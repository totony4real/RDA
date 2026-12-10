import dataclasses
import math
import time
from functools import partial
from pathlib import Path

import lightning.pytorch as pl
import torch
from einops import repeat

import rolling_da.appa.diffusion
import rolling_da.prob_path
from rolling_da.conditioning import MMPSConditioning, ObservedFrames, SelectFrames
from rolling_da.assimilation import (
    CheckpointPolicy,
    Checkpointer,
    ReanalysisData,
    checkpoint_path,
    parameters_hash,
    resume_checkpoint,
    write_metrics,
    sampled_observations,
    build_observation_operator,
    check_frame,
    configure_inference,
    configure_conditioning,
    configure_initial_state_guidance,
    configure_trajectory,
    date_isoformat,
    derive_seeds,
    extend_data,
    load_config,
    load_models,
    noised_initial_state,
    prepare_data,
    run_validation,
    setup_data_modules,
    source_residual_rmse,
    teardown_data_modules,
    trajectory_geometry,
    write_outputs,
)

# MMPS strength and clip of the first-frame guidance (``initial_state_guidance``).
INITIAL_STATE_STRENGTH = 1.0
INITIAL_STATE_CLIP = 0.0

__all__ = ['Reanalysis', 'ReanalysisData', 'reanalysis', 'reanalysis_data', 'trajectory_geometry']


class Reanalysis(pl.LightningModule):
    """APPA reanalysis of one member: the whole padded trajectory, conditioned per blanket.

    Each blanket conditions on its frames' observations by MMPS or the soft mask,
    whichever group the experiment carries. With ``reanalysis->initial_state_guidance``,
    the blanket holding the first frame also observes that frame's latent state (MMPS):
    the latent truth plus ``initial_state_noise_scale`` noise from the member's
    ``initial_state`` stream, with variance the scale squared, as filtering starts
    from the noised truth. That observation is its own MMPS term, solved apart from
    the observations', with strength 1 and no clip.

    Blankets are spread across ranks; every rank loads the frames its blankets cover.

    Parameters
    ----------
    models : object
        Loaded denoiser, autoencoder, probability path and diffusion frames.
    data : ReanalysisData
        Prepared truth, dates, blanket geometry, observation operator and seeds.
    observations : callable
        Provider of frame observations and variances.
    inference : InferenceConfig
        Inference settings.
    parameters : mapping
        Experiment parameters.
    output_dir : str or path-like
        Output and checkpoint directory.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint and deadline policy.
    """

    def __init__(
        self, models, data, observations, inference, parameters, output_dir, checkpoint_policy=None,
    ):
        super().__init__()
        self.denoiser = models.denoiser
        self.autoencoder = models.autoencoder
        self.prob_path = models.prob_path
        self.diffusion_frames = models.diffusion_frames
        self.inference = inference
        self.parameters_config = parameters
        self.solver = rolling_da.prob_path.configure_solver(parameters)
        self.output_dir = Path(output_dir)
        self.data = data
        self.physical_data_module = data.physical_data_module
        self.latent_data_module = data.latent_data_module
        self.latent_shape = data.latent_shape
        self.assimilation_frame_count = data.assimilation_frame_count
        self.padded_frame_count = data.padded_frame_count
        self.blanket_size = data.blanket_size
        self.blanket_stride = data.blanket_stride
        self.physical_grid_shape = data.physical_grid_shape
        self.physical_channel_count = data.physical_channel_count
        self.context_channel_count = data.context_channel_count
        self.observation_operator = data.observation_operator
        self.observation_operator.validate(
            self.assimilation_frame_count,
            math.prod(self.physical_grid_shape),
            self.physical_channel_count,
        )
        for name in ('dates', 'latent_mean', 'latent_effective_std'):
            self.register_buffer(name, getattr(data, name), persistent=False)
        self.observations = observations
        self.seeds = data.seeds
        self.conditioning = configure_conditioning(parameters, models, data)
        self.initial_state_variance = configure_initial_state_guidance(parameters, inference)
        self.member_id = data.member_id
        self._set_up_data_modules = []
        self._frame_cache = {}
        self._truth = []
        self._trajectory = None
        self._rows = []
        # Frozen models are reloaded from their training checkpoints, never saved.
        self.strict_loading = False
        self.checkpointer = Checkpointer(
            checkpoint_path(output_dir),
            checkpoint_policy or CheckpointPolicy(),
            parameters_hash(parameters),
        )
        self._resume = None
        self._sampler_state = None

    def setup(self, stage):
        # Once per task, not once per node: remove outputs of an earlier attempt.
        if self.trainer.is_global_zero:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir/'trajectories.pt').unlink(missing_ok=True)
            for temporary_path in self.output_dir.glob('.*.tmp'):
                temporary_path.unlink(missing_ok=True)
        self.trainer.strategy.barrier('reanalysis-setup')

    def on_load_checkpoint(self, checkpoint):
        self._resume = checkpoint['assimilation']

    def on_save_checkpoint(self, checkpoint):
        # Every rank holds the same trajectory; rank 0's generator drives the noise.
        checkpoint['state_dict'] = {}
        checkpoint['assimilation'] = {
            **self.checkpointer.metadata(),
            'committed': self._sampler_state['step'],
            'device_type': self.device.type,
            'member_id': self.member_id,
            'trajectory': self._sampler_state['trajectory'],
            'generator': self._sampler_state['generator'],
        }

    @property
    def blanket_count(self):
        return (
            (self.padded_frame_count - self.blanket_size)
            // self.blanket_stride
            + 1
        )

    def on_validation_start(self):
        assignments = torch.arange(self.blanket_count).tensor_split(self.trainer.world_size)
        self.local_blanket_ids = tuple(
            int(value) for value in assignments[self.trainer.global_rank]
        )
        required_frames = set()
        for blanket_id in self.local_blanket_ids:
            start = blanket_id * self.blanket_stride
            required_frames.update(range(
                start, min(start + self.blanket_size, self.assimilation_frame_count),
            ))
        if self.trainer.is_global_zero:
            required_frames.update(range(self.assimilation_frame_count))
        self.required_frames = required_frames
        self.device_observation_operator = self.observation_operator.to(self.device)
        self._frame_cache.clear()
        self._truth.clear()
        self._trajectory = None
        self._rows = []
        resume = self._resume
        if resume is not None:
            if resume['device_type'] != self.device.type:
                raise ValueError(
                    f'Checkpoint was saved on {resume["device_type"]}; resuming on '
                    f'{self.device.type} would not reproduce its random streams'
                )
            if resume['member_id'] != self.member_id:
                raise ValueError(f'Checkpoint belongs to member {resume["member_id"]}, not {self.member_id}')
        self.checkpointer.start(self.trainer, None if resume is None else resume['timings'])

    def val_dataloader(self):
        loader, self._set_up_data_modules = setup_data_modules(
            dict(physical=self.physical_data_module, latent=self.latent_data_module),
            self.assimilation_frame_count,
            load=True,
            method_name='Reanalysis',
        )
        return loader

    def _cache_frame(self, batch, frame_index):
        state, context, truth = check_frame(batch, self.dates[frame_index], self.data)
        if self.trainer.is_global_zero:
            self._truth.append(truth.detach().cpu())
        if frame_index not in self.required_frames:
            return
        observation, variance = self.observations(frame_index, state)
        self._frame_cache[frame_index] = {
            'observation': observation.detach().cpu(),
            'variance': variance.detach().cpu(),
            'context': context.detach().cpu(),
        }
        if frame_index == 0 and self.initial_state_variance is not None:
            self._frame_cache[0]['initial_state'] = noised_initial_state(
                truth.detach().cpu(),
                self.inference.initial_state_noise_scale,
                self.seeds.initial_state(self.member_id),
            )

    def _denoise_blanket(
        self, latent_window, noise_level, *, date, blanket_id,
    ):
        start = blanket_id * self.blanket_stride
        stop = min(start + self.blanket_size, self.assimilation_frame_count)
        frame_indices = tuple(range(start, stop))
        if not frame_indices:
            return self.denoiser(latent_window, noise_level, date=date)
        entries = [self._frame_cache[index] for index in frame_indices]
        observation = torch.cat([
            entry['observation'] for entry in entries
        ]).to(self.device)
        variance = torch.cat([
            entry['variance'] for entry in entries
        ]).to(self.device)
        context = torch.stack([
            entry['context'] for entry in entries
        ]).to(self.device)
        timestamps = self.dates[list(frame_indices)]
        observation_operator = partial(
            self.device_observation_operator.latent_window,
            frame_indices=frame_indices,
            autoencoder=self.autoencoder,
            latent_mean=self.latent_mean,
            latent_effective_std=self.latent_effective_std,
            timestamps=timestamps,
            context=context,
        )
        conditioning = self.conditioning.observing(ObservedFrames(
            frame_indices=frame_indices,
            timestamps=timestamps,
            context=context,
            observation=repeat(observation, '... -> B ...', B=latent_window.shape[0]),
            variance=repeat(variance, '... -> B ...', B=latent_window.shape[0]),
            operator=observation_operator,
            observations=tuple(entry['observation'] for entry in entries),
        ))
        if self.initial_state_variance is not None and start == 0:
            # The first frame sits at the blanket's position 0; its own term guides
            # at full strength, unclipped, whatever the observations' mmps settings.
            # configure_initial_state_guidance allows this only with MMPS.
            assert isinstance(conditioning, MMPSConditioning)
            initial_state = entries[0]['initial_state'].to(self.device).flatten()
            initial_state_term = rolling_da.appa.diffusion.MMPSTerm(
                SelectFrames((0,)),
                repeat(initial_state, '... -> B ...', B=latent_window.shape[0]),
                torch.full_like(initial_state, self.initial_state_variance),
                strength_coefficient=INITIAL_STATE_STRENGTH,
                clip=INITIAL_STATE_CLIP,
            )
            conditioning = dataclasses.replace(
                conditioning, terms=(*conditioning.terms, initial_state_term),
            )
        return conditioning.wrap_denoiser(self.denoiser)(latent_window, noise_level, date=date)

    def _sample(self):
        trajectory_denoiser = (
            rolling_da.appa.diffusion.DistributedOverlappingTrajectoryDenoiser(
                self._denoise_blanket,
                self.blanket_size,
                self.blanket_stride,
                rank=self.trainer.global_rank,
                world_size=self.trainer.world_size,
                all_gather=self.all_gather,
            )
        )
        dates = self.dates[None].expand(1, -1, -1)

        def model(noise_level, trajectory):
            return trajectory_denoiser(trajectory, noise_level, date=dates)

        generator = torch.Generator(device=self.device).manual_seed(self.seeds.member(self.member_id))
        steps = int(self.inference.window_sampling_steps)
        resume, self._resume = self._resume, None
        start_step, initial_state = 0, None
        if resume is not None:
            start_step = resume['committed']
            initial_state = resume['trajectory'].to(self.device)
            generator.set_state(resume['generator'].clone())

        def on_step(step, x):
            # A boundary is one solver step; the last one is followed by outputs.
            self._sampler_state = {
                'step': step, 'trajectory': x.detach().cpu(), 'generator': generator.get_state(),
            }
            self.checkpointer.boundary(step, final=step == steps)

        self.checkpointer.restart_clock()
        return self.diffusion_frames.sample_trajectory(
            self.prob_path,
            model,
            self.solver,
            steps,
            (1, self.padded_frame_count, *self.latent_shape),
            generator=generator,
            device=self.device,
            dtype=self.latent_mean.dtype,
            start_step=start_step,
            initial_state=initial_state,
            on_step=on_step,
            rank=self.trainer.global_rank,
            broadcast=self.trainer.strategy.broadcast if self.trainer.world_size > 1 else None,
            conditioning=self.conditioning,
        )

    def _diagnostics(self, trajectory, sampling_time):
        truth = torch.stack(self._truth).to(self.device)
        rows = []
        for frame_index in range(self.assimilation_frame_count):
            analysis = trajectory[0, frame_index]
            entry = self._frame_cache[frame_index]
            predicted = self.device_observation_operator.latent_window(
                analysis[None, None],
                (frame_index,),
                self.autoencoder,
                self.latent_mean,
                self.latent_effective_std,
                self.dates[frame_index:frame_index + 1],
                entry['context'][None].to(self.device),
            )[0]
            observation = entry['observation'].to(self.device)
            residual = predicted - observation
            row = {
                'time_index': frame_index,
                'datetime': date_isoformat(self.dates[frame_index]),
                'latent_rmse': (
                    analysis - truth[frame_index]
                ).square().mean().sqrt().item(),
                'observation_residual_rmse': (
                    residual.square().mean().sqrt().item()
                ),
                'sampling_time_s': sampling_time,
            }
            row.update(source_residual_rmse(
                self.device_observation_operator, frame_index, residual,
            ))
            rows.append(row)
        return rows

    def validation_step(self, batch, batch_idx):
        self._cache_frame(batch, batch_idx)
        if batch_idx + 1 != self.assimilation_frame_count:
            return None
        self.trainer.strategy.barrier()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        trajectory = self._sample()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = trajectory.new_tensor(time.perf_counter() - started)
        sampling_time = self.trainer.strategy.reduce(
            elapsed, reduce_op='max',
        ).item()
        trajectory = trajectory[:, :self.assimilation_frame_count]
        if not self.trainer.is_global_zero:
            return None
        self._trajectory = trajectory.detach().cpu()
        rows = self._diagnostics(trajectory, sampling_time)
        self._rows = [{'step': batch_idx, **row} for row in rows]
        return rows

    def on_validation_epoch_end(self):
        if self.trainer.is_global_zero and self._trajectory is not None:
            write_metrics(self.output_dir, self._rows)
            write_outputs(
                self.output_dir,
                member_ids=torch.tensor([self.member_id]),
                analyses=self._trajectory,
                timestamps=self.dates[:self.assimilation_frame_count],
                operator=self.observation_operator,
                provenance=self.seeds.provenance(),
            )
        self.checkpointer.finish()

    def on_validation_end(self):
        teardown_data_modules(self._set_up_data_modules)
        self._frame_cache.clear()
        self._truth.clear()



def reanalysis_data(config, inference, diffusion_frames, member_id):
    """Load reanalysis's padded dates, data modules, observation operator and seeds.

    ``member_id`` is the ensemble member the task samples.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved experiment configuration.
    inference : InferenceConfig
        Inference settings.
    diffusion_frames : DiffusionFrames
        Model's temporal diffusion schedule.
    member_id : int
        Ensemble member sampled by this task.

    Returns
    -------
    ReanalysisData
        Prepared reanalysis inputs.

    Raises
    ------
    ValueError
        If ``member_id`` is outside the ensemble.
    """
    if not 0 <= member_id < inference.ensemble_size:
        raise ValueError(
            f'Reanalysis member {member_id} is outside denoiser_inference->ensemble_size '
            f'{inference.ensemble_size}'
        )
    padded_count, blanket_stride = configure_trajectory(
        config.parameters, inference, diffusion_frames,
    )
    seeds = derive_seeds(inference.rng_seed, inference.first_datetime)
    data = prepare_data(config, inference, padded_count)
    data = extend_data(
        data,
        ReanalysisData,
        observation_operator=build_observation_operator(config, data, inference, seeds),
        seeds=seeds,
        member_id=member_id,
        padded_frame_count=padded_count,
        blanket_size=diffusion_frames.frame_count,
        blanket_stride=blanket_stride,
    )
    data.dates = data.dates[:padded_count]
    return data


def reanalysis(
    context,
    accelerator,
    devices,
    num_nodes=1,
    callbacks=(),
    *,
    member_id,
):
    config = load_config(context.experiment.alt_id, 'Reanalysis')
    models = load_models(config, rolling_da.prob_path.UniformDiffusionFrames)
    inference = configure_inference(config.parameters, models.diffusion_frames)
    data = reanalysis_data(config, inference, models.diffusion_frames, member_id)
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    module = Reanalysis(
        models, data, sampled_observations(data), inference, config.parameters, output_dir,
        checkpoint_policy=CheckpointPolicy.from_environment(),
    )
    run_validation(
        module, output_dir, config.parameters, accelerator, devices, num_nodes, callbacks,
        ckpt_path=resume_checkpoint(output_dir, config.parameters),
    )
