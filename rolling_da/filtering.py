import datetime
import math
import time
from collections import deque
from functools import partial
from pathlib import Path

import lightning.pytorch as pl
import torch

import rolling_da.prob_path
from rolling_da.assimilation import (
    CheckpointPolicy,
    Checkpointer,
    FilteringData,
    checkpoint_path,
    gather_members,
    parameters_hash,
    resume_checkpoint,
    write_metrics,
    sampled_observations,
    build_observation_operator,
    check_frame,
    configure_conditioning,
    configure_inference,
    date_isoformat,
    datetime_tuple,
    derive_seeds,
    extend_data,
    filter_date_count,
    latent_crps,
    load_config,
    load_models,
    prepare_data,
    run_validation,
    setup_data_modules,
    source_residual_rmse,
    teardown_data_modules,
    write_outputs,
)
from rolling_da.cobalt import TaskContext
from rolling_da.conditioning import ObservedFrames


def _sample_model(noise_level, x, *, denoiser, date):
    return denoiser(x, noise_level, date=date)


class Filter(pl.LightningModule):
    """Filtering: a rolling window advances one conditioned frame per cycle.

    Each cycle conditions the window's observed frames by MMPS or the soft mask,
    whichever group the experiment carries.

    Ensemble members are spread across ranks. Rank 0 loads every frame and
    shares truth, observation and context with the other ranks.

    Parameters
    ----------
    models : object
        Loaded denoiser, autoencoder, probability path and diffusion frames.
    data : FilteringData
        Prepared truth, dates, observation operator and seeds.
    observations : callable
        Provider of frame observations and variances.
    inference : InferenceConfig
        Inference and ensemble settings.
    parameters : mapping
        Experiment parameters.
    output_dir : str or path-like
        Output and checkpoint directory.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint and deadline policy.

    Raises
    ------
    ValueError
        If the rolling model has no clean context frames.
    """

    def __init__(
        self, models, data, observations, inference, parameters, output_dir, checkpoint_policy=None,
    ):
        super().__init__()
        if models.diffusion_frames.clean_frame_count < 1:
            raise ValueError(
                'Filtering requires at least one clean frame; the denoiser has '
                'rolling_diffusion_frames->clean_frame_frac giving none'
            )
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
        self.physical_grid_shape = data.physical_grid_shape
        self.physical_channel_count = data.physical_channel_count
        self.context_channel_count = data.context_channel_count
        self.observation_operator = data.observation_operator
        self.observation_operator.validate(
            self.assimilation_frame_count,
            math.prod(self.physical_grid_shape),
            self.physical_channel_count,
        )
        self._set_up_data_modules = []
        self.ensemble_batches = []
        self.history = deque(maxlen=self.diffusion_frames.clean_frame_count)

        if len(data.dates) < 2:
            raise ValueError(
                'Filtering needs at least two dates to date its clean frames; increase '
                'denoiser_inference->inference_frame_count'
            )
        for name in ('dates', 'latent_mean', 'latent_effective_std'):
            self.register_buffer(name, getattr(data, name), persistent=False)
        datetime_now = datetime.datetime(*self.dates[0].numpy())
        datetime_delta = datetime.datetime(*self.dates[1].numpy()) - datetime_now
        self.register_buffer('previous_dates_descending', torch.stack([
            torch.tensor(datetime_tuple(datetime_now - i * datetime_delta))
            for i in range(self.diffusion_frames.clean_frame_count)
        ]))
        self.observations = observations
        self.seeds = data.seeds
        self.conditioning = configure_conditioning(parameters, models, data)
        # Frozen models are reloaded from their training checkpoints, never saved.
        self.strict_loading = False
        self.checkpointer = Checkpointer(
            checkpoint_path(output_dir),
            checkpoint_policy or CheckpointPolicy(),
            parameters_hash(parameters),
        )
        self._resume = None
        self._start_frame = 0
        self._committed = None
        self._rows = []

    def on_load_checkpoint(self, checkpoint):
        self._resume = checkpoint['assimilation']
        self._start_frame = self._resume['committed'] + 1

    def on_save_checkpoint(self, checkpoint):
        checkpoint['state_dict'] = {}
        members = []
        windows, t_globals, generators, trajectories = [], [], [], []
        for ensemble_batch in self.ensemble_batches:
            members.extend(ensemble_batch['member_ids'].tolist())
            windows.append(ensemble_batch['window'])
            t_globals.append(ensemble_batch['t_global'])
            generators.extend(generator.get_state() for generator in ensemble_batch['generators'])
            trajectories.append(torch.stack(ensemble_batch['trajectories'], dim=1))
        generator_size = torch.Generator(device=self.device).get_state().shape
        frame_count = self._committed + 1
        empty = (0, *self.latent_shape)
        states = {
            'window': torch.cat(windows) if windows else torch.zeros(0, self.diffusion_frames.frame_count, *self.latent_shape),
            't_global': torch.cat(t_globals) if t_globals else torch.zeros(0),
            'generator': torch.stack(generators) if generators else torch.zeros(0, *generator_size, dtype=torch.uint8),
            'trajectory': torch.cat(trajectories) if trajectories else torch.zeros(empty[0], frame_count, *empty[1:]),
        }
        checkpoint['assimilation'] = {
            **self.checkpointer.metadata(),
            'committed': self._committed,
            'device_type': self.device.type,
            'members': gather_members(self, members, states, self.inference.ensemble_size),
            'history': [
                tuple(value.detach().cpu() if torch.is_tensor(value) else value for value in entry)
                for entry in self.history
            ],
            'rows': list(self._rows),
        }

    def _restore(self, resume):
        if resume['device_type'] != self.device.type:
            raise ValueError(
                f'Checkpoint was saved on {resume["device_type"]}; resuming on '
                f'{self.device.type} would not reproduce its random streams'
            )
        members = resume['members']
        for ensemble_batch in self.ensemble_batches:
            ids = ensemble_batch['member_ids']
            ensemble_batch['window'] = members['window'][ids].clone()
            ensemble_batch['t_global'] = members['t_global'][ids].clone()
            ensemble_batch['trajectories'] = list(members['trajectory'][ids].unbind(1))
            for generator, state in zip(ensemble_batch['generators'], members['generator'][ids]):
                generator.set_state(state.clone())
        self.history.extend(
            tuple(value.to(self.device) if torch.is_tensor(value) else value for value in entry)
            for entry in resume['history']
        )
        self._rows = list(resume['rows'])
        self._committed = resume['committed']

    def on_validation_start(self):
        self.observation_operator = self.observation_operator.to(self.device)
        member_ids = list(range(
            self.trainer.global_rank,
            self.inference.ensemble_size,
            self.trainer.world_size,
        ))
        batch_size = self.inference.batch_size
        self.ensemble_batches = []
        for offset in range(0, len(member_ids), batch_size):
            batch_member_ids = member_ids[offset:offset + batch_size]
            generators = [
                torch.Generator(device=self.device).manual_seed(self.seeds.member(member_id))
                for member_id in batch_member_ids
            ]
            self.ensemble_batches.append({
                'member_ids': torch.tensor(batch_member_ids),
                'generators': generators,
                't_global': None,
                'window': None,
                'trajectories': [],
            })
        self.history.clear()
        self._rows = []
        resume, self._resume = self._resume, None
        if resume is not None:
            self._restore(resume)
        self.checkpointer.start(self.trainer, None if resume is None else resume['timings'])

    def val_dataloader(self):
        loader, self._set_up_data_modules = setup_data_modules(
            dict(physical=self.physical_data_module, latent=self.latent_data_module),
            self.assimilation_frame_count,
            load=self.trainer.is_global_zero,
            method_name='Filtering',
            start=self._start_frame,
        )
        return loader

    def _observe_window(self, latent_window, frame_indices, timestamps, context):
        return self.observation_operator.latent_window(
            latent_window,
            frame_indices,
            self.autoencoder,
            self.latent_mean, self.latent_effective_std,
            timestamps,
            context,
        )

    def _shared_data_frame(self, batch, batch_idx):
        position_count = math.prod(self.physical_grid_shape)
        observation_variance = self.observation_operator.variance(batch_idx, self.latent_mean)
        observation_count = len(observation_variance)
        if self.trainer.is_global_zero:
            state, context, truth = check_frame(batch, self.dates[batch_idx], self.data)
            truth = truth.to(device=self.device, dtype=self.latent_mean.dtype)
            observation, observation_variance = self.observations(batch_idx, state)
            observation = observation.to(device=self.device, dtype=truth.dtype)
            context = context.to(device=self.device, dtype=truth.dtype)
        else:
            truth = self.latent_mean.new_zeros(self.latent_shape)
            observation = self.latent_mean.new_zeros(observation_count)
            context = self.latent_mean.new_zeros(position_count, self.context_channel_count)
        truth = self.trainer.strategy.reduce(truth, reduce_op='sum')
        observation = self.trainer.strategy.reduce(observation, reduce_op='sum')
        context = self.trainer.strategy.reduce(context, reduce_op='sum')
        return truth, observation, observation_variance, context

    def _initialize_ensemble(self, truth):
        frame_count = self.diffusion_frames.frame_count
        for ensemble_batch in self.ensemble_batches:
            member_count = len(ensemble_batch['member_ids'])
            first = truth.expand(member_count, -1, -1, -1)
            first = first + self.inference.initial_state_noise_scale * self.diffusion_frames._randn(first.shape, generators=ensemble_batch['generators'], device=truth.device, dtype=truth.dtype)
            window = first[:, None].expand(-1, frame_count, -1, -1, -1).clone()
            t_global = window.new_ones(member_count)
            noise_level = self.prob_path.noise_level(self.diffusion_frames.batch_t(t_global))
            window += self.diffusion_frames.sample_noise(
                noise_level, window.shape,
                generators=ensemble_batch['generators'], dtype=window.dtype, device=window.device,
            )
            ensemble_batch['t_global'] = t_global.detach().cpu()
            ensemble_batch['window'] = window.detach().cpu()
            ensemble_batch['trajectories'].append(first.detach().cpu())

    def _record_cycle_diagnostics(self, truth, observation, frame_index):
        latent_sum = torch.zeros_like(truth)
        predicted_sum = observation.new_zeros(observation.shape)
        local_count = truth.new_zeros(())
        local_timing_count = truth.new_zeros(())
        local_timing_sum = truth.new_zeros(())
        local_timing_min = truth.new_tensor(float('inf'))
        local_timing_max = truth.new_tensor(float('-inf'))
        for ensemble_batch in self.ensemble_batches:
            analysis = ensemble_batch['current_analysis']
            predicted = ensemble_batch['current_predicted_observation']
            sampling_time = ensemble_batch.pop('current_sampling_time')
            latent_sum += analysis.sum(dim=0)
            predicted_sum += predicted.sum(dim=0)
            local_count += len(analysis)
            local_timing_count += 1
            local_timing_sum += sampling_time
            local_timing_min = torch.minimum(
                local_timing_min, local_timing_min.new_tensor(sampling_time),
            )
            local_timing_max = torch.maximum(
                local_timing_max, local_timing_max.new_tensor(sampling_time),
            )

        # CRPS needs every member's analysis in one place.
        local_analyses = [ensemble_batch['current_analysis'] for ensemble_batch in self.ensemble_batches]
        ensemble = gather_members(
            self,
            [member_id for ensemble_batch in self.ensemble_batches for member_id in ensemble_batch['member_ids'].tolist()],
            {'analysis': torch.cat(local_analyses) if local_analyses else truth.new_zeros(0, *truth.shape)},
            self.inference.ensemble_size,
        )['analysis']
        count = self.trainer.strategy.reduce(local_count, reduce_op='sum')
        latent_sum = self.trainer.strategy.reduce(latent_sum, reduce_op='sum')
        predicted_sum = self.trainer.strategy.reduce(predicted_sum, reduce_op='sum')
        ensemble_mean = latent_sum / count
        local_squared_deviation = torch.zeros_like(truth)
        for ensemble_batch in self.ensemble_batches:
            analysis = ensemble_batch.pop('current_analysis')
            ensemble_batch.pop('current_predicted_observation')
            local_squared_deviation += (
                analysis - ensemble_mean
            ).square().sum(dim=0)
        squared_deviation = self.trainer.strategy.reduce(
            local_squared_deviation, reduce_op='sum',
        )
        timing_count = self.trainer.strategy.reduce(
            local_timing_count, reduce_op='sum',
        )
        timing_sum = self.trainer.strategy.reduce(
            local_timing_sum, reduce_op='sum',
        )
        timing_min = self.trainer.strategy.reduce(
            local_timing_min, reduce_op='min',
        )
        timing_max = self.trainer.strategy.reduce(
            local_timing_max, reduce_op='max',
        )
        if not self.trainer.is_global_zero:
            return None

        residual = predicted_sum / count - observation
        diagnostics = {
            'time_index': frame_index,
            'datetime': date_isoformat(self.dates[frame_index]),
            'latent_ensemble_mean_rmse': (
                ensemble_mean - truth
            ).square().mean().sqrt().item(),
            'latent_spread': (
                squared_deviation / count
            ).mean().sqrt().item(),
            'latent_crps': latent_crps(ensemble.to(truth), truth).item(),
            'observation_residual_rmse': (
                residual.square().mean().sqrt().item()
                if residual.numel() else float('nan')
            ),
            'sampling_time_s_min': timing_min.item(),
            'sampling_time_s_mean': (timing_sum / timing_count).item(),
            'sampling_time_s_max': timing_max.item(),
        }
        diagnostics.update(source_residual_rmse(self.observation_operator, frame_index, residual))
        return diagnostics

    def validation_step(self, batch, batch_idx):
        frame = self._start_frame + batch_idx
        diagnostics = self._cycle(batch, frame)
        if self.trainer.is_global_zero:
            self._rows.append({'step': frame, **diagnostics})
        self._committed = frame
        self.checkpointer.boundary(frame, final=frame + 1 == self.assimilation_frame_count)
        return diagnostics

    def _cycle(self, batch, batch_idx):
        """Assimilate one frame.

        Parameters
        ----------
        batch : mapping
            Physical and latent truth for this cycle.
        batch_idx : int
            Frame index.

        Returns
        -------
        dict or None
            Diagnostics on rank zero; None on other ranks.

        Raises
        ------
        RuntimeError
            If the sampler does not generate exactly one frame.
        """
        truth, observation, observation_variance, context = self._shared_data_frame(batch, batch_idx)

        if batch_idx == 0:
            self.history.extend(reversed(list((
                batch_idx, self.previous_dates_descending[i:i+1],
                context[None],
                observation, observation_variance,
            ) for i in range(self.diffusion_frames.clean_frame_count))))
            self._initialize_ensemble(truth)
            for ensemble_batch in self.ensemble_batches:
                first = ensemble_batch['trajectories'][0].to(self.device)
                predicted_observation = self._observe_window(
                    first[:, None], [0], self.dates[:1], context[None],
                ).reshape(len(first), -1)
                ensemble_batch['current_sampling_time'] = 0.0
                ensemble_batch['current_analysis'] = first
                ensemble_batch['current_predicted_observation'] = predicted_observation
            return self._record_cycle_diagnostics(truth, observation, batch_idx)

        current_entry = (
            batch_idx, self.dates[batch_idx:batch_idx+1],
            context[None],
            observation, observation_variance,
        )

        observed_indices, *observed = zip(*self.history, current_entry)
        (
            observed_dates,
            observed_context,
            observed_observation,
            observed_variance,
        ) = map(torch.cat, observed)
        future_count = self.diffusion_frames.frame_count - self.diffusion_frames.clean_frame_count
        date_window = torch.cat((
            observed_dates[:-1], self.dates[batch_idx:batch_idx+future_count],
        ))
        observation_operator = partial(
            self._observe_window,
            frame_indices=observed_indices, timestamps=observed_dates, context=observed_context,
        )
        frame_observations = tuple(entry[3] for entry in (*self.history, current_entry))
        for ensemble_batch in self.ensemble_batches:
            member_count = len(ensemble_batch['member_ids'])
            window = ensemble_batch['window'].to(self.device)
            t_global = ensemble_batch['t_global'].to(self.device)
            conditioning = self.conditioning.observing(ObservedFrames(
                frame_indices=observed_indices,
                timestamps=observed_dates,
                context=observed_context,
                observation=observed_observation.expand(member_count, -1),
                variance=observed_variance.expand(member_count, -1),
                operator=observation_operator,
                observations=frame_observations,
            ))
            model = partial(
                _sample_model,
                denoiser=conditioning.wrap_denoiser(self.denoiser),
                date=date_window[None].expand(member_count, -1, -1),
            )
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            t_global, window, generated = self.diffusion_frames.sample(
                self.prob_path,
                model,
                self.solver,
                self.inference.sampling_steps_per_frame,
                t_global,
                window,
                generators=ensemble_batch['generators'],
                conditioning=conditioning,
            )
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            ensemble_batch['current_sampling_time'] = time.perf_counter() - started
            if generated.shape[1] != 1:
                raise RuntimeError(f'Filtering expected one generated frame, got {generated.shape[1]}')
            analysis = generated[:, 0]
            predicted_observation = self._observe_window(
                analysis[:, None], [batch_idx],
                self.dates[batch_idx:batch_idx+1], context[None],
            ).reshape(len(analysis), -1)
            ensemble_batch['t_global'] = t_global.detach().cpu()
            ensemble_batch['window'] = window.detach().cpu()
            ensemble_batch['trajectories'].append(analysis.detach().cpu())
            ensemble_batch['current_analysis'] = analysis
            ensemble_batch['current_predicted_observation'] = predicted_observation

        diagnostics = self._record_cycle_diagnostics(truth, observation, batch_idx)
        self.history.append(current_entry)
        return diagnostics

    def on_validation_epoch_end(self):
        if self._committed != self.assimilation_frame_count - 1:
            raise RuntimeError('Filtering ended before committing every frame')
        member_ids = [
            member_id for ensemble_batch in self.ensemble_batches
            for member_id in ensemble_batch['member_ids'].tolist()
        ]
        trajectories = [
            torch.stack(ensemble_batch['trajectories'], dim=1) for ensemble_batch in self.ensemble_batches
        ]
        empty = torch.zeros(0, self.assimilation_frame_count, *self.latent_shape)
        gathered = gather_members(
            self, member_ids,
            {'trajectory': torch.cat(trajectories) if trajectories else empty},
            self.inference.ensemble_size,
        )
        if self.trainer.is_global_zero:
            write_metrics(self.output_dir, self._rows)
            write_outputs(
                self.output_dir,
                member_ids=torch.arange(self.inference.ensemble_size),
                analyses=gathered['trajectory'],
                timestamps=self.dates[:self.assimilation_frame_count],
                operator=self.observation_operator,
                provenance=self.seeds.provenance(),
            )
        self.checkpointer.finish()
        self.ensemble_batches.clear()

    def on_validation_end(self):
        teardown_data_modules(self._set_up_data_modules)


def filtering_data(config, inference, diffusion_frames):
    """Prepare filtering data, observations and seeds.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved experiment configuration.
    inference : InferenceConfig
        Inference settings.
    diffusion_frames : DiffusionFrames
        Rolling window schedule.

    Returns
    -------
    FilteringData
        Prepared filtering inputs.
    """
    seeds = derive_seeds(inference.rng_seed, inference.first_datetime)
    data = prepare_data(config, inference, filter_date_count(inference, diffusion_frames))
    return extend_data(
        data,
        FilteringData,
        observation_operator=build_observation_operator(config, data, inference, seeds),
        seeds=seeds,
    )


def filtering(
    context: TaskContext,
    accelerator,
    devices,
    num_nodes=1,
    callbacks=(),
):
    config = load_config(context.experiment.alt_id, 'Filtering')
    models = load_models(config, rolling_da.prob_path.RollingDiffusionFrames)
    inference = configure_inference(config.parameters, models.diffusion_frames)
    data = filtering_data(config, inference, models.diffusion_frames)
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    module = Filter(
        models, data, sampled_observations(data), inference, config.parameters, output_dir,
        checkpoint_policy=CheckpointPolicy.from_environment(),
    )
    run_validation(
        module, output_dir, config.parameters, accelerator, devices, num_nodes, callbacks,
        ckpt_path=resume_checkpoint(output_dir, config.parameters),
    )
