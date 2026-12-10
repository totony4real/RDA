"""DiffDA assimilation: cycle a one-frame forecast and a DiffDA analysis per member.

For every frame after the first and every ensemble member:

1. **Forecast.** Run the forecast strategy of the DiffDA model's forecast
   experiment (``dataset_sources->forecast_experiment_alt_id``) from the member's ``c`` most recent analyses, lead one frame.
2. **Analysis.** Sample the scaled residual ``r`` from DiffDA conditioned on that
   forecast ``f``, guided by the frame's observation (MMPS or soft mask, acting on
   the full state ``f + s * r``), and take ``f + s * r`` as the analysis.
3. **Advance.** Append the analysis to the member's history.

The first frame's analysis and the history before it are the true frames plus
``denoiser_inference->initial_state_noise_scale`` noise, one draw of the whole
history from the member's generator. Members are spread across ranks as in filtering; each member's forecast
and analysis noise come from one generator of the ``member`` stream. A boundary
is one cycle.
"""
import datetime
import math
import time
from pathlib import Path

import lightning.pytorch as pl
import h5py
import numpy as np
import torch
from einops import rearrange

import rolling_da.prob_path
from rolling_da import diffda, forecasting
from rolling_da.assimilation import (
    LATENT_GRID_SHAPE,
    CheckpointPolicy,
    Checkpointer,
    FilteringData,
    build_observation_operator,
    check_frame,
    checkpoint_path,
    configure_conditioning,
    configure_inference,
    date_isoformat,
    datetime_tuple,
    derive_seeds,
    extend_data,
    gather_members,
    load_config,
    load_models,
    parameters_hash,
    prepare_data,
    resume_checkpoint,
    run_validation,
    sampled_observations,
    setup_data_modules,
    source_residual_rmse,
    teardown_data_modules,
    write_metrics,
    write_outputs,
)
from rolling_da.cobalt import TaskContext
from rolling_da.conditioning import ObservedFrames, StateView

METHOD_NAME = 'DiffDA assimilation'


class ConditionedDenoiser(torch.nn.Module):
    """DiffDA's denoiser with its forecast condition bound.

    Parameters
    ----------
    denoiser : torch.nn.Module
        Conditional DiffDA denoiser.
    condition : torch.Tensor
        Forecast supplied to the denoiser.
    """

    def __init__(self, denoiser, condition):
        super().__init__()
        self.denoiser = denoiser
        self.condition = condition

    @property
    def prob_path(self):
        return self.denoiser.prob_path

    def forward(self, x, noise_level, **kwargs):
        return self.denoiser(x, noise_level, condition=self.condition, **kwargs)


class DiffDACycle(pl.LightningModule):
    """DiffDA assimilation of every frame, for every member.

    Parameters
    ----------
    models : object
        Loaded DiffDA denoiser, autoencoder, probability path and diffusion frames.
    forecast : ForecastSettings
        Forecast model, strategy and settings from the DiffDA model's forecast
        experiment, plus residual scale and initial history.
    data : AssimilationData
        Prepared assimilation data and observation operator.
    observations : callable
        Provider of frame observations and variances.
    inference : InferenceConfig
        Inference and ensemble settings.
    parameters : mapping
        Experiment parameters used for conditioning and checkpoint provenance.
    output_dir : str or path-like
        Output directory.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint and deadline policy.

    Raises
    ------
    ValueError
        If the DiffDA model does not use uniform one-frame windows, or fewer
        than two dates are available.
    """

    def __init__(
        self, models, forecast, data, observations, inference, parameters, output_dir,
        checkpoint_policy=None,
    ):
        """Initialize the assimilation cycle.

        Parameters
        ----------
        models : object
            Loaded DiffDA model components.
        forecast : ForecastSettings
            Forecast model, strategy, residual scale and initial history.
        data : AssimilationData
            Prepared assimilation data and observation operator.
        observations : callable
            Provider of frame observations and variances.
        inference : InferenceConfig
            Inference and ensemble settings.
        parameters : mapping
            Experiment parameters.
        output_dir : str or path-like
            Output directory.
        checkpoint_policy : CheckpointPolicy or None, optional
            Checkpoint and deadline policy.

        Raises
        ------
        ValueError
            If the DiffDA model lacks a uniform one-frame window or there are fewer than
            two dates.
        """
        super().__init__()
        if not isinstance(models.diffusion_frames, rolling_da.prob_path.UniformDiffusionFrames) or (
            models.diffusion_frames.frame_count != 1
        ):
            raise ValueError(f'{METHOD_NAME} needs a DiffDA model with a uniform one-frame window')
        self.denoiser = models.denoiser
        self.autoencoder = models.autoencoder
        self.prob_path = models.prob_path
        self.diffusion_frames = models.diffusion_frames
        self.forecast = forecast
        self.forecast_denoiser = forecast.model.denoiser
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
        self.context_channel_count = data.context_channel_count
        self.observation_operator = data.observation_operator
        self.observation_operator.validate(
            self.assimilation_frame_count, math.prod(self.physical_grid_shape), data.physical_channel_count,
        )
        if len(data.dates) < 2:
            raise ValueError(
                f'{METHOD_NAME} needs at least two dates; increase denoiser_inference->inference_frame_count'
            )
        for name in ('dates', 'latent_mean', 'latent_effective_std'):
            self.register_buffer(name, getattr(data, name), persistent=False)
        self.register_buffer('residual_scale', forecast.residual_scale.float(), persistent=False)
        self.register_buffer('history_truth', forecast.history.float(), persistent=False)
        self.observations = observations
        self.seeds = data.seeds
        self.conditioning = configure_conditioning(parameters, models, data)
        self.strict_loading = False
        self.checkpointer = Checkpointer(
            checkpoint_path(output_dir), checkpoint_policy or CheckpointPolicy(), parameters_hash(parameters),
        )
        self.ensemble_batches = []
        self._set_up_data_modules = []
        self._resume = None
        self._start_frame = 0
        self._committed = None
        self._rows = []

    # Dates

    def frame_dates(self, first, count):
        """Construct dates for a range of model frames.

        Parameters
        ----------
        first : int
            First frame offset; negative offsets precede the start date.
        count : int
            Number of dates to produce.

        Returns
        -------
        torch.Tensor
            Date features of shape ``(count, 4)`` on the module's device.
        """
        start = datetime.datetime(*self.dates[0].tolist())
        delta = datetime.datetime(*self.dates[1].tolist()) - start
        return torch.tensor(
            [list(datetime_tuple(start + (first + offset) * delta)) for offset in range(count)],
            device=self.device,
        )

    # Checkpoints

    def on_load_checkpoint(self, checkpoint):
        self._resume = checkpoint['assimilation']
        self._start_frame = self._resume['committed'] + 1

    def on_save_checkpoint(self, checkpoint):
        checkpoint['state_dict'] = {}
        members, histories, generators, trajectories = [], [], [], []
        for batch in self.ensemble_batches:
            members.extend(batch['member_ids'].tolist())
            histories.append(batch['history'])
            generators.extend(generator.get_state() for generator in batch['generators'])
            trajectories.append(torch.stack(batch['trajectories'], dim=1))
        frame_count = self._committed + 1
        context = self.forecast.config.context_frames
        generator_size = torch.Generator(device=self.device).get_state().shape
        states = {
            'history': torch.cat(histories) if histories else torch.zeros(0, context, *self.latent_shape),
            'generator': torch.stack(generators) if generators else torch.zeros(0, *generator_size, dtype=torch.uint8),
            'trajectory': torch.cat(trajectories) if trajectories else torch.zeros(0, frame_count, *self.latent_shape),
        }
        checkpoint['assimilation'] = {
            **self.checkpointer.metadata(),
            'committed': self._committed,
            'device_type': self.device.type,
            'members': gather_members(self, members, states, self.inference.ensemble_size),
            'rows': list(self._rows),
        }

    def on_validation_start(self):
        self.observation_operator = self.observation_operator.to(self.device)
        member_ids = list(range(self.trainer.global_rank, self.inference.ensemble_size, self.trainer.world_size))
        self.ensemble_batches = []
        for offset in range(0, len(member_ids), self.inference.batch_size):
            ids = member_ids[offset:offset + self.inference.batch_size]
            self.ensemble_batches.append({
                'member_ids': torch.tensor(ids),
                'generators': [
                    torch.Generator(device=self.device).manual_seed(self.seeds.member(member_id))
                    for member_id in ids
                ],
                'history': None,
                'trajectories': [],
            })
        self._rows = []
        resume, self._resume = self._resume, None
        if resume is not None:
            if resume['device_type'] != self.device.type:
                raise ValueError(
                    f'Checkpoint was saved on {resume["device_type"]}; resuming on '
                    f'{self.device.type} would not reproduce its random streams'
                )
            members = resume['members']
            for batch in self.ensemble_batches:
                ids = batch['member_ids']
                batch['history'] = members['history'][ids].clone()
                batch['trajectories'] = list(members['trajectory'][ids].unbind(1))
                for generator, state in zip(batch['generators'], members['generator'][ids]):
                    generator.set_state(state.clone())
            self._rows = list(resume['rows'])
            self._committed = resume['committed']
        self.checkpointer.start(self.trainer, None if resume is None else resume['timings'])

    def val_dataloader(self):
        loader, self._set_up_data_modules = setup_data_modules(
            dict(physical=self.physical_data_module, latent=self.latent_data_module),
            self.assimilation_frame_count,
            load=self.trainer.is_global_zero,
            method_name=METHOD_NAME,
            start=self._start_frame,
        )
        return loader

    # A cycle

    def _shared_frame(self, batch, frame):
        position_count = math.prod(self.physical_grid_shape)
        variance = self.observation_operator.variance(frame, self.latent_mean)
        if self.trainer.is_global_zero:
            state, context, truth = check_frame(batch, self.dates[frame], self.data)
            truth = truth.to(device=self.device, dtype=self.latent_mean.dtype)
            observation, variance = self.observations(frame, state)
            observation = observation.to(device=self.device, dtype=truth.dtype)
            context = context.to(device=self.device, dtype=truth.dtype)
        else:
            truth = self.latent_mean.new_zeros(self.latent_shape)
            observation = self.latent_mean.new_zeros(len(variance))
            context = self.latent_mean.new_zeros(position_count, self.context_channel_count)
        reduce = self.trainer.strategy.reduce
        return (
            reduce(truth, reduce_op='sum'), reduce(observation, reduce_op='sum'),
            variance, reduce(context, reduce_op='sum'),
        )

    def _observe(self, window, frame, context):
        return self.observation_operator.latent_window(
            window, [frame], self.autoencoder, self.latent_mean, self.latent_effective_std,
            self.dates[frame:frame + 1], context[None],
        )

    def forecast_batch(self, history, generators, frame):
        """Forecast one lead from each member's history.

        Parameters
        ----------
        history : torch.Tensor
            Member histories of shape ``(B, c, ...)``.
        generators : sequence of torch.Generator
            Per-member sampling generators.
        frame : int
            Index of the target frame.

        Returns
        -------
        torch.Tensor
            One forecast frame per member.
        """
        settings = self.forecast
        config = settings.config
        context = config.context_frames
        dates = self.frame_dates(frame - context, settings.date_count)
        if config.strategy == 'rolling':
            return forecasting.rolling_forecast(
                settings.model, history, dates.expand(len(history), -1, -1), 1, generators,
                steps_per_frame=settings.steps_per_frame,
            )
        if config.strategy == 'sliding_window':
            return forecasting.sliding_window_forecast(
                settings.model, history, dates.expand(len(history), -1, -1), 1, generators,
                sampling_steps=config.sampling_steps, conditioning=settings.conditioning,
            )
        return torch.cat([
            forecasting.full_trajectory_forecast(
                settings.model, history[index:index + 1], dates[None], 1, generator,
                sampling_steps=config.sampling_steps, blanket_overlap_frac=settings.blanket_overlap_frac,
                conditioning=settings.conditioning,
            )
            for index, generator in enumerate(generators)
        ])

    def analyse(self, forecast, generators, frame, observation, variance, context):
        """Sample DiffDA analyses conditioned on forecasts and observations.

        Parameters
        ----------
        forecast : torch.Tensor
            Forecasts of shape ``(B, 1, ...)``.
        generators : sequence of torch.Generator
            Per-member sampling generators.
        frame : int
            Index of the frame being analysed.
        observation, variance : torch.Tensor
            Shared observation values and error variances.
        context : torch.Tensor
            Physical context for the frame.

        Returns
        -------
        torch.Tensor
            Analysis states for the members.
        """
        count = len(forecast)
        view = StateView(forecast, self.residual_scale)
        conditioning = self.conditioning.observing(ObservedFrames(
            frame_indices=(frame,),
            timestamps=self.dates[frame:frame + 1],
            context=context[None],
            observation=observation.expand(count, -1),
            variance=variance.expand(count, -1),
            operator=lambda window: self._observe(window, frame, context),
            observations=(observation,),
            state=view,
        ))
        denoiser = conditioning.wrap_denoiser(ConditionedDenoiser(self.denoiser, forecast))
        date = self.dates[frame:frame + 1][None].expand(count, -1, -1)
        residual = self.diffusion_frames.sample_window(
            self.prob_path,
            lambda noise_level, window: denoiser(window, noise_level, date=date),
            self.solver,
            self.inference.window_sampling_steps,
            forecast.shape,
            generators=generators,
            device=forecast.device,
            dtype=forecast.dtype,
            conditioning=conditioning,
        )
        return view.state(residual)

    def validation_step(self, batch, batch_idx):
        frame = self._start_frame + batch_idx
        truth, observation, variance, context = self._shared_frame(batch, frame)
        stats = []
        for ensemble in self.ensemble_batches:
            count = len(ensemble['member_ids'])
            started = time.perf_counter()
            if frame == 0:
                history = torch.cat((self.history_truth[:-1].to(truth), truth[None]))
                history = history[None].expand(count, *history.shape)
                history = history + self.inference.initial_state_noise_scale * self.diffusion_frames._randn(
                    history.shape, generators=ensemble['generators'], device=truth.device, dtype=truth.dtype,
                )
                ensemble['history'] = history.cpu()
                analysis = forecast = history[:, -1]
            else:
                history = ensemble['history'].to(self.device)
                forecast = self.forecast_batch(history, ensemble['generators'], frame)
                analysis = self.analyse(forecast, ensemble['generators'], frame, observation, variance, context)
                forecast, analysis = forecast[:, 0], analysis[:, 0]
                ensemble['history'] = torch.cat((history[:, 1:], analysis[:, None]), dim=1).detach().cpu()
            ensemble['trajectories'].append(analysis.detach().cpu())
            predicted = self._observe(analysis[:, None], frame, context).reshape(count, -1)
            stats.append((analysis, forecast, predicted, time.perf_counter() - started))
        diagnostics = self._diagnostics(stats, truth, observation, frame)
        if self.trainer.is_global_zero:
            self._rows.append({'step': frame, **diagnostics})
        self._committed = frame
        self.checkpointer.boundary(frame, final=frame + 1 == self.assimilation_frame_count)
        return diagnostics

    def _diagnostics(self, stats, truth, observation, frame):
        reduce = self.trainer.strategy.reduce
        count = truth.new_tensor(sum(len(analysis) for analysis, *_ in stats))
        analysis_sum = sum((analysis.sum(0) for analysis, *_ in stats), torch.zeros_like(truth))
        forecast_sum = sum((forecast.sum(0) for _, forecast, *_ in stats), torch.zeros_like(truth))
        predicted_sum = sum((predicted.sum(0) for *_, predicted, _ in stats), observation.new_zeros(observation.shape))
        elapsed = truth.new_tensor(max([seconds for *_, seconds in stats], default=0.0))
        count = reduce(count, reduce_op='sum')
        mean = reduce(analysis_sum, reduce_op='sum') / count
        forecast_mean = reduce(forecast_sum, reduce_op='sum') / count
        predicted_mean = reduce(predicted_sum, reduce_op='sum') / count
        deviation = sum(((analysis - mean).square().sum(0) for analysis, *_ in stats), torch.zeros_like(truth))
        deviation = reduce(deviation, reduce_op='sum')
        elapsed = reduce(elapsed, reduce_op='max')
        if not self.trainer.is_global_zero:
            return None
        residual = predicted_mean - observation
        row = {
            'time_index': frame,
            'datetime': date_isoformat(self.dates[frame]),
            'latent_ensemble_mean_rmse': (mean - truth).square().mean().sqrt().item(),
            'latent_forecast_mean_rmse': (forecast_mean - truth).square().mean().sqrt().item(),
            'latent_spread': (deviation / count).mean().sqrt().item(),
            'observation_residual_rmse': residual.square().mean().sqrt().item() if residual.numel() else float('nan'),
            'sampling_time_s_max': elapsed.item(),
        }
        row.update(source_residual_rmse(self.observation_operator, frame, residual))
        return row

    def on_validation_epoch_end(self):
        if self._committed != self.assimilation_frame_count - 1:
            raise RuntimeError(f'{METHOD_NAME} ended before committing every frame')
        member_ids = [member for batch in self.ensemble_batches for member in batch['member_ids'].tolist()]
        trajectories = [torch.stack(batch['trajectories'], dim=1) for batch in self.ensemble_batches]
        empty = torch.zeros(0, self.assimilation_frame_count, *self.latent_shape)
        gathered = gather_members(
            self, member_ids, {'trajectory': torch.cat(trajectories) if trajectories else empty},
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


# Setup -----------------------------------------------------------------------------


class ForecastSettings:
    """Settings for the forecast corrected by a DiffDA model.

    These come from the model's forecast experiment, identified by
    ``dataset_sources->forecast_experiment_alt_id``.

    Parameters
    ----------
    model : ForecastModel
        Forecast model and sampler.
    config : ForecastConfig
        Forecast strategy and window settings.
    conditioning : ContextConditioning
        Conditioning used for forecast context.
    steps_per_frame : int or None
        Rolling-sampler steps per frame.
    blanket_overlap_frac : float or None
        Full-trajectory blanket overlap fraction.
    residual_scale : torch.Tensor
        Scale converting sampled residuals to latent state units.
    history : torch.Tensor
        True initial context frames, oldest first.
    """

    def __init__(self, model, config, conditioning, steps_per_frame, blanket_overlap_frac, residual_scale, history):
        self.model = model
        self.config = config
        self.conditioning = conditioning
        self.steps_per_frame = steps_per_frame
        self.blanket_overlap_frac = blanket_overlap_frac
        self.residual_scale = residual_scale
        # The true frames before the start, oldest first, ``(c, ...)``; the last is replaced by truth.
        self.history = history
        lead_one = forecasting.ForecastConfig(**{**vars(config), 'lead_frames': 1})
        self.date_count = forecasting.date_count(lead_one, model.diffusion_frames, blanket_overlap_frac)


def history_frames(config, inference, context_frames, latent_mean, latent_effective_std):
    """The ``context_frames`` true latent frames ending at the start date, normalized.

    The last one (the start frame) is a placeholder: the cycle uses the loaded truth.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved model and dataset configuration.
    inference : InferenceConfig
        Inference start date.
    context_frames : int
        Number of context frames.
    latent_mean, latent_effective_std : torch.Tensor
        Latent normalization statistics.

    Returns
    -------
    torch.Tensor
        Normalized context frames, oldest first.

    Raises
    ------
    ValueError
        If the first date is not a latent date or too few latent frames precede it.
    """
    stride = int(config.denoiser_parameters['dataset_window']['window_stride'])
    with h5py.File(config.source_paths['latent_era5'], 'r') as dataset:
        dates = np.asarray(dataset['dates'][:])
        matches = np.nonzero((dates == np.asarray(inference.first_date)).all(axis=1))[0]
        if len(matches) != 1:
            raise ValueError(f'denoiser_inference->first_datetime {inference.first_date} is not a latent date')
        indices = [int(matches[0]) - offset * stride for offset in range(context_frames - 1, -1, -1)]
        if indices[0] < 0:
            raise ValueError(
                f'{METHOD_NAME} needs {context_frames} latent frames up to denoiser_inference->first_datetime'
            )
        latents = torch.as_tensor(dataset['latents'][indices])
    frames = (latents - latent_mean) / latent_effective_std
    return rearrange(frames.float(), 'T (H W) C -> T H W C', H=LATENT_GRID_SHAPE[0], W=LATENT_GRID_SHAPE[1])


def forecast_settings(config, inference, data):
    """Load settings from the DiffDA model's forecast experiment.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved DiffDA configuration.
    inference : InferenceConfig
        Inference start and sampling settings.
    data : AssimilationData
        Prepared data and latent normalization.

    Returns
    -------
    ForecastSettings
        Loaded forecast model, settings, residual scale and history.
    """
    source = diffda.forecast_source(config.denoiser_parameters)
    forecast_config = source.setup.forecast_config
    frames_type = forecasting.STRATEGIES[forecast_config.strategy]
    forecast_models = load_models(source.setup.config, frames_type)
    solver = rolling_da.prob_path.configure_solver(source.setup.config.parameters)
    model = forecasting.ForecastModel(
        forecast_models.denoiser, forecast_models.prob_path, forecast_models.diffusion_frames, solver,
    )
    diffda.check_latent_statistics(
        source, config.source_paths['latent_statistics'],
        float(config.autoencoder_parameters['autoencoder']['autoencoder_latent_noise_level']),
    )
    conditioning = (
        None if forecast_config.strategy == 'rolling'
        else forecasting.configure_context_conditioning(
            source.setup.config.parameters, forecast_config.context_variance,
        )
    )
    return ForecastSettings(
        model, forecast_config, conditioning,
        forecasting.check_strategy(forecast_config, forecast_models.diffusion_frames),
        source.setup.blanket_overlap_frac,
        source.residual_scale,
        history_frames(config, inference, forecast_config.context_frames, data.latent_mean, data.latent_effective_std),
    )


def diffda_data(config, inference):
    seeds = derive_seeds(inference.rng_seed, inference.first_datetime)
    data = prepare_data(config, inference, max(inference.frame_count, 2))
    return extend_data(
        data, FilteringData,
        observation_operator=build_observation_operator(config, data, inference, seeds),
        seeds=seeds,
    )


def diffda_assimilation(context: TaskContext, accelerator, devices, num_nodes=1, callbacks=()):
    config = load_config(context.experiment.alt_id, METHOD_NAME, model_group='diffda_checkpoint')
    models = load_models(config, rolling_da.prob_path.UniformDiffusionFrames)
    inference = configure_inference(config.parameters, models.diffusion_frames)
    data = diffda_data(config, inference)
    forecast = forecast_settings(config, inference, data)
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    module = DiffDACycle(
        models, forecast, data, sampled_observations(data), inference, config.parameters, output_dir,
        checkpoint_policy=CheckpointPolicy.from_environment(),
    )
    run_validation(
        module, output_dir, config.parameters, accelerator, devices, num_nodes, callbacks,
        ckpt_path=resume_checkpoint(output_dir, config.parameters),
    )
