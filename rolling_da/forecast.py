"""The forecast method: many (initial time, member) forecasts into one Zarr store.

One example is one (initial time, member) pair with its own generator from the
``member`` stream, keyed by the initial date and member ID, so results do not depend
on how initial times are batched or sharded across tasks and ranks. Every strategy
starts from the true context frames plus ``forecast->initial_state_noise_scale``
noise, drawn per example from the ``initial_state`` stream with the same keys; the
APPA strategies guide toward that noised context with the scale squared as the MMPS
variance (:attr:`~rolling_da.forecasting.ForecastConfig.context_variance`). Rolling and
sliding-window forecasts batch a store chunk of initial times and spread its
examples across ranks; full-trajectory forecasts take one example at a time and
spread its blankets across ranks. A boundary is one forecast step: one frame
(``rolling``), one window (``sliding_window``) or one solver step
(``full_trajectory``), so long forecasts checkpoint and resume like the
assimilation methods.

``forecasts.zarr`` holds ``forecasts`` ``(initial time, member, lead, 16, 32, C)`` in
the normalized latent space, ``squared_error`` (mean over the frame, per initial
time, member and lead), ``written`` per initial time, and the ``init_dates`` and
``lead_frames`` coordinates. Each task writes only whole chunks of its own initial
times, so tasks run in any order and reruns rewrite only their own chunks.
"""
import datetime
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import h5py
import lightning.pytorch as pl
import numpy as np
import polars
import torch
import zarr
from einops import rearrange
from torch.utils.data import DataLoader, Dataset

import rolling_da.prob_path
from rolling_da import forecasting
from rolling_da.assimilation import (
    LATENT_GRID_SHAPE,
    SEEDING_VERSION,
    CheckpointPolicy,
    Checkpointer,
    atomic_torch_save,
    checkpoint_path,
    datetime_tuple,
    denoiser_schedule,
    gather_members,
    load_config,
    load_models,
    noised_initial_state,
    parameter,
    parameters_hash,
    resume_checkpoint,
    run_validation,
    start_key,
    stream_seed,
    trajectory_geometry,
    write_metrics,
    write_outputs,
)
from rolling_da.cobalt import TaskContext

FORECAST_STORE = 'forecasts.zarr'
RESIDUAL_STATISTICS = 'residual_statistics.csv'


def method_name(strategy):
    return f'The {strategy} forecast strategy'


# Data --------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastData:
    """Where a forecast's truth comes from, and its initial times.

    ``init_indices`` are latent-dataset indices of the initial times; one model frame
    is ``window_stride`` dataset steps of ``step_hours`` hours.

    Parameters
    ----------
    latent_path : pathlib.Path
        Latent truth dataset.
    latent_mean, latent_effective_std : torch.Tensor
        Latent normalization statistics.
    dataset_dates : numpy.ndarray
        Date features for all dataset times.
    init_indices : tuple of int
        Dataset indices selected as forecast initial times.
    window_stride : int
        Dataset steps per model frame.
    step_hours : int
        Hours per dataset step.
    latent_shape : tuple of int
        Latent grid height, width and channels.
    """
    latent_path: Path
    latent_mean: torch.Tensor
    latent_effective_std: torch.Tensor
    dataset_dates: np.ndarray
    init_indices: tuple
    window_stride: int
    step_hours: int
    latent_shape: tuple

    @property
    def init_dates(self):
        return torch.as_tensor(self.dataset_dates[list(self.init_indices)], dtype=torch.int64)

    def frame_dates(self, init_index, first, count):
        """Construct dates at model-frame offsets from an initial time.

        Parameters
        ----------
        init_index : int
            Initial time's index in the latent dataset.
        first : int
            First model-frame offset.
        count : int
            Number of dates.

        Returns
        -------
        torch.Tensor
            Date features of shape ``(count, 4)``.
        """
        origin = datetime.datetime(*(int(value) for value in self.dataset_dates[init_index]))
        hours = self.step_hours * self.window_stride
        return torch.tensor([
            list(datetime_tuple(origin + datetime.timedelta(hours=hours * (first + offset))))
            for offset in range(count)
        ], dtype=torch.int64)


def forecast_data(config, forecast_config, diffusion_frames, blanket_overlap_frac=None):
    """Find the initial times in the latent dataset and check each has its truth.

    Refuses an initial time without ``c`` frames of history before it or without
    truth for its whole lead after it.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved experiment configuration.
    forecast_config : ForecastConfig
        Forecast initial times and strategy settings.
    diffusion_frames : DiffusionFrames
        Model's temporal diffusion schedule.
    blanket_overlap_frac : float or None, optional
        Full-trajectory blanket overlap fraction.

    Returns
    -------
    ForecastData
        Latent truth metadata and validated initial times.

    Raises
    ------
    ValueError
        If the latent shape or statistics are inconsistent, the dates are too few or
        unevenly spaced, or the initial times lack context or lead truth.
    """
    source_paths = config.source_paths
    stride = parameter(config.denoiser_parameters, 'dataset_window', 'window_stride', int)
    noise_level = parameter(
        config.autoencoder_parameters, 'autoencoder', 'autoencoder_latent_noise_level', float,
    )
    statistics = polars.read_csv(source_paths['latent_statistics'])
    latent_mean = torch.as_tensor(statistics['mean'].to_numpy(writable=True))
    latent_effective_std = (torch.as_tensor(statistics['std'].to_numpy(writable=True)).square() + noise_level**2).sqrt()
    with h5py.File(source_paths['latent_era5'], 'r') as dataset:
        dates = np.asarray(dataset['dates'][:], dtype=np.int64)
        latent_shape = dataset['latents'].shape[1:]
    if latent_shape[0] != math.prod(LATENT_GRID_SHAPE):
        raise ValueError(f'Expected {math.prod(LATENT_GRID_SHAPE)} latent positions, found {latent_shape[0]}')
    if latent_shape[-1] != len(latent_mean):
        raise ValueError('Latent statistics do not match latent channel count')
    if len(dates) < 2:
        raise ValueError('The latent dataset needs at least two dates')
    times = [datetime.datetime(*(int(value) for value in date)) for date in dates]
    steps = {(later - earlier) for earlier, later in zip(times, times[1:])}
    if len(steps) != 1:
        raise ValueError('Latent dataset dates are not evenly spaced')
    step_hours = int(steps.pop().total_seconds() // 3600)

    def index_of(date, name):
        matches = np.nonzero((dates == np.asarray(date)).all(axis=1))[0]
        if len(matches) != 1:
            raise ValueError(f'forecast->{name} {date} is not a latent dataset date')
        return int(matches[0])

    first = index_of(forecast_config.first_datetime, 'first_datetime')
    last = index_of(forecast_config.last_datetime, 'last_datetime')
    init_indices = tuple(range(first, last + 1, stride))
    context, lead = forecast_config.context_frames, forecast_config.lead_frames
    if init_indices[0] - (context - 1) * stride < 0:
        raise ValueError(
            f'forecast->first_datetime has fewer than {context} context frames before it'
        )
    if init_indices[-1] + lead * stride >= len(dates):
        raise ValueError(
            f'forecast->last_datetime lacks truth for its {lead} lead frames'
        )
    return ForecastData(
        latent_path=Path(source_paths['latent_era5']),
        latent_mean=latent_mean,
        latent_effective_std=latent_effective_std,
        dataset_dates=dates,
        init_indices=init_indices,
        window_stride=stride,
        step_hours=step_hours,
        latent_shape=(*LATENT_GRID_SHAPE, latent_shape[-1]),
    )


class ForecastExamples(Dataset):
    """Truth and dates around each initial time, by initial-time position.

    An item holds ``frames`` ``(c + lead, 16, 32, C)``, the normalized truth from the
    first context frame through the last lead frame, and ``dates`` ``(D, 4)`` for the
    frames the strategy's windows reach.

    Parameters
    ----------
    data : ForecastData
        Truth dataset and initial-time metadata.
    context_frames : int
        Number of context frames.
    lead_frames : int
        Number of forecast lead frames.
    date_frames : int
        Number of date features needed by the strategy.
    """

    def __init__(self, data, context_frames, lead_frames, date_frames):
        self.data = data
        self.context_frames = context_frames
        self.lead_frames = lead_frames
        self.date_frames = date_frames
        self._file = None

    def __len__(self):
        return len(self.data.init_indices)

    def __getitem__(self, position):
        data = self.data
        init_index = data.init_indices[position]
        stride = data.window_stride
        indices = [
            init_index + offset * stride
            for offset in range(1 - self.context_frames, self.lead_frames + 1)
        ]
        if self._file is None:
            self._file = h5py.File(data.latent_path, 'r')
        latents = torch.as_tensor(self._file['latents'][indices])
        frames = (latents - data.latent_mean) / data.latent_effective_std
        frames = rearrange(frames.float(), 'T (H W) C -> T H W C', H=LATENT_GRID_SHAPE[0], W=LATENT_GRID_SHAPE[1])
        return {
            'position': position,
            'frames': frames,
            'dates': data.frame_dates(init_index, 1 - self.context_frames, self.date_frames),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_file'] = None
        return state


# The store ------------------------------------------------------------------------


def store_attributes(config, forecast_config, conditioning_kind):
    return {
        'forecast_alt_id': config.alt_id,
        'denoiser_alt_id': config.denoiser_alt_id,
        'strategy': forecast_config.strategy,
        'context_frames': forecast_config.context_frames,
        'sampling_steps': forecast_config.sampling_steps,
        'conditioning': conditioning_kind,
        'latent_statistics_dataset_alt_id': parameter(
            config.parameters, 'dataset_sources', 'latent_statistics_dataset_alt_id', str,
        ),
        'seeding_version': SEEDING_VERSION,
        'rng_seed': str(forecast_config.rng_seed),
        'initial_state_noise_scale': forecast_config.initial_state_noise_scale,
    }


def create_store(path, *, init_dates, member_count, lead_frames, latent_shape, chunk, attributes):
    """Create the forecast store at its full size, or check an existing one matches.

    The store is built beside ``path`` and moved into place, so a half-made store
    never appears; an existing store with other dimensions or attributes is refused.

    Parameters
    ----------
    path : str or path-like
        Destination store path.
    init_dates : array-like
        Forecast initial dates.
    member_count : int
        Number of ensemble members.
    lead_frames : int
        Number of forecast lead frames.
    latent_shape : tuple of int
        Shape of each latent frame.
    chunk : int
        Initial times per store chunk.
    attributes : mapping
        Store metadata to write or validate.

    Returns
    -------
    pathlib.Path
        Path to the created or validated store.

    Raises
    ------
    ValueError
        If an existing store was created for a different forecast.
    """
    path = Path(path)
    init_dates = torch.as_tensor(init_dates, dtype=torch.int64).numpy()
    shape = (len(init_dates), member_count, lead_frames, *latent_shape)
    if path.exists():
        group = zarr.open_group(path, mode='r')
        existing = dict(group.attrs)
        if (
            tuple(group['forecasts'].shape) != shape
            or tuple(group['forecasts'].chunks)[0] != chunk
            or not np.array_equal(group['init_dates'][:], init_dates)
            or existing != json.loads(json.dumps(attributes))
        ):
            raise ValueError(
                f'{path} was created for a different forecast; delete it to start over'
            )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f'.{path.name}.tmp')
    shutil.rmtree(temporary_path, ignore_errors=True)
    group = zarr.open_group(temporary_path, mode='w')
    group.create_array('forecasts', shape=shape, chunks=(chunk, *shape[1:]), dtype='float32', fill_value=np.nan)
    group.create_array(
        'squared_error', shape=shape[:3], chunks=(chunk, *shape[1:3]), dtype='float32', fill_value=np.nan,
    )
    group.create_array('written', shape=(shape[0],), chunks=(chunk,), dtype='bool', fill_value=False)
    group.create_array('init_dates', shape=init_dates.shape, chunks=init_dates.shape, dtype='int64')[:] = init_dates
    group.create_array('lead_frames', shape=(lead_frames,), chunks=(lead_frames,), dtype='int64')[:] = (
        np.arange(1, lead_frames + 1)
    )
    group.attrs.update(attributes)
    temporary_path.rename(path)
    return path


def chunk_ranges(init_count, chunk):
    """Partition initial-time positions into store chunks.

    Parameters
    ----------
    init_count : int
        Number of initial times.
    chunk : int
        Initial times per chunk.

    Returns
    -------
    list
        Contiguous position ranges for the chunks.
    """
    return [range(start, min(start + chunk, init_count)) for start in range(0, init_count, chunk)]


def split_chunks(init_count, chunk, task_count):
    """Split store chunks into contiguous task assignments.

    Parameters
    ----------
    init_count : int
        Number of initial times.
    chunk : int
        Initial times per chunk.
    task_count : int
        Number of task assignments.

    Returns
    -------
    list
        Half-open chunk-index ranges.

    Raises
    ------
    ValueError
        If ``task_count`` is not between one and the chunk count.
    """
    chunk_count = math.ceil(init_count / chunk)
    if not 1 <= task_count <= chunk_count:
        raise ValueError(
            f'--forecast-tasks must be between 1 and the {chunk_count} chunks of '
            f'forecast->batch_size initial times'
        )
    return [
        (task * chunk_count // task_count, (task + 1) * chunk_count // task_count)
        for task in range(task_count)
    ]


# The method ------------------------------------------------------------------------


class Forecast(pl.LightningModule):
    """Forecast the initial times of some store chunks and write them to the store.

    Parameters
    ----------
    models : object
        Loaded forecast denoiser, probability path and diffusion frames.
    data : ForecastData
        Truth and initial-time metadata.
    forecast_config : ForecastConfig
        Strategy and sampling settings.
    conditioning : ContextConditioning
        Factory for context conditioning.
    parameters : mapping
        Experiment parameters.
    output_dir : str or path-like
        Task output and checkpoint directory.
    store_path : str or path-like
        Destination forecast store.
    chunks : tuple of int
        Half-open range of store chunk indices assigned to this task.
    blanket_overlap_frac : float or None, optional
        Blanket overlap for full-trajectory forecasts.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint and deadline policy.

    Raises
    ------
    ValueError
        If the diffusion frames, blanket overlap or assigned chunks are invalid.
    """

    def __init__(
        self, models, data, forecast_config, conditioning, parameters, output_dir, store_path, chunks,
        *, blanket_overlap_frac=None, checkpoint_policy=None,
    ):
        super().__init__()
        frames_type = forecasting.STRATEGIES[forecast_config.strategy]
        if not isinstance(models.diffusion_frames, frames_type):
            raise ValueError(
                f'{method_name(forecast_config.strategy)} requires {frames_type.__name__}, but the '
                f'denoiser uses {type(models.diffusion_frames).__name__}'
            )
        self.denoiser = models.denoiser
        self.prob_path = models.prob_path
        self.diffusion_frames = models.diffusion_frames
        self.solver = rolling_da.prob_path.configure_solver(parameters)
        self.config = forecast_config
        self.steps_per_frame = forecasting.check_strategy(forecast_config, models.diffusion_frames)
        self.conditioning = conditioning
        self.data = data
        self.parameters_config = parameters
        self.output_dir = Path(output_dir)
        self.store_path = Path(store_path)
        self.blanket_overlap_frac = blanket_overlap_frac
        if forecast_config.strategy == 'full_trajectory' and blanket_overlap_frac is None:
            raise ValueError('A full-trajectory forecast needs reanalysis->blanket_overlap_frac')
        init_count = len(data.init_indices)
        all_chunks = chunk_ranges(init_count, forecast_config.batch_size)
        first, last = chunks
        if not 0 <= first < last <= len(all_chunks):
            raise ValueError(f'Chunks {chunks} are outside the store\'s {len(all_chunks)} chunks')
        self.batches = [list(positions) for positions in all_chunks[first:last]]
        self.examples = ForecastExamples(
            data, forecast_config.context_frames, forecast_config.lead_frames,
            forecasting.date_count(forecast_config, models.diffusion_frames, blanket_overlap_frac),
        )
        self.strict_loading = False
        # A checkpoint's batch indices count from this task's first chunk.
        self.checkpoint_scope = {'chunks': [first, last]}
        self.checkpointer = Checkpointer(
            checkpoint_path(output_dir), checkpoint_policy or CheckpointPolicy(), parameters_hash(parameters),
            scope=self.checkpoint_scope,
        )
        self._resume = None
        self._start_batch = 0
        self._progress = None
        self._boundaries = 0

    # Checkpoints

    def on_load_checkpoint(self, checkpoint):
        self._resume = checkpoint['assimilation']
        progress = self._resume['progress']
        self._start_batch = progress['batch'] + (1 if progress['done'] else 0)

    def on_save_checkpoint(self, checkpoint):
        checkpoint['state_dict'] = {}
        progress = dict(self._progress)
        state = progress.pop('local_state', None)
        if self.config.strategy != 'full_trajectory' and not progress['done']:
            ids = progress.pop('local_ids')
            # A rank without examples ran a discarded copy of example 0: keep no rows.
            state = {name: value[:len(ids)] for name, value in state.items()}
            progress['state'] = gather_members(self, ids, state, progress.pop('example_count'))
        elif state is not None:
            progress['state'] = {
                name: value.detach().cpu() if torch.is_tensor(value) else value
                for name, value in state.items()
            }
        checkpoint['assimilation'] = {
            **self.checkpointer.metadata(),
            'device_type': self.device.type,
            'boundaries': self._boundaries,
            'progress': progress,
        }

    def on_validation_start(self):
        resume = self._resume
        if resume is not None:
            if resume['device_type'] != self.device.type:
                raise ValueError(
                    f'Checkpoint was saved on {resume["device_type"]}; resuming on '
                    f'{self.device.type} would not reproduce its random streams'
                )
            self._boundaries = resume['boundaries']
        self.checkpointer.start(self.trainer, None if resume is None else resume['timings'])

    def val_dataloader(self):
        batches = self.batches[self._start_batch:]
        return DataLoader(self.examples, batch_sampler=batches, num_workers=0)

    # Forecasting

    def _seed(self, stream, position, member):
        return stream_seed(
            self.config.rng_seed, stream,
            start_key(datetime.datetime(*self.data.init_dates[position].tolist())), member,
        )

    def _generators(self, positions, members):
        return [
            torch.Generator(device=self.device).manual_seed(self._seed('member', position, member))
            for position, member in zip(positions, members)
        ]

    def _noised_context(self, context, positions, members):
        """Add per-example initial-state noise to the true context.

        Parameters
        ----------
        context : torch.Tensor
            True context frames of shape ``(B, c, ...)``.
        positions, members : sequence of int
            Initial-time positions and member identifiers for each example.

        Returns
        -------
        torch.Tensor
            Noised contexts of the same shape as ``context``.
        """
        return torch.stack([
            noised_initial_state(
                frames, self.config.initial_state_noise_scale,
                self._seed('initial_state', position, member),
            )
            for frames, position, member in zip(context, positions, members)
        ])

    def _boundary(self, final=False):
        index = self._boundaries
        self._boundaries += 1
        self.checkpointer.boundary(index, final=final)

    def _resumed_state(self, batch_index):
        resume = self._resume
        if resume is None or resume['progress']['done'] or resume['progress']['batch'] != batch_index:
            return None
        self._resume = None
        return resume['progress']

    def validation_step(self, batch, batch_idx):
        batch_index = self._start_batch + batch_idx
        last_batch = batch_index + 1 == len(self.batches)
        self.checkpointer.restart_clock()
        if self.config.strategy == 'full_trajectory':
            self._full_trajectory_batch(batch, batch_index, last_batch)
        else:
            self._batched(batch, batch_index, last_batch)
        self._resume = None

    def _model(self):
        return forecasting.ForecastModel(self.denoiser, self.prob_path, self.diffusion_frames, self.solver)

    def _batched(self, batch, batch_index, last_batch):
        config = self.config
        positions = batch['position'].tolist()
        examples = [(position, member) for position in positions for member in range(config.member_count)]
        rank, world = self.trainer.global_rank, self.trainer.world_size
        local_ids = list(range(rank, len(examples), world))
        # A rank without examples runs a discarded copy of example 0, so every rank
        # takes part in each boundary and collective with state of the same shape.
        run_ids = local_ids or [0]
        local = [examples[index] for index in run_ids]
        rows = [positions.index(position) for position, _ in local]
        frames = batch['frames'].to(self.device)
        context = self._noised_context(
            frames[rows, :config.context_frames], [p for p, _ in local], [m for _, m in local],
        )
        dates = batch['dates'].to(self.device)[rows]
        generators = self._generators([p for p, _ in local], [m for _, m in local])
        resumed = self._resumed_state(batch_index)
        state = None
        if resumed is not None:
            state = {name: value[run_ids] for name, value in resumed['state'].items()}
        steps = (
            config.lead_frames if config.strategy == 'rolling'
            else math.ceil(config.lead_frames / (self.diffusion_frames.frame_count - config.context_frames))
        )

        def on_step(step, step_state):
            self._progress = {
                'batch': batch_index, 'done': False, 'local_ids': local_ids,
                'example_count': len(examples), 'local_state': step_state,
            }
            if step < steps:
                self._boundary()

        if config.strategy == 'rolling':
            forecast = forecasting.rolling_forecast(
                self._model(), context, dates, config.lead_frames, generators,
                steps_per_frame=self.steps_per_frame, state=state, on_step=on_step,
            )
        else:
            forecast = forecasting.sliding_window_forecast(
                self._model(), context, dates, config.lead_frames, generators,
                sampling_steps=config.sampling_steps, conditioning=self.conditioning,
                state=state, on_step=on_step,
            )
        forecast = forecast[:len(local_ids)]
        gathered = gather_members(self, local_ids, {'forecast': forecast}, len(examples))['forecast']
        if self.trainer.is_global_zero:
            forecasts = gathered.reshape(len(positions), config.member_count, *gathered.shape[1:])
            self._write(positions, forecasts, frames.cpu())
        self._progress = {'batch': batch_index, 'done': True}
        self._boundary(final=last_batch)

    def _full_trajectory_batch(self, batch, batch_index, last_batch):
        config = self.config
        positions = batch['position'].tolist()
        frames = batch['frames'].to(self.device)
        dates = batch['dates'].to(self.device)
        resumed = self._resumed_state(batch_index)
        first_example = 0 if resumed is None else resumed['example']
        examples = [(row, member) for row in range(len(positions)) for member in range(config.member_count)]
        # Examples before ``first_example`` were written to the store before the checkpoint.
        for example in range(first_example, len(examples)):
            row, member = examples[example]
            generator = self._generators([positions[row]], [member])[0]
            state = resumed.get('state') if resumed is not None and example == first_example else None
            last_example = example + 1 == len(examples)

            def on_step(step, step_state, example=example):
                self._progress = {
                    'batch': batch_index, 'done': False, 'example': example, 'local_state': step_state,
                }
                if step < config.sampling_steps:
                    self._boundary()

            context = self._noised_context(
                frames[row:row + 1, :config.context_frames], [positions[row]], [member],
            )
            forecast = forecasting.full_trajectory_forecast(
                self._model(), context, dates[row:row + 1],
                config.lead_frames, generator,
                sampling_steps=config.sampling_steps,
                blanket_overlap_frac=self.blanket_overlap_frac,
                conditioning=self.conditioning,
                rank=self.trainer.global_rank,
                world_size=self.trainer.world_size,
                all_gather=self.all_gather,
                broadcast=self.trainer.strategy.broadcast if self.trainer.world_size > 1 else None,
                state=state,
                on_step=on_step,
            )
            if self.trainer.is_global_zero:
                self._write_example(positions[row], member, forecast[0].cpu(), frames[row].cpu())
            if not last_example:
                self._progress = {'batch': batch_index, 'done': False, 'example': example + 1}
                self._boundary()
        if self.trainer.is_global_zero:
            group = zarr.open_group(self.store_path, mode='r+')
            group['written'][positions[0]:positions[-1] + 1] = True
        self._progress = {'batch': batch_index, 'done': True}
        self._boundary(final=last_batch)

    def _squared_error(self, forecasts, frames):
        truth = frames[..., self.config.context_frames:, :, :, :]
        return (forecasts - truth).square().mean(dim=(-3, -2, -1))

    def _write(self, positions, forecasts, frames):
        """Write forecasts and truth for contiguous, whole store chunks.

        Parameters
        ----------
        positions : sequence of int
            Initial-time positions.
        forecasts : torch.Tensor
            Forecasts of shape ``(B, M, L, ...)``.
        frames : torch.Tensor
            Corresponding true context and lead frames.
        """
        group = zarr.open_group(self.store_path, mode='r+')
        region = slice(positions[0], positions[-1] + 1)
        group['forecasts'][region] = forecasts.numpy()
        group['squared_error'][region] = self._squared_error(forecasts, frames[:, None]).numpy()
        group['written'][region] = True

    def _write_example(self, position, member, forecast, frames):
        group = zarr.open_group(self.store_path, mode='r+')
        group['forecasts'][position, member] = forecast.numpy()
        group['squared_error'][position, member] = self._squared_error(forecast, frames).numpy()

    def on_validation_epoch_end(self):
        self.checkpointer.finish()


# Entrypoints -----------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastSetup:
    config: object
    forecast_config: forecasting.ForecastConfig
    data: ForecastData
    store_path: Path
    blanket_overlap_frac: float | None
    conditioning_kind: str | None


def store_path_for(run_dir, alt_id):
    return Path(run_dir)/alt_id/'forecast'/FORECAST_STORE


def forecast_setup(alt_id, run_dir):
    """Resolve forecast configuration and initial times without loading weights.

    Parameters
    ----------
    alt_id : str
        Forecast experiment identifier.
    run_dir : str or path-like
        Experiment storage root.

    Returns
    -------
    ForecastSetup
        Resolved forecast configuration and data.
    """
    from rolling_da.assimilation import conditioning_kind

    config = load_config(alt_id, 'Forecast', observes=False)
    forecast_config = forecasting.configure_forecast(config.parameters)
    frames_type = forecasting.STRATEGIES[forecast_config.strategy]
    _, diffusion_frames = denoiser_schedule(
        config.denoiser_parameters, frames_type, method_name(forecast_config.strategy),
    )
    forecasting.check_strategy(forecast_config, diffusion_frames)
    overlap = None
    if forecast_config.strategy == 'full_trajectory':
        overlap = parameter(config.parameters, 'reanalysis', 'blanket_overlap_frac', float)
        trajectory_geometry(
            forecast_config.context_frames + forecast_config.lead_frames, diffusion_frames.frame_count, overlap,
        )
    kind = None if forecast_config.strategy == 'rolling' else conditioning_kind(config.parameters)
    data = forecast_data(config, forecast_config, diffusion_frames, overlap)
    return ForecastSetup(config, forecast_config, data, store_path_for(run_dir, alt_id), overlap, kind)


def prepare_store(setup):
    """Create or validate the full-size forecast store before tasks run.

    Parameters
    ----------
    setup : ForecastSetup
        Forecast configuration and store metadata.

    Returns
    -------
    pathlib.Path
        Path to the created or validated store.
    """
    return create_store(
        setup.store_path,
        init_dates=setup.data.init_dates,
        member_count=setup.forecast_config.member_count,
        lead_frames=setup.forecast_config.lead_frames,
        latent_shape=setup.data.latent_shape,
        chunk=setup.forecast_config.batch_size,
        attributes=store_attributes(setup.config, setup.forecast_config, setup.conditioning_kind),
    )


def forecast_part(context: TaskContext, accelerator, devices, num_nodes=1, callbacks=(), *, chunks, run_dir):
    """Forecast the initial times assigned to a chunk range.

    Parameters
    ----------
    context : TaskContext
        Workflow task context.
    accelerator : str
        Lightning accelerator.
    devices : int
        Devices per node.
    num_nodes : int, optional
        Number of nodes.
    callbacks : sequence, optional
        Additional Lightning callbacks.
    chunks : tuple of int
        Half-open range of chunk indices.
    run_dir : str or path-like
        Experiment storage root.
    """
    setup = forecast_setup(context.experiment.alt_id, run_dir)
    prepare_store(setup)
    config, forecast_config = setup.config, setup.forecast_config
    models = load_models(config, forecasting.STRATEGIES[forecast_config.strategy])
    conditioning = (
        None if forecast_config.strategy == 'rolling'
        else forecasting.configure_context_conditioning(config.parameters, forecast_config.context_variance)
    )
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    module = Forecast(
        models, setup.data, forecast_config, conditioning, config.parameters, output_dir,
        setup.store_path, chunks, blanket_overlap_frac=setup.blanket_overlap_frac,
        checkpoint_policy=CheckpointPolicy.from_environment(),
    )
    run_validation(
        module, output_dir, config.parameters, accelerator, devices, num_nodes, callbacks,
        ckpt_path=resume_checkpoint(output_dir, config.parameters, scope=module.checkpoint_scope),
    )


def finish_forecast(setup, output_dir):
    """Check the forecast store is complete and write the sink's outputs.

    Writes ``metrics.csv``, the output contract for one initial time, and
    ``residual_statistics.csv`` at lead 1 over the training period.

    Parameters
    ----------
    setup : ForecastSetup
        Forecast configuration and store metadata.
    output_dir : str or path-like
        Destination for metrics, single-time output and residual statistics.

    Raises
    ------
    ValueError
        If any initial time was not written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    group = zarr.open_group(setup.store_path, mode='r')
    written = group['written'][:]
    if not written.all():
        missing = np.flatnonzero(~written)
        raise ValueError(
            f'{len(missing)} initial times of {setup.store_path} were not written, from position {missing[0]}'
        )
    squared_error = torch.as_tensor(group['squared_error'][:], dtype=torch.float64)
    lead_frames = group['lead_frames'][:].tolist()
    write_metrics(output_dir, [
        {'lead_frame': lead, 'latent_rmse': squared_error[:, :, index].mean().sqrt().item()}
        for index, lead in enumerate(lead_frames)
    ])
    data, forecast_config = setup.data, setup.forecast_config
    if len(data.init_indices) == 1:
        write_outputs(
            output_dir,
            member_ids=torch.arange(forecast_config.member_count),
            analyses=torch.as_tensor(group['forecasts'][0]),
            timestamps=data.frame_dates(data.init_indices[0], 1, forecast_config.lead_frames),
            operator=None,
            provenance={'seeding_version': SEEDING_VERSION, 'rng_seed': forecast_config.rng_seed},
        )
    write_residual_statistics(setup, group, output_dir)


def training_period(config):
    window = config.denoiser_parameters.get('dataset_window', {})
    if 'train_start' not in window or 'train_end' not in window:
        return None
    return datetime_tuple(window['train_start']), datetime_tuple(window['train_end'])


def write_residual_statistics(setup, group, output_dir):
    """Per-channel mean and standard deviation of truth minus forecast at lead 1.

    Only initial times whose lead-1 frame falls in the forecast model's training
    period (``dataset_window`` ``train_start`` to ``train_end``, inclusive) count.

    Parameters
    ----------
    setup : ForecastSetup
        Forecast configuration and training period.
    group : zarr.Group
        Completed forecast store.
    output_dir : str or path-like
        Destination for ``residual_statistics.csv``.

    Returns
    -------
    pathlib.Path or None
        Written statistics path, or None if no training-period samples exist.
    """
    path = Path(output_dir)/RESIDUAL_STATISTICS
    period = training_period(setup.config)
    data = setup.data
    if period is None:
        path.unlink(missing_ok=True)
        return None
    total = count = None
    squares = None
    with h5py.File(data.latent_path, 'r') as dataset:
        for position, init_index in enumerate(data.init_indices):
            lead_index = init_index + data.window_stride
            if not period[0] <= tuple(int(value) for value in data.dataset_dates[lead_index]) <= period[1]:
                continue
            truth = (torch.as_tensor(dataset['latents'][lead_index]) - data.latent_mean) / data.latent_effective_std
            forecast = torch.as_tensor(group['forecasts'][position, :, 0], dtype=torch.float64)
            residual = truth.reshape(1, *forecast.shape[1:]) - forecast  # (M, 16, 32, C)
            residual = residual.reshape(-1, residual.shape[-1])
            total = residual.sum(0) if total is None else total + residual.sum(0)
            squares = residual.square().sum(0) if squares is None else squares + residual.square().sum(0)
            count = len(residual) if count is None else count + len(residual)
    if count is None:
        path.unlink(missing_ok=True)
        return None
    mean = total / count
    std = (squares / count - mean.square()).clamp(min=0).sqrt()
    temporary_path = path.with_name(f'.{path.name}.tmp')
    polars.DataFrame({'mean': mean.numpy(), 'std': std.numpy()}).write_csv(temporary_path)
    temporary_path.replace(path)
    return path


def forecast_sink(context: TaskContext, *, run_dir):
    finish_forecast(forecast_setup(context.experiment.alt_id, run_dir), context.output_dir)
