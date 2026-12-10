"""DiffDA training data: forecast pairs from a precomputed lead-1 forecast store.

DiffDA learns a correction to a one-frame forecast. For each initial time of the
forecast experiment named by ``dataset_sources->forecast_experiment_alt_id``, the target frame is the frame one
model frame later, ``f`` is its forecast (lead 1, member 0 of ``forecasts.zarr``) and
``s`` the per-channel residual standard deviation from the forecast's
``residual_statistics.csv``. An example holds the scaled residual
``r = (x - f) / s`` as ``x``, the forecast as ``condition``, and the target frame's
date, so the skip connection ``x = f + s * r`` recovers the true frame.
"""
import datetime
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

import rolling_da.utils
from rolling_da.assimilation import LATENT_GRID_SHAPE, datetime_tuple, parameter
from rolling_da.utils import forecast_experiment_alt_id

SPLITS = ('train', 'val', 'test')


@dataclass(frozen=True)
class ForecastSource:
    """The forecast experiment a DiffDA model corrects and its outputs.

    Parameters
    ----------
    alt_id : str
        Forecast experiment identifier.
    setup : ForecastSetup
        Forecast configuration and data.
    store_path : pathlib.Path
        Path to the completed forecast store.
    residual_scale : torch.Tensor or None
        Per-channel residual scale, or None when it has not been loaded.
    """
    alt_id: str
    setup: object  # rolling_da.forecast.ForecastSetup
    store_path: Path
    residual_scale: torch.Tensor | None  # (C,), s; None from forecast_store

    @property
    def data(self):
        return self.setup.data


def forecast_store(parameters, run_dir=None):
    """The complete lead-1 forecast store ``dataset_sources->forecast_experiment_alt_id`` names.

    Its ``residual_scale`` is ``None``; :func:`forecast_source` adds it.

    Parameters
    ----------
    parameters : mapping
        DiffDA experiment parameter groups.
    run_dir : str or path-like or None, optional
        Forecast experiment storage root.

    Returns
    -------
    ForecastSource
        Forecast source without a residual scale.

    Raises
    ------
    ValueError
        If no forecast experiment is named, or its store is missing, incomplete or lacks
        lead 1.
    """
    from rolling_da.forecast import forecast_setup

    run_dir = rolling_da.utils.RUN_DIR if run_dir is None else Path(run_dir)
    alt_id = forecast_experiment_alt_id(parameters)
    if alt_id is None:
        raise ValueError('Missing parameter dataset_sources->forecast_experiment_alt_id')
    setup = forecast_setup(alt_id, run_dir)
    if not setup.store_path.exists():
        raise ValueError(f'dataset_sources->forecast_experiment_alt_id {alt_id} has no store {setup.store_path}')
    group = zarr.open_group(setup.store_path, mode='r')
    if not group['written'][:].all():
        raise ValueError(f'The forecast store of {alt_id} is incomplete; finish its forecast workflow first')
    if 1 not in group['lead_frames'][:].tolist():
        raise ValueError(f'The forecast of {alt_id} does not include lead 1')
    return ForecastSource(alt_id, setup, setup.store_path, None)


def forecast_source(parameters, run_dir=None):
    """Read ``dataset_sources->forecast_experiment_alt_id`` and the forecast experiment it names.

    Everything about the forecast (model, strategy, context, sampling steps,
    conditioning) comes from that experiment. Its store must hold lead 1 and its
    sink must have written ``residual_statistics.csv``.

    Parameters
    ----------
    parameters : mapping
        DiffDA experiment parameter groups.
    run_dir : str or path-like or None, optional
        Forecast experiment storage root.

    Returns
    -------
    ForecastSource
        Forecast source including its residual scale.

    Raises
    ------
    ValueError
        If the residual statistics are missing, do not match the latent channel count,
        or have a zero standard deviation.
    """
    from rolling_da.forecast import RESIDUAL_STATISTICS

    store = forecast_store(parameters, run_dir)
    alt_id, setup = store.alt_id, store.setup
    statistics_path = setup.store_path.parent/RESIDUAL_STATISTICS
    if not statistics_path.is_file():
        raise ValueError(
            f'The forecast of {alt_id} has no {RESIDUAL_STATISTICS}; its initial times must reach the '
            'forecast model\'s training period'
        )
    scale = torch.as_tensor(polars.read_csv(statistics_path)['std'].to_numpy(writable=True), dtype=torch.float32)
    if len(scale) != setup.data.latent_shape[-1]:
        raise ValueError(f'{statistics_path} does not match the latent channel count')
    if not bool((scale > 0).all()):
        raise ValueError(f'{statistics_path} has a channel with zero residual standard deviation')
    return ForecastSource(alt_id, setup, setup.store_path, scale)


def check_latent_statistics(source, latent_statistics_path, latent_noise_level):
    """Check that DiffDA and forecast latent normalization agree.

    Parameters
    ----------
    source : ForecastSource
        Forecast source and its normalization.
    latent_statistics_path : str or path-like
        DiffDA latent statistics file.
    latent_noise_level : float
        DiffDA latent normalization noise scale.

    Raises
    ------
    ValueError
        If the normalization differs.
    """
    statistics = polars.read_csv(latent_statistics_path)
    mean = torch.as_tensor(statistics['mean'].to_numpy(writable=True))
    effective_std = (torch.as_tensor(statistics['std'].to_numpy(writable=True)).square() + latent_noise_level**2).sqrt()
    data = source.data
    if not (
        mean.shape == data.latent_mean.shape
        and torch.allclose(mean, data.latent_mean)
        and torch.allclose(effective_std, data.latent_effective_std)
    ):
        raise ValueError(
            f'DiffDA latent statistics differ from those of forecast experiment {source.alt_id}'
        )


# Target latents read from the HDF5 file per slab of consecutive dataset indices.
LATENT_BLOCK = 1024


def load_forecasts(source, positions):
    """Lead 1, member 0 of the forecasts at ``positions``, ``(N, H, W, C)`` float32.

    The store is chunked by many initial times, so each chunk holding a requested
    position is read and decompressed once, whatever the order of ``positions``.

    Parameters
    ----------
    source : ForecastSource
        Completed forecast store.
    positions : sequence of int
        Initial-time positions to load.

    Returns
    -------
    torch.Tensor
        Lead-1, member-0 forecasts of shape ``(N, H, W, C)``.
    """
    array = zarr.open_group(source.store_path, mode='r')['forecasts']
    positions = np.asarray(positions, dtype=np.int64)
    out = torch.empty((len(positions), *array.shape[3:]), dtype=torch.float32)
    chunk = array.chunks[0]
    for first in np.unique(positions // chunk) * chunk:
        block = np.asarray(array[first:first + chunk, 0, 0], dtype=np.float32)
        (where,) = np.nonzero((positions >= first) & (positions < first + chunk))
        out[torch.from_numpy(where)] = torch.from_numpy(block[positions[where] - first])
    return out


def load_truths(source, targets):
    """Load normalized latent truth at dataset indices.

    Parameters
    ----------
    source : ForecastSource
        Latent data and normalization.
    targets : sequence of int
        Target dataset indices.

    Returns
    -------
    torch.Tensor
        Normalized float32 frames of shape ``(N, H, W, C)``.
    """
    data = source.data
    targets = np.asarray(targets, dtype=np.int64)
    out = torch.empty((len(targets), *LATENT_GRID_SHAPE, data.latent_shape[-1]), dtype=torch.float32)
    with h5py.File(data.latent_path, 'r') as file:
        latents = file['latents']
        for first in np.unique(targets // LATENT_BLOCK) * LATENT_BLOCK:
            (where,) = np.nonzero((targets >= first) & (targets < first + LATENT_BLOCK))
            low, high = int(targets[where].min()), int(targets[where].max()) + 1
            block = torch.as_tensor(np.asarray(latents[low:high]))[torch.from_numpy(targets[where] - low)]
            block = (block - data.latent_mean) / data.latent_effective_std
            out[torch.from_numpy(where)] = rearrange(
                block.float(), 'N (H W) C -> N H W C', H=LATENT_GRID_SHAPE[0], W=LATENT_GRID_SHAPE[1],
            )
    return out


class ForecastPairs(Dataset):
    """Forecast pairs at the given store positions (initial times), held in memory.

    Reading pairs one at a time in shuffled order would decompress a whole store
    chunk per example (100 initial times for a 256 KB forecast), starving the GPU;
    the split is loaded once instead (``load_forecasts``, ``load_truths``: about
    0.5 MB per pair). DataLoader workers fork after loading and share the tensors.

    Parameters
    ----------
    source : ForecastSource
        Forecast store, truth and residual scale.
    positions : sequence of int
        Initial-time positions to load.
    """

    def __init__(self, source, positions):
        self.source = source
        self.positions = list(positions)
        targets = [self.target_index(position) for position in self.positions]
        self.forecasts = load_forecasts(source, self.positions)
        self.truths = load_truths(source, targets)
        self.dates = torch.as_tensor(
            np.asarray(source.data.dataset_dates)[targets].reshape(len(targets), -1), dtype=torch.int64,
        )

    def __len__(self):
        return len(self.positions)

    def target_index(self, position):
        data = self.source.data
        return data.init_indices[position] + data.window_stride

    def __getitem__(self, index):
        forecast = self.forecasts[index]
        residual = (self.truths[index] - forecast) / self.source.residual_scale
        return {
            'x': residual[None],
            'condition': forecast[None],
            'datetime': self.dates[index][None],
        }


def target_dates(source):
    """Return the target frame's date for every forecast initial time.

    Parameters
    ----------
    source : ForecastSource
        Forecast data and initial-time metadata.

    Returns
    -------
    numpy.ndarray
        Target dates of shape ``(I, 4)``.
    """
    data = source.data
    return np.asarray([data.dataset_dates[index + data.window_stride] for index in data.init_indices])


def split_positions(source, splits):
    """Select store positions by inclusive target-frame date splits.

    Parameters
    ----------
    source : ForecastSource
        Forecast data and initial-time metadata.
    splits : mapping
        Start and end dates for each split.

    Returns
    -------
    dict
        Initial-time positions keyed by split.
    """
    dates = [tuple(int(value) for value in date) for date in target_dates(source)]
    positions = {}
    for split in SPLITS:
        start, end = datetime_tuple(splits[f'{split}_start']), datetime_tuple(splits[f'{split}_end'])
        positions[split] = [position for position, date in enumerate(dates) if start <= date <= end]
    return positions


class ForecastPairsDataset(pl.LightningDataModule):
    """DiffDA data module with forecast pairs split by target-frame date.

    Parameters
    ----------
    source : ForecastSource
        Forecast store, truth and residual scale.
    splits : mapping
        Inclusive date endpoints for training, validation and test splits.
    batch_size : int
        Data loader batch size.
    num_workers : int, optional
        Data loader worker count.
    single_validation_batch : bool, optional
        Limit validation to one evenly sampled batch.

    Raises
    ------
    ValueError
        If the training or validation split has no forecast targets.
    """

    def __init__(self, source, splits, batch_size, num_workers=0, single_validation_batch=False):
        super().__init__()
        self.source = source
        self.splits = splits
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.single_validation_batch = single_validation_batch
        self.positions = split_positions(source, splits)
        for split in ('train', 'val'):
            if not self.positions[split]:
                raise ValueError(
                    f'Forecast experiment {source.alt_id} has no forecast for a {split} frame '
                    f'(dataset_window {split}_start to {split}_end)'
                )

    def setup(self, stage):
        """Load the splits used by a Lightning stage once into memory.

        Parameters
        ----------
        stage : str or None
            Lightning stage. Other values load all splits.
        """
        splits = {'fit': ('train', 'val'), 'validate': ('val',), 'test': ('test',)}.get(stage, SPLITS)
        for split in splits:
            if getattr(self, f'{split}_dataset', None) is None:
                setattr(self, f'{split}_dataset', ForecastPairs(self.source, self.positions[split]))

    def _dataloader(self, dataset, *, shuffle):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self):
        return self._dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        dataset = self.val_dataset
        if self.single_validation_batch and len(dataset) > self.batch_size:
            indices = np.linspace(0, len(dataset) - 1, self.batch_size, dtype=int).tolist()
            dataset = torch.utils.data.Subset(dataset, indices)
        return self._dataloader(dataset, shuffle=False)

    def test_dataloader(self):
        return self._dataloader(self.test_dataset, shuffle=False)
