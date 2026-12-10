import datetime
from pathlib import Path

import dask
from einops import rearrange
import numpy as np
import polars
import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import xarray as xr


from rolling_da.appa.data.const import (
    CONTEXT_VARIABLES,
    DATA_NAN_VALUE,
    DATASET_SPLIT_DATETIMES,
    ERA5_PRESSURE_LEVELS,
    ERA5_VARIABLES,
    SUB_PRESSURE_LEVELS,
)
from rolling_da.appa.data.transforms import StandardizeTransform
from rolling_da.appa.date import get_date_features


def _apply_sample_stride(dataset, sample_stride):
    if sample_stride == 1:
        return dataset
    return Subset(dataset, range(0, len(dataset), sample_stride))


def stack_channels(sample, variables=None):
    """Stack a dataset's variables and levels into ``(time, channels, latitude, longitude)``.

    This fixes the physical state's channel order; anything aligned with physical
    frames, such as the climatology, must stack through it.

    Parameters
    ----------
    sample : xarray.Dataset
        Physical data with time, latitude and longitude dimensions.
    variables : sequence of str or None, optional
        Variables to select before stacking; None selects all.

    Returns
    -------
    torch.Tensor
        Loaded data of shape ``(time, channels, latitude, longitude)``.
    """
    if variables is not None:
        sample = sample[variables]

    sample = sample.to_stacked_array(
        new_dim="z_total", sample_dims=("time", "longitude", "latitude")
    ).transpose("time", "z_total", "latitude", "longitude")

    return torch.tensor(sample.load().data)


class ERA5Dataset(Dataset):
    r"""Read ERA5 trajectories from a Zarr dataset.

    Reference format of ERA5 is WeatherBench2 (ref: https://weatherbench2.readthedocs.io/en/latest/data-guide.html).

    For ERA5, the path, variables, and levels can be found in the :mod:`rolling_da.appa.data.const` module.

    Parameters
    ----------
    file_path : str or path-like
        Path to the Zarr dataset.
    start_and_end_datetimes : mapping
        Inclusive split endpoints under the keys ``start`` and ``end``.
    frame_count : int, optional
        Number of frames per sample.
    window_stride : int, optional
        Number of dataset samples between successive trajectory frames.
    num_samples : int or None, optional
        Number of equally spaced time samples to retain; None retains all.
    state_variables, context_variables : sequence of str or None, optional
        Variables to use for state and context. If both are None, all variables
        form the state and the context has zero channels.
    levels : sequence or None, optional
        Atmospheric levels to retain.
    transform : callable or None, optional
        Transform accepting and returning the state and context tensors.
    fill_nans : bool, optional
        Whether to replace NaNs after transformation.
    """
    def __init__(
        self,
        file_path,
        start_and_end_datetimes,
        frame_count: int = 1,
        window_stride: int = 1,
        num_samples = None,
        state_variables = None,
        context_variables = None,
        levels = None,
        transform = None,
        fill_nans = True,
    ):
        super().__init__()
        self.file_path = file_path

        self.start_and_end_datetimes = start_and_end_datetimes
        self.pressure_levels = levels
        self.num_samples = num_samples

        self.frame_count = frame_count
        self.window_stride = window_stride
        self.fill_nans = fill_nans
        self.transform = transform

        self.dataset_variables = None
        if state_variables or context_variables:
            state_variables = state_variables or []
            context_variables = context_variables or []
            self.dataset_variables = state_variables + context_variables
        self.state_variables = state_variables
        self.context_variables = context_variables

        with xr.open_dataset(self.file_path, engine='zarr').sortby('time') as dataset:
            self.start_and_end_indices = self._compute_start_and_end_indices(dataset, self.start_and_end_datetimes)

        self._dataset = None

    def _compute_start_and_end_indices(self, dataset, start_and_end_datetimes):
        start_and_end_indices = {}
        for endpoint in ('start', 'end'):
            _datetime = start_and_end_datetimes[endpoint]
            matches = np.nonzero((
                dataset['time'] == np.datetime64(_datetime.replace(tzinfo=None))
            ).values)[0]
            if len(matches) != 1:
                raise ValueError(
                    f'Expected one index for {endpoint} datetime '
                    f'{_datetime}, found {len(matches)}.'
                )
            start_and_end_indices[endpoint] = matches.item()
        return start_and_end_indices

    @property
    def dataset(self):
        if self._dataset is not None:
            return self._dataset

        dataset = (
            xr.open_dataset(self.file_path, engine='zarr')
            .sortby('time')
            .isel(time=slice(self.start_and_end_indices['start'], self.start_and_end_indices['end'] + 1))
        )

        if self.pressure_levels is not None:
            dataset = dataset.sel(level=self.pressure_levels)

        if self.num_samples is not None:
            indices = np.linspace(0, len(dataset.time) - 1, self.num_samples, dtype=int)
            dataset = dataset.isel(time=indices)

        if self.dataset_variables is not None:
            dataset = dataset[self.dataset_variables]

        self._dataset = dataset
        return self._dataset

    def __len__(self) -> int:
        r"""Return the number of valid trajectory starts.

        Returns
        -------
        int
            Number of samples.
        """
        return self.trajectory_count(self.frame_count)

    def trajectory_count(self, frame_count):
        span = (frame_count - 1) * self.window_stride
        if self.num_samples is not None:
            sample_count = self.num_samples
        else:
            endpoints = self.start_and_end_indices
            sample_count = endpoints['end'] - endpoints['start'] + 1
        return max(0, sample_count - span)

    def __getitem__(self, idx: int):
        r"""Get and preprocess a trajectory.

        Parameters
        ----------
        idx : int
            Index of the first time sample in the selected dataset.

        Returns
        -------
        dict
            State and context tensors under ``state`` and ``context``, and
            per-frame date features under ``time``.
        """
        return self._trajectory(idx, self.frame_count)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_dataset'] = None
        return state

    def _zarr_to_tensor(
        self, sample: xr.DataArray, variables = None
    ):
        return stack_channels(sample, variables)

    def _trajectory(self, index: int, frame_count: int):
        r"""Extract and reshape a trajectory from the dataset.

        Parameters
        ----------
        index : int
            Index of the first time sample.
        frame_count : int
            Number of frames to select.

        Returns
        -------
        dict
            ``state`` and ``context`` tensors of shape ``(frames, channels,
            latitude, longitude)``, and per-frame date features under ``time``.

        Raises
        ------
        ValueError
            If the selected trajectory is incomplete.
        """

        # Handle large data by splitting into smaller chunks
        with dask.config.set(**{"array.slicing.split_large_chunks": True}):
            select = slice(index, index + frame_count * self.window_stride, self.window_stride)
            sub_trajectory = self.dataset.isel(time=select)

            if len(sub_trajectory.time) < self.frame_count:
                # Do not return incomplete trajectories. Can't be batched.
                raise ValueError("Incomplete trajectory. Probably wrong dates or trajectory dt value.")

            time = torch.stack([
                get_date_features(sub_trajectory.time[i].values)
                for i in range(sub_trajectory.time.size)
            ], dim=0)

            # Process separately to support different levels for the context (<=> num channels ≠ num variables)
            if self.state_variables is None and self.context_variables is None:
                state = self._zarr_to_tensor(sub_trajectory)
                context_shape = list(state.shape)
                context_shape[1] = 0  # Does not break DataLoader batching
                context = torch.empty(context_shape)
            elif self.state_variables is None or len(self.state_variables) == 0:
                context = self._zarr_to_tensor(sub_trajectory, self.context_variables)
                state_shape = list(context.shape)
                state_shape[1] = 0  # Does not break DataLoader batching
                state = torch.empty(state_shape)
            elif self.context_variables is None or len(self.context_variables) == 0:
                state = self._zarr_to_tensor(sub_trajectory, self.state_variables)
                context_shape = list(state.shape)
                context_shape[1] = 0  # Does not break DataLoader batching
                context = torch.empty(context_shape)
            else:
                state = self._zarr_to_tensor(sub_trajectory, self.state_variables)
                context = self._zarr_to_tensor(sub_trajectory, self.context_variables)

            if self.transform is not None:
                state, context = self.transform(state, context)

            if self.fill_nans:  # Fill NaNs after transformation.
                state = torch.nan_to_num(state, nan=DATA_NAN_VALUE)
                context = torch.nan_to_num(context, nan=DATA_NAN_VALUE)

        return dict(state=state, context=context, time=time)

    def close(self):
        if self._dataset is not None:
            self._dataset.close()
            self._dataset = None


class _ERA5Windows(Dataset):
    def __init__(self, file_path, stats_file_path, frame_count, window_stride, start_and_end_datetimes, latent_noise_level=0.0):
        self.file_path = Path(file_path)
        self.stats_file_path = Path(stats_file_path)
        self.frame_count = frame_count
        self.window_stride = window_stride
        self.start_and_end_datetimes = start_and_end_datetimes

        statistics = polars.read_csv(self.stats_file_path)
        self.stats_mean = torch.as_tensor(statistics['mean'])
        self.latent_std = torch.as_tensor(statistics['std'])
        self.stats_std = (
            self.latent_std.square() + latent_noise_level**2
        ).sqrt()

        with xr.open_dataset(self.file_path, engine='h5netcdf', phony_dims='sort') as dataset:
            self.start_and_end_indices = self._compute_start_and_end_indices(dataset, start_and_end_datetimes)

        self._dataset = None

    @staticmethod
    def datetime_to_list(_datetime, /):
        return _datetime.year, _datetime.month, _datetime.day, _datetime.hour

    def _compute_start_and_end_indices(self, data, start_and_end_datetimes):
        start_and_end_indices = {}
        for endpoint in ('start', 'end'):
            _datetime = start_and_end_datetimes[endpoint]
            matches = np.nonzero((
                data['dates'] == self.datetime_to_list(_datetime)
            ).all('phony_dim_1').values)[0]
            if len(matches) != 1:
                raise ValueError(
                    f'Expected one index for {endpoint} datetime '
                    f'{_datetime}, found {len(matches)}.'
                )
            start_and_end_indices[endpoint] = matches.item()
        return start_and_end_indices

    def __len__(self):
        return self.trajectory_count(self.frame_count)

    def _data(self):
        if self._dataset is None:
            endpoints = self.start_and_end_indices
            self._dataset = (
                xr.open_dataset(self.file_path, engine='h5netcdf', phony_dims='sort')
                .isel(phony_dim_0=slice(endpoints['start'], endpoints['end'] + 1))
            )
        return self._dataset

    def _trajectory(self, index, frame_count):
        select = slice(index, index + frame_count * self.window_stride, self.window_stride)
        data = self._data().isel(phony_dim_0=select)
        date = torch.as_tensor(data['dates'].values)
        window = torch.as_tensor(data['latents'].values)
        window = (window - self.stats_mean) / self.stats_std
        window = rearrange(window, 'T (H W) C -> T H W C', H=16, W=32)
        return dict(x=window, datetime=date)

    def trajectory_count(self, frame_count):
        """Return the number of valid trajectory starts in a data split.

        Parameters
        ----------
        frame_count : int
            Number of frames in the requested trajectory.

        Returns
        -------
        int
            Number of valid starting indices.
        """
        endpoints = self.start_and_end_indices
        span = (frame_count - 1) * self.window_stride
        sample_count = endpoints['end'] - endpoints['start'] + 1
        return max(0, sample_count - span)

    def trajectory(self, index, frame_count):
        """Load a normalized trajectory from a configured data split.

        Parameters
        ----------
        index : int
            Start offset within the split.
        frame_count : int
            Number of frames to load.

        Returns
        -------
        dict
            Normalized latent frames and matching datetimes.

        Raises
        ------
        IndexError
            If ``index`` is outside the trajectory count.
        """
        if not 0 <= index < self.trajectory_count(frame_count):
            raise IndexError(index)
        return self._trajectory(index, frame_count)

    def __getitem__(self, index):
        return self.trajectory(index, self.frame_count)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_dataset'] = None
        return state

    def close(self):
        if self._dataset is not None:
            self._dataset.close()
            self._dataset = None


class ERA5FramesDataset(pl.LightningDataModule):
    """Provide date-based ERA5 splits and independently strided sample starts.

    Parameters
    ----------
    path : str or path-like
        ERA5 Zarr dataset path.
    batch_size : int
        Data loader batch size.
    frame_count : int, optional
        Frames per trajectory.
    window_stride : int, optional
        Dataset samples between frames within a trajectory.
    sample_stride : int, optional
        Spacing between trajectory starts.
    start_and_end_datetimes : mapping or None, optional
        Inclusive date endpoints for each split; None uses the defaults.
    num_samples : int or None, optional
        Number of equally spaced time samples per split.
    state_variables, context_variables : sequence of str or None, optional
        Variables selected for state and context.
    levels : sequence or None, optional
        Atmospheric levels to retain.
    transform : callable or None, optional
        Transform applied to state and context.
    fill_nans : bool, optional
        Whether to replace NaNs after transformation.
    num_workers : int, optional
        Data loader worker count.
    single_validation_batch : bool, optional
        Limit validation to one evenly sampled batch.

    Raises
    ------
    ValueError
        If ``sample_stride`` is not a positive integer.
    """

    def __init__(
        self,
        path,
        batch_size,
        frame_count=1,
        window_stride=1,
        sample_stride=1,
        *,
        start_and_end_datetimes=None,
        num_samples=None,
        state_variables=None,
        context_variables=None,
        levels=None,
        transform=None,
        fill_nans=True,
        num_workers=0,
        single_validation_batch=False,
    ):
        super().__init__()
        self.path = path
        self.batch_size = batch_size
        self.frame_count = frame_count
        self.window_stride = window_stride
        if sample_stride < 1 or not float(sample_stride).is_integer():
            raise ValueError('sample_stride must be a positive integer')
        self.sample_stride = int(sample_stride)
        self.start_and_end_datetimes = start_and_end_datetimes or DATASET_SPLIT_DATETIMES
        self.num_samples = num_samples
        self.state_variables = state_variables
        self.context_variables = context_variables
        self.levels = levels
        self.transform = transform
        self.fill_nans = fill_nans
        self.num_workers = num_workers
        self.single_validation_batch = single_validation_batch

    def setup(self, stage=None):
        if stage == 'fit':
            splits = ('train', 'val')
        elif stage == 'validate':
            splits = ('val',)
        elif stage == 'test':
            splits = ('test',)
        elif stage == 'predict':
            splits = ('train', 'val', 'test')
        elif stage is None:
            splits = ('train', 'val', 'test')
        else:
            raise ValueError(f'Unknown stage: {stage}')

        for split in splits:
            current_dataset = getattr(self, f'{split}_dataset', None)
            if current_dataset is not None:
                current_dataset.close()
            setattr(
                self,
                f'{split}_dataset',
                ERA5Dataset(
                    self.path,
                    {name: self.start_and_end_datetimes[f'{split}_{name}'] for name in ('start', 'end')},
                    frame_count=self.frame_count,
                    window_stride=self.window_stride,
                    num_samples=self.num_samples,
                    state_variables=self.state_variables,
                    context_variables=self.context_variables,
                    levels=self.levels,
                    transform=self.transform,
                    fill_nans=self.fill_nans,
                ),
            )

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
        dataset = _apply_sample_stride(self.train_dataset, self.sample_stride)
        return self._dataloader(dataset, shuffle=True)

    def val_dataloader(self):
        dataset = _apply_sample_stride(self.val_dataset, self.sample_stride)
        if self.single_validation_batch and len(dataset) > self.batch_size:
            indices = np.linspace(0, len(dataset) - 1, self.batch_size, dtype=int).tolist()
            dataset = Subset(dataset, indices)
        return self._dataloader(dataset, shuffle=False)

    def test_dataloader(self):
        dataset = _apply_sample_stride(self.test_dataset, self.sample_stride)
        return self._dataloader(dataset, shuffle=False)

    def predict_dataloader(self):
        return [
            self._dataloader(
                _apply_sample_stride(
                    getattr(self, f'{split}_dataset'), self.sample_stride,
                ),
                shuffle=False,
            )
            for split in ('train', 'val', 'test')
        ]

    def teardown(self, stage=None):
        for split in ('train', 'val', 'test'):
            dataset = getattr(self, f'{split}_dataset', None)
            if dataset is not None:
                dataset.close()


class WindowsDataset(pl.LightningDataModule):
    """Provide latent windows with independently strided sample starts.

    Parameters
    ----------
    file_path, stats_file_path : str or path-like
        Latent data and channel statistics paths.
    start_and_end_datetime_splits : mapping
        Inclusive date endpoints for each split.
    frame_count : int
        Frames per trajectory.
    window_stride : int
        Dataset samples between frames within a trajectory.
    batch_size : int
        Data loader batch size.
    latent_noise_level : float
        Noise scale incorporated into the normalization standard deviation;
        it does not inject noise into samples.
    sample_stride : int, optional
        Spacing between trajectory starts.
    num_workers : int, optional
        Data loader worker count.
    single_validation_batch : bool, optional
        Limit validation to one evenly sampled batch.

    Raises
    ------
    ValueError
        If ``sample_stride`` is not a positive integer.
    """

    def __init__(
        self,
        file_path,
        stats_file_path,
        start_and_end_datetime_splits,
        frame_count,
        window_stride,
        batch_size,
        latent_noise_level,
        sample_stride=1,
        num_workers=0,
        single_validation_batch=False,
    ):
        super().__init__()
        self.file_path = file_path
        self.stats_file_path = stats_file_path
        self.start_and_end_datetime_splits = start_and_end_datetime_splits
        self.frame_count = frame_count
        self.window_stride = window_stride
        if sample_stride < 1 or not float(sample_stride).is_integer():
            raise ValueError('sample_stride must be a positive integer')
        self.sample_stride = int(sample_stride)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.single_validation_batch = single_validation_batch

        stats = polars.read_csv(stats_file_path).to_dict()
        self.stats_mean = torch.as_tensor(stats['mean'])
        self.latent_std = torch.as_tensor(stats['std'])
        self.stats_std = self.latent_std
        self.latent_noise_level = latent_noise_level
        if self.latent_noise_level > 0:
            self.stats_std = (
                self.stats_std.square() + self.latent_noise_level**2
            ).sqrt()

    @staticmethod
    def datetime_to_list(_datetime, /):
        return _datetime.year, _datetime.month, _datetime.day, _datetime.hour

    def _make_subset(self, split):
        window_span = (self.frame_count - 1) * self.window_stride
        return Subset(self, range(
            self.split_indices[split]['start'],
            self.split_indices[split]['end'] - window_span + 1,
        ))

    def setup(self, stage):
        if stage == 'fit':
            splits = ('train', 'val')
        elif stage == 'validate':
            splits = ('val',)
        elif stage == 'test':
            splits = ('test',)
        elif stage == 'predict':
            splits = ('train', 'val', 'test')
        else:
            raise ValueError(f'Unknown stage: {stage}')

        for split in splits:
            setattr(
                self,
                f'{split}_dataset',
                _ERA5Windows(
                    self.file_path,
                    self.stats_file_path,
                    self.frame_count,
                    self.window_stride,
                    dict(
                        start=self.start_and_end_datetime_splits[f'{split}_start'],
                        end=self.start_and_end_datetime_splits[f'{split}_end'],
                    ),
                    self.latent_noise_level,
                ),
            )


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
        dataset = _apply_sample_stride(self.train_dataset, self.sample_stride)
        return self._dataloader(dataset, shuffle=True)

    def val_dataloader(self):
        dataset = _apply_sample_stride(self.val_dataset, self.sample_stride)
        if self.single_validation_batch and len(dataset) > self.batch_size:
            indices = np.linspace(0, len(dataset) - 1, self.batch_size, dtype=int).tolist()
            dataset = Subset(dataset, indices)
        return self._dataloader(dataset, shuffle=False)

    def test_dataloader(self):
        dataset = _apply_sample_stride(self.test_dataset, self.sample_stride)
        return self._dataloader(dataset, shuffle=False)

    def teardown(self, stage):
        for split in ('train', 'val', 'test'):
            dataset = getattr(self, f'{split}_dataset', None)
            if dataset is not None:
                dataset.close()

