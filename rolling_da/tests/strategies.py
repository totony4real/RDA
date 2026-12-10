"""Hypothesis strategies and synthetic experiments shared by the property tests.

A synthetic experiment is a small set of real files on disk (latent HDF5, latent
statistics, physical and statistics Zarr stores and station metadata) plus the
parameter dicts an experiment, its denoiser and its autoencoder would carry.
"""
import copy
import datetime
from dataclasses import dataclass
from pathlib import Path

import h5py
import numcodecs
import numpy as np
import polars
import torch
import xarray as xr
from hypothesis import settings, strategies as st

from rolling_da.appa.data.const import (
    CONTEXT_VARIABLES,
    ERA5_ATMOSPHERIC_VARIABLES,
    ERA5_VARIABLES,
    SUB_PRESSURE_LEVELS,
)
from rolling_da.appa.data.transforms import write_statistics
from rolling_da.assimilation import AssimilationConfig
from rolling_da.climatology import compute_climatology


def examples(divisor):
    """Scale the active profile's example count for expensive properties.

    Parameters
    ----------
    divisor : int
        Divisor applied to the active profile's example count.

    Returns
    -------
    int
        Scaled example count.
    """
    return max(1, settings().max_examples // divisor)


# A property that runs a Lightning trainer in one process.
TRAINER = settings(max_examples=examples(5), deadline=None)
# A property that spawns processes; mark it ``@pytest.mark.slow`` as well.
MULTIPROCESS = settings(max_examples=examples(20), deadline=None)


LATITUDES = np.linspace(-78.75, 78.75, 8)
LONGITUDES = np.linspace(0.0, 337.5, 16)
FIRST_DATE = datetime.datetime(2021, 1, 1)
DATE_COUNT = 48
HOURS_PER_DATE = 6
LATENT_CHANNELS = 3
PHYSICAL_CHANNELS = 71
CONTEXT_CHANNELS = 5
STATION_COUNT = 40
DENOISER_ALT_ID = 'exp_denoiser'
AUTOENCODER_ALT_ID = 'exp_autoencoder'


def synthetic_date(index):
    return FIRST_DATE + datetime.timedelta(hours=HOURS_PER_DATE * index)


@dataclass(frozen=True)
class SyntheticSources:
    """Paths of a synthetic experiment's files.

    Parameters
    ----------
    paths : dict
        Paths keyed by dataset alternative ID.
    """
    paths: dict

    def saved_dataset_file_path(self, alt_id):
        try:
            return self.paths[alt_id]
        except KeyError:
            raise ValueError(f'Unknown saved dataset alternative ID: {alt_id}') from None


def write_synthetic_sources(directory):
    """Write the files read by a synthetic experiment.

    Parameters
    ----------
    directory : str or path-like
        Destination directory.

    Returns
    -------
    SyntheticSources
        Paths of the generated sources.
    """
    directory = Path(directory)
    rng = np.random.default_rng(0)
    dates = np.array([
        [date.year, date.month, date.day, date.hour]
        for date in map(synthetic_date, range(DATE_COUNT))
    ])
    latent_path = directory/'latents.h5'
    with h5py.File(latent_path, 'w') as dataset:
        dataset['latents'] = rng.normal(size=(DATE_COUNT, 512, LATENT_CHANNELS)).astype(np.float32)
        dataset['dates'] = dates
    latent_statistics_path = directory/'latent_statistics.csv'
    polars.DataFrame({
        'mean': rng.normal(size=LATENT_CHANNELS),
        'std': rng.uniform(0.5, 2.0, size=LATENT_CHANNELS),
    }).write_csv(latent_statistics_path)

    times = np.array([np.datetime64(synthetic_date(index)) for index in range(DATE_COUNT)])
    shape = (DATE_COUNT, len(LATITUDES), len(LONGITUDES))
    level_shape = (DATE_COUNT, len(SUB_PRESSURE_LEVELS), len(LATITUDES), len(LONGITUDES))
    variables = {}
    statistics = {}
    for name in ERA5_VARIABLES + CONTEXT_VARIABLES:
        if name in ERA5_ATMOSPHERIC_VARIABLES:
            variables[name] = (
                ('time', 'level', 'latitude', 'longitude'),
                rng.normal(size=level_shape).astype(np.float32),
            )
            statistics[name] = (
                ('statistic', 'level'),
                np.stack((np.zeros(len(SUB_PRESSURE_LEVELS)), np.ones(len(SUB_PRESSURE_LEVELS)))),
            )
        else:
            variables[name] = (
                ('time', 'latitude', 'longitude'),
                rng.normal(size=shape).astype(np.float32),
            )
            statistics[name] = ('statistic', np.array([0.0, 1.0]))
    physical_path = directory/'physical.zarr'
    physical_statistics_path = directory/'physical_statistics.csv'
    # Like the real ERA5 store: zarr format 2, Blosc-compressed.
    xr.Dataset(variables, coords={
        'time': times,
        'level': SUB_PRESSURE_LEVELS,
        'latitude': LATITUDES,
        'longitude': LONGITUDES,
    }).to_zarr(
        physical_path, consolidated=False, zarr_format=2,
        encoding={name: {'compressor': numcodecs.Blosc(cname='lz4', clevel=5)} for name in variables},
    )
    write_statistics(
        xr.Dataset(statistics, coords={'statistic': ['mean', 'std'], 'level': SUB_PRESSURE_LEVELS}),
        physical_statistics_path,
    )

    # Stations sit at distinct grid cells, so every added station adds a cell.
    cells = rng.permutation(len(LATITUDES) * len(LONGITUDES))[:STATION_COUNT]
    station_path = directory/'stations.csv'
    polars.DataFrame({
        'STATION': [f'S{index:03d}' for index in range(STATION_COUNT)],
        'LATITUDE': LATITUDES[cells // len(LONGITUDES)],
        'LONGITUDE': np.where(
            LONGITUDES[cells % len(LONGITUDES)] > 180,
            LONGITUDES[cells % len(LONGITUDES)] - 360,
            LONGITUDES[cells % len(LONGITUDES)],
        ),
    }).write_csv(station_path)
    climatology_path = compute_climatology(
        physical_path, synthetic_date(0), synthetic_date(DATE_COUNT - 1), directory/'climatology.zarr',
    )
    return SyntheticSources({
        'physical_era5': physical_path,
        'physical_statistics': physical_statistics_path,
        'latent_era5': latent_path,
        'latent_statistics': latent_statistics_path,
        'station_metadata': station_path,
        'physical_climatology': climatology_path,
    })


@dataclass
class SyntheticExperiment:
    """Parameter dictionaries for a synthetic assimilation experiment and its models.

    Parameters
    ----------
    parameters : dict
        Assimilation experiment parameters.
    denoiser_parameters, autoencoder_parameters : dict
        Referenced model experiment parameters.
    """
    parameters: dict
    denoiser_parameters: dict
    autoencoder_parameters: dict

    def by_alt_id(self, alt_id):
        experiments = {
            'exp_assimilation': self.parameters,
            DENOISER_ALT_ID: self.denoiser_parameters,
            AUTOENCODER_ALT_ID: self.autoencoder_parameters,
        }
        try:
            return copy.deepcopy(experiments[alt_id])
        except KeyError:
            raise ValueError(f'Experiment with {alt_id=} does not exist, or has no parameters.') from None

    def config(self, sources, method_name):
        """Build an assimilation configuration without a database.

        Parameters
        ----------
        sources : SyntheticSources
            Synthetic dataset paths.
        method_name : str
            Assimilation method name.

        Returns
        -------
        AssimilationConfig
            Configuration equivalent to one built by ``load_config``.
        """
        source_paths = {
            name: sources.paths[name]
            for name in ('physical_era5', 'physical_statistics', 'latent_era5', 'latent_statistics')
        }
        if 'station_observations' in self.parameters:
            source_paths['station_metadata'] = sources.paths['station_metadata']
        if 'soft_mask' in self.parameters:
            source_paths['physical_climatology'] = sources.paths['physical_climatology']
        return AssimilationConfig(
            alt_id='exp_assimilation',
            method_name=method_name,
            parameters=copy.deepcopy(self.parameters),
            denoiser_alt_id=DENOISER_ALT_ID,
            denoiser_parameters=copy.deepcopy(self.denoiser_parameters),
            autoencoder_alt_id=AUTOENCODER_ALT_ID,
            autoencoder_parameters=copy.deepcopy(self.autoencoder_parameters),
            source_paths=source_paths,
        )


seeds = st.integers(0, 2**128 - 1)


@st.composite
def inference_groups(draw, *, max_frame_count=6):
    start = synthetic_date(draw(st.integers(0, 8)))
    return {
        'first_datetime': start.isoformat(),
        'inference_frame_count': draw(st.integers(1, max_frame_count)),
        'window_sampling_steps': float(draw(st.integers(5, 64))),
        'ensemble_size': draw(st.integers(1, 4)),
        'batch_size': draw(st.integers(1, 4)),
        'rng_seed': draw(seeds),
        'initial_state_noise_scale': 1e-2,
    }


@st.composite
def channel_ranges(draw):
    low = draw(st.integers(0, PHYSICAL_CHANNELS - 1))
    high = draw(st.integers(low, min(low + 4, PHYSICAL_CHANNELS - 1)))
    return {'variable_low': low, 'variable_high': high}


variances = st.floats(1e-3, 10.0, allow_nan=False)


@st.composite
def station_groups(draw):
    return {
        'num_stations': draw(st.integers(1, STATION_COUNT)),
        'observation_variance': draw(variances),
        **draw(channel_ranges()),
    }


@st.composite
def satellite_groups(draw):
    return {
        'observation_variance': draw(variances),
        'orbital_altitude': draw(st.floats(400.0, 1000.0)),
        'inclination': draw(st.floats(0.0, 180.0)),
        'initial_phase': draw(st.floats(0.0, 360.0)),
        'obs_freq': draw(st.integers(1, 60)),
        'fov': draw(st.floats(10.0, 40.0)),
        **draw(channel_ranges()),
    }


@st.composite
def observation_groups(draw):
    """Draw station and satellite groups, at least one of which is present.

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.

    Returns
    -------
    dict
        Observation parameter groups.
    """
    present = draw(st.sampled_from([('station',), ('satellite',), ('station', 'satellite')]))
    groups = {}
    if 'station' in present:
        groups['station_observations'] = draw(station_groups())
    if 'satellite' in present:
        groups['satellite_observations'] = draw(satellite_groups())
    return groups


mmps_groups = st.fixed_dictionaries({
    'mmps_coefficient': st.floats(0.0, 10.0),
    'mmps_clip': st.floats(0.0, 10.0),
    'mmps_tweedie_covariance': st.booleans(),
    'mmps_iterations': st.integers(1, 3),
})


soft_mask_groups = st.fixed_dictionaries({
    'soft_mask_sigma': st.floats(0.0, 3.0),
    'soft_mask_kernel_size': st.integers(0, 5).map(lambda half: 2 * half + 1),
    'soft_mask_resample_count': st.integers(1, 3),
    'soft_mask_kriging_range': st.floats(0.5, 5.0),
    'soft_mask_kriging_drift': st.sampled_from(['constant', 'linear']),
})


@st.composite
def conditioning_groups(draw, kinds=('mmps', 'soft_mask')):
    """Draw one conditioning group.

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.
    kinds : sequence of str, optional
        Allowed conditioning kinds.

    Returns
    -------
    dict
        MMPS or soft-mask parameter group.
    """
    kind = draw(st.sampled_from(kinds))
    return {kind: draw(mmps_groups if kind == 'mmps' else soft_mask_groups)}


@st.composite
def rolling_frame_groups(draw):
    """Draw window and rolling-frame groups accepted by RollingDiffusionFrames.

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.

    Returns
    -------
    dict
        Compatible parameter groups.
    """
    frame_count = draw(st.integers(2, 5))
    clean_count = draw(st.integers(0, frame_count - 1))
    return {
        'dataset_window': {'frame_count': frame_count, 'window_stride': draw(st.integers(1, 2))},
        'rolling_diffusion_frames': {
            # Midway between clean counts, so int(frame_count * frac) is exact.
            'clean_frame_frac': (clean_count + 0.5) / frame_count,
            'noise_clean_frames': draw(st.booleans()),
        },
    }


@st.composite
def uniform_frame_groups(draw):
    return {
        'dataset_window': {'frame_count': draw(st.integers(1, 5)), 'window_stride': draw(st.integers(1, 2))},
    }


blanket_overlap_fracs = st.floats(0.0, 1.0, exclude_max=True)


@st.composite
def experiments(draw, method, conditionings=('mmps', 'soft_mask')):
    """Draw synthetic assimilation experiments for a method.

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.
    method : str
        ``Filtering`` or ``Reanalysis``.
    conditionings : sequence of str, optional
        Allowed conditioning kinds.

    Returns
    -------
    SyntheticExperiment
        Generated experiment parameters.
    """
    frames = draw(rolling_frame_groups() if method == 'Filtering' else uniform_frame_groups())
    parameters = {
        'denoiser_inference': draw(inference_groups()),
        **draw(conditioning_groups(conditionings)),
        'sampler_euler': {'sampler_name': 'euler'},
        'trainer': {'precision': '32-true'},
        'dataset_sources': {
            f'{name}_dataset_alt_id': name
            for name in (
                'physical_era5', 'physical_statistics', 'latent_era5',
                'latent_statistics', 'station_metadata', 'physical_climatology',
            )
        },
        'denoiser_checkpoint': {
            'training_experiment_alt_id': DENOISER_ALT_ID, 'training_checkpoint': 'last',
        },
        'autoencoder_checkpoint': {
            'training_experiment_alt_id': AUTOENCODER_ALT_ID, 'training_checkpoint': 'best',
        },
        **draw(observation_groups()),
    }
    if method == 'Reanalysis':
        parameters['reanalysis'] = {
            'blanket_overlap_frac': draw(blanket_overlap_fracs), 'initial_state_guidance': False,
        }
    denoiser_parameters = {
        **frames,
        'prob_path_elucidated': {'sigma_min': 0.1, 'sigma_max': 1.0, 'rho': 1.0},
        'denoiser': {'in_channels': LATENT_CHANNELS},
        'autoencoder_checkpoint': {'training_experiment_alt_id': AUTOENCODER_ALT_ID},
        'dataset_sources': {'latent_statistics_dataset_alt_id': 'latent_statistics'},
    }
    autoencoder_parameters = {'autoencoder': {
        'in_channels': PHYSICAL_CHANNELS,
        'autoencoder_context_channels': CONTEXT_CHANNELS,
        'autoencoder_latent_channels': LATENT_CHANNELS,
        'autoencoder_latent_noise_level': draw(st.floats(0.0, 1.0)),
    }}
    return SyntheticExperiment(parameters, denoiser_parameters, autoencoder_parameters)


def tensors_equal(left, right):
    """Compare nested values, tensors and arrays exactly.

    Parameters
    ----------
    left, right : object
        Values to compare.

    Returns
    -------
    bool
        Whether the values are structurally equal.
    """
    if isinstance(left, (torch.Tensor, np.ndarray)) or isinstance(right, (torch.Tensor, np.ndarray)):
        return (
            type(left) is type(right)
            and left.shape == right.shape
            and left.dtype == right.dtype
            and bool((torch.as_tensor(left) == torch.as_tensor(right)).all())
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(tensors_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return (
            type(left) is type(right)
            and len(left) == len(right)
            and all(map(tensors_equal, left, right))
        )
    return left == right
