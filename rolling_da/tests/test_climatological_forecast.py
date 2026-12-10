import hypothesis
import hypothesis.strategies as st
import numpy as np
import polars
import pytest
import xarray as xr

from rolling_da.appa.data.const import ERA5_VARIABLES
import rolling_da.climatological_forecast as climatological_forecast
from rolling_da.tests import strategies
from rolling_da.trajectory_decoding import _channel_metadata


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    return strategies.write_synthetic_sources(tmp_path_factory.mktemp('sources'))


def shifted_climatology(sources, directory, offsets):
    """The synthetic climatology with ``offsets[name]`` added to each variable.

    Every synthetic day of year and hour occurs once, so the unshifted climatology
    equals the truth and the forecast's error is exactly the offset.

    Parameters
    ----------
    sources : SyntheticSources
        Synthetic dataset paths.
    directory : pathlib.Path
        Destination directory.
    offsets : mapping
        Per-variable offsets.

    Returns
    -------
    pathlib.Path
        Shifted climatology store path.
    """
    path = directory/'climatology.zarr'
    with xr.open_zarr(sources.paths['physical_climatology'], consolidated=None) as dataset:
        shifted = dataset.load()
    for name, offset in offsets.items():
        shifted[name] = shifted[name] + np.float32(offset)
    for variable in shifted.variables.values():
        variable.encoding = {}
    shifted.to_zarr(path, consolidated=False)
    return path


# Each example writes a climatology store and reads physical ERA5, so run fewer.
@hypothesis.settings(
    strategies.TRAINER, suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
)
@hypothesis.given(
    first=st.integers(0, strategies.DATE_COUNT - 1),
    frame_count=st.integers(1, 6),
    stride=st.integers(1, 4),
    offsets=st.fixed_dictionaries({
        name: st.floats(-3, 3, allow_nan=False, width=16) for name in ERA5_VARIABLES
    }),
)
def test_climatological_forecast_scores_climatology_against_truth(
    tmp_path_factory, sources, first, frame_count, stride, offsets,
):
    # The forecast is the one-member climatology at each target time, written and
    # scored as a decoded trajectory: its physical error is the climatology's offset.
    hypothesis.assume(first + (frame_count - 1) * stride < strategies.DATE_COUNT)
    directory = tmp_path_factory.mktemp('climatological_forecast')
    paths = {
        'ds_physical': sources.paths['physical_era5'],
        'ds_statistics': sources.paths['physical_statistics'],
        'ds_climatology': shifted_climatology(sources, directory, offsets),
    }
    parameters = {
        'dataset_sources': {
            'physical_era5_dataset_alt_id': 'ds_physical',
            'physical_statistics_dataset_alt_id': 'ds_statistics',
            'physical_climatology_dataset_alt_id': 'ds_climatology',
        },
        'dataset_window': {'window_stride': stride},
        'denoiser_inference': {
            'first_datetime': strategies.synthetic_date(first).isoformat() + 'Z',
            'inference_frame_count': frame_count,
        },
    }
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            climatological_forecast.rolling_da.utils, 'experiment_alt_id_to_dict',
            {'exp_climatology': parameters}.__getitem__,
        )
        monkeypatch.setattr(
            climatological_forecast.rolling_da.utils, 'saved_dataset_file_path',
            paths.__getitem__,
        )
        climatological_forecast.climatological_forecast('exp_climatology', directory/'out')

    variables, _ = _channel_metadata()
    channel_offsets = np.asarray([offsets[name] for name in variables], dtype=np.float32)
    expected_times = [
        np.datetime64(strategies.synthetic_date(first + frame * stride))
        for frame in range(frame_count)
    ]
    with xr.open_zarr(directory/'out'/'decoded_trajectories.zarr') as store:
        assert store.attrs['complete']
        assert list(store.member.values) == [0]
        assert list(store.time.values) == expected_times
        analyses = store.analyses.values
        truth = store.truth.values
    np.testing.assert_allclose(
        analyses[0] - truth, np.broadcast_to(channel_offsets[None, :, None, None], truth.shape),
        atol=1e-4,
    )

    diagnostics = polars.read_csv(directory/'out'/'diagnostics.csv')
    physical = diagnostics.filter(polars.col('space') == 'physical').sort('step', 'channel_index')
    assert physical.height == frame_count * len(variables)
    assert (physical['ensemble_size'] == 1).all()
    expected = np.tile(channel_offsets, frame_count)
    np.testing.assert_allclose(physical['bias'], expected, atol=1e-4)
    np.testing.assert_allclose(physical['rmse'], np.abs(expected), atol=1e-4)
    np.testing.assert_allclose(physical['crps'], np.abs(expected), atol=1e-4)
    np.testing.assert_allclose(physical['spread'], 0.0, atol=1e-6)
    assert not (directory/'out'/'.decoded_trajectories.zarr.tmp').exists()
