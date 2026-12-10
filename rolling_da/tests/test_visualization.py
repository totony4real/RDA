import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
import torch
import xarray as xr

from rolling_da import visualization


def training_sample(frame_count=3, channel_count=2):
    shape = (1, frame_count, 16, 32, channel_count)
    return {
        'x': torch.zeros(shape),
        'xt': torch.ones(shape),
        'xhat': torch.full(shape, 2.0),
        't': torch.linspace(0, 1, frame_count).unsqueeze(0),
        't_global': torch.tensor([0.5]),
        'datetime': torch.tensor([[
            [2020, 1, 1, 6 * index]
            for index in range(frame_count)
        ]]),
    }


def test_load_metrics_handles_sparse_rows_and_downsamples(tmp_path):
    path = tmp_path/'metrics.csv'
    path.write_text(
        'epoch,loss,loss_per_frame_0,step,val_loss\n'
        '0,4.0,5.0,0,\n'
        '0,3.0,4.0,1,\n'
        '0,,,1,2.0\n'
    )

    metrics = visualization.load_metrics(path)

    assert metrics['training'][0] == {
        'name': 'loss',
        'points': [[0, 0.0, 4.0], [1, 0.0, 3.0]],
    }
    assert metrics['validation'] == [
        {'name': 'val_loss', 'points': [[1, 0.0, 2.0]]}
    ]
    assert visualization._downsample(list(range(20)), limit=5) == [0, 4, 9, 14, 19]


def test_load_learning_rate_finder_filters_invalid_points(tmp_path):
    path = tmp_path/'learning_rate_finder.csv'
    path.write_text(
        'learning_rate,loss\n'
        '1e-6,2.0\n'
        'NaN,1.0\n'
        '-1,3.0\n'
        '1e-5,1.5\n'
    )

    assert visualization.load_learning_rate_finder(path) == {
        'learning_rate': [1e-6, 1e-5],
        'loss': [2.0, 1.5],
    }


def test_load_learning_rate_finder_requires_expected_columns(tmp_path):
    path = tmp_path/'learning_rate_finder.csv'
    path.write_text('learning_rate,value\n1e-6,2.0\n')

    with pytest.raises(visualization.ArtifactError, match='missing columns: loss'):
        visualization.load_learning_rate_finder(path)


def test_robust_limits_expand_constant_data():
    low, high, full_min, full_max = visualization._robust_limits(np.ones(100))

    assert low < 1 < high
    assert full_min == low
    assert full_max == high


def test_load_training_loss_sample_validates_and_squeezes_batch(tmp_path):
    path = tmp_path/'training_loss_sample.pt'
    artifact = training_sample()
    torch.save(artifact, path)

    sample = visualization._load_training_loss_sample(path)

    assert sample['x'].shape == (3, 16, 32, 2)
    assert sample['xt'].shape == sample['x'].shape
    assert sample['xhat'].shape == sample['x'].shape
    assert sample['t'].shape == (3,)
    assert sample['t_global'] == pytest.approx(0.5)
    assert sample['datetime'].shape == (3, 4)


def test_load_training_loss_sample_accepts_missing_datetime(tmp_path):
    path = tmp_path/'training_loss_sample.pt'
    artifact = training_sample()
    del artifact['datetime']
    torch.save(artifact, path)

    sample = visualization._load_training_loss_sample(path)

    assert 'datetime' not in sample


def test_load_training_loss_sample_rejects_mismatched_shape(tmp_path):
    path = tmp_path/'training_loss_sample.pt'
    artifact = training_sample()
    artifact['xt'] = torch.zeros(1, 2)
    torch.save(artifact, path)

    with pytest.raises(visualization.ArtifactError, match='shapes do not match'):
        visualization._load_training_loss_sample(path)


def test_load_training_loss_sample_ignores_earlier_submission(tmp_path):
    path = tmp_path/'training_loss_sample.pt'
    torch.save(training_sample(), path)
    (tmp_path/'job.sh').write_text('# new submission\n')

    with pytest.raises(visualization.ArtifactError, match='current training run'):
        visualization._load_training_loss_sample(path)


@patch('rolling_da.visualization._noise_scale', return_value=torch.tensor([0.1, 0.2, 0.3]))
@patch('rolling_da.visualization._load_training_loss_sample')
def test_load_reel_builds_denoising_comparison(load_sample, noise_scale, tmp_path, settings):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    artifact = training_sample()
    load_sample.return_value = {
        key: value[0] if key != 't_global' else float(value[0])
        for key, value in artifact.items()
    }

    reel = visualization.load_reel(SimpleNamespace(alt_id='exp_test'), 1)

    assert reel['channel'] == 1
    assert reel['shape'] == [16, 32]
    assert reel['t_global'] == pytest.approx(0.5)
    assert [frame['t'] for frame in reel['frames']] == pytest.approx([0, 0.5, 1])
    assert [frame['noise_scale'] for frame in reel['frames']] == pytest.approx([0.1, 0.2, 0.3])
    assert reel['frames'][0]['rmse'] == 2
    assert reel['x'][0][0][0] == 0
    assert reel['xt'][0][0][0] == 1
    assert reel['xhat'][0][0][0] == 2
    assert reel['limits']['color_min'] < reel['limits']['color_max']
    assert reel['limits']['color_max'] < 1
    assert reel['limits']['error_extent'] == pytest.approx(1e-6)


@patch('rolling_da.visualization._noise_scale', return_value=torch.tensor([0.1, 0.2, 0.3]))
@patch('rolling_da.visualization._load_training_loss_sample')
def test_load_reel_labels_frames_without_datetime(load_sample, noise_scale, tmp_path, settings):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    artifact = training_sample()
    del artifact['datetime']
    load_sample.return_value = {
        key: value[0] if key != 't_global' else float(value[0])
        for key, value in artifact.items()
    }

    reel = visualization.load_reel(SimpleNamespace(alt_id='exp_test'), 0)

    assert [frame['datetime'] for frame in reel['frames']] == [
        'Frame 0', 'Frame 1', 'Frame 2',
    ]


@patch('rolling_da.visualization._noise_scale', return_value=torch.tensor([0.1]))
@patch('rolling_da.visualization._load_training_loss_sample')
def test_load_reel_validates_channel(load_sample, noise_scale, tmp_path, settings):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    artifact = training_sample(frame_count=1)
    load_sample.return_value = {
        key: value[0] if key != 't_global' else float(value[0])
        for key, value in artifact.items()
    }

    with pytest.raises(visualization.ArtifactError, match='valid range 0-1'):
        visualization.load_reel(SimpleNamespace(alt_id='exp_test'), 2)


def test_load_training_loss_sample_rejects_non_finite_values(tmp_path):
    path = tmp_path/'training_loss_sample.pt'
    artifact = training_sample()
    artifact['xhat'][0, 0, 0, 0, 0] = torch.nan
    torch.save(artifact, path)

    with pytest.raises(visualization.ArtifactError, match='non-finite'):
        visualization._load_training_loss_sample(path)


def test_train_dir_can_be_overridden(settings, tmp_path):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    experiment = SimpleNamespace(alt_id='exp_test')

    assert visualization.train_dir(experiment) == tmp_path/'exp_test'/'train'


def write_inference_artifacts(
    root, experiment, workflow, trajectories, member_ids, timestamps
):
    experiment_dir = root/experiment.alt_id
    task_directory = experiment_dir/workflow
    task_directory.mkdir(parents=True)
    (experiment_dir/'workflow-manifest.json').write_text(json.dumps({
        'schema_version': 1,
        'workflow': workflow,
        'experiment_alt_id': experiment.alt_id,
        'submitted_at': '2026-01-01T00:00:00+00:00',
        'sink': workflow,
        'tasks': [{
            'name': workflow,
            'dependencies': [],
            'skip': False,
        }],
    }))
    torch.save(
        {'member_ids': torch.as_tensor(member_ids), 'analyses': trajectories},
        task_directory/'trajectories.pt',
    )
    torch.save(timestamps, task_directory/'timestamps.pt')


def test_load_inference_trajectory_supports_reanalysis_and_filter(settings, tmp_path):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    timestamps = torch.tensor([[2020, 1, 1, 0], [2020, 1, 1, 6]])
    for pk, workflow in enumerate(('reanalysis', 'filter'), start=1):
        experiment = SimpleNamespace(pk=pk, alt_id=f'exp_{workflow}')
        trajectories = torch.zeros(2, 2, 3, 4, 1)
        write_inference_artifacts(
            tmp_path, experiment, workflow, trajectories, [3, 5], timestamps
        )

        loaded = visualization._load_inference_trajectory(experiment)

        assert loaded['workflow'] == workflow
        assert torch.equal(loaded['member_ids'], torch.tensor([3, 5]))
        assert torch.equal(loaded['trajectories'], trajectories)
        assert torch.equal(loaded['timestamps'], timestamps)


def test_load_inference_trajectory_rejects_stale_artifacts(settings, tmp_path):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    experiment = SimpleNamespace(pk=1, alt_id='exp_reanalysis')
    write_inference_artifacts(
        tmp_path,
        experiment,
        'reanalysis',
        torch.zeros(1, 2, 3, 4, 1),
        [0],
        torch.tensor([[2020, 1, 1, 0], [2020, 1, 1, 6]]),
    )
    (tmp_path/experiment.alt_id/'reanalysis'/'job.sh').touch()

    with pytest.raises(visualization.ArtifactError, match='current trajectory'):
        visualization._load_inference_trajectory(experiment)


@pytest.mark.parametrize(
    ('member_ids', 'trajectories', 'message'),
    [
        (torch.tensor([True]), torch.zeros(1, 2, 3, 4, 1), 'nonnegative integers'),
        (torch.tensor([0]), torch.zeros(1, 0, 3, 4, 1), 'trajectory shape'),
    ],
)
def test_load_inference_trajectory_rejects_invalid_dimensions_and_ids(
    member_ids, trajectories, message, settings, tmp_path
):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    experiment = SimpleNamespace(pk=1, alt_id='exp_reanalysis')
    timestamps = torch.empty((trajectories.shape[1], 4), dtype=torch.int64)
    write_inference_artifacts(
        tmp_path,
        experiment,
        'reanalysis',
        trajectories,
        member_ids,
        timestamps,
    )

    with pytest.raises(visualization.ArtifactError, match=message):
        visualization._load_inference_trajectory(experiment)


def test_load_latent_ground_truth_uses_effective_standard_deviation(tmp_path):
    latent_path = tmp_path/'latents.h5'
    values = np.arange(2 * 4 * 2, dtype=np.float32).reshape(2, 4, 2)
    dates = np.array([[2020, 1, 1, 0], [2020, 1, 1, 6]])
    xr.Dataset({
        'latents': (('time', 'position', 'channel'), values),
        'dates': (('time', 'date_component'), dates),
    }).to_netcdf(latent_path, engine='h5netcdf')
    statistics_path = tmp_path/'stats.csv'
    pl.DataFrame({'mean': [1.0, 2.0], 'std': [3.0, 4.0]}).write_csv(
        statistics_path
    )

    ground_truth = visualization._load_latent_ground_truth(
        {
            'latent_path': latent_path,
            'statistics_path': statistics_path,
            'latent_noise_level': 0.5,
        },
        torch.from_numpy(dates),
        (2, 2, 2),
    )

    effective_std = np.sqrt(np.array([3.0, 4.0])**2 + 0.25)
    assert np.allclose(
        ground_truth,
        ((values - np.array([1.0, 2.0])) / effective_std).reshape(2, 2, 2, 2),
    )


@patch('rolling_da.visualization._load_latent_ground_truth')
@patch('rolling_da.visualization._inference_source')
def test_load_rollout_comparison_supports_mean_and_member_selection(
    load_source, load_ground_truth, settings, tmp_path
):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    timestamps = torch.tensor([[2020, 1, 1, 0], [2020, 1, 1, 6]])
    experiments = [
        SimpleNamespace(pk=1, alt_id='exp_reanalysis'),
        SimpleNamespace(pk=2, alt_id='exp_filter'),
    ]
    write_inference_artifacts(
        tmp_path, experiments[0], 'reanalysis',
        torch.zeros(1, 2, 3, 4, 1), [0], timestamps,
    )
    write_inference_artifacts(
        tmp_path, experiments[1], 'filter',
        torch.stack((torch.zeros(2, 3, 4, 1), torch.full((2, 3, 4, 1), 2.0))),
        [3, 5], timestamps,
    )
    load_source.return_value = {
        'latent_path': tmp_path/'latents.h5',
        'statistics_path': tmp_path/'stats.csv',
        'latent_noise_level': 0.0,
        'frame_count': 2,
        'clean_frame_count': 1,
    }
    load_ground_truth.return_value = np.ones((2, 3, 4, 1), dtype=np.float32)

    comparison = visualization.load_rollout_comparison(
        experiments, channel=0, trajectory_choices={'1': 'mean', '2': '5'}
    )

    assert comparison['models'][0]['selection'] == 'mean'
    assert comparison['models'][1]['selection'] == '5'
    assert comparison['models'][1]['member_ids'] == [3, 5]
    assert np.array_equal(comparison['models'][1]['values'], np.full((2, 3, 4), 2.0))
    assert comparison['models'][0]['frames'][0]['phase'] == 'initialized'
    assert comparison['models'][1]['frames'][1]['phase'] == 'analysis'
    assert comparison['models'][0]['frames'][0]['rmse'] == pytest.approx(1)
    assert comparison['frames'][0]['datetime'] == '2020-01-01T00:00:00+00:00'

    mean_comparison = visualization.load_rollout_comparison(experiments, channel=0)
    assert np.array_equal(
        mean_comparison['models'][1]['values'], np.ones((2, 3, 4))
    )


@patch('rolling_da.visualization._inference_source')
def test_load_rollout_comparison_requires_identical_timestamps(
    load_source, settings, tmp_path
):
    settings.ROLLING_DA_RUN_DIR = tmp_path
    experiments = [
        SimpleNamespace(pk=1, alt_id='exp_reanalysis'),
        SimpleNamespace(pk=2, alt_id='exp_filter'),
    ]
    source = {
        'latent_path': tmp_path/'latents.h5',
        'statistics_path': tmp_path/'stats.csv',
        'latent_noise_level': 0.0,
        'frame_count': 2,
        'clean_frame_count': 1,
    }
    load_source.return_value = source
    for experiment, workflow, hour in zip(
        experiments, ('reanalysis', 'filter'), (6, 12), strict=True
    ):
        write_inference_artifacts(
            tmp_path, experiment, workflow,
            torch.zeros(1, 2, 3, 4, 1), [0],
            torch.tensor([[2020, 1, 1, 0], [2020, 1, 1, hour]]),
        )

    with pytest.raises(visualization.ArtifactError, match='identical timestamps'):
        visualization.load_rollout_comparison(experiments)
