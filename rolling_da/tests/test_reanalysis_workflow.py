from types import SimpleNamespace

import polars
import pytest
import torch
from hypothesis import given, settings, strategies as st

import rolling_da.assimilation as assimilation
import rolling_da.workflows.reanalysis as reanalysis_workflow
from rolling_da.cobalt import InvalidWorkflow


def test_reanalysis_workflow_uses_configured_ensemble_size(monkeypatch, tmp_path):
    monkeypatch.setattr(reanalysis_workflow, 'RUN_DIR', tmp_path)
    monkeypatch.setattr(
        reanalysis_workflow,
        'experiment_alt_id_to_dict',
        lambda alt_id: {'denoiser_inference': {'ensemble_size': 3}},
    )

    sink = reanalysis_workflow.build(SimpleNamespace(alt_id='exp_source'))

    assert sink.name == 'reanalysis'
    assert [task.name for task in sink.dependencies] == [
        'reanalysis_0', 'reanalysis_1', 'reanalysis_2',
    ]


@pytest.mark.parametrize('ensemble_size', [0, -1])
def test_reanalysis_workflow_rejects_nonpositive_ensemble_size(monkeypatch, ensemble_size):
    monkeypatch.setattr(
        reanalysis_workflow,
        'experiment_alt_id_to_dict',
        lambda alt_id: {'denoiser_inference': {'ensemble_size': ensemble_size}},
    )

    with pytest.raises(InvalidWorkflow, match='ensemble_size must be at least 1'):
        reanalysis_workflow.build(SimpleNamespace(alt_id='exp_source'))


def test_reanalysis_workflow_binds_each_member_id(monkeypatch, tmp_path):
    monkeypatch.setattr(reanalysis_workflow, 'RUN_DIR', tmp_path)
    monkeypatch.setattr(
        reanalysis_workflow,
        'experiment_alt_id_to_dict',
        lambda alt_id: {'denoiser_inference': {'ensemble_size': 12}},
    )
    sink = reanalysis_workflow.build(SimpleNamespace(alt_id='exp_source'))
    assert [task.function.keywords['member_id'] for task in sink.dependencies] == list(range(12))


def _stub_truth(monkeypatch, truth, dates):
    monkeypatch.setattr(reanalysis_workflow, 'load_config', lambda alt_id, method_name: SimpleNamespace(alt_id=alt_id))
    monkeypatch.setattr(reanalysis_workflow, 'latent_truth', lambda config, frame_count: (truth[:frame_count], dates[:frame_count]))


@settings(deadline=None)
@given(st.integers(1, 12), st.randoms(use_true_random=False))
def test_reanalysis_aggregation_orders_members_by_id(tmp_path_factory, member_count, random):
    root = tmp_path_factory.mktemp('aggregate')
    dependency_dirs = {}
    for member_id in random.sample(range(member_count), member_count):
        directory = root/f'reanalysis_{member_id}'
        directory.mkdir()
        torch.save(
            {'member_ids': torch.tensor([member_id]), 'analyses': torch.full((1, 2, 1, 1, 1), float(member_id))},
            directory/'trajectories.pt',
        )
        torch.save(torch.zeros(2, 4, dtype=torch.int64), directory/'timestamps.pt')
        polars.DataFrame({
            'datetime': ['a', 'b'], 'step': [0, 1], 'time_index': [0, 1], 'sampling_time_s': [1.0, 2.0],
        }).write_csv(directory/'metrics.csv')
        dependency_dirs[directory.name] = directory
    output_dir = root/'reanalysis'
    output_dir.mkdir()
    with pytest.MonkeyPatch.context() as monkeypatch:
        _stub_truth(monkeypatch, torch.zeros(2, 1, 1, 1), torch.zeros(2, 4, dtype=torch.int64))
        reanalysis_workflow.reanalysis_aggregation(
            SimpleNamespace(experiment=SimpleNamespace(alt_id='exp_r'), dependency_dirs=dependency_dirs, output_dir=output_dir),
        )
    trajectories = torch.load(output_dir/'trajectories.pt', weights_only=True)
    assert torch.equal(trajectories['member_ids'], torch.arange(member_count))
    assert torch.equal(trajectories['analyses'][:, 0, 0, 0, 0], torch.arange(member_count, dtype=torch.float32))
    assert not (output_dir/'station_mask.pt').is_symlink()


@settings(deadline=None)
@given(st.integers(1, 6), st.integers(1, 4), st.randoms(use_true_random=False))
def test_reanalysis_aggregation_scores_the_ensemble_against_the_reloaded_truth(tmp_path_factory, member_count, frame_count, random):
    root = tmp_path_factory.mktemp('aggregate')
    generator = torch.Generator().manual_seed(random.getrandbits(32))
    analyses = torch.randn(member_count, frame_count, 2, 1, 3, generator=generator)
    truth = torch.randn(frame_count, 2, 1, 3, generator=generator)
    dates = torch.arange(frame_count * 4, dtype=torch.int64).reshape(frame_count, 4)
    dependency_dirs = {}
    for member_id in range(member_count):
        directory = root/f'reanalysis_{member_id}'
        directory.mkdir()
        torch.save({'member_ids': torch.tensor([member_id]), 'analyses': analyses[member_id:member_id + 1]}, directory/'trajectories.pt')
        torch.save(dates, directory/'timestamps.pt')
        polars.DataFrame({
            'datetime': [str(index) for index in range(frame_count)], 'step': [frame_count - 1] * frame_count,
            'time_index': list(range(frame_count)), 'sampling_time_s': [1.0] * frame_count,
        }).write_csv(directory/'metrics.csv')
        dependency_dirs[directory.name] = directory
    output_dir = root/'reanalysis'
    output_dir.mkdir()
    with pytest.MonkeyPatch.context() as monkeypatch:
        _stub_truth(monkeypatch, truth, dates)
        reanalysis_workflow.reanalysis_aggregation(
            SimpleNamespace(experiment=SimpleNamespace(alt_id='exp_r'), dependency_dirs=dependency_dirs, output_dir=output_dir),
        )
    metrics = polars.read_csv(output_dir/'metrics.csv').sort('time_index')
    for frame_index in range(frame_count):
        expected = assimilation.ensemble_latent_diagnostics(analyses[:, frame_index], truth[frame_index])
        row = metrics.row(frame_index, named=True)
        for name, value in expected.items():
            assert row[name] == pytest.approx(value, rel=1e-5, abs=1e-6)


def test_reanalysis_aggregation_rejects_truth_from_other_dates(monkeypatch, tmp_path):
    directory = tmp_path/'reanalysis_0'
    directory.mkdir()
    torch.save({'member_ids': torch.tensor([0]), 'analyses': torch.zeros(1, 2, 1, 1, 1)}, directory/'trajectories.pt')
    torch.save(torch.zeros(2, 4, dtype=torch.int64), directory/'timestamps.pt')
    polars.DataFrame({'datetime': ['a', 'b'], 'step': [1, 1], 'time_index': [0, 1], 'sampling_time_s': [1.0, 1.0]}).write_csv(directory/'metrics.csv')
    _stub_truth(monkeypatch, torch.zeros(2, 1, 1, 1), torch.ones(2, 4, dtype=torch.int64))
    output_dir = tmp_path/'reanalysis'
    with pytest.raises(RuntimeError, match='dates'):
        reanalysis_workflow.reanalysis_aggregation(
            SimpleNamespace(experiment=SimpleNamespace(alt_id='exp_r'), dependency_dirs={'reanalysis_0': directory}, output_dir=output_dir),
        )
    assert not (output_dir/'trajectories.pt').exists()
