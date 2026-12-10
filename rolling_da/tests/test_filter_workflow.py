from types import SimpleNamespace
from unittest.mock import Mock

import rolling_da.workflows.filter as filter_workflow
from rolling_da.cobalt import TaskContext
import rolling_da.workflows.decode_trajectory as decode_workflow


def test_filter_workflow_runs_one_multigpu_task(monkeypatch, tmp_path):
    filtering = Mock()
    monkeypatch.setattr(filter_workflow, 'filtering', filtering)
    context = TaskContext(SimpleNamespace(alt_id='exp_source'), 'filter', tmp_path, {}, devices=2)

    filter_workflow.run(context)

    kwargs = filtering.call_args.kwargs
    assert filtering.call_args.args == (context,)
    assert kwargs['devices'] == 2
    assert kwargs['num_nodes'] == 1


def test_filter_workflow_builds_single_sink(monkeypatch, tmp_path):
    monkeypatch.setattr(filter_workflow, 'RUN_DIR', tmp_path)
    task = filter_workflow.build(SimpleNamespace(alt_id='exp_source'))

    assert task.name == 'filter'
    assert task.function is filter_workflow.run
    assert task.dependencies == ()
    assert not task.skip


def test_filter_workflow_optionally_appends_trajectory_decoding(
    monkeypatch, tmp_path,
):
    monkeypatch.setattr(filter_workflow, 'RUN_DIR', tmp_path)
    filter_dir = tmp_path/'exp_source'/'filter'
    filter_dir.mkdir(parents=True)
    (filter_dir/'trajectories.pt').touch()
    task = filter_workflow.build(
        SimpleNamespace(alt_id='exp_source'), decode_trajectory=True,
    )

    assert task.name == 'decode_trajectory'
    assert task.function is decode_workflow.run
    assert not task.skip
    assert len(task.dependencies) == 1
    assert task.dependencies[0].name == 'filter'
    assert task.dependencies[0].function is filter_workflow.run
    assert task.dependencies[0].skip


def test_filter_workflow_skips_existing_trajectory_artifact(monkeypatch, tmp_path):
    monkeypatch.setattr(filter_workflow, 'RUN_DIR', tmp_path)
    filter_dir = tmp_path/'exp_source'/'filter'
    filter_dir.mkdir(parents=True)
    (filter_dir/'trajectories.pt').touch()

    task = filter_workflow.build(SimpleNamespace(alt_id='exp_source'))

    assert task.skip


def test_filter_workflow_does_not_skip_empty_filter_directory(
    monkeypatch, tmp_path,
):
    monkeypatch.setattr(filter_workflow, 'RUN_DIR', tmp_path)
    (tmp_path/'exp_source'/'filter').mkdir(parents=True)

    task = filter_workflow.build(SimpleNamespace(alt_id='exp_source'))

    assert not task.skip


def test_decode_trajectory_workflow_uses_filter_dependency(monkeypatch, tmp_path):
    decode = Mock()
    monkeypatch.setattr(decode_workflow, 'decode_trajectory', decode)
    filter_dir = tmp_path/'filter'
    context = TaskContext(
        SimpleNamespace(alt_id='exp_source'), 'decode_trajectory', tmp_path, {'filter': filter_dir}, devices=2,
    )

    decode_workflow.run(context)

    decode.assert_called_once_with(
        'exp_source',
        accelerator='gpu',
        devices=2,
        input_dir=filter_dir,
        output_dir=context.output_dir,
        num_nodes=1,
    )
