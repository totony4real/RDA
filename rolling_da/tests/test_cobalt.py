import subprocess
from unittest.mock import Mock, patch

import pytest
from hypothesis import given, strategies as st


from rolling_da.callbacks import StopBeforeCobaltWalltime
from rolling_da.cobalt import (
    InvalidWorkflow,
    TaskSpec,
    cobalt_job_is_active,
    cobalt_job_states,
    cobalt_seconds_until_stop,
    cobalt_time_remaining,
    make_task_context,
    parse_duration_to_seconds,
    validate_workflow,
)
from rolling_da.workflows import train as train_workflow


@pytest.mark.parametrize(
    ('value', 'seconds'),
    [('15', 900), ('00:15:00', 900), ('12:34:56', 45296)],
)
def test_parse_duration(value, seconds):
    assert parse_duration_to_seconds(value) == seconds


@pytest.mark.parametrize('value', ['', '1:00', '00:60:00', 'invalid'])
def test_parse_duration_rejects_invalid_values(value):
    with pytest.raises(ValueError, match='Invalid duration'):
        parse_duration_to_seconds(value)


@patch('rolling_da.cobalt.subprocess.run')
def test_cobalt_time_remaining_reads_qstat(run_mock):
    run_mock.return_value = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout='JobID TimeRemaining\n123 01:02:03\n',
    )

    assert cobalt_time_remaining('123') == 3723
    run_mock.assert_called_once_with(
        ['qstat', '--header=JobID:TimeRemaining', '123'],
        capture_output=True,
        check=True,
        text=True,
    )


@pytest.mark.parametrize(
    ('stdout', 'active'),
    [
        ('JobID State\n123 running\n', True),
        ('JobID State\n456 queued\n', False),
        ('JobID State\n123 completed\n', False),
    ],
)
@patch('rolling_da.cobalt.subprocess.run')
def test_cobalt_job_is_active_reads_active_job_table(run_mock, stdout, active):
    run_mock.return_value = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=stdout,
    )

    assert cobalt_job_is_active('123') is active
    run_mock.assert_called_once_with(
        ['qstat', '--header=JobID:State'],
        capture_output=True,
        check=True,
        text=True,
    )


@patch('rolling_da.cobalt.cobalt_time_remaining', return_value=1200)
def test_cobalt_deadline_subtracts_stop_margin(remaining_mock):
    environment = {
        'COBALT_JOBID': '123',
        'ROLLING_DA_COBALT_WALLTIME': '01:00:00',
        'ROLLING_DA_COBALT_STOP_BEFORE': '00:15:00',
        'ROLLING_DA_COBALT_BATCH_STARTED_AT': '1000',
    }
    with patch.dict('os.environ', environment, clear=True):
        assert cobalt_seconds_until_stop() == 300.0


@patch('rolling_da.cobalt.time.time', return_value=1300.0)
@patch(
    'rolling_da.cobalt.cobalt_time_remaining',
    side_effect=subprocess.CalledProcessError(1, 'qstat'),
)
def test_cobalt_deadline_falls_back_to_batch_start(
    remaining_mock,
    time_mock,
):
    environment = {
        'COBALT_JOBID': '123',
        'ROLLING_DA_COBALT_WALLTIME': '01:00:00',
        'ROLLING_DA_COBALT_STOP_BEFORE': '00:15:00',
        'ROLLING_DA_COBALT_BATCH_STARTED_AT': '1000',
    }
    with patch.dict('os.environ', environment, clear=True):
        assert cobalt_seconds_until_stop() == 2400.0


def test_workflow_orders_tasks_and_builds_dependency_context(tmp_path):
    map_0 = TaskSpec('map_0', Mock())
    map_1 = TaskSpec('map_1', Mock())
    reduce = TaskSpec('reduce', Mock(), dependencies=(map_0, map_1))

    workflow = validate_workflow(reduce)
    experiment = Mock(alt_id='exp_example')
    context = make_task_context(experiment, reduce, run_dir=tmp_path)

    assert workflow.tasks == (map_0, map_1, reduce)
    assert workflow.sink is reduce
    assert context.output_dir == tmp_path / 'exp_example' / 'reduce'
    assert context.dependency_dirs == {
        'map_0': tmp_path / 'exp_example' / 'map_0',
        'map_1': tmp_path / 'exp_example' / 'map_1',
    }


def test_workflow_rejects_duplicate_names():
    first = TaskSpec('same', Mock())
    second = TaskSpec('same', Mock())
    left = TaskSpec('left', Mock(), dependencies=(first,))
    right = TaskSpec('right', Mock(), dependencies=(second,))
    sink = TaskSpec('sink', Mock(), dependencies=(left, right))

    with pytest.raises(InvalidWorkflow, match='Duplicate task name'):
        validate_workflow(sink)


def test_workflow_builder_must_return_sink_task():
    with pytest.raises(InvalidWorkflow, match='must return its sink TaskSpec'):
        validate_workflow((TaskSpec('task', Mock()),))


def test_workflow_rejects_dependency_cycles():
    first = TaskSpec('first', Mock())
    second = TaskSpec('second', Mock(), dependencies=(first,))
    object.__setattr__(first, 'dependencies', (second,))

    with pytest.raises(InvalidWorkflow, match='dependency cycle'):
        validate_workflow(second)


@patch('rolling_da.callbacks.cobalt_seconds_until_stop', return_value=0.0)
@patch('rolling_da.callbacks.time.monotonic', return_value=100.0)
def test_walltime_callback_stops_at_deadline(monotonic_mock, deadline_mock):
    trainer = Mock(should_stop=False)
    trainer.is_global_zero = True
    trainer.strategy.broadcast.side_effect = lambda value: value
    trainer.strategy.reduce_boolean_decision.side_effect = lambda value, all: value
    callback = StopBeforeCobaltWalltime()

    callback.on_fit_start(trainer, Mock())
    callback.on_train_batch_end(trainer, Mock(), None, None, 0)

    assert trainer.should_stop is True


@patch('rolling_da.workflows.train.train')
def test_train_workflow_uses_task_output_directory(train_mock, tmp_path):
    experiment = Mock(alt_id='exp_example')
    task = train_workflow.build(experiment)
    context = make_task_context(experiment, task, run_dir=tmp_path, devices=2)

    task.function(context)

    train_mock.assert_called_once_with(
        'exp_example',
        accelerator='gpu',
        devices=2,
        num_nodes=1,
        output_dir=tmp_path / 'exp_example' / 'train',
        checkpoint_path=None,
    )


@patch('rolling_da.workflows.train.train')
def test_train_workflow_passes_submitted_node_count(train_mock, tmp_path):
    experiment = Mock(alt_id='exp_example')
    task = train_workflow.build(experiment)
    context = make_task_context(experiment, task, run_dir=tmp_path, devices=2, num_nodes=2)

    task.function(context)

    assert train_mock.call_args.kwargs['num_nodes'] == 2


@pytest.mark.parametrize('preempted', [False, True])
@patch('rolling_da.workflows.train.train')
def test_train_workflow_is_one_task_resuming_from_its_own_checkpoint(train_mock, tmp_path, preempted):
    experiment = Mock(alt_id='exp_example')
    task = train_workflow.build(experiment)
    assert (task.name, task.dependencies, task.skip) == ('train', (), False)
    context = make_task_context(experiment, task, run_dir=tmp_path, devices=1)
    checkpoint = context.output_dir/'checkpoints'/'last.ckpt'
    if preempted:
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()

    task.function(context)

    assert train_mock.call_args.kwargs['checkpoint_path'] == (checkpoint if preempted else None)


@given(st.dictionaries(st.from_regex(r'[0-9]{1,8}', fullmatch=True), st.sampled_from(['queued', 'running', 'exiting', 'killing', 'dep_fail', 'done', 'Running', ''])))
def test_cobalt_job_states_reads_every_job_with_one_qstat(states):
    table = 'JobID State\n' + ''.join(f'{job_id} {state}\n' for job_id, state in states.items())
    with patch('rolling_da.cobalt.subprocess.run') as run_mock:
        run_mock.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout=table)
        read = cobalt_job_states()
    run_mock.assert_called_once_with(['qstat', '--header=JobID:State'], capture_output=True, check=True, text=True)
    assert {job_id: read[job_id] for job_id in states} == {job_id: state.lower() for job_id, state in states.items()}
