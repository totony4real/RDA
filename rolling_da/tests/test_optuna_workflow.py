import datetime
import json
from types import SimpleNamespace
from unittest.mock import Mock

import optuna
import polars
import pytest
from django_experiment_tracker.models import (
    GitCommit,
    Parameter,
    ParameterGroup,
    ParameterGroupParameter,
    Tag,
)
from hypothesis import given, settings, strategies as st
from optuna.trial import TrialState

from rolling_da.cobalt import TaskPreempted, validate_workflow
from rolling_da.models import Experiment, ExperimentParameter
import rolling_da.workflows.optuna_ as optuna_workflow
from rolling_da.workflows.optuna_ import (
    _journal_storage,
    _objective,
    _trial_experiments,
    build,
    complete,
    first_datetimes,
    run,
    trial_workflow,
)

DATES = ('2020-01-21T00:00:00', '2020-03-21T00:00:00', '2020-06-21T00:00:00', '2020-09-21T00:00:00')


def _write_metrics(run_dir, alt_id, workflow, values):
    path = run_dir/alt_id/workflow/'metrics.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    polars.DataFrame({'time_index': list(range(len(values))), 'latent_crps': values}).write_csv(path)


@settings(deadline=None)
@given(
    st.sampled_from(['filter', 'reanalysis']),
    st.lists(st.lists(st.floats(0, 10), min_size=1, max_size=6), min_size=1, max_size=4),
)
def test_objective_averages_frames_then_start_dates(tmp_path_factory, workflow, trajectories):
    run_dir = tmp_path_factory.mktemp('runs')
    alt_ids = [f'exp_{index}' for index in range(len(trajectories))]
    for alt_id, values in zip(alt_ids, trajectories):
        _write_metrics(run_dir, alt_id, workflow, values)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(optuna_workflow, 'RUN_DIR', run_dir)
        objective = _objective(workflow, alt_ids)
    expected = sum(sum(values) / len(values) for values in trajectories) / len(trajectories)
    assert objective == pytest.approx(expected)


def test_objective_rejects_missing_or_non_finite_crps(monkeypatch, tmp_path):
    monkeypatch.setattr(optuna_workflow, 'RUN_DIR', tmp_path)
    path = tmp_path/'exp_old'/'filter'/'metrics.csv'
    path.parent.mkdir(parents=True)
    polars.DataFrame({'latent_ensemble_mean_rmse': [0.1]}).write_csv(path)
    with pytest.raises(ValueError, match='latent_crps'):
        _objective('filter', ['exp_old'])
    _write_metrics(tmp_path, 'exp_nan', 'filter', [0.1, float('nan')])
    with pytest.raises(ValueError, match='non-finite'):
        _objective('filter', ['exp_nan'])


def test_trial_workflow_follows_the_source_method():
    assert trial_workflow({'reanalysis': {'blanket_overlap_frac': 0.5}}) == 'reanalysis'
    assert trial_workflow({'denoiser_inference': {}}) == 'filter'


@given(st.lists(st.sampled_from(DATES), min_size=1, max_size=4, unique=True))
def test_first_datetimes_lists_the_configured_dates_in_order(dates):
    parameters = {
        'optuna': {'optuna_first_datetimes': ', '.join(dates)},
        'denoiser_inference': {'first_datetime': '1999-01-01T00:00:00'},
    }
    assert first_datetimes(parameters) == tuple(dates)


def test_first_datetimes_must_be_given():
    for optuna_group in ({}, {'optuna_first_datetimes': '???'}):
        parameters = {'optuna': optuna_group, 'denoiser_inference': {'first_datetime': DATES[0]}}
        with pytest.raises(ValueError, match='optuna_first_datetimes'):
            first_datetimes(parameters)
    with pytest.raises(ValueError, match='distinct'):
        first_datetimes({'optuna': {'optuna_first_datetimes': f'{DATES[0]},{DATES[0]}'}})


@pytest.fixture
def optuna_task(monkeypatch, tmp_path):
    """Build an in-memory study and a task with named trial experiments.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to replace experiment lookups.
    tmp_path : pathlib.Path
        Temporary run directory.

    Returns
    -------
    types.SimpleNamespace
        Storage, task context, created experiments and run directory.
    """
    storage = optuna.storages.InMemoryStorage()
    monkeypatch.setattr(optuna_workflow, '_journal_storage', lambda: storage)
    monkeypatch.setattr(optuna_workflow, 'RUN_DIR', tmp_path/'runs')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    parameters = {
        'optuna': {
            'optuna_direction': 'minimize',
            'optuna_first_datetimes': ','.join(DATES[:2]),
        },
        'reanalysis': {'blanket_overlap_frac': 0.5},
        'denoiser_inference': {'first_datetime': DATES[3]},
    }
    monkeypatch.setattr(optuna_workflow, 'experiment_alt_id_to_dict', lambda alt_id: parameters)
    created = []

    def trial_experiments(source, trial, parameters, dates):
        experiments = [SimpleNamespace(alt_id=f'exp_t{trial.number}_{index}') for index in range(len(dates))]
        created.append([experiment.alt_id for experiment in experiments])
        return experiments

    monkeypatch.setattr(optuna_workflow, '_trial_experiments', trial_experiments)
    monkeypatch.setattr(optuna_workflow, '_trial_creation_lock', lambda: _null_context())
    context = SimpleNamespace(
        experiment=SimpleNamespace(alt_id='exp_optuna'), name='optuna_0',
        output_dir=tmp_path/'task', devices=4, require_gpus=lambda purpose: None,
    )
    return SimpleNamespace(storage=storage, context=context, created=created, run_dir=tmp_path/'runs')


class _null_context:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _finishing(run_dir, values=lambda index: [float(index), float(index) + 1]):
    """Build a fake local runner that finishes experiments and records calls.

    Parameters
    ----------
    run_dir : pathlib.Path
        Temporary experiment storage root.
    values : callable, optional
        Function producing metrics for a trial index.

    Returns
    -------
    callable
        Fake local runner.
    """
    calls = []

    def run_local(alt_ids, workflow, options, gpus, gpus_per_task=None):
        calls.append(list(alt_ids))
        assert gpus == ['0', '1', '2', '3'] and gpus_per_task is None
        for index, alt_id in enumerate(alt_ids):
            _write_metrics(run_dir, alt_id, workflow, values(index))
        return {(alt_id, workflow): optuna_workflow.tasks.Outcome.FINISHED for alt_id in alt_ids}

    run_local.calls = calls
    return run_local


def test_run_scores_one_trial_over_its_start_dates(monkeypatch, optuna_task):
    run_local = _finishing(optuna_task.run_dir)
    monkeypatch.setattr(optuna_workflow.tasks, 'run_local', run_local)

    run(optuna_task.context)

    study = optuna.load_study(study_name='exp_optuna', storage=optuna_task.storage)
    [trial] = study.trials
    assert trial.state is TrialState.COMPLETE
    assert trial.value == pytest.approx(1.0)
    assert trial.user_attrs['experiment_alt_ids'] == ['exp_t0_0', 'exp_t0_1']
    assert trial.user_attrs['first_datetimes'] == list(DATES[:2])
    assert trial.user_attrs['optuna_task'] == 'exp_optuna/optuna_0'
    assert not (optuna_task.context.output_dir/'active-trial.json').exists()

    # A rerun of the finished task asks for no second trial.
    run(optuna_task.context)
    assert len(study.trials) == 1 and len(run_local.calls) == 1


def test_each_task_runs_its_own_trial(monkeypatch, optuna_task):
    monkeypatch.setattr(optuna_workflow.tasks, 'run_local', _finishing(optuna_task.run_dir))
    for name in ('optuna_0', 'optuna_1', 'optuna_2'):
        context = SimpleNamespace(
            **{**vars(optuna_task.context), 'name': name, 'output_dir': optuna_task.context.output_dir.with_name(name)},
        )
        run(context)

    study = optuna.load_study(study_name='exp_optuna', storage=optuna_task.storage)
    assert [trial.user_attrs['optuna_task'] for trial in study.trials] == [
        'exp_optuna/optuna_0', 'exp_optuna/optuna_1', 'exp_optuna/optuna_2',
    ]
    assert all(trial.state is TrialState.COMPLETE for trial in study.trials)


def test_run_resumes_a_preempted_trial_with_the_same_experiments(monkeypatch, optuna_task):
    finishing = _finishing(optuna_task.run_dir, lambda index: [0.5])
    calls = []

    def run_local(alt_ids, workflow, options, gpus, gpus_per_task=None):
        calls.append(list(alt_ids))
        if len(calls) == 1:
            return {(alt_ids[0], workflow): optuna_workflow.tasks.Outcome.PREEMPTED}
        return finishing(alt_ids, workflow, options, gpus, gpus_per_task)

    monkeypatch.setattr(optuna_workflow.tasks, 'run_local', run_local)
    with pytest.raises(TaskPreempted):
        run(optuna_task.context)
    active = json.loads((optuna_task.context.output_dir/'active-trial.json').read_text())
    assert active == {'trial_number': 0, 'alt_ids': ['exp_t0_0', 'exp_t0_1']}
    study = optuna.load_study(study_name='exp_optuna', storage=optuna_task.storage)
    assert study.trials[0].state is TrialState.RUNNING

    run(optuna_task.context)

    assert calls[1] == calls[0]
    assert optuna_task.created == [['exp_t0_0', 'exp_t0_1']]
    [trial] = study.trials
    assert trial.state is TrialState.COMPLETE and trial.value == pytest.approx(0.5)
    assert not (optuna_task.context.output_dir/'active-trial.json').exists()


def test_run_reports_a_failed_trial_and_finishes(monkeypatch, optuna_task):
    run_local = Mock(side_effect=optuna_workflow.tasks.WorkflowFailed('boom'))
    monkeypatch.setattr(optuna_workflow.tasks, 'run_local', run_local)

    run(optuna_task.context)

    study = optuna.load_study(study_name='exp_optuna', storage=optuna_task.storage)
    assert [trial.state for trial in study.trials] == [TrialState.FAIL]
    assert not (optuna_task.context.output_dir/'active-trial.json').exists()


def test_run_reports_an_unexpected_error_and_raises(monkeypatch, optuna_task):
    monkeypatch.setattr(optuna_workflow.tasks, 'run_local', Mock(side_effect=OSError('disk')))

    with pytest.raises(OSError):
        run(optuna_task.context)

    study = optuna.load_study(study_name='exp_optuna', storage=optuna_task.storage)
    assert [trial.state for trial in study.trials] == [TrialState.FAIL]


def test_journal_storage_uses_optuna_log_next_to_database(monkeypatch, tmp_path):
    from django.conf import settings

    monkeypatch.setitem(
        settings.DATABASES['default'], 'NAME', tmp_path/'db.sqlite3',
    )

    storage = _journal_storage()

    assert storage._backend._file_path == str(tmp_path/'optuna.log')
    assert (tmp_path/'optuna.log').is_file()


def test_builds_parallel_optuna_workers_and_completion_sink():
    sink = build(SimpleNamespace(), optuna_tasks=3)
    workflow = validate_workflow(sink)

    assert sink.name == 'optuna_complete'
    assert sink.function is complete
    assert workflow.sink is sink
    assert [task.name for task in sink.dependencies] == [
        'optuna_0', 'optuna_1', 'optuna_2',
    ]
    assert all(task.function is run for task in sink.dependencies)

    with pytest.raises(ValueError, match='optuna-tasks'):
        build(SimpleNamespace(), optuna_tasks=0)


def test_trial_creation_lock_uses_nfs_symlink_lock(monkeypatch, tmp_path):
    from django.conf import settings

    monkeypatch.setitem(
        settings.DATABASES['default'], 'NAME', tmp_path/'db.sqlite3',
    )
    lock = Mock()
    symlink_lock = Mock(return_value=lock)
    monkeypatch.setattr(
        optuna_workflow, 'JournalFileSymlinkLock', symlink_lock,
    )

    with optuna_workflow._trial_creation_lock():
        pass

    symlink_lock.assert_called_once_with(str(tmp_path/'optuna-trial-creation'))
    lock.acquire.assert_called_once_with()
    lock.release.assert_called_once_with()


@pytest.mark.django_db
def test_trial_experiments_copy_parameters_once_per_start_date():
    suffix = 'trial-workflow-test'
    commit = GitCommit.objects.create(
        commit_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        branch='main',
        commit_sha='a' * 40,
    )
    source = Experiment.objects.create(
        git_commit_created=commit,
        git_commit_valid_for=commit,
    )
    source_tag = Tag.objects.create(value=f'{suffix}-source')
    source.tags.add(source_tag)

    def membership(group_name, parameter_name, data_type, value):
        group, _ = ParameterGroup.objects.get_or_create(name=group_name)
        parameter, _ = Parameter.objects.get_or_create(name=parameter_name, defaults={'data_type': data_type})
        definition, _ = ParameterGroupParameter.objects.get_or_create(
            parameter_group=group,
            parameter=parameter,
            defaults={'parameter_default_value': value},
        )
        ExperimentParameter.objects.create(
            experiment=source, definition=definition, value=value,
        )
        return definition

    target = membership(f'{suffix}-mmps', f'{suffix}-coefficient', 'float', '1.0')
    retained = membership(f'{suffix}-dataset', f'{suffix}-frame-count', 'int', '3')
    date = membership('denoiser_inference', 'first_datetime', 'str', DATES[3])
    membership('optuna', 'optuna_direction', 'str', 'minimize')
    trial = optuna.create_study().ask()
    parameters = {
        f'optuna_suggest_{suffix}': {
            'optuna_param_group_name': target.parameter_group.name,
            'optuna_param_name': target.parameter.name,
            'optuna_param_type': 'float',
            'optuna_param_min': 2.0,
            'optuna_param_max': 2.0,
            'optuna_param_log_space': False,
        },
    }

    experiments = _trial_experiments(source, trial, parameters, DATES[:2])

    assert len(experiments) == 2
    for experiment, first_datetime in zip(experiments, DATES[:2]):
        values = {
            parameter.definition_id: parameter.value
            for parameter in experiment.experimentparameter_set.all()
        }
        assert values == {target.id: '2e0', retained.id: '3', date.id: first_datetime}
        assert set(experiment.tags.values_list('value', flat=True)) == {
            source_tag.value, f'OptunaTrial({source.alt_id})',
        }
        assert experiment.git_commit_created_id == source.git_commit_created_id
