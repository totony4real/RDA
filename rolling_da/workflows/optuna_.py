"""Optuna tuning of an assimilation method's parameters.

The Optuna experiment is a filtering or reanalysis experiment (reanalysis when it
carries a ``reanalysis`` group) plus an ``optuna`` group and ``optuna_suggest_*``
groups. Each ``optuna_k`` task runs one trial, so ``--optuna-tasks`` sets the
trial count and the GPU slots how many run at once. A trial creates one
experiment per start date in ``optuna->optuna_first_datetimes`` (required), runs
the method's workflow for all of them on the task's GPUs, and scores the trial by
``latent_crps`` averaged over each trajectory's frames and then over the start
dates.

A trial whose experiments are preempted is not abandoned: the task records it in
``active-trial.json`` and raises ``TaskPreempted``, and the rerun resumes the same
experiments from their checkpoints before telling Optuna the value.
"""
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import optuna
import polars
from django.conf import settings
from django.db import transaction
from django_experiment_tracker.models import Parameter, Tag
from optuna.storages.journal import (
    JournalFileBackend,
    JournalFileSymlinkLock,
    JournalStorage,
)
from optuna.trial import TrialState

from rolling_da.cobalt import TaskContext, TaskPreempted, TaskSpec
from rolling_da.models import Experiment, ExperimentParameter
from rolling_da import tasks
from rolling_da.utils import RUN_DIR, experiment_alt_id_to_dict, parameter

OBJECTIVE_COLUMN = 'latent_crps'
ACTIVE_TRIAL_FILENAME = 'active-trial.json'
FIRST_DATETIME = ('denoiser_inference', 'first_datetime')


def _journal_storage():
    journal_path = Path(settings.DATABASES['default']['NAME']).with_name('optuna.log')
    journal_path_string = str(journal_path)
    source_backend = JournalFileBackend(
        journal_path_string,
        lock_obj=JournalFileSymlinkLock(journal_path_string),
    )
    return JournalStorage(source_backend)


@contextmanager
def _trial_creation_lock():
    lock_path = Path(settings.DATABASES['default']['NAME']).with_name(
        'optuna-trial-creation',
    )
    lock = JournalFileSymlinkLock(str(lock_path))
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


def _visible_gpus():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    return [device.strip() for device in visible.split(',') if device.strip() not in ('', '-1')]


def trial_workflow(parameters):
    """Select the workflow and sink task used by a trial.

    Parameters
    ----------
    parameters : mapping
        Source experiment parameter groups.

    Returns
    -------
    str
        Filtering or reanalysis workflow name.
    """
    return 'reanalysis' if 'reanalysis' in parameters else 'filter'


def first_datetimes(parameters):
    """Read the start dates used by every trial.

    Parameters
    ----------
    parameters : mapping
        Source experiment parameter groups.

    Returns
    -------
    tuple
        Start dates in configured order.

    Raises
    ------
    ValueError
        If the dates are missing, empty or repeated.
    """
    value = parameter(parameters, 'optuna', 'optuna_first_datetimes', str)
    if value == Parameter.PLACEHOLDER:
        raise ValueError('optuna->optuna_first_datetimes must be given')
    dates = tuple(date.strip() for date in value.split(','))
    if not all(dates) or len(set(dates)) != len(dates):
        raise ValueError(
            f'optuna->optuna_first_datetimes must list distinct dates separated by commas, got {value!r}'
        )
    return dates


def _objective(workflow, alt_ids):
    """Calculate mean frame-mean latent CRPS over trial dates.

    Parameters
    ----------
    workflow : str
        Trial workflow and sink name.
    alt_ids : sequence of str
        Trial experiment identifiers.

    Returns
    -------
    float
        Mean latent CRPS.

    Raises
    ------
    ValueError
        If the objective column is missing or holds missing or non-finite values.
    """
    scores = []
    for alt_id in alt_ids:
        metrics = polars.read_csv(RUN_DIR/alt_id/workflow/'metrics.csv')
        if OBJECTIVE_COLUMN not in metrics.columns:
            raise ValueError(f'{alt_id}/{workflow} did not produce {OBJECTIVE_COLUMN}')
        values = metrics[OBJECTIVE_COLUMN]
        if values.is_empty() or values.null_count() or not values.is_finite().all():
            raise ValueError(f'{alt_id}/{workflow} has missing or non-finite {OBJECTIVE_COLUMN}')
        scores.append(values.mean())
    return sum(scores) / len(scores)


def _run_trial(workflow, alt_ids):
    """Run trial experiments using all GPUs assigned to this task.

    Parameters
    ----------
    workflow : str
        Trial workflow name.
    alt_ids : sequence of str
        Trial experiment identifiers.

    Returns
    -------
    float or None
        Objective value, or None if the trial was preempted.
    """
    outcomes = tasks.run_local(list(alt_ids), workflow, {}, _visible_gpus())
    if any(outcome is tasks.Outcome.PREEMPTED for outcome in outcomes.values()):
        return None
    return _objective(workflow, alt_ids)


def _suggested_values(trial, parameters, definitions):
    """Ask an Optuna trial for each configured parameter suggestion.

    Parameters
    ----------
    trial : optuna.Trial
        Trial supplying suggestions.
    parameters : mapping
        Source experiment parameter groups.
    definitions : mapping
        Parameter definitions used to format suggestions.

    Returns
    -------
    dict
        Formatted suggested values keyed by definition ID.

    Raises
    ------
    ValueError
        If suggestions repeat a target, target ``first_datetime`` or an unknown
        parameter, or have an unsupported type.
    """
    values = {}
    suggested_targets = set()
    for group_name, suggestion in parameters.items():
        if not group_name.startswith('optuna_suggest_'):
            continue
        target = (
            suggestion['optuna_param_group_name'],
            suggestion['optuna_param_name'],
        )
        if target in suggested_targets:
            raise ValueError(f'Multiple Optuna suggestions target {target!r}')
        if target == FIRST_DATETIME:
            raise ValueError('Optuna cannot suggest first_datetime; list start dates in optuna_first_datetimes')
        suggested_targets.add(target)
        try:
            definition = definitions[target]
        except KeyError as exc:
            raise ValueError(
                f'Optuna suggestion target {target!r} is not a source parameter',
            ) from exc

        suggest_name = '->'.join(target)
        minimum = suggestion['optuna_param_min']
        maximum = suggestion['optuna_param_max']
        log = suggestion['optuna_param_log_space']
        match suggestion['optuna_param_type']:
            case 'float':
                value = trial.suggest_float(suggest_name, minimum, maximum, log=log)
            case 'integer':
                value = trial.suggest_int(suggest_name, int(minimum), int(maximum), log=log)
            case value:
                raise ValueError(
                    f'Unsupported Optuna parameter type {value!r} in {group_name!r}',
                )
        values[definition['definition_id']] = Parameter.format_value(
            definition['definition__parameter__data_type'], value,
        )
    return values


def _trial_experiments(source_experiment, trial, parameters, dates):
    """Create one trial experiment per start date.

    Parameters
    ----------
    source_experiment : Experiment
        Experiment to copy.
    trial : optuna.Trial
        Trial supplying suggestions.
    parameters : mapping
        Source experiment parameter groups.
    dates : sequence
        Trial start dates.

    Returns
    -------
    list of Experiment
        Created trial experiments.
    """
    parameter_rows = list(
        source_experiment.experimentparameter_set
        .exclude(definition__parameter_group__name='optuna')
        .exclude(definition__parameter_group__name__startswith='optuna_suggest_')
        .values(
            'definition_id',
            'value',
            'definition__parameter_group__name',
            'definition__parameter__name',
            'definition__parameter__data_type',
        )
    )
    definitions = {
        (
            parameter['definition__parameter_group__name'],
            parameter['definition__parameter__name'],
        ): parameter
        for parameter in parameter_rows
    }
    values = {
        parameter['definition_id']: parameter['value']
        for parameter in parameter_rows
    }
    values.update(_suggested_values(trial, parameters, definitions))
    date_definition = definitions[FIRST_DATETIME]

    experiments = []
    with transaction.atomic():
        optuna_tag, _ = Tag.objects.get_or_create(value=f'OptunaTrial({source_experiment.alt_id})')
        source_tags = list(source_experiment.tags.all())
        for date in dates:
            experiment = Experiment.objects.create(
                git_commit_created=source_experiment.git_commit_created,
                git_commit_valid_for=source_experiment.git_commit_valid_for,
            )
            date_values = {
                **values,
                date_definition['definition_id']: Parameter.format_value(
                    date_definition['definition__parameter__data_type'], date,
                ),
            }
            ExperimentParameter.objects.bulk_create([
                ExperimentParameter(
                    experiment=experiment,
                    definition_id=parameter['definition_id'],
                    value=date_values[parameter['definition_id']],
                )
                for parameter in parameter_rows
            ])
            experiment.tags.add(*source_tags, optuna_tag)
            experiments.append(experiment)
    return experiments


def _read_active(path, study):
    """Read this task's unfinished trial if it is still running in Optuna.

    Parameters
    ----------
    path : pathlib.Path
        Active-trial metadata path.
    study : optuna.Study
        Shared study.

    Returns
    -------
    object or None
        Active trial information, or None if no trial can be resumed.
    """
    if not path.is_file():
        return None
    active = json.loads(path.read_text())
    if study.trials[active['trial_number']].state is not TrialState.RUNNING:
        path.unlink()
        return None
    return active


def run(context: TaskContext) -> None:
    context.require_gpus('Optuna trials')

    parameters = experiment_alt_id_to_dict(context.experiment.alt_id)
    workflow = trial_workflow(parameters)
    dates = first_datetimes(parameters)
    study = optuna.create_study(
        study_name=context.experiment.alt_id,
        storage=_journal_storage(),
        direction=parameter(parameters, 'optuna', 'optuna_direction', str),
        load_if_exists=True,
    )
    task_key = f'{context.experiment.alt_id}/{context.name}'
    active_path = context.output_dir/ACTIVE_TRIAL_FILENAME

    # One trial per task; a rerun after it was reported has nothing left to do.
    if any(
        trial.user_attrs.get('optuna_task') == task_key
        for trial in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.FAIL))
    ):
        active_path.unlink(missing_ok=True)
        return
    active = _read_active(active_path, study)
    if active is None:
        trial = study.ask()
        with _trial_creation_lock():
            experiments = _trial_experiments(context.experiment, trial, parameters, dates)
        alt_ids = [experiment.alt_id for experiment in experiments]
        trial.set_user_attr('optuna_task', task_key)
        trial.set_user_attr('experiment_alt_ids', alt_ids)
        trial.set_user_attr('first_datetimes', list(dates))
        active = {'trial_number': trial.number, 'alt_ids': alt_ids}
        context.output_dir.mkdir(parents=True, exist_ok=True)
        active_path.write_text(json.dumps(active))
    try:
        value = _run_trial(workflow, active['alt_ids'])
    except tasks.WorkflowFailed as exc:
        print(f'Optuna trial {active["trial_number"]} failed: {exc}')
        study.tell(active['trial_number'], state=TrialState.FAIL)
        active_path.unlink()
        return
    except Exception:
        study.tell(active['trial_number'], state=TrialState.FAIL)
        active_path.unlink()
        raise
    if value is None:
        # The rerun resumes these experiments from their checkpoints.
        raise TaskPreempted(f'Optuna trial {active["trial_number"]} was preempted')
    if math.isfinite(value):
        study.tell(active['trial_number'], value)
    else:
        study.tell(active['trial_number'], state=TrialState.FAIL)
    active_path.unlink()


def add_arguments(parser) -> None:
    parser.add_argument(
        '--optuna-tasks',
        type=int,
        default=1,
        help='Number of Optuna trials, one per task; slots set how many run at once (default: 1)',
    )


def complete(context: TaskContext) -> None:
    pass


def build(experiment, optuna_tasks=1, **kwargs) -> TaskSpec:
    if optuna_tasks < 1:
        raise ValueError('--optuna-tasks must be at least 1')
    tasks = tuple(
        TaskSpec(name=f'optuna_{index}', function=run)
        for index in range(optuna_tasks)
    )
    return TaskSpec(name='optuna_complete', function=complete, dependencies=tasks)
