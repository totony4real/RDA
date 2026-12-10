import datetime
import json
import os
import re
import subprocess
import tempfile
import time
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rolling_da.models import Experiment


TASK_NAME_PATTERN = re.compile(r'^[A-Za-z0-9_]+$')
WORKFLOW_MANIFEST_FILENAME = 'workflow-manifest.json'
WORKFLOW_MANIFEST_SCHEMA_VERSION = 1


class InvalidWorkflow(ValueError):
    pass


class TaskPreempted(Exception):
    """A task saved its final checkpoint before the deadline and stopped; resubmit it."""


@dataclass(frozen=True, slots=True)
class TaskContext:
    experiment: 'Experiment'
    name: str
    output_dir: Path
    dependency_dirs: Mapping[str, Path]
    devices: int = 0
    num_nodes: int = 1

    @property
    def accelerator(self):
        return 'gpu' if self.devices else 'cpu'

    def require_gpus(self, purpose):
        """Require at least one GPU per node.

        Parameters
        ----------
        purpose : str
            Description of the operation requiring a GPU, used in the error.

        Raises
        ------
        RuntimeError
            If the task was not assigned any GPUs.
        """
        if self.devices < 1:
            raise RuntimeError(f'{purpose} needs at least one GPU; the task was given none')

    @property
    def sha256(self):
        return hashlib.sha256(self.name.encode('utf-8')).hexdigest()

    @property
    def rng_seed(self):
        return int(self.sha256, 16) & ((1 << 128) - 1)


@dataclass(frozen=True, slots=True, eq=False)
class TaskSpec:
    name: str
    function: Callable[[TaskContext], None]
    dependencies: tuple['TaskSpec', ...] = ()
    skip: bool = False


@dataclass(frozen=True, slots=True)
class Workflow:
    tasks: tuple[TaskSpec, ...]
    tasks_by_name: Mapping[str, TaskSpec]
    sink: TaskSpec


@dataclass(frozen=True, slots=True)
class WorkflowManifestTask:
    name: str
    dependencies: tuple[str, ...]
    skip: bool


@dataclass(frozen=True, slots=True)
class WorkflowManifest:
    workflow: str
    experiment_alt_id: str
    submitted_at: str
    tasks: tuple[WorkflowManifestTask, ...]
    tasks_by_name: Mapping[str, WorkflowManifestTask]
    sink: WorkflowManifestTask


def validate_workflow(sink: TaskSpec) -> Workflow:
    if not isinstance(sink, TaskSpec):
        raise InvalidWorkflow('A workflow builder must return its sink TaskSpec')

    graph = {}
    pending = [sink]

    while pending:
        task = pending.pop()
        if not isinstance(task, TaskSpec):
            raise InvalidWorkflow('Workflow dependencies must be TaskSpec instances')
        if task in graph:
            continue

        try:
            dependencies = tuple(task.dependencies)
        except TypeError as exc:
            raise InvalidWorkflow(
                f'Task {task.name!r} dependencies must be an iterable of TaskSpec instances'
            ) from exc
        graph[task] = dependencies
        pending.extend(dependencies)

    try:
        tasks = tuple(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        raise InvalidWorkflow('Workflow contains a dependency cycle') from exc

    tasks_by_name = {}
    for task in tasks:
        if not TASK_NAME_PATTERN.fullmatch(task.name):
            raise InvalidWorkflow(
                f'Task name {task.name!r} must contain only letters, numbers, and underscores'
            )
        if not isinstance(task.dependencies, tuple):
            raise InvalidWorkflow(f'Task {task.name!r} dependencies must be a tuple')
        if not isinstance(task.skip, bool):
            raise InvalidWorkflow(f'Task {task.name!r} skip flag must be a boolean')

        canonical = tasks_by_name.get(task.name)
        if canonical is not None and canonical is not task:
            raise InvalidWorkflow(f'Duplicate task name: {task.name}')
        tasks_by_name[task.name] = task

        dependency_names = [dependency.name for dependency in task.dependencies]
        if len(dependency_names) != len(set(dependency_names)):
            raise InvalidWorkflow(f'Task {task.name!r} contains duplicate dependencies')
        unskipped_dependencies = [
            dependency.name for dependency in task.dependencies
            if task.skip and not dependency.skip
        ]
        if unskipped_dependencies:
            raise InvalidWorkflow(
                f'Skipped task {task.name!r} has unskipped dependencies: '
                f'{", ".join(unskipped_dependencies)}'
            )

    return Workflow(
        tasks=tasks,
        tasks_by_name=MappingProxyType(tasks_by_name),
        sink=sink,
    )


def workflow_manifest_data(
    workflow: Workflow,
    *,
    workflow_name: str,
    experiment_alt_id: str,
    submitted_at: str,
) -> dict:
    return {
        'schema_version': WORKFLOW_MANIFEST_SCHEMA_VERSION,
        'workflow': workflow_name,
        'experiment_alt_id': experiment_alt_id,
        'submitted_at': submitted_at,
        'sink': workflow.sink.name,
        'tasks': [
            {
                'name': task.name,
                'dependencies': [dependency.name for dependency in task.dependencies],
                'skip': task.skip,
            }
            for task in workflow.tasks
        ],
    }


def write_workflow_manifest(alt_id, manifest, *, run_dir):
    experiment_dir = run_dir / alt_id
    manifest_path = experiment_dir / WORKFLOW_MANIFEST_FILENAME
    temporary_path = None
    try:
        experiment_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=experiment_dir,
            prefix='.workflow-manifest.',
            suffix='.tmp',
            text=True,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, 'w') as temporary_file:
            json.dump(manifest, temporary_file, indent=2, sort_keys=True)
            temporary_file.write('\n')
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, manifest_path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def parse_workflow_manifest(data, *, expected_alt_id=None) -> WorkflowManifest:
    if not isinstance(data, dict):
        raise InvalidWorkflow('Workflow manifest must be a JSON object')
    if data.get('schema_version') != WORKFLOW_MANIFEST_SCHEMA_VERSION:
        raise InvalidWorkflow('Unsupported workflow manifest schema version')

    workflow_name = data.get('workflow')
    experiment_alt_id = data.get('experiment_alt_id')
    submitted_at = data.get('submitted_at')
    sink_name = data.get('sink')
    task_data = data.get('tasks')
    if not isinstance(workflow_name, str) or not workflow_name:
        raise InvalidWorkflow('Workflow manifest has an invalid workflow name')
    if not isinstance(experiment_alt_id, str) or not experiment_alt_id:
        raise InvalidWorkflow('Workflow manifest has an invalid experiment alternative ID')
    if expected_alt_id is not None and experiment_alt_id != expected_alt_id:
        raise InvalidWorkflow(
            'Workflow manifest experiment alternative ID does not match the experiment'
        )
    if not isinstance(submitted_at, str) or not submitted_at:
        raise InvalidWorkflow('Workflow manifest has an invalid submission timestamp')
    try:
        submission_time = datetime.datetime.fromisoformat(submitted_at)
    except ValueError as exc:
        raise InvalidWorkflow(
            'Workflow manifest has an invalid submission timestamp'
        ) from exc
    if submission_time.tzinfo is None:
        raise InvalidWorkflow('Workflow manifest submission timestamp must include a timezone')
    if not isinstance(sink_name, str):
        raise InvalidWorkflow('Workflow manifest has an invalid sink')
    if not isinstance(task_data, list) or not task_data:
        raise InvalidWorkflow('Workflow manifest must contain at least one task')

    tasks = []
    tasks_by_name = {}
    for item in task_data:
        if not isinstance(item, dict):
            raise InvalidWorkflow('Workflow manifest tasks must be JSON objects')
        name = item.get('name')
        dependencies = item.get('dependencies')
        skip = item.get('skip')
        if not isinstance(name, str) or not TASK_NAME_PATTERN.fullmatch(name):
            raise InvalidWorkflow(f'Workflow manifest has an invalid task name: {name!r}')
        if name in tasks_by_name:
            raise InvalidWorkflow(f'Workflow manifest contains duplicate task name: {name}')
        if (
            not isinstance(dependencies, list)
            or not all(isinstance(dependency, str) for dependency in dependencies)
            or len(dependencies) != len(set(dependencies))
        ):
            raise InvalidWorkflow(
                f'Workflow manifest task {name!r} has invalid dependencies'
            )
        if not isinstance(skip, bool):
            raise InvalidWorkflow(
                f'Workflow manifest task {name!r} has an invalid skip flag'
            )
        task = WorkflowManifestTask(name, tuple(dependencies), skip)
        tasks.append(task)
        tasks_by_name[name] = task

    graph = {}
    for task in tasks:
        unknown = [
            dependency for dependency in task.dependencies
            if dependency not in tasks_by_name
        ]
        if unknown:
            raise InvalidWorkflow(
                f'Workflow manifest task {task.name!r} has unknown dependencies: '
                f'{", ".join(unknown)}'
            )
        unskipped_dependencies = [
            dependency for dependency in task.dependencies
            if task.skip and not tasks_by_name[dependency].skip
        ]
        if unskipped_dependencies:
            raise InvalidWorkflow(
                f'Skipped workflow manifest task {task.name!r} has unskipped dependencies: '
                f'{", ".join(unskipped_dependencies)}'
            )
        graph[task.name] = task.dependencies
    try:
        tuple(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        raise InvalidWorkflow('Workflow manifest contains a dependency cycle') from exc

    sinks = set(tasks_by_name) - {
        dependency
        for task in tasks
        for dependency in task.dependencies
    }
    if sinks != {sink_name}:
        raise InvalidWorkflow('Workflow manifest sink does not match its unique DAG sink')

    return WorkflowManifest(
        workflow=workflow_name,
        experiment_alt_id=experiment_alt_id,
        submitted_at=submitted_at,
        tasks=tuple(tasks),
        tasks_by_name=MappingProxyType(tasks_by_name),
        sink=tasks_by_name[sink_name],
    )


def make_task_context(
    experiment: 'Experiment',
    task: TaskSpec,
    *,
    run_dir: Path,
    devices: int = 0,
    num_nodes: int = 1,
) -> TaskContext:
    return TaskContext(
        experiment=experiment,
        name=task.name,
        output_dir=run_dir / experiment.alt_id / task.name,
        dependency_dirs=MappingProxyType({
            dependency.name: run_dir / experiment.alt_id / dependency.name
            for dependency in task.dependencies
        }),
        devices=devices,
        num_nodes=num_nodes,
    )


def parse_duration_to_seconds(value):
    parts = value.split(':')
    if len(parts) == 1:
        if not parts[0].isdigit():
            raise ValueError(f'Invalid duration {value!r}')
        return int(parts[0]) * 60
    if len(parts) != 3 or any(not part.isdigit() for part in parts):
        raise ValueError(f'Invalid duration {value!r}')

    hours, minutes, seconds = map(int, parts)
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f'Invalid duration {value!r}')
    return hours * 3600 + minutes * 60 + seconds


def cobalt_time_remaining(job_id):
    result = subprocess.run(
        ['qstat', '--header=JobID:TimeRemaining', job_id],
        capture_output=True,
        check=True,
        text=True,
    )
    rows = [
        line.split()
        for line in result.stdout.splitlines()
        if line.strip() and not line.lstrip().startswith('JobID')
    ]
    for row in rows:
        if row[0] == job_id and len(row) >= 2:
            return parse_duration_to_seconds(row[-1])
    raise ValueError(f'qstat did not return TimeRemaining for job {job_id}')


# Lower-case Cobalt job states. A listed job is active unless it has ended.
ENDED_JOB_STATES = frozenset({'done', 'completed', 'failed', 'cancelled', 'deleted'})
# A job shutting down (after qdel or at its end) or one that can never start because
# a dependency failed. It still looks active, but planning against it would be a guess:
# its tasks would be skipped, and new jobs would wait on it for good. These names are
# Cobalt's job states, not yet confirmed against this site's qstat output.
ENDING_JOB_STATES = frozenset({'exiting', 'killing', 'dep_fail'})


def cobalt_job_states():
    """Map every job ``qstat`` lists to its lower-case state, with one ``qstat`` call.

    A job listed without a state maps to ``''``.

    Returns
    -------
    dict
        Job IDs mapped to lower-case states.
    """
    result = subprocess.run(
        ['qstat', '--header=JobID:State'],
        capture_output=True,
        check=True,
        text=True,
    )
    states = {}
    for line in result.stdout.splitlines():
        row = line.split()
        if row:
            states[row[0]] = row[1].lower() if len(row) > 1 else ''
    return states


def job_state_is_active(state):
    """Determine whether a job may still run its tasks.

    Parameters
    ----------
    state : str or None
        Cobalt job state, or None if the job is not listed.

    Returns
    -------
    bool
        Whether the job is considered active.
    """
    return state is not None and state not in ENDED_JOB_STATES


def cobalt_job_is_active(job_id):
    return job_state_is_active(cobalt_job_states().get(job_id))


def cobalt_seconds_until_stop():
    job_id = os.environ.get('COBALT_JOBID')
    walltime = os.environ.get('ROLLING_DA_COBALT_WALLTIME')
    stop_before = os.environ.get('ROLLING_DA_COBALT_STOP_BEFORE')
    if not job_id or not walltime or not stop_before:
        return None

    try:
        remaining = cobalt_time_remaining(job_id)
    except (OSError, subprocess.SubprocessError, ValueError):
        started_at = float(os.environ['ROLLING_DA_COBALT_BATCH_STARTED_AT'])
        remaining = max(0, parse_duration_to_seconds(walltime) - (time.time() - started_at))

    return max(0, remaining - parse_duration_to_seconds(stop_before))
