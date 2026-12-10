"""Plan, run and submit workflow tasks.

Four parts, each the only place its work happens:

- :func:`plan` builds and validates workflows, writes manifests and each task's
  ``workflow-options.json``, and classifies every task.
- :func:`run_task` runs one task in this process and records its outcome in the
  task's ``status.json``.
- :class:`Scheduler` runs ready tasks within GPU slots and is the only writer of
  an experiment's status.
- :func:`submit` groups pending tasks into Cobalt jobs that each run
  ``workflow run`` on their tasks.

A task's outcome comes only from its ``status.json``: ``finished`` when it returned,
``preempted`` when it saved its final checkpoint and raised ``TaskPreempted``. A
missing file means it failed, which covers crashes and kills alike.
"""
import contextlib
import datetime
import enum
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from rolling_da.cobalt import (
    ENDING_JOB_STATES,
    InvalidWorkflow,
    TaskPreempted,
    TaskSpec,
    cobalt_job_is_active,
    cobalt_job_states,
    job_state_is_active,
    cobalt_seconds_until_stop,
    make_task_context,
    parse_duration_to_seconds,
    validate_workflow,
    workflow_manifest_data,
    write_workflow_manifest,
)
from rolling_da.utils import BASE_DIR, RUN_DIR


STATUS_FILENAME = 'status.json'
OPTIONS_FILENAME = 'workflow-options.json'
JOB_FILENAME = 'job.json'
JOB_ID_PATTERN = re.compile(r'^[A-Za-z0-9_.-]+$')
COBALT_LOG_DIR = BASE_DIR/'cobalt-job-logs'
# Grace (aarch64) nodes cannot run the x86_64 .venv or uv; they use this environment,
# synced once by hand on such a node (UV_PROJECT_ENVIRONMENT=.venv-aarch64 uv sync --frozen).
AARCH64_ENVIRONMENT = BASE_DIR/'.venv-aarch64'


class TaskState(enum.StrEnum):
    FINISHED = 'finished'
    PREEMPTED = 'preempted'
    PENDING = 'pending'
    ACTIVE = 'active'  # In a Cobalt job that is queued or running.


class WorkflowFailed(RuntimeError):
    """Report a workflow failure and the outcomes of its started tasks.

    Parameters
    ----------
    message : str
        Failure description.
    outcomes : mapping or None, optional
        Outcomes keyed by task.
    """

    def __init__(self, message, outcomes=None):
        super().__init__(message)
        self.outcomes = dict(outcomes or {})


class SubmissionAcceptedWithUnknownJobId(RuntimeError):
    pass


# Task status -----------------------------------------------------------------


def read_status(task_dir):
    """Read a task's recorded outcome.

    Parameters
    ----------
    task_dir : str or path-like
        Task output directory.

    Returns
    -------
    str or None
        ``finished`` or ``preempted``, or None if no status exists.
    """
    try:
        state = json.loads((Path(task_dir)/STATUS_FILENAME).read_text()).get('state')
    except (OSError, ValueError, AttributeError):
        return None
    return state if state in (TaskState.FINISHED, TaskState.PREEMPTED) else None


def write_status(task_dir, state):
    path = Path(task_dir)/STATUS_FILENAME
    temporary_path = path.with_name(f'.{path.name}.tmp')
    temporary_path.write_text(json.dumps({
        'state': str(state),
        'time': datetime.datetime.now(datetime.UTC).isoformat(),
        'host': socket.gethostname(),
    }) + '\n')
    temporary_path.replace(path)


def visible_device_count(environment=os.environ):
    value = environment.get('CUDA_VISIBLE_DEVICES', '')
    if value.strip() in ('', '-1'):
        return 0
    devices = [device.strip() for device in value.split(',')]
    if any(not device for device in devices):
        raise RuntimeError('CUDA_VISIBLE_DEVICES contains an empty device ID')
    return len(devices)


def node_rank(environment=os.environ, hostname=None):
    """Find this process's node rank.

    Parameters
    ----------
    environment : mapping, optional
        Environment containing ``NODE_RANK`` or ``COBALT_NODEFILE``.
    hostname : str or None, optional
        Hostname override for node-file lookup.

    Returns
    -------
    int
        Node rank.

    Raises
    ------
    RuntimeError
        If the host is not in the Cobalt node file.
    """
    if 'NODE_RANK' in environment:
        return int(environment['NODE_RANK'])
    nodefile = environment.get('COBALT_NODEFILE')
    if not nodefile or int(environment.get('ROLLING_DA_NODES', 1)) <= 1:
        return 0
    nodes = [line.strip() for line in Path(nodefile).read_text().splitlines() if line.strip()]
    hostname = hostname or socket.gethostname()
    short = hostname.split('.')[0]
    for index, node in enumerate(nodes):
        if node in (hostname, short) or node.split('.')[0] == short:
            return index
    raise RuntimeError(f'Host {hostname} is not in Cobalt node file {nodefile}')


def is_global_zero_process(environment=os.environ):
    return environment.get('LOCAL_RANK', '0') == '0' and node_rank(environment) == 0


# Running one task --------------------------------------------------------------


def load_task(alt_id, task_name, options):
    from rolling_da.models import Experiment
    from rolling_da.workflows import get_workflow_builder

    experiment = Experiment.objects.get(alt_id=alt_id)
    workflow = validate_workflow(get_workflow_builder(options['workflow'])(experiment, **options))
    try:
        return experiment, workflow, workflow.tasks_by_name[task_name]
    except KeyError:
        raise InvalidWorkflow(f'Workflow {options["workflow"]!r} has no task {task_name!r}') from None


def run_task(alt_id, task_name, options, *, run_dir=RUN_DIR, environment=os.environ):
    """Run one task in this process; record ``finished`` or ``preempted`` on rank 0.

    Never writes the experiment's status; the scheduler does, from ``status.json``.
    Returns the outcome on every rank.

    Parameters
    ----------
    alt_id, task_name : str
        Experiment identifier and task name.
    options : mapping
        Workflow builder options.
    run_dir : str or path-like, optional
        Experiment storage root.
    environment : mapping, optional
        Task execution environment.

    Returns
    -------
    TaskState
        Task outcome.
    """
    experiment, _, task = load_task(alt_id, task_name, options)
    context = make_task_context(
        experiment, task, run_dir=run_dir,
        devices=visible_device_count(environment),
        num_nodes=int(environment.get('ROLLING_DA_NODES', 1)),
    )
    zero = is_global_zero_process(environment)
    context.output_dir.mkdir(parents=True, exist_ok=True)
    if zero:
        (context.output_dir/STATUS_FILENAME).unlink(missing_ok=True)
    try:
        task.function(context)
    except TaskPreempted:
        if zero:
            write_status(context.output_dir, TaskState.PREEMPTED)
        return TaskState.PREEMPTED
    if zero:
        write_status(context.output_dir, TaskState.FINISHED)
    return TaskState.FINISHED


# Planning --------------------------------------------------------------------


@dataclass(frozen=True)
class PlannedTask:
    alt_id: str
    name: str
    dependencies: tuple[tuple[str, str], ...]
    state: TaskState
    is_sink: bool
    job_id: str | None = None

    @property
    def key(self):
        return (self.alt_id, self.name)


@dataclass
class Plan:
    workflow: str
    options: dict
    tasks: dict  # (alt_id, name) -> PlannedTask, in an order that respects dependencies.
    run_dir: Path

    def task_dir(self, key):
        return self.run_dir/key[0]/key[1]

    def options_path(self, key):
        return self.task_dir(key)/OPTIONS_FILENAME

    def runnable(self):
        return [task for task in self.tasks.values() if task.state in (TaskState.PENDING, TaskState.PREEMPTED)]


def serializable_options(options):
    """Convert workflow builder options to JSON-safe values.

    Parameters
    ----------
    options : mapping
        Workflow builder options.

    Returns
    -------
    dict
        Serializable options.

    Raises
    ------
    InvalidWorkflow
        If the options are not JSON serializable.
    """
    try:
        return json.loads(json.dumps(options, default=str))
    except (TypeError, ValueError) as exc:
        raise InvalidWorkflow(f'Workflow options are not JSON serializable: {exc}') from exc


def plan(
    alt_ids, workflow_name, options, *, run_dir=RUN_DIR, current_job=None,
    job_states=cobalt_job_states, only=None,
):
    """Build, validate and classify every task of ``workflow_name`` for each experiment.

    ``current_job`` is the Cobalt job running this plan; its own tasks are runnable,
    not active. ``only`` restricts the runnable tasks to these ``(alt_id, name)``
    keys; every other unfinished task counts as active, without asking Cobalt.
    ``job_states`` reads every job's state at once; it is called at most once per
    plan, and only if a task's job must be looked up.

    Parameters
    ----------
    alt_ids : sequence of str
        Experiment identifiers.
    workflow_name : str
        Registered workflow name.
    options : mapping
        Workflow builder options.
    run_dir : str or path-like, optional
        Experiment storage root.
    current_job : str or None, optional
        Cobalt job currently running the plan.
    job_states : callable, optional
        Reader returning a snapshot of Cobalt job states.
    only : collection or None, optional
        Task keys allowed to run in this plan.

    Returns
    -------
    Plan
        Validated and classified workflow tasks.

    Raises
    ------
    InvalidWorkflow
        If the alternative IDs repeat or name unknown experiments.
    """
    from rolling_da.models import Experiment
    from rolling_da.workflows import get_workflow_builder

    if len(alt_ids) != len(set(alt_ids)):
        raise InvalidWorkflow('Experiment alternative IDs must not contain duplicates')
    experiments = {experiment.alt_id: experiment for experiment in Experiment.objects.filter(alt_id__in=alt_ids)}
    missing = sorted(set(alt_ids) - experiments.keys())
    if missing:
        raise InvalidWorkflow(f"Unknown experiment(s): {', '.join(missing)}")
    options = serializable_options({**options, 'workflow': workflow_name})
    builder = get_workflow_builder(workflow_name)
    workflows = {alt_id: validate_workflow(builder(experiments[alt_id], **options)) for alt_id in alt_ids}

    submitted_at = datetime.datetime.now(datetime.UTC).isoformat()
    snapshot = JobStates(job_states)
    tasks = {}
    for alt_id in alt_ids:
        workflow = workflows[alt_id]
        write_workflow_manifest(
            alt_id,
            workflow_manifest_data(
                workflow, workflow_name=workflow_name, experiment_alt_id=alt_id, submitted_at=submitted_at,
            ),
            run_dir=run_dir,
        )
        for task in workflow.tasks:
            key = (alt_id, task.name)
            task_dir = run_dir/alt_id/task.name
            if only is not None and key not in only:
                state, job_id = classify(task, task_dir, current_job, None)
                if state is not TaskState.FINISHED:
                    state = TaskState.ACTIVE
            else:
                state, job_id = classify(task, task_dir, current_job, snapshot)
            if state is not TaskState.FINISHED:
                task_dir.mkdir(parents=True, exist_ok=True)
                (task_dir/OPTIONS_FILENAME).write_text(json.dumps(options, indent=2, sort_keys=True) + '\n')
            tasks[key] = PlannedTask(
                alt_id=alt_id,
                name=task.name,
                dependencies=tuple((alt_id, dependency.name) for dependency in task.dependencies),
                state=state,
                is_sink=task is workflow.sink,
                job_id=job_id,
            )
    unfinished = {key[0] for key, task in tasks.items() if task.state is not TaskState.FINISHED}
    Experiment.objects.filter(alt_id__in=unfinished).update(exit_code=None, time_completed=None)
    return Plan(workflow=workflow_name, options=options, tasks=tasks, run_dir=Path(run_dir))


class JobStates:
    """One snapshot of every Cobalt job's state for a whole plan, read on first use.

    Classifying all tasks against one snapshot keeps the tasks of one job together:
    a job leaving the queue mid-plan cannot make some of them active and others
    pending. It also makes one ``qstat`` call instead of one per task.

    Parameters
    ----------
    read : callable
        Function returning a mapping of job IDs to states.
    """

    def __init__(self, read):
        self._read = read
        self._states = None

    def state(self, job_id):
        if self._states is None:
            self._states = self._read()
        return self._states.get(job_id)


class JobEnding(InvalidWorkflow):
    """A task's job is shutting down or can never start; plan again once it is gone."""


def classify(task: TaskSpec, task_dir, current_job, job_states):
    """Return a task's state and the Cobalt job ID it was last given, if any.

    ``job_states`` is a :class:`JobStates` snapshot, or ``None`` to skip looking up
    the task's job (the caller decides between finished and active itself). Raises
    :class:`JobEnding` when the task's job is exiting, being killed, or stuck behind
    a failed dependency.

    Parameters
    ----------
    task : TaskSpec
        Task to classify.
    task_dir : str or path-like
        Task output directory.
    current_job : str or None
        ID of the job running this plan.
    job_states : JobStates or None
        Snapshot of job states, or None to skip lookup.

    Returns
    -------
    tuple
        Task state and most recently assigned Cobalt job ID, if any.

    Raises
    ------
    JobEnding
        If the task's job is ending or has a failed dependency.
    """
    status = read_status(task_dir)
    if task.skip or status == TaskState.FINISHED:
        return TaskState.FINISHED, None
    job_id = None
    job_id_path = Path(task_dir)/'jobid'
    if job_id_path.exists():
        job_id = job_id_path.read_text().strip()
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise InvalidWorkflow(f'Invalid existing Cobalt job ID in {job_id_path}')
        if job_states is not None and job_id != current_job:
            job_state = job_states.state(job_id)
            if job_state in ENDING_JOB_STATES:
                advice = (
                    'it will never start; qdel it, then plan again'
                    if job_state == 'dep_fail' else 'plan again once it has left the queue'
                )
                raise JobEnding(
                    f'{Path(task_dir).parent.name}/{task.name} belongs to Cobalt job {job_id}, '
                    f'which is {job_state}; {advice}'
                )
            if job_state_is_active(job_state):
                return TaskState.ACTIVE, job_id
    if status == TaskState.PREEMPTED:
        return TaskState.PREEMPTED, job_id
    return TaskState.PENDING, job_id


# Scheduling ------------------------------------------------------------------


class Outcome(enum.StrEnum):
    FINISHED = 'finished'
    PREEMPTED = 'preempted'
    FAILED = 'failed'


@dataclass(frozen=True)
class SchedulerTask:
    key: tuple[str, str]
    dependencies: tuple[tuple[str, str], ...]
    minimum_start_seconds: float = 0.0
    is_sink: bool = False


@dataclass
class ExperimentStatusWriter:
    """Writes an experiment's status: failed if a task failed, succeeded once its sink finished."""

    def __call__(self, alt_id, outcome, is_sink):
        from django.utils import timezone
        from rolling_da.models import Experiment

        if outcome is Outcome.FAILED:
            Experiment.objects.filter(alt_id=alt_id).update(exit_code=1, time_completed=timezone.now())
        elif outcome is Outcome.FINISHED and is_sink:
            Experiment.objects.filter(alt_id=alt_id, exit_code__isnull=True).update(
                exit_code=0, time_completed=timezone.now(),
            )


STOPPING_SIGNALS = (signal.SIGTERM, signal.SIGHUP)
STOP_GRACE_SECONDS = 10.0


@contextlib.contextmanager
def signals_raise_system_exit(signals=STOPPING_SIGNALS):
    """Turn ``signals`` into ``SystemExit`` so cleanup runs, as Ctrl-C does.

    Their default action ends Python without unwinding; only the main thread
    can install handlers, so elsewhere this changes nothing.

    Parameters
    ----------
    signals : iterable of int, optional
        Signals whose handlers should raise ``SystemExit``.

    Yields
    ------
    None
        Control while the handlers are installed.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum, frame):
        raise SystemExit(128 + signum)

    previous = {signum: signal.signal(signum, handler) for signum in signals}
    try:
        yield
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)


class Scheduler:
    """Run ready tasks within slots; the only writer of experiment status.

    ``launcher`` starts a task on a slot and reports when it ended and its outcome,
    read from ``status.json``. A task starts only when every dependency finished
    and, with a deadline, when more than its minimum start time is left. A
    preempted task keeps its dependents waiting and never fails its experiment.

    Parameters
    ----------
    tasks : iterable
        Planned tasks and their dependencies.
    slots : iterable
        Available execution slots.
    launcher : object
        Launcher implementing start, completion, outcome and stop operations.
    deadline : float or None, optional
        Monotonic deadline for launching tasks.
    clock : callable, optional
        Monotonic clock.
    sleep : callable, optional
        Wait function used between checks.
    record : callable or None, optional
        Experiment-status callback accepting identifier, outcome and sink flag.
    log : callable, optional
        Scheduler message sink.
    """

    def __init__(
        self, tasks, slots, launcher, *, deadline=None, clock=time.monotonic,
        sleep=time.sleep, record=None, log=print,
    ):
        self.tasks = {task.key: task for task in tasks}
        self.slots = list(slots)
        self.launcher = launcher
        self.deadline = deadline
        self.clock = clock
        self.sleep = sleep
        self.record = record or (lambda alt_id, outcome, is_sink: None)
        self.log = log
        self.outcomes = {}

    def _ready(self):
        running = set(self.running.values())
        return [
            task for key, task in self.tasks.items()
            if key not in self.outcomes and key not in running and key not in self.blocked
            and all(self.outcomes.get(dependency) is Outcome.FINISHED for dependency in task.dependencies)
        ]

    def _time_allows(self, task):
        return self.deadline is None or self.deadline - self.clock() > task.minimum_start_seconds

    def _block_dependents(self):
        changed = True
        while changed:
            changed = False
            for key, task in self.tasks.items():
                if key in self.blocked or key in self.outcomes:
                    continue
                if any(
                    self.outcomes.get(dependency) is Outcome.FAILED or dependency in self.blocked
                    for dependency in task.dependencies
                ):
                    self.blocked.add(key)
                    changed = True

    def run(self):
        """Run until nothing more can start; return each started task's outcome.

        If the scheduler is interrupted (Ctrl-C, or SIGTERM or SIGHUP turned into
        ``SystemExit``), it stops every running task before re-raising: tasks run
        in their own sessions, so no signal reaches them otherwise.

        Returns
        -------
        dict
            Outcomes keyed by started task.
        """
        self.running = {}  # handle -> key
        self.slot_of = {}  # handle -> slot
        self.blocked = set()
        free = list(self.slots)
        try:
            with signals_raise_system_exit():
                return self._loop(free)
        except BaseException:
            self.launcher.stop(list(self.running))
            raise

    def _loop(self, free):
        while True:
            launched = False
            for task in self._ready():
                if not free:
                    break
                if not self._time_allows(task):
                    continue
                slot = free.pop(0)
                handle = self.launcher.start(task.key, slot)
                self.running[handle] = task.key
                self.slot_of[handle] = slot
                self.log(f'Started {task.key[0]}/{task.key[1]} on slot {slot!r}.')
                launched = True
            ended = [handle for handle in self.running if self.launcher.ended(handle)]
            for handle in ended:
                key = self.running.pop(handle)
                free.append(self.slot_of.pop(handle))
                outcome = Outcome(self.launcher.outcome(key) or Outcome.FAILED)
                self.outcomes[key] = outcome
                self.log(f'{key[0]}/{key[1]} {outcome}.')
                self.record(key[0], outcome, self.tasks[key].is_sink)
                if outcome is Outcome.FAILED:
                    self._block_dependents()
            if not self.running and not launched and not ended:
                return dict(self.outcomes)
            if not ended and not launched:
                self.sleep(0.1)


@dataclass
class ProcessLauncher:
    """Start each task as a ``workflow task`` subprocess with its slot's GPUs.

    Parameters
    ----------
    plan : Plan
        Task plan and output paths.
    environment : dict, optional
        Base subprocess environment.
    python : str, optional
        Python interpreter used to launch tasks.
    processes : dict, optional
        Mapping of task keys to subprocesses.
    """
    plan: Plan
    environment: dict = field(default_factory=lambda: dict(os.environ))
    python: str = sys.executable
    processes: dict = field(default_factory=dict)

    def command(self, key):
        return [
            self.python, str(BASE_DIR/'manage.py'), 'workflow', 'task', key[0], key[1],
            '--options', str(self.plan.options_path(key)),
        ]

    def start(self, key, slot):
        from django.db import connections

        task_dir = self.plan.task_dir(key)
        task_dir.mkdir(parents=True, exist_ok=True)
        environment = {**self.environment, 'CUDA_VISIBLE_DEVICES': slot, 'ROLLING_DA_NODES': '1'}
        environment.pop('LOCAL_RANK', None)
        connections.close_all()
        with (task_dir/'stdout.log').open('w') as stdout, (task_dir/'stderr.log').open('w') as stderr:
            process = subprocess.Popen(
                self.command(key), env=environment, stdout=stdout, stderr=stderr,
                cwd=BASE_DIR, start_new_session=True,
            )
        self.processes[key] = process
        return key

    def ended(self, handle):
        return self.processes[handle].poll() is not None

    def outcome(self, key):
        return read_status(self.plan.task_dir(key))

    def stop(self, handles, grace=STOP_GRACE_SECONDS):
        """Stop the tasks' process groups: SIGTERM, then SIGKILL after ``grace`` seconds.

        Lightning catches SIGTERM and acts on it only after the current batch, so a
        task can outlive SIGTERM for a long time; the whole group (the task and the
        ranks Lightning started) is killed once ``grace`` has passed.

        Parameters
        ----------
        handles : sequence
            Handles of subprocesses to stop.
        grace : float, optional
            Seconds to wait after SIGTERM before SIGKILL.
        """
        groups = [self.processes[handle] for handle in handles]
        groups = [process for process in groups if process.poll() is None]
        for process in groups:
            _signal_group(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while groups and time.monotonic() < deadline:
            time.sleep(0.1)
            groups = [process for process in groups if process.poll() is None]
        for handle in handles:
            # The leader may have exited while ranks it started remain in its group.
            _signal_group(self.processes[handle].pid, signal.SIGKILL)
        for handle in handles:
            try:
                self.processes[handle].wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass


def _signal_group(group, signum):
    try:
        os.killpg(group, signum)
    except (ProcessLookupError, PermissionError):
        pass


# Variables every node of a multinode task needs; pdsh does not forward the environment.
NODE_VARIABLES = (
    'COBALT_JOBID', 'COBALT_NODEFILE', 'ROLLING_DA_COBALT_WALLTIME', 'ROLLING_DA_COBALT_STOP_BEFORE',
    'ROLLING_DA_COBALT_BATCH_STARTED_AT', 'ROLLING_DA_CHECKPOINT_EVERY', 'DJANGO_SETTINGS_MODULE',
)


def pdsh_command(task_command, nodes, gpus, environment, *, base_dir=BASE_DIR):
    """Start one ``workflow task`` per node of a Cobalt job; Lightning starts the rest.

    The remote command sets ``COBALT_JOBID``, ``COBALT_NODEFILE``, the deadline
    variables, the node count and the GPUs explicitly. ``-S`` makes pdsh return the
    largest remote exit code.

    Parameters
    ----------
    task_command : sequence of str
        Command to run on each node.
    nodes : int
        Number of nodes.
    gpus : str
        GPU IDs assigned on each node.
    environment : mapping
        Environment containing Cobalt job and deadline variables.
    base_dir : str or path-like, optional
        Working directory on remote nodes.

    Returns
    -------
    list of str
        ``pdsh`` command and arguments.

    Raises
    ------
    InvalidWorkflow
        If not run inside a Cobalt job.
    """
    nodefile = environment.get('COBALT_NODEFILE')
    if not nodefile or not environment.get('COBALT_JOBID'):
        raise InvalidWorkflow('A multinode task must run inside a Cobalt job (COBALT_NODEFILE, COBALT_JOBID)')
    assignments = [
        f'{name}={environment[name]}' for name in NODE_VARIABLES if environment.get(name) is not None
    ]
    assignments += [f'ROLLING_DA_NODES={nodes}', f'CUDA_VISIBLE_DEVICES={gpus}']
    remote = f'cd {shlex.quote(str(base_dir))} && exec env {shlex.join(assignments)} {shlex.join(task_command)}'
    return ['pdsh', '-S', '-f', str(nodes), '-w', f'^{nodefile}', remote]


@dataclass
class MultinodeLauncher(ProcessLauncher):
    """Start a multinode task with pdsh, one ``workflow task`` per node.

    Parameters
    ----------
    plan : Plan
        Task plan and output paths.
    environment : dict, optional
        Base subprocess environment.
    python : str, optional
        Python interpreter used to launch tasks.
    processes : dict, optional
        Mapping of task keys to subprocesses.
    nodes : int, optional
        Number of nodes assigned to each task.
    """
    nodes: int = 1

    def start(self, key, slot):
        from django.db import connections

        task_dir = self.plan.task_dir(key)
        task_dir.mkdir(parents=True, exist_ok=True)
        command = pdsh_command(self.command(key), self.nodes, slot, self.environment)
        connections.close_all()
        with (task_dir/'stdout.log').open('w') as stdout, (task_dir/'stderr.log').open('w') as stderr:
            process = subprocess.Popen(
                command, env=self.environment, stdout=stdout, stderr=stderr,
                cwd=BASE_DIR, start_new_session=True,
            )
        self.processes[key] = process
        return key


def gpu_slots(gpus, gpus_per_task):
    """Group GPU IDs into execution slots.

    Parameters
    ----------
    gpus : sequence
        GPU IDs; an empty sequence creates one CPU slot.
    gpus_per_task : int
        Number of GPUs per slot.

    Returns
    -------
    list of str
        Comma-separated GPU IDs for each slot.

    Raises
    ------
    InvalidWorkflow
        If the GPU count cannot be divided into slots.
    """
    if not gpus:
        return ['']
    if gpus_per_task < 1 or len(gpus) % gpus_per_task:
        raise InvalidWorkflow(f'{len(gpus)} GPUs cannot be split into slots of {gpus_per_task}')
    return [','.join(gpus[index:index + gpus_per_task]) for index in range(0, len(gpus), gpus_per_task)]


def scheduler_tasks(plan):
    from rolling_da.workflows import get_workflow_definition

    minimum = get_workflow_definition(plan.workflow).minimum_start_seconds
    return [
        SchedulerTask(task.key, task.dependencies, minimum, task.is_sink)
        for task in plan.tasks.values()
        if task.state in (TaskState.PENDING, TaskState.PREEMPTED)
    ]


def run_plan(plan, gpus, gpus_per_task, *, launcher=None, record=None, log=print):
    """Run a plan's runnable tasks locally.

    Parameters
    ----------
    plan : Plan
        Classified task plan.
    gpus : sequence
        Available GPU IDs.
    gpus_per_task : int
        GPUs assigned to each task.
    launcher : object or None, optional
        Task launcher override.
    record : callable or None, optional
        Experiment status callback.
    log : callable, optional
        Scheduler message sink.

    Returns
    -------
    dict
        Started task outcomes.

    Raises
    ------
    WorkflowFailed
        If a task fails.
    """
    seconds = cobalt_seconds_until_stop()
    scheduler = Scheduler(
        scheduler_tasks(plan),
        gpu_slots(gpus, gpus_per_task),
        launcher or ProcessLauncher(plan),
        deadline=None if seconds is None else time.monotonic() + seconds,
        record=record or ExperimentStatusWriter(),
        log=log,
    )
    # Finished dependencies outside this run count as finished.
    scheduler.outcomes.update({
        key: Outcome.FINISHED for key, task in plan.tasks.items() if task.state is TaskState.FINISHED
    })
    already = set(scheduler.outcomes)
    outcomes = {key: outcome for key, outcome in scheduler.run().items() if key not in already}
    failed = sorted(key for key, outcome in outcomes.items() if outcome is Outcome.FAILED)
    if failed:
        raise WorkflowFailed(
            'Failed tasks: ' + ', '.join(f'{alt_id}/{name}' for alt_id, name in failed), outcomes,
        )
    return outcomes


def run_local(alt_ids, workflow_name, options, gpus, gpus_per_task=None, **kwargs):
    """Plan and run workflows on the current node.

    Parameters
    ----------
    alt_ids : sequence of str
        Experiment identifiers.
    workflow_name : str
        Registered workflow name.
    options : mapping
        Workflow builder options.
    gpus : sequence
        Available GPU IDs.
    gpus_per_task : int or None, optional
        GPUs per task; None uses all available GPUs.
    **kwargs
        Additional arguments passed to the local runner.

    Returns
    -------
    dict
        Started task outcomes.
    """
    gpus = list(gpus)
    the_plan = plan(alt_ids, workflow_name, options)
    return run_plan(the_plan, gpus, gpus_per_task or max(1, len(gpus)), **kwargs)


# Submitting ------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    name: str
    tasks: tuple[tuple[str, str], ...]
    dependencies: tuple[str, ...]  # Job names of new jobs and IDs of active jobs.


def independent_groups(the_plan, tasks_per_job):
    """Fill groups of at most ``tasks_per_job`` with tasks needing no other job.

    A task joins the current group only when each unfinished dependency is in that
    group; a task depending on an earlier group, on an active job, or on a task
    left out is itself left out. Plan order puts dependencies first, so groups
    fill in that order. Returns the groups and the tasks left out.

    Parameters
    ----------
    the_plan : Plan
        Classified task plan in dependency order.
    tasks_per_job : int
        Maximum tasks per job.

    Returns
    -------
    tuple
        Independent task groups and tasks left pending.
    """
    groups, current, current_keys, deferred = [], [], set(), []
    for task in the_plan.runnable():
        if any(
            dependency not in current_keys
            for dependency in task.dependencies
            if the_plan.tasks[dependency].state is not TaskState.FINISHED
        ):
            deferred.append(task.key)
            continue
        current.append(task)
        current_keys.add(task.key)
        if len(current) == tasks_per_job:
            groups.append(current)
            current, current_keys = [], set()
    if current:
        groups.append(current)
    return groups, deferred


def group_jobs(the_plan, tasks_per_job, *, defer_dependents=False):
    """Group runnable tasks into jobs of at most ``tasks_per_job``, dependencies first.

    Each job depends on the jobs holding its tasks' unfinished dependencies: new
    jobs by name, already active jobs by Cobalt job ID. With ``defer_dependents``
    no job depends on another: tasks that would need one are left out (see
    :func:`independent_groups`) and stay pending for a later submission.

    Parameters
    ----------
    the_plan : Plan
        Classified task plan.
    tasks_per_job : int
        Maximum tasks per job.
    defer_dependents : bool, optional
        Leave tasks requiring another job pending instead of adding job dependencies.

    Returns
    -------
    list
        Grouped jobs in dependency order.

    Raises
    ------
    InvalidWorkflow
        If ``tasks_per_job`` is less than one.
    """
    if tasks_per_job < 1:
        raise InvalidWorkflow('--tasks-per-job must be at least 1')
    if defer_dependents:
        groups, _ = independent_groups(the_plan, tasks_per_job)
    else:
        runnable = the_plan.runnable()  # Plan order respects dependencies.
        groups = [runnable[index:index + tasks_per_job] for index in range(0, len(runnable), tasks_per_job)]
    stamp = datetime.datetime.now(datetime.UTC).strftime('%Y%m%dT%H%M%S')
    job_of = {}
    jobs = []
    for index, group in enumerate(groups):
        if len(group) == 1:
            name = f'{group[0].alt_id}_{group[0].name}'
        else:
            name = f'{the_plan.workflow}_{stamp}_{index:03d}'
        dependencies = []
        for task in group:
            for dependency in task.dependencies:
                planned = the_plan.tasks[dependency]
                if dependency in job_of and job_of[dependency] != name:
                    dependencies.append(job_of[dependency])
                elif planned.state is TaskState.ACTIVE and planned.job_id is not None:
                    dependencies.append(planned.job_id)
        for task in group:
            job_of[task.key] = name
        jobs.append(Job(name, tuple(task.key for task in group), tuple(dict.fromkeys(dependencies))))
    return jobs


@dataclass(frozen=True)
class SubmitSettings:
    queue: str
    walltime: str
    gpus: int
    gpus_per_task: int
    nodes_per_task: int = 1
    stop_before: str = '00:05:00'
    # Minutes; None leaves ROLLING_DA_CHECKPOINT_EVERY unset, so each method uses its
    # own default backstop (CheckpointPolicy.from_environment).
    checkpoint_every: float | None = None
    max_resubmits: int = 0

    def __post_init__(self):
        if self.gpus < 1:
            raise InvalidWorkflow('--gpus must be at least 1')
        if self.nodes_per_task < 1:
            raise InvalidWorkflow('--nodes-per-task must be at least 1')
        if self.max_resubmits < 0:
            raise InvalidWorkflow('--max-resubmits must not be negative')
        if self.checkpoint_every is not None and self.checkpoint_every < 0:
            raise InvalidWorkflow('--checkpoint-every must not be negative')
        gpu_slots([str(index) for index in range(self.gpus)], self.gpus_per_task)
        if parse_duration_to_seconds(self.stop_before) >= parse_duration_to_seconds(self.walltime):
            raise InvalidWorkflow('--stop-before must be shorter than --time')


def job_script(job_path, settings, *, uv='uv'):
    """The batch script every job runs: export the deadline, then ``workflow run``.

    On an aarch64 (Grace) node it runs the ``AARCH64_ENVIRONMENT`` interpreter directly,
    since the x86_64 ``uv`` cannot run there; elsewhere ``uv run --frozen``.

    Parameters
    ----------
    job_path : str or path-like
        Job metadata path.
    settings : object
        Cobalt submission settings.
    uv : str, optional
        Path or command name for uv on non-aarch64 nodes.

    Returns
    -------
    str
        Batch script text.
    """
    workflow_run = [str(BASE_DIR/'manage.py'), 'workflow', 'run', '--job', str(job_path)]
    command = [uv, 'run', '--project', str(BASE_DIR), '--frozen', 'python', *workflow_run]
    aarch64_python = AARCH64_ENVIRONMENT/'bin'/'python'
    checkpoint_every = (
        [] if settings.checkpoint_every is None
        else [f'export ROLLING_DA_CHECKPOINT_EVERY={shlex.quote(str(settings.checkpoint_every))}']
    )
    return '\n'.join([
        '#!/bin/bash',
        'set -euo pipefail',
        f'export ROLLING_DA_COBALT_WALLTIME={shlex.quote(settings.walltime)}',
        f'export ROLLING_DA_COBALT_STOP_BEFORE={shlex.quote(settings.stop_before)}',
        'export ROLLING_DA_COBALT_BATCH_STARTED_AT="$(date +%s)"',
        *checkpoint_every,
        f'cd {shlex.quote(str(BASE_DIR))}',
        'if [ "$(uname -m)" = aarch64 ]; then',
        f'    if [ ! -x {shlex.quote(str(aarch64_python))} ]; then',
        f'        echo {shlex.quote(f"No aarch64 environment at {AARCH64_ENVIRONMENT}; on a Grace node run: UV_PROJECT_ENVIRONMENT={AARCH64_ENVIRONMENT} uv sync --frozen")} >&2',
        '        exit 1',
        '    fi',
        f'    exec {shlex.join([str(aarch64_python), *workflow_run])}',
        'fi',
        shlex.join(command),
        '',
    ])


def qsub_command(job, job_dir, settings, dependency_ids):
    log_dir = COBALT_LOG_DIR/'jobs'
    command = [
        'qsub',
        '--cwd', str(BASE_DIR),
        '-o', str(log_dir/f'{job.name}.stdout.log'),
        '-e', str(log_dir/f'{job.name}.stderr.log'),
        '--debuglog', str(log_dir/'$jobid.cobaltlog'),
        '--jobname', job.name,
        '-n', str(settings.nodes_per_task),
        '-t', settings.walltime,
        '-q', settings.queue,
    ]
    if dependency_ids:
        command.extend(['--dependencies', ':'.join(dependency_ids)])
    command.append(str(job_dir/'job.sh'))
    return command


def run_qsub(command):
    try:
        result = subprocess.run(command, capture_output=True, check=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, 'stderr', None) or str(exc)
        raise InvalidWorkflow(f'qsub failed: {detail.strip()}') from exc
    job_id = result.stdout.strip()
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise SubmissionAcceptedWithUnknownJobId(
            f'qsub accepted a job but returned an invalid job ID {job_id!r}; inspect qstat '
            'before submitting again'
        )
    return job_id


def record_job_id(the_plan, keys, job_id):
    for key in keys:
        task_dir = the_plan.task_dir(key)
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir/'jobid').write_text(f'{job_id}\n')
        link = task_dir/f'{job_id}.cobaltlog'
        link.unlink(missing_ok=True)
        link.symlink_to(COBALT_LOG_DIR/'jobs'/f'{job_id}.cobaltlog')


def jobs_dir(run_dir=RUN_DIR):
    return Path(run_dir)/'jobs'


def submit(the_plan, settings, *, tasks_per_job, defer_dependents=False, qsub=run_qsub, log=print, uv=None):
    """Submit a plan's runnable tasks as Cobalt jobs; return job names and IDs.

    With ``defer_dependents`` no job waits on another job; the tasks that would
    have made one wait are reported and left pending for a later submission.

    Parameters
    ----------
    the_plan : Plan
        Classified workflow plan.
    settings : object
        Cobalt submission settings.
    tasks_per_job : int
        Maximum number of tasks per job.
    defer_dependents : bool, optional
        Leave tasks requiring another job pending.
    qsub : callable, optional
        Scheduler submission function.
    log : callable, optional
        Submission message sink.
    uv : str or None, optional
        Override for the uv command in job scripts.

    Returns
    -------
    object
        Submitted job names and Cobalt IDs.

    Raises
    ------
    InvalidWorkflow
        If a multinode task shares its job or ``uv`` is not on ``PATH``.
    """
    if settings.nodes_per_task > 1 and tasks_per_job != 1:
        raise InvalidWorkflow('--nodes-per-task above 1 requires --tasks-per-job 1')
    uv = uv or shutil.which('uv')
    if uv is None:
        raise InvalidWorkflow('Could not find uv on PATH')
    jobs = group_jobs(the_plan, tasks_per_job, defer_dependents=defer_dependents)
    if defer_dependents:
        in_jobs = {key for job in jobs for key in job.tasks}
        deferred = [task.key for task in the_plan.runnable() if task.key not in in_jobs]
        if deferred:
            log(
                f'Deferred {len(deferred)} task(s) that would wait on another job: '
                + ', '.join(f'{alt_id}/{name}' for alt_id, name in deferred)
                + '. Submit again once the jobs they depend on have finished.'
            )
    has_dependents = {dependency for job in jobs for dependency in job.dependencies}
    (COBALT_LOG_DIR/'jobs').mkdir(parents=True, exist_ok=True)
    submitted = {}
    try:
        for job in jobs:
            job_dir = jobs_dir(the_plan.run_dir)/job.name
            job_dir.mkdir(parents=True, exist_ok=True)
            job_path = job_dir/JOB_FILENAME
            write_job(job_path, {
                'workflow': the_plan.workflow,
                'options': the_plan.options,
                'tasks': [list(key) for key in job.tasks],
                'gpus': settings.gpus,
                'gpus_per_task': settings.gpus_per_task,
                'nodes_per_task': settings.nodes_per_task,
                'max_resubmits': settings.max_resubmits,
                'resubmits': 0,
                'has_dependents': job.name in has_dependents,
                'qsub': None,
            })
            (job_dir/'job.sh').write_text(job_script(job_path, settings, uv=uv))
            (job_dir/'job.sh').chmod(0o755)
            dependency_ids = [submitted.get(dependency, dependency) for dependency in job.dependencies]
            command = qsub_command(job, job_dir, settings, dependency_ids)
            job_id = qsub(command)
            submitted[job.name] = job_id
            # A job resubmits itself only once nothing depends on it, so without dependencies.
            update_job(job_path, job_id=job_id, qsub=qsub_command(job, job_dir, settings, []))
            record_job_id(the_plan, job.tasks, job_id)
            for dependency in job.dependencies:
                if dependency not in submitted:
                    mark_has_dependents(the_plan.run_dir, dependency)
            log(f'Submitted {len(job.tasks)} task(s) as Cobalt job {job_id} ({job.name}).')
    except SubmissionAcceptedWithUnknownJobId:
        raise
    except BaseException:
        if submitted:
            subprocess.run(['qdel', *submitted.values()], capture_output=True, text=True)
        raise
    return submitted


def write_job(path, job):
    temporary_path = Path(path).with_name(f'.{Path(path).name}.tmp')
    temporary_path.write_text(json.dumps(job, indent=2, sort_keys=True) + '\n')
    temporary_path.replace(path)


def read_job(path):
    return json.loads(Path(path).read_text())


def update_job(path, **values):
    write_job(path, {**read_job(path), **values})


def mark_has_dependents(run_dir, job_id):
    """Mark an active job as having dependents.

    Parameters
    ----------
    run_dir : str or path-like
        Experiment storage root.
    job_id : str
        Cobalt job identifier.
    """
    for path in jobs_dir(run_dir).glob(f'*/{JOB_FILENAME}'):
        job = read_job(path)
        if job.get('job_id') == job_id:
            update_job(path, has_dependents=True)


def retry_keys(the_plan, keys, outcomes):
    """The job's tasks a resubmitted job runs: unfinished ones untouched by a failure.

    A failed task, and every task depending on one, waits for a manual rerun, so a
    task that crashes is not retried with every resubmission. Preempted tasks and
    tasks that never started for another reason (a preempted dependency, too little
    time left) are retried.

    Parameters
    ----------
    the_plan : Plan
        Classified task plan.
    keys : iterable
        Task keys assigned to the job.
    outcomes : mapping
        Outcomes of tasks started by the job.

    Returns
    -------
    list
        Unfinished task keys eligible for retry.
    """
    failed = {key for key, outcome in outcomes.items() if outcome is Outcome.FAILED}
    changed = True
    while changed:
        changed = False
        for key in keys:
            if key not in failed and any(dep in failed for dep in the_plan.tasks[key].dependencies):
                failed.add(key)
                changed = True
    return sorted(
        key for key in keys
        if key not in failed and read_status(the_plan.task_dir(key)) != TaskState.FINISHED
    )


def run_job(job_path, *, environment=os.environ, log=print):
    """Run one Cobalt job's tasks on this node, then request a resubmission if allowed.

    Compute nodes have no ``qsub``, so the job only writes ``resubmit.json`` next to
    its ``job.json``; ``workflow watch`` on the login node submits it (:func:`watch_once`).
    The request carries only :func:`retry_keys`; failed tasks keep this job's ID in
    their ``jobid`` file, so the next ``workflow submit`` reruns them.

    Parameters
    ----------
    job_path : str or path-like
        Job metadata path.
    environment : mapping, optional
        Job execution environment.
    log : callable, optional
        Scheduler message sink.

    Returns
    -------
    dict
        Job task outcomes.

    Raises
    ------
    WorkflowFailed
        If a task failed, after any resubmission request is written.
    """
    job_path = Path(job_path)
    job = read_job(job_path)
    current_job = environment.get('COBALT_JOBID')
    if current_job:
        update_job(job_path, job_id=current_job)
    keys = {tuple(key) for key in job['tasks']}
    alt_ids = list(dict.fromkeys(key[0] for key in keys))
    the_plan = plan(alt_ids, job['workflow'], job['options'], current_job=current_job, only=keys)
    gpus = [str(index) for index in range(job['gpus'])]
    launcher = None
    if job['nodes_per_task'] > 1:
        launcher = MultinodeLauncher(the_plan, environment=dict(environment), nodes=job['nodes_per_task'])
    failure = None
    try:
        outcomes = run_plan(the_plan, gpus, job['gpus_per_task'], launcher=launcher, log=log)
    except WorkflowFailed as exc:
        failure, outcomes = exc, exc.outcomes
    retry = retry_keys(the_plan, keys, outcomes)
    preempted = [key for key in retry if read_status(the_plan.task_dir(key)) == TaskState.PREEMPTED]
    job = read_job(job_path)
    if preempted and job['resubmits'] < job['max_resubmits'] and not job['has_dependents'] and job['qsub']:
        write_resubmit_request(job_path, from_job=current_job or job.get('job_id'), tasks=retry)
        log(f'Requested a resubmission of {len(retry)} unfinished task(s); `workflow watch` submits it.')
    if failure is not None:
        raise failure
    return outcomes


# Watching for resubmission requests -------------------------------------------
#
# A job cannot resubmit itself: compute nodes have no ``qsub``. It writes
# ``resubmit.json`` instead, and ``workflow watch`` on the login node submits it once
# the job has left the queue. A request is claimed by renaming it to
# ``resubmit.claimed.json`` before ``qsub`` and removed after, so a watcher that
# dies in between leaves the claim for a person to resolve instead of submitting twice.

RESUBMIT_FILENAME = 'resubmit.json'
CLAIMED_FILENAME = 'resubmit.claimed.json'


def write_resubmit_request(job_path, *, from_job, tasks):
    path = Path(job_path).with_name(RESUBMIT_FILENAME)
    temporary_path = path.with_name(f'.{path.name}.tmp')
    temporary_path.write_text(json.dumps({
        'from_job': from_job,
        'tasks': [list(key) for key in tasks],
        'requested_at': datetime.datetime.now(datetime.UTC).isoformat(),
    }, indent=2) + '\n')
    temporary_path.replace(path)


def resubmit_tasks(request, job, run_dir):
    """The request's tasks still to resubmit, or ``None`` when the request is stale.

    Stale means something else took over its tasks since the job wrote it: the job
    was already resubmitted, a task's ``jobid`` names another job (a manual
    ``workflow submit``), or every task finished.

    Parameters
    ----------
    request : mapping
        Resubmission request.
    job : mapping
        Original job metadata.
    run_dir : str or path-like
        Experiment storage root.

    Returns
    -------
    list or None
        Task keys to resubmit, or None for a stale request.
    """
    from_job = request.get('from_job')
    if not from_job or job.get('job_id') != from_job or job['resubmits'] >= job['max_resubmits']:
        return None
    remaining = []
    for alt_id, name in request['tasks']:
        task_dir = Path(run_dir)/alt_id/name
        try:
            job_id = (task_dir/'jobid').read_text().strip()
        except OSError:
            return None
        if job_id != from_job:
            return None
        if read_status(task_dir) != TaskState.FINISHED:
            remaining.append((alt_id, name))
    return remaining or None


def watch_once(*, run_dir=RUN_DIR, qsub=run_qsub, job_is_active=cobalt_job_is_active, log=print):
    """Submit resubmission requests whose jobs have left the queue.

    Parameters
    ----------
    run_dir : str or path-like, optional
        Experiment storage root.
    qsub : callable, optional
        Scheduler submission function.
    job_is_active : callable, optional
        Predicate checking whether a Cobalt job is active.
    log : callable, optional
        Submission message sink.

    Returns
    -------
    list
        New Cobalt job IDs.
    """
    submitted = {}
    for request_path in sorted(jobs_dir(run_dir).glob(f'*/{RESUBMIT_FILENAME}')):
        job_dir = request_path.parent
        job_path = job_dir/JOB_FILENAME
        try:
            request = json.loads(request_path.read_text())
            job = read_job(job_path)
        except (OSError, ValueError) as exc:
            log(f'{job_dir.name}: cannot read its resubmission request: {exc}')
            continue
        from_job = request.get('from_job')
        try:
            if from_job and job_is_active(from_job):
                continue  # Still exiting; its tasks must not overlap the new job's.
        except (OSError, subprocess.SubprocessError) as exc:
            log(f'{job_dir.name}: qstat failed, retrying later: {exc}')
            continue
        retry = resubmit_tasks(request, job, run_dir)
        if retry is None:
            request_path.unlink(missing_ok=True)
            log(f'{job_dir.name}: dropped a stale resubmission request from job {from_job}.')
            continue
        claimed_path = job_dir/CLAIMED_FILENAME
        request_path.replace(claimed_path)
        # Narrow the task list before queueing, so the new job never sees failed tasks.
        update_job(job_path, tasks=[list(key) for key in retry])
        try:
            job_id = qsub(job['qsub'])
        except SubmissionAcceptedWithUnknownJobId as exc:
            log(f'{job_dir.name}: {exc}; leaving {claimed_path} for you to resolve.')
            continue
        except InvalidWorkflow as exc:
            claimed_path.replace(request_path)
            log(f'{job_dir.name}: {exc}; retrying later.')
            continue
        update_job(job_path, resubmits=job['resubmits'] + 1, job_id=job_id)
        record_job_id(Plan(job['workflow'], job['options'], {}, Path(run_dir)), retry, job_id)
        claimed_path.unlink()
        submitted[job_dir.name] = job_id
        log(f'{job_dir.name}: resubmitted {len(retry)} task(s) as Cobalt job {job_id} '
            f'(resubmit {job["resubmits"] + 1} of {job["max_resubmits"]}).')
    return submitted


def watch(*, interval=60.0, run_dir=RUN_DIR, log=print, sleep=time.sleep, **kwargs):
    """Watch for resubmission requests until interrupted.

    Parameters
    ----------
    interval : float, optional
        Seconds between checks.
    run_dir : str or path-like, optional
        Experiment storage root.
    log : callable, optional
        Message sink.
    sleep : callable, optional
        Wait function.
    **kwargs
        Additional arguments passed to :func:`watch_once`.
    """
    for claimed_path in sorted(jobs_dir(run_dir).glob(f'*/{CLAIMED_FILENAME}')):
        log(f'{claimed_path}: a claimed request whose submission may have succeeded; '
            'check qstat, then delete it or rename it to resubmit.json.')
    log(f'Watching {jobs_dir(run_dir)} for resubmission requests every {interval:g} s.')
    while True:
        watch_once(run_dir=run_dir, log=log, **kwargs)
        sleep(interval)
