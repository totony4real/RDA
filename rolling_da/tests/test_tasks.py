"""Properties of planning, running and submitting workflow tasks (migration step 7)."""
import datetime
import json
import multiprocessing
import os
import signal
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import django.test
import pytest
from django_experiment_tracker.models import GitCommit
from hypothesis import assume, example, given, settings, strategies as st

import rolling_da.models
import rolling_da.workflows
from rolling_da.models import Experiment
from rolling_da import tasks
from rolling_da.cobalt import TaskPreempted, TaskSpec
from rolling_da.tasks import Outcome, PlannedTask, Scheduler, SchedulerTask, TaskState


# Generated workflows ---------------------------------------------------------


@st.composite
def task_graphs(draw, max_experiments=3, max_tasks=6):
    """Draw tasks whose dependencies precede them within each experiment.

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.
    max_experiments, max_tasks : int, optional
        Bounds on generated experiments and tasks.

    Returns
    -------
    object
        Generated task graphs.
    """
    tasks_ = []
    for experiment in range(draw(st.integers(1, max_experiments))):
        alt_id = f'exp_{experiment}'
        count = draw(st.integers(1, max_tasks))
        keys = [(alt_id, f't{index}') for index in range(count)]
        for index, key in enumerate(keys):
            dependencies = draw(st.sets(st.sampled_from(keys[:index]))) if index else set()
            tasks_.append((key, tuple(sorted(dependencies)), index == count - 1))
    return tasks_


# The scheduler ---------------------------------------------------------------


class Simulation:
    """Fake launcher and clock with predetermined task durations and outcomes.

    Parameters
    ----------
    durations : mapping
        Simulated durations keyed by task.
    outcomes : mapping
        Simulated outcomes keyed by task.
    """

    def __init__(self, durations, outcomes):
        self.now = 0
        self.durations = durations
        self.outcomes = outcomes
        self.started = {}
        self.ended_at = {}
        self.events = []

    def clock(self):
        return self.now

    def sleep(self, _):
        self.now += 1

    def start(self, key, slot):
        self.started[key] = (self.now, slot)
        self.events.append(('start', self.now, key, slot))
        return key

    def ended(self, key):
        done = self.now >= self.started[key][0] + self.durations[key]
        if done and key not in self.ended_at:
            self.ended_at[key] = self.now
        return done

    def outcome(self, key):
        result = self.outcomes[key]
        return None if result is Outcome.FAILED else str(result)

    def stop(self, keys):
        pass


@st.composite
def scheduling_scenarios(draw):
    graph = draw(task_graphs())
    keys = [key for key, _, _ in graph]
    durations = {key: draw(st.integers(1, 5)) for key in keys}
    outcomes = {key: draw(st.sampled_from(list(Outcome))) for key in keys}
    slots = [f'slot{index}' for index in range(draw(st.integers(1, 4)))]
    deadline = draw(st.none() | st.integers(0, 40))
    minimum = draw(st.integers(0, 10))
    return graph, durations, outcomes, slots, deadline, minimum


def simulate(graph, durations, outcomes, slots, deadline, minimum, finished=()):
    simulation = Simulation(durations, outcomes)
    records = []
    scheduler = Scheduler(
        [SchedulerTask(key, dependencies, minimum, is_sink) for key, dependencies, is_sink in graph if key not in finished],
        slots, simulation, deadline=deadline, clock=simulation.clock, sleep=simulation.sleep,
        record=lambda alt_id, outcome, is_sink: records.append((alt_id, outcome, is_sink)), log=lambda message: None,
    )
    scheduler.outcomes.update({key: Outcome.FINISHED for key in finished})
    result = scheduler.run()
    return simulation, records, result


@given(scheduling_scenarios())
@settings(max_examples=300)
def test_the_scheduler_keeps_its_invariants(scenario):
    graph, durations, outcomes, slots, deadline, minimum = scenario
    simulation, records, result = simulate(*scenario)
    dependencies = {key: deps for key, deps, _ in graph}

    # Never over slot capacity, and never two tasks on one slot at once. A task holds
    # its slot from its start until the scheduler sees it end.
    for instant in {start for start, _ in simulation.started.values()}:
        running = [
            slot for key, (start, slot) in simulation.started.items()
            if start <= instant < simulation.ended_at[key]
        ]
        assert len(running) <= len(slots)
        assert len(running) == len(set(running))

    for key, (start, _) in simulation.started.items():
        # Dependents wait until each dependency finished.
        for dependency in dependencies[key]:
            assert outcomes[dependency] is Outcome.FINISHED
            assert dependency in simulation.ended_at and simulation.ended_at[dependency] <= start
        # Nothing launches with too little time left.
        if deadline is not None:
            assert deadline - start > minimum

    # Preempted never marks an experiment failed; only a failed task does.
    failed_experiments = {alt_id for alt_id, outcome, _ in records if outcome is Outcome.FAILED}
    assert failed_experiments == {key[0] for key in simulation.started if outcomes[key] is Outcome.FAILED}
    succeeded = {alt_id for alt_id, outcome, is_sink in records if outcome is Outcome.FINISHED and is_sink}
    assert all(any(is_sink and key[0] == alt_id for key, _, is_sink in graph) for alt_id in succeeded)

    # The scheduler stops only when nothing else could start.
    for key, deps, _ in graph:
        if key in simulation.started:
            continue
        ready = all(result.get(dependency) is Outcome.FINISHED for dependency in deps)
        assert not ready or (deadline is not None and deadline - simulation.now <= minimum)


@given(scheduling_scenarios())
@settings(max_examples=200)
def test_rerunning_resumes_exactly_the_unfinished_tasks(scenario):
    graph, durations, outcomes, slots, _, minimum = scenario
    first, _, result = simulate(graph, durations, outcomes, slots, None, minimum)
    finished = {key for key, outcome in result.items() if outcome is Outcome.FINISHED}
    # The rerun's tasks now succeed; what it starts is exactly what was not finished.
    second, _, _ = simulate(graph, durations, {key: Outcome.FINISHED for key in outcomes}, slots, None, minimum, finished)
    assert set(second.started) == {key for key, _, _ in graph} - finished


# Outcomes come only from status.json ------------------------------------------


def fake_task(monkeypatch, tmp_path, function):
    experiment = SimpleNamespace(alt_id='exp_a')
    task = TaskSpec('work', function)
    monkeypatch.setattr(tasks, 'load_task', lambda alt_id, name, options: (experiment, None, task))
    # Running a task must never write the experiment row.
    monkeypatch.setattr(rolling_da.models.Experiment, 'objects', Mock(side_effect=AssertionError))
    return tmp_path/'exp_a'/'work'


def finish(context):
    pass


def preempt(context):
    raise TaskPreempted('saved')


def crash(context):
    raise RuntimeError('crashed')


def kill(context):
    os.kill(os.getpid(), signal.SIGKILL)


@settings(deadline=None, max_examples=20)
@given(st.sampled_from(['finish', 'preempt', 'crash', 'kill']), st.booleans(), st.sampled_from(['0', '1']))
def test_outcomes_come_only_from_status_json(tmp_path_factory, behavior, stale, local_rank):
    tmp_path = tmp_path_factory.mktemp('task')
    function = {'finish': finish, 'preempt': preempt, 'crash': crash, 'kill': kill}[behavior]
    environment = {'LOCAL_RANK': local_rank, 'CUDA_VISIBLE_DEVICES': '0,1'}
    with pytest.MonkeyPatch.context() as monkeypatch:
        task_dir = fake_task(monkeypatch, tmp_path, function)
        task_dir.mkdir(parents=True)
        if stale:
            tasks.write_status(task_dir, TaskState.FINISHED)

        def target():
            tasks.run_task('exp_a', 'work', {'workflow': 'any'}, run_dir=tmp_path, environment=environment)

        process = multiprocessing.get_context('fork').Process(target=target)
        process.start()
        process.join()

    expected = {'finish': 'finished', 'preempt': 'preempted', 'crash': None, 'kill': None}[behavior]
    if local_rank == '0':
        assert tasks.read_status(task_dir) == expected
    else:
        # Other ranks neither write nor clear the status.
        assert tasks.read_status(task_dir) == ('finished' if stale else None)
    assert (process.exitcode == 0) == (behavior in ('finish', 'preempt'))


def test_run_task_passes_devices_and_nodes_to_the_context(monkeypatch, tmp_path):
    seen = []
    fake_task(monkeypatch, tmp_path, seen.append)
    tasks.run_task(
        'exp_a', 'work', {'workflow': 'any'}, run_dir=tmp_path,
        environment={'CUDA_VISIBLE_DEVICES': '2,5,7', 'ROLLING_DA_NODES': '1'},
    )
    assert seen[0].devices == 3 and seen[0].num_nodes == 1 and seen[0].accelerator == 'gpu'


# Planning ---------------------------------------------------------------------


# Lower-case states qstat may report: None means the job is not listed.
JOB_STATES = [None, '', 'queued', 'running', 'user_hold', 'dep_hold', 'exiting', 'killing', 'dep_fail', 'done', 'deleted']


@given(
    st.booleans(), st.sampled_from([None, 'finished', 'preempted', 'junk']),
    st.sampled_from([None, '100', '200']), st.sampled_from(JOB_STATES), st.sampled_from([None, '100']),
    st.booleans(),
)
@settings(deadline=None)
def test_classification(tmp_path_factory, skip, status, job_id, job_state, current_job, look_up):
    task_dir = tmp_path_factory.mktemp('classify')
    if status in ('finished', 'preempted'):
        tasks.write_status(task_dir, status)
    elif status == 'junk':
        (task_dir/'status.json').write_text('not json')
    if job_id is not None:
        (task_dir/'jobid').write_text(f'{job_id}\n')
    reads = []

    def read():
        reads.append(1)
        return {} if job_state is None else {job_id: job_state}

    states = tasks.JobStates(read)
    looked_up = look_up and job_id is not None and job_id != current_job and not skip and status != 'finished'
    if looked_up and job_state in ('exiting', 'killing', 'dep_fail'):
        with pytest.raises(tasks.JobEnding, match=f'job {job_id}, which is {job_state}'):
            tasks.classify(TaskSpec('t', finish, skip=skip), task_dir, current_job, states if look_up else None)
        return
    state, recorded = tasks.classify(TaskSpec('t', finish, skip=skip), task_dir, current_job, states if look_up else None)
    if skip or status == 'finished':
        assert state is TaskState.FINISHED
    elif looked_up and job_state not in (None, 'done', 'deleted'):
        assert state is TaskState.ACTIVE and recorded == job_id
    elif status == 'preempted':
        assert state is TaskState.PREEMPTED
    else:
        assert state is TaskState.PENDING
    # Cobalt is asked only when the task's job must be looked up.
    assert len(reads) <= int(looked_up)


@st.composite
def job_plans(draw):
    """Draw a toy job plan and changing qstat responses.

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.

    Returns
    -------
    object
        Generated plan and scheduler responses.
    """
    count = draw(st.integers(1, 8))
    jobs = ['100', '200', '300']
    job_ids = draw(st.lists(st.sampled_from([None, *jobs]), min_size=count, max_size=count))
    finished = draw(st.lists(st.booleans(), min_size=count, max_size=count))
    answers = draw(st.lists(
        st.dictionaries(st.sampled_from(jobs), st.sampled_from(JOB_STATES[1:]), max_size=3),
        min_size=2, max_size=4,
    ))
    current_job = draw(st.sampled_from([None, *jobs]))
    only = draw(st.none() | st.sets(st.integers(0, count - 1)))
    return job_ids, finished, answers, current_job, only


@pytest.mark.django_db
@given(job_plans())
@settings(deadline=None, max_examples=40)
def test_plan_reads_cobalt_once_and_keeps_each_jobs_tasks_together(tmp_path_factory, case):
    job_ids, finished, answers, current_job, only = case
    commit, _ = GitCommit.objects.get_or_create(
        commit_sha='f' * 40,
        defaults={'commit_time': datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC), 'branch': 'main'},
    )
    experiment = Experiment.objects.create(git_commit_created=commit, git_commit_valid_for=commit)
    alt_id = experiment.alt_id
    run_dir = tmp_path_factory.mktemp('runs')
    for index, (job_id, done) in enumerate(zip(job_ids, finished)):
        task_dir = run_dir/alt_id/f't{index}'
        task_dir.mkdir(parents=True)
        if job_id is not None:
            (task_dir/'jobid').write_text(job_id)
        if done:
            tasks.write_status(task_dir, 'finished')

    def build(experiment, **options):
        return TaskSpec('sink', finish, dependencies=tuple(TaskSpec(f't{index}', finish) for index in range(len(job_ids))))

    reads = []

    def job_states():
        # Jobs come and go between calls, as when a deleted job leaves the queue.
        reads.append(1)
        return answers[min(len(reads), len(answers)) - 1]

    keys = None if only is None else {(alt_id, f't{index}') for index in only} | {(alt_id, 'sink')}
    snapshot = answers[0]
    looked_up = [
        index for index, (job_id, done) in enumerate(zip(job_ids, finished))
        if job_id is not None and not done and job_id != current_job and (only is None or index in only)
    ]
    ending = [index for index in looked_up if snapshot.get(job_ids[index]) in ('exiting', 'killing', 'dep_fail')]
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setitem(rolling_da.workflows.WORKFLOWS, 'toy', build)
        if ending:
            with pytest.raises(tasks.JobEnding):
                tasks.plan([alt_id], 'toy', {}, run_dir=run_dir, current_job=current_job, job_states=job_states, only=keys)
            assert len(reads) == 1
            return
        the_plan = tasks.plan([alt_id], 'toy', {}, run_dir=run_dir, current_job=current_job, job_states=job_states, only=keys)

    # One qstat for the whole plan, and none unless a task's job had to be looked up.
    assert len(reads) == (1 if looked_up else 0)
    states = {index: the_plan.tasks[(alt_id, f't{index}')].state for index in range(len(job_ids))}
    for index in looked_up:
        expected = TaskState.ACTIVE if snapshot.get(job_ids[index]) not in (None, 'done', 'deleted') else TaskState.PENDING
        assert states[index] is expected
    # Every looked-up task of one job is classified the same way.
    for job_id in set(job_ids) - {None}:
        assert len({states[index] for index in looked_up if job_ids[index] == job_id}) <= 1
    for index, done in enumerate(finished):
        if done:
            assert states[index] is TaskState.FINISHED
        elif only is not None and index not in only:
            assert states[index] is TaskState.ACTIVE


# Grouping and submitting -------------------------------------------------------


@st.composite
def plans(draw):
    graph = draw(task_graphs())
    planned = {}
    for key, dependencies, is_sink in graph:
        state = draw(st.sampled_from(list(TaskState)))
        job_id = str(draw(st.integers(100, 999))) if state is TaskState.ACTIVE else None
        planned[key] = PlannedTask(key[0], key[1], dependencies, state, is_sink, job_id)
    # A finished task's dependencies are finished.
    for key, task in reversed(list(planned.items())):
        if task.state is TaskState.FINISHED:
            for dependency in task.dependencies:
                planned[dependency] = PlannedTask(*dependency, planned[dependency].dependencies, TaskState.FINISHED, planned[dependency].is_sink)
    return tasks.Plan('filter', {'workflow': 'filter'}, planned, Path('/nonexistent'))


@given(plans(), st.integers(1, 5))
def test_job_grouping_respects_dependencies(the_plan, tasks_per_job):
    jobs = tasks.group_jobs(the_plan, tasks_per_job)
    runnable = [task.key for task in the_plan.runnable()]
    assigned = [key for job in jobs for key in job.tasks]
    assert sorted(assigned) == sorted(runnable) and len(assigned) == len(set(assigned))
    assert all(1 <= len(job.tasks) <= tasks_per_job for job in jobs)
    position = {job.name: index for index, job in enumerate(jobs)}
    job_of = {key: job.name for job in jobs for key in job.tasks}
    for index, job in enumerate(jobs):
        for dependency in job.dependencies:
            # Only jobs submitted earlier, or jobs already active.
            assert position.get(dependency, -1) < index
        for key in job.tasks:
            for dependency in the_plan.tasks[key].dependencies:
                planned = the_plan.tasks[dependency]
                if dependency in job_of and job_of[dependency] != job.name:
                    assert job_of[dependency] in job.dependencies
                elif planned.state is TaskState.ACTIVE:
                    assert planned.job_id in job.dependencies


@given(plans(), st.integers(1, 5))
def test_deferred_grouping_submits_no_job_that_waits_on_another(the_plan, tasks_per_job):
    jobs = tasks.group_jobs(the_plan, tasks_per_job, defer_dependents=True)
    runnable = [task.key for task in the_plan.runnable()]
    assigned = [key for job in jobs for key in job.tasks]
    deferred = [key for key in runnable if key not in assigned]
    assert len(assigned) == len(set(assigned)) and set(assigned) <= set(runnable)
    assert all(1 <= len(job.tasks) <= tasks_per_job for job in jobs)
    job_of = {key: job.name for job in jobs for key in job.tasks}

    def unfinished(key):
        return [
            dependency for dependency in the_plan.tasks[key].dependencies
            if the_plan.tasks[dependency].state is not TaskState.FINISHED
        ]

    for job in jobs:
        assert job.dependencies == ()
        # Every unfinished dependency of a submitted task runs in the same job.
        assert all(job_of.get(dependency) == job.name for key in job.tasks for dependency in unfinished(key))
    # A task is held back only because of a dependency, never for nothing.
    assert all(unfinished(key) for key in deferred)
    # Without the option the same tasks are all submitted.
    assert sorted(key for job in tasks.group_jobs(the_plan, tasks_per_job) for key in job.tasks) == sorted(runnable)


@given(st.integers(1, 60), st.integers(1, 61))
def test_deferring_an_optuna_sink_leaves_independent_trial_jobs(trials, tasks_per_job):
    planned = {
        ('exp', f'optuna_{index}'): PlannedTask('exp', f'optuna_{index}', (), TaskState.PENDING, False)
        for index in range(trials)
    }
    planned[('exp', 'optuna_complete')] = PlannedTask(
        'exp', 'optuna_complete', tuple(planned), TaskState.PENDING, True,
    )
    the_plan = tasks.Plan('optuna', {'workflow': 'optuna'}, planned, Path('/nonexistent'))

    jobs = tasks.group_jobs(the_plan, tasks_per_job, defer_dependents=True)

    sizes = [len(job.tasks) for job in jobs]
    assigned = {key for job in jobs for key in job.tasks}
    if trials < tasks_per_job:
        # Everything fits in one job, so the sink goes with its trials and nothing is deferred.
        assert sizes == [trials + 1]
    else:
        # 50 trials at 26 per job: jobs of 26 and 24, and the sink waits for a later submit.
        assert sizes == [tasks_per_job] * (trials // tasks_per_job) + ([trials % tasks_per_job] if trials % tasks_per_job else [])
        assert ('exp', 'optuna_complete') not in assigned
    assert all(job.dependencies == () for job in jobs)


@given(plans(), st.integers(1, 4))
@settings(deadline=None, max_examples=30)
def test_deferred_submit_passes_no_dependencies_to_qsub(tmp_path_factory, the_plan, tasks_per_job):
    root = tmp_path_factory.mktemp('submit')
    the_plan.run_dir = root/'runs'
    settings_ = tasks.SubmitSettings(queue='q', walltime='01:00:00', gpus=2, gpus_per_task=1)
    commands, messages = [], []

    def qsub(command):
        commands.append(command)
        return str(6000 + len(commands))

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(tasks, 'COBALT_LOG_DIR', root/'logs')
        tasks.submit(
            the_plan, settings_, tasks_per_job=tasks_per_job, defer_dependents=True,
            qsub=qsub, uv='uv', log=messages.append,
        )
    assert not any('--dependencies' in command for command in commands)
    submitted = {key for job in tasks.group_jobs(the_plan, tasks_per_job, defer_dependents=True) for key in job.tasks}
    deferred = [task.key for task in the_plan.runnable() if task.key not in submitted]
    for key in deferred:
        # Deferred tasks get no job ID and are named in the report.
        assert not (the_plan.task_dir(key)/'jobid').exists()
        assert any(f'{key[0]}/{key[1]}' in message for message in messages)
    if not deferred:
        assert not any(message.startswith('Deferred') for message in messages)


durations = st.builds(
    lambda hours, minutes: f'{hours:02d}:{minutes:02d}:00', st.integers(0, 23), st.integers(0, 59),
)


@given(durations, durations, st.one_of(st.none(), st.floats(0, 600)), st.integers(1, 8), st.integers(1, 3), st.text(min_size=1, max_size=8, alphabet='abcdefgh_'))
@settings(deadline=None)
def test_job_scripts_are_valid_and_complete(walltime, stop_before, checkpoint_every, gpus, nodes, queue):
    assume(tasks.parse_duration_to_seconds(stop_before) < tasks.parse_duration_to_seconds(walltime))
    settings_ = tasks.SubmitSettings(
        queue=queue, walltime=walltime, gpus=gpus, gpus_per_task=gpus, nodes_per_task=nodes,
        stop_before=stop_before, checkpoint_every=checkpoint_every,
    )
    script = tasks.job_script(Path('/runs/jobs/a b/job.json'), settings_, uv='/usr/bin/uv')
    assert subprocess.run(['bash', '-n'], input=script, text=True).returncode == 0
    for variable in (
        'ROLLING_DA_COBALT_WALLTIME', 'ROLLING_DA_COBALT_STOP_BEFORE', 'ROLLING_DA_COBALT_BATCH_STARTED_AT',
    ):
        assert f'export {variable}=' in script
    # Without --checkpoint-every each method keeps its own default backstop.
    assert ('export ROLLING_DA_CHECKPOINT_EVERY=' in script) == (checkpoint_every is not None)
    # Grace (aarch64) nodes run their own environment's interpreter, never the x86_64 uv.
    aarch64 = script[script.index('if [ "$(uname -m)" = aarch64 ]'):script.index('\nfi\n')]
    assert str(tasks.AARCH64_ENVIRONMENT/'bin'/'python') in aarch64
    assert '/usr/bin/uv' not in aarch64 and 'exec ' in aarch64
    assert script.rstrip().splitlines()[-1].startswith('/usr/bin/uv run ')
    job = tasks.Job('job', (('exp', 't'),), ())
    command = tasks.qsub_command(job, Path('/runs/jobs/job'), settings_, ['11', '12'])
    assert command[command.index('-n') + 1] == str(nodes)
    assert command[command.index('-t') + 1] == walltime
    assert command[command.index('--dependencies') + 1] == '11:12'


def test_multinode_tasks_require_one_task_per_job(tmp_path):
    settings_ = tasks.SubmitSettings(queue='q', walltime='01:00:00', gpus=4, gpus_per_task=4, nodes_per_task=2)
    the_plan = tasks.Plan('train', {}, {}, tmp_path)
    with pytest.raises(tasks.InvalidWorkflow, match='--tasks-per-job 1'):
        tasks.submit(the_plan, settings_, tasks_per_job=2, uv='uv')


@given(plans(), st.integers(1, 4), st.integers(0, 2))
@settings(deadline=None, max_examples=50)
def test_submit_queues_each_job_after_its_dependencies(tmp_path_factory, the_plan, tasks_per_job, max_resubmits):
    root = tmp_path_factory.mktemp('submit')
    the_plan.run_dir = root/'runs'
    settings_ = tasks.SubmitSettings(
        queue='q', walltime='01:00:00', gpus=2, gpus_per_task=1, max_resubmits=max_resubmits,
    )
    submitted = []

    def qsub(command):
        dependencies = command[command.index('--dependencies') + 1].split(':') if '--dependencies' in command else []
        job_id = str(5000 + len(submitted))
        submitted.append((job_id, dependencies, command))
        return job_id

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(tasks, 'COBALT_LOG_DIR', root/'logs')
        result = tasks.submit(the_plan, settings_, tasks_per_job=tasks_per_job, qsub=qsub, uv='uv', log=lambda m: None)
    known = {task.job_id for task in the_plan.tasks.values() if task.job_id}
    for index, (job_id, dependencies, _) in enumerate(submitted):
        earlier = {submitted_id for submitted_id, _, _ in submitted[:index]}
        assert set(dependencies) <= earlier | known
    for task in the_plan.runnable():
        job_id = (the_plan.task_dir(task.key)/'jobid').read_text().strip()
        assert job_id in result.values()
    for name, job_id in result.items():
        job = json.loads((tasks.jobs_dir(the_plan.run_dir)/name/'job.json').read_text())
        assert job['job_id'] == job_id and '--dependencies' not in job['qsub']
        assert job['max_resubmits'] == max_resubmits and job['resubmits'] == 0


@st.composite
def job_runs(draw):
    """A job's tasks (each depending on earlier ones) and what happened to each.

    A task runs only once its dependencies finished; then it finishes, is
    preempted, fails, or never starts (too little time left).

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.

    Returns
    -------
    object
        Generated job tasks and outcomes.
    """
    count = draw(st.integers(1, 5))
    dependencies, results = [], []
    for index in range(count):
        deps = draw(st.sets(st.integers(0, index - 1), max_size=2)) if index else set()
        dependencies.append(tuple(sorted(deps)))
        if all(results[dep] == 'finished' for dep in deps):
            results.append(draw(st.sampled_from(['finished', 'preempted', 'failed', 'not_started'])))
        else:
            results.append('not_started')
    return dependencies, results


@given(job_runs(), st.integers(0, 2), st.integers(0, 2), st.booleans())
@settings(deadline=None, max_examples=60)
@example(run=([()], ['preempted']), max_resubmits=1, resubmits=0, has_dependents=False)
@example(run=([(), ()], ['preempted', 'failed']), max_resubmits=1, resubmits=0, has_dependents=False)
def test_a_resubmitted_job_retries_only_tasks_untouched_by_a_failure(
    tmp_path_factory, run, max_resubmits, resubmits, has_dependents,
):
    dependencies, results = run
    root = tmp_path_factory.mktemp('resubmit')
    keys = [('exp', f't{index}') for index in range(len(results))]
    the_plan = tasks.Plan('filter', {'workflow': 'filter'}, {
        key: PlannedTask('exp', key[1], tuple(keys[dep] for dep in deps), TaskState.PENDING, index == len(keys) - 1)
        for index, (key, deps) in enumerate(zip(keys, dependencies))
    }, root/'runs')
    outcomes = {}
    for key, result in zip(keys, results):
        task_dir = the_plan.task_dir(key)
        task_dir.mkdir(parents=True)
        (task_dir/'jobid').write_text('600\n')
        if result in ('finished', 'preempted'):
            tasks.write_status(task_dir, result)
        if result != 'not_started':
            outcomes[key] = tasks.Outcome(result)
    job_path = root/'job.json'
    tasks.write_job(job_path, {
        'workflow': 'filter', 'options': {}, 'tasks': [list(key) for key in keys], 'gpus': 1,
        'gpus_per_task': 1, 'nodes_per_task': 1, 'max_resubmits': max_resubmits, 'resubmits': resubmits,
        'has_dependents': has_dependents, 'qsub': ['qsub', 'job.sh'],
    })

    def fake_run_plan(*args, **kwargs):
        if tasks.Outcome.FAILED in outcomes.values():
            raise tasks.WorkflowFailed('failed', outcomes)
        return outcomes

    # The job runs on a compute node and can only request the resubmission; the
    # login node's watcher submits it once the job has left the queue.
    job_dir = root/'runs'/'jobs'/'exp_job'
    job_dir.mkdir(parents=True)
    job_path.replace(job_dir/'job.json')
    job_path = job_dir/'job.json'
    qsub = Mock(return_value='777')
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(tasks, 'COBALT_LOG_DIR', root/'logs')
        monkeypatch.setattr(tasks, 'plan', lambda *args, **kwargs: the_plan)
        monkeypatch.setattr(tasks, 'run_plan', fake_run_plan)
        if 'failed' in results:
            with pytest.raises(tasks.WorkflowFailed):
                tasks.run_job(job_path, environment={'COBALT_JOBID': '600'}, log=lambda m: None)
        else:
            tasks.run_job(job_path, environment={'COBALT_JOBID': '600'}, log=lambda m: None)
        assert tasks.read_job(job_path)['resubmits'] == resubmits
        tasks.watch_once(run_dir=root/'runs', qsub=qsub, job_is_active=lambda job_id: False, log=lambda m: None)

    tainted = set()
    for index, deps in enumerate(dependencies):
        if results[index] == 'failed' or any(dep in tainted for dep in deps):
            tainted.add(index)
    retry = [keys[index] for index in range(len(keys)) if index not in tainted and results[index] != 'finished']
    expected = 'preempted' in results and resubmits < max_resubmits and not has_dependents
    assert qsub.called == expected
    job = tasks.read_job(job_path)
    if expected:
        assert job['resubmits'] == resubmits + 1
        assert [tuple(key) for key in job['tasks']] == retry
        for key in keys:
            job_id = (the_plan.task_dir(key)/'jobid').read_text().strip()
            assert job_id == ('777' if key in retry else '600')
    else:
        assert job['resubmits'] == resubmits and len(job['tasks']) == len(keys)
    assert not (job_dir/tasks.RESUBMIT_FILENAME).exists() and not (job_dir/tasks.CLAIMED_FILENAME).exists()


@st.composite
def resubmit_requests(draw):
    """Draw a finished job's resubmission request and subsequent events.

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.

    Returns
    -------
    object
        Generated resubmission scenario.
    """
    count = draw(st.integers(1, 4))
    keys = [('exp', f't{index}') for index in range(count)]
    statuses = draw(st.lists(st.sampled_from([None, 'preempted', 'finished']), min_size=count, max_size=count))
    return {
        'keys': keys,
        'statuses': statuses,
        'still_queued': draw(st.booleans()),
        'takeover': draw(st.sampled_from([None, 'job_resubmitted', 'manual_submit', 'exhausted'])),
        'qsub': draw(st.sampled_from(['ok', 'rejected', 'unknown_id'])),
    }


@given(resubmit_requests())
@settings(deadline=None, max_examples=80)
@example({'keys': [('exp', 't0')], 'statuses': ['preempted'], 'still_queued': False, 'takeover': None, 'qsub': 'ok'})
def test_the_watcher_submits_each_live_request_exactly_once(tmp_path_factory, case):
    run_dir = tmp_path_factory.mktemp('watch')/'runs'
    job_dir = run_dir/'jobs'/'exp_job'
    job_dir.mkdir(parents=True)
    keys, statuses = case['keys'], case['statuses']
    for index, (key, status) in enumerate(zip(keys, statuses)):
        task_dir = run_dir/key[0]/key[1]
        task_dir.mkdir(parents=True)
        manual = case['takeover'] == 'manual_submit' and index == 0
        (task_dir/'jobid').write_text('900\n' if manual else '600\n')
        if status is not None:
            tasks.write_status(task_dir, status)
    job = {
        'workflow': 'filter', 'options': {}, 'tasks': [list(key) for key in keys], 'gpus': 1, 'gpus_per_task': 1,
        'nodes_per_task': 1, 'max_resubmits': 1 if case['takeover'] == 'exhausted' else 3,
        'resubmits': 1 if case['takeover'] == 'exhausted' else 0,
        'has_dependents': False, 'qsub': ['qsub', 'job.sh'],
        'job_id': '650' if case['takeover'] == 'job_resubmitted' else '600',
    }
    tasks.write_job(job_dir/'job.json', job)
    tasks.write_resubmit_request(job_dir/'job.json', from_job='600', tasks=keys)

    def qsub(command):
        assert command == ['qsub', 'job.sh']
        if case['qsub'] == 'rejected':
            raise tasks.InvalidWorkflow('qsub failed: queue full')
        if case['qsub'] == 'unknown_id':
            raise tasks.SubmissionAcceptedWithUnknownJobId('accepted with no job ID')
        return '777'

    qsub = Mock(side_effect=qsub)
    poll = lambda: tasks.watch_once(
        run_dir=run_dir, qsub=qsub, job_is_active=lambda job_id: case['still_queued'], log=lambda m: None,
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(tasks, 'COBALT_LOG_DIR', run_dir/'logs')
        poll()
        poll()  # A second poll never submits the same request again.

    request, claimed = job_dir/tasks.RESUBMIT_FILENAME, job_dir/tasks.CLAIMED_FILENAME
    after = tasks.read_job(job_dir/'job.json')
    remaining = [key for key, status in zip(keys, statuses) if status != 'finished']
    if case['still_queued']:
        assert not qsub.called and request.exists() and after == job
        return
    if case['takeover'] is not None or not remaining:
        assert not qsub.called and not request.exists() and not claimed.exists() and after == job
        return
    if case['qsub'] == 'rejected':
        # Retried on every poll until qsub accepts it; nothing is recorded meanwhile.
        assert qsub.call_count == 2 and request.exists() and not claimed.exists()
        assert after['resubmits'] == 0 and after['job_id'] == '600'
    elif case['qsub'] == 'unknown_id':
        # The job may exist: the claim stays for a person, and nothing is submitted again.
        assert qsub.call_count == 1 and claimed.exists() and not request.exists()
    else:
        assert qsub.call_count == 1 and not request.exists() and not claimed.exists()
        assert after['resubmits'] == 1 and after['job_id'] == '777'
        assert [tuple(key) for key in after['tasks']] == remaining
        for key in keys:
            job_id = (run_dir/key[0]/key[1]/'jobid').read_text().strip()
            assert job_id == ('777' if key in remaining else '600')


def test_the_watcher_waits_out_a_failing_qstat(tmp_path):
    job_dir = tmp_path/'jobs'/'exp_job'
    job_dir.mkdir(parents=True)
    tasks.write_job(job_dir/'job.json', {'job_id': '600', 'resubmits': 0, 'max_resubmits': 1, 'qsub': ['qsub']})
    tasks.write_resubmit_request(job_dir/'job.json', from_job='600', tasks=[])

    def qstat_fails(job_id):
        raise subprocess.CalledProcessError(1, ['qstat'])

    qsub = Mock()
    assert tasks.watch_once(run_dir=tmp_path, qsub=qsub, job_is_active=qstat_fails, log=lambda m: None) == {}
    assert not qsub.called and (job_dir/tasks.RESUBMIT_FILENAME).exists()


@given(st.lists(st.sampled_from([str(index) for index in range(8)]), unique=True), st.integers(1, 8))
def test_gpu_slots_partition_the_gpus(gpus, per_task):
    if not gpus:
        assert tasks.gpu_slots(gpus, per_task) == ['']
        return
    if len(gpus) % per_task:
        with pytest.raises(tasks.InvalidWorkflow):
            tasks.gpu_slots(gpus, per_task)
        return
    slots = tasks.gpu_slots(gpus, per_task)
    assert [gpu for slot in slots for gpu in slot.split(',')] == gpus
    assert all(len(slot.split(',')) == per_task for slot in slots)


class ScriptLauncher(tasks.ProcessLauncher):
    """Process launcher whose task command is a small script instead of manage.py.

    Parameters
    ----------
    the_plan : Plan
        Task plan.
    script : str or path-like
        Script used as the task command.
    """

    def __init__(self, the_plan, script):
        super().__init__(the_plan, environment={'PATH': os.environ.get('PATH', '')})
        self.script = script

    def command(self, key):
        return [self.python, '-c', self.script, str(self.plan.task_dir(key))]


@pytest.mark.parametrize(('script', 'expected'), [
    ('import sys, rolling_da.tasks as t; t.write_status(sys.argv[1], "finished")', Outcome.FINISHED),
    ('import sys, rolling_da.tasks as t; t.write_status(sys.argv[1], "preempted")', Outcome.PREEMPTED),
    ('import os, signal; os.kill(os.getpid(), signal.SIGKILL)', Outcome.FAILED),
])
def test_process_launcher_reads_outcomes_from_status_json(tmp_path, script, expected):
    the_plan = tasks.Plan('filter', {'workflow': 'filter'}, {
        ('exp', 't'): PlannedTask('exp', 't', (), TaskState.PENDING, True),
    }, tmp_path)
    launcher = ScriptLauncher(the_plan, script)
    scheduler = Scheduler([SchedulerTask(('exp', 't'), ())], ['3'], launcher, log=lambda message: None)
    assert scheduler.run() == {('exp', 't'): expected}
    assert (the_plan.task_dir(('exp', 't'))/'stdout.log').exists()


class PlanTests(django.test.TestCase):
    def setUp(self):
        commit = GitCommit.objects.create(
            commit_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC), branch='main', commit_sha='e' * 40,
        )
        self.experiments = [
            Experiment.objects.create(
                git_commit_created=commit, git_commit_valid_for=commit,
                exit_code=1, time_completed=datetime.datetime.now(datetime.UTC),
            )
            for _ in range(2)
        ]

    def test_plan_classifies_tasks_writes_options_and_resets_unfinished_experiments(self):
        def build(experiment, **options):
            first = TaskSpec('first', finish, skip=experiment.alt_id == self.experiments[1].alt_id)
            return TaskSpec('sink', finish, dependencies=(first,))

        with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
            run_dir = Path(directory)
            monkeypatch.setitem(rolling_da.workflows.WORKFLOWS, 'toy', build)
            alt_ids = [experiment.alt_id for experiment in self.experiments]
            (run_dir/alt_ids[1]/'sink').mkdir(parents=True)
            tasks.write_status(run_dir/alt_ids[1]/'sink', 'finished')
            the_plan = tasks.plan(alt_ids, 'toy', {'flag': True}, run_dir=run_dir, job_states=lambda: {})

            states = {key: task.state for key, task in the_plan.tasks.items()}
            assert states == {
                (alt_ids[0], 'first'): TaskState.PENDING,
                (alt_ids[0], 'sink'): TaskState.PENDING,
                (alt_ids[1], 'first'): TaskState.FINISHED,
                (alt_ids[1], 'sink'): TaskState.FINISHED,
            }
            assert list(the_plan.tasks)[0] == (alt_ids[0], 'first')
            options = json.loads(the_plan.options_path((alt_ids[0], 'sink')).read_text())
            assert options == {'flag': True, 'workflow': 'toy'}
            assert (run_dir/alt_ids[0]/'workflow-manifest.json').is_file()
        for experiment, expected in zip(self.experiments, (None, 1)):
            experiment.refresh_from_db()
            assert experiment.exit_code == expected

    def test_the_status_writer_marks_failure_and_sink_success(self):
        experiment = self.experiments[0]
        Experiment.objects.filter(pk=experiment.pk).update(exit_code=None, time_completed=None)
        writer = tasks.ExperimentStatusWriter()
        writer(experiment.alt_id, Outcome.PREEMPTED, True)
        writer(experiment.alt_id, Outcome.FINISHED, False)
        experiment.refresh_from_db()
        assert experiment.exit_code is None
        writer(experiment.alt_id, Outcome.FINISHED, True)
        experiment.refresh_from_db()
        assert experiment.exit_code == 0
        writer(experiment.alt_id, Outcome.FAILED, False)
        experiment.refresh_from_db()
        assert experiment.exit_code == 1


STUBBORN_TASK = '''
import signal, subprocess, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])
Path(sys.argv[1], 'pids').write_text(f'{__import__("os").getpid()} {child.pid}')
time.sleep(60)
'''


def gone(pid):
    try:
        state = Path(f'/proc/{pid}/stat').read_text().split(')')[-1].split()[0]
    except FileNotFoundError:
        return True
    return state == 'Z'


def test_stopping_a_task_kills_its_whole_group_even_when_it_ignores_sigterm(tmp_path):
    key = ('exp', 't')
    the_plan = tasks.Plan('filter', {'workflow': 'filter'}, {
        key: PlannedTask('exp', 't', (), TaskState.PENDING, True),
    }, tmp_path)
    launcher = ScriptLauncher(the_plan, STUBBORN_TASK)
    launcher.start(key, '0')
    pids_file = the_plan.task_dir(key)/'pids'
    deadline = time.monotonic() + 30
    while not pids_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    pids = [int(pid) for pid in pids_file.read_text().split()]
    launcher.stop([key], grace=0.5)
    deadline = time.monotonic() + 5
    while not all(gone(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert all(gone(pid) for pid in pids)


class SignalledLauncher:
    """Launcher whose run is interrupted by a signal while its task runs.

    Parameters
    ----------
    signum : int
        Signal to send.
    """

    def __init__(self, signum):
        self.signum = signum
        self.stopped = []

    def start(self, key, slot):
        return key

    def ended(self, key):
        os.kill(os.getpid(), self.signum)
        return False

    def outcome(self, key):
        return None

    def stop(self, keys):
        self.stopped.append(list(keys))


@pytest.mark.parametrize('signum', [signal.SIGTERM, signal.SIGHUP])
def test_a_signalled_scheduler_stops_its_running_tasks(signum):
    previous = signal.getsignal(signum)
    launcher = SignalledLauncher(signum)
    scheduler = Scheduler([SchedulerTask(('exp', 't'), ())], ['0'], launcher, log=lambda message: None)
    with pytest.raises(SystemExit):
        scheduler.run()
    assert launcher.stopped == [[('exp', 't')]]
    assert signal.getsignal(signum) is previous
