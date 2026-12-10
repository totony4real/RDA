"""Properties of checkpointing, the save rule and exact resume (migration step 6)."""
import numpy as np
import polars
import pytest
import torch
from hypothesis import assume, example, given, strategies as st

import lightning.fabric.plugins.io.torch_io as torch_io
import rolling_da.assimilation as assimilation
from rolling_da.assimilation import CheckpointPolicy, SaveRule, checkpoint_path, resume_checkpoint
from rolling_da.cobalt import TaskPreempted
from rolling_da.tests.strategies import MULTIPROCESS, TRAINER, soft_mask_groups
from rolling_da.tests.test_filtering import make_filter, make_trainer
from rolling_da.tests.test_reanalysis import make_reanalysis


class InterruptAt:
    """Stop at selected boundaries, as a deadline would.

    Parameters
    ----------
    boundaries : iterable of int
        Boundary indices at which to request interruption.
    """

    def __init__(self, boundaries):
        self.boundaries = frozenset(boundaries)

    def __call__(self, boundary):
        return boundary in self.boundaries


class SimulatedKill(BaseException):
    pass


# The save rule ---------------------------------------------------------------


@st.composite
def schedules(draw):
    window = draw(st.integers(1, 8))
    safety = draw(st.floats(1.0, 2.0))
    count = draw(st.integers(1, 40))
    nominal = draw(st.lists(st.floats(0.1, 100.0), min_size=count, max_size=count))
    first_save = draw(st.floats(0.01, 50.0))
    later_saves = draw(st.lists(st.floats(0.0, 1.0), min_size=2 * count, max_size=2 * count))
    deadline = draw(st.floats(0.0, 5000.0))
    return window, safety, nominal, first_save, later_saves, deadline


@given(schedules())
@example((5, 1.25, [10.0, 12.0, 12.5, 11.0], 3.0, [1.0] * 8, 40.0))
def test_save_rule_never_loses_work_to_the_deadline(schedule):
    window, safety, nominal, first_save, later_saves, deadline = schedule
    rule = SaveRule(window, safety)
    saves = iter(later_saves)
    now = 0.0
    saved_boundary = None
    finished = []

    def save(first, boundary):
        nonlocal now, saved_boundary
        # Later saves take no longer than the longest save measured so far.
        duration = first_save if first else next(saves) * rule.save_time
        now += duration
        rule.record_save(duration)
        if now <= deadline:
            saved_boundary = boundary

    for boundary, duration in enumerate(nominal):
        if rule.durations:
            # The rule's assumption: a boundary takes at most s times the recent maximum.
            duration = min(duration, safety * max(rule.durations))
        now += duration
        rule.record_boundary(duration)
        if boundary == 0:
            assume(now + first_save <= deadline)
        finished.append(now)
        stop = rule.must_stop(deadline - now)
        if stop or boundary == 0:
            save(boundary == 0, boundary)
            if boundary == 0 and not stop and rule.must_stop(deadline - now):
                stop = True
                save(False, boundary)
        if stop:
            break
    assert all(end <= deadline for end in finished)
    if len(finished) < len(nominal) or rule.must_stop(deadline - now):
        # The task stopped; its last boundary is saved before the deadline.
        assert saved_boundary == len(finished) - 1


@given(st.lists(st.floats(0, 100), max_size=10), st.floats(0, 100), st.integers(1, 6))
def test_save_rule_timings_round_trip(durations, save_time, window):
    rule = SaveRule(window, 1.25)
    for duration in durations:
        rule.record_boundary(duration)
    rule.record_save(save_time)
    restored = SaveRule(window, 1.25)
    restored.load_state_dict(rule.state_dict())
    assert restored == rule
    assert len(rule.durations) <= window


# Checkpoint contents ---------------------------------------------------------


def run_until_done(make, devices=1):
    """Run a module, resuming after each preemption.

    Parameters
    ----------
    make : callable
        Factory for a fresh module instance.
    devices : int, optional
        Number of trainer devices.

    Returns
    -------
    int
        Number of runs, including preempted attempts.
    """
    runs = 0
    while True:
        module = make()
        runs += 1
        ckpt = resume_checkpoint(module.output_dir, module.parameters_config)
        trainer = make_trainer(
            module.output_dir, devices=devices, strategy='ddp_spawn' if devices > 1 else 'auto',
        )
        try:
            trainer.validate(module, ckpt_path=ckpt)
            return runs
        except TaskPreempted:
            pass
        except Exception as exc:  # A spawned rank's TaskPreempted arrives wrapped.
            if 'TaskPreempted' not in repr(exc):
                raise


@TRAINER
@given(st.integers(1, 4), st.integers(0, 3))
def test_checkpoint_holds_state_without_weights_and_refuses_changes(tmp_path_factory, ensemble_size, stop):
    output_dir = tmp_path_factory.mktemp('checkpoint')
    policy = CheckpointPolicy(interrupt=InterruptAt({stop}))
    module, *_ = make_filter(output_dir, ensemble_size=ensemble_size, frame_count=5, checkpoint_policy=policy)
    with pytest.raises(TaskPreempted):
        make_trainer(output_dir).validate(module)
    checkpoint = torch.load(checkpoint_path(output_dir), weights_only=True)
    assert checkpoint['state_dict'] == {}
    metadata = checkpoint['assimilation']
    assert metadata['state'] == 'preempted'
    assert metadata['committed'] == stop
    assert metadata['seeding_version'] == assimilation.SEEDING_VERSION
    assert metadata['members']['trajectory'].shape[:2] == (ensemble_size, stop + 1)
    assert [row['step'] for row in metadata['rows']] == list(range(stop + 1))
    assert len(metadata['timings']['durations']) >= 1

    parameters = module.parameters_config
    assert resume_checkpoint(output_dir, parameters) == checkpoint_path(output_dir)
    changed = {**parameters, 'mmps': {**parameters['mmps'], 'mmps_coefficient': 2.0}}
    with pytest.raises(ValueError, match='different experiment parameters'):
        resume_checkpoint(output_dir, changed)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(assimilation, 'SEEDING_VERSION', assimilation.SEEDING_VERSION + 1)
        with pytest.raises(ValueError, match='seeding version'):
            resume_checkpoint(output_dir, parameters)


# Exact resume --------------------------------------------------------------


def outputs(output_dir):
    trajectories = torch.load(output_dir/'trajectories.pt', weights_only=True)
    metrics = polars.read_csv(output_dir/'metrics.csv')
    metrics = metrics.select([column for column in metrics.columns if 'sampling_time' not in column])
    return trajectories, metrics


def assert_same_outputs(left, right, *, exact_metrics=True):
    """Assert matching analyses and diagnostics.

    Diagnostics reduce sums across ranks, so different rank counts can change
    floating-point summation order and last bits.

    Parameters
    ----------
    left, right : tuple
        Trajectory artifacts and metric tables to compare.
    exact_metrics : bool, optional
        Whether diagnostic metrics must match exactly.
    """
    assert torch.equal(left[0]['member_ids'], right[0]['member_ids'])
    assert torch.equal(left[0]['analyses'], right[0]['analyses'])
    if exact_metrics:
        assert left[1].equals(right[1])
        return
    assert left[1].columns == right[1].columns
    for column in left[1].columns:
        if left[1][column].dtype.is_float():
            assert np.allclose(left[1][column], right[1][column], rtol=1e-6, equal_nan=True)
        else:
            assert left[1][column].equals(right[1][column])


FILTER_FRAMES = 6


@TRAINER
@given(
    st.integers(1, 4),
    st.sampled_from(['stations', 'both']),
    st.sets(st.integers(0, FILTER_FRAMES - 2)),
    st.none() | soft_mask_groups,
)
@example(ensemble_size=3, observation_mode='both', stops={0, 2, 3}, soft_mask=None)
def test_filtering_resumes_exactly(tmp_path_factory, ensemble_size, observation_mode, stops, soft_mask):
    def make(output_dir, policy):
        return lambda: make_filter(
            output_dir, ensemble_size=ensemble_size, observation_mode=observation_mode,
            frame_count=FILTER_FRAMES, checkpoint_policy=policy, soft_mask=soft_mask,
        )[0]

    reference_dir = tmp_path_factory.mktemp('reference')
    assert run_until_done(make(reference_dir, CheckpointPolicy())) == 1
    resumed_dir = tmp_path_factory.mktemp('resumed')
    runs = run_until_done(make(resumed_dir, CheckpointPolicy(interrupt=InterruptAt(stops))))
    assert runs == len(stops) + 1
    assert_same_outputs(outputs(reference_dir), outputs(resumed_dir))
    assert not checkpoint_path(resumed_dir).parent.exists()


REANALYSIS_STEPS = 5


@TRAINER
@given(
    st.sampled_from(['stations', 'both']), st.integers(1, 3),
    st.sets(st.integers(1, REANALYSIS_STEPS - 1)), st.none() | soft_mask_groups,
)
@example(observation_mode='both', blanket_size=2, stops={1, 3}, soft_mask=None)
def test_reanalysis_resumes_exactly(tmp_path_factory, observation_mode, blanket_size, stops, soft_mask):
    def make(output_dir, policy):
        return lambda: make_reanalysis(
            output_dir, observation_mode, blanket_size, 0.5,
            frame_count=4, sampling_steps=REANALYSIS_STEPS, checkpoint_policy=policy,
            soft_mask=soft_mask,
        )[0]

    reference_dir = tmp_path_factory.mktemp('reference')
    run_until_done(make(reference_dir, CheckpointPolicy()))
    resumed_dir = tmp_path_factory.mktemp('resumed')
    runs = run_until_done(make(resumed_dir, CheckpointPolicy(interrupt=InterruptAt(stops))))
    assert runs == len(stops) + 1
    assert_same_outputs(outputs(reference_dir), outputs(resumed_dir))
    assert not checkpoint_path(resumed_dir).parent.exists()


@TRAINER
@given(st.integers(1, 6), st.sampled_from(['filter', 'reanalysis']))
def test_a_kill_during_a_save_keeps_the_previous_checkpoint(tmp_path_factory, killed_save, method):
    # Saves happen at every boundary here, so the kill lands mid-run.
    every_boundary = CheckpointPolicy(checkpoint_every=0.0)

    def make(output_dir, policy):
        if method == 'filter':
            return lambda: make_filter(output_dir, frame_count=FILTER_FRAMES, checkpoint_policy=policy)[0]
        return lambda: make_reanalysis(
            output_dir, 'stations', 2, 0.5, frame_count=4,
            sampling_steps=REANALYSIS_STEPS, checkpoint_policy=policy,
        )[0]

    reference_dir = tmp_path_factory.mktemp('reference')
    run_until_done(make(reference_dir, CheckpointPolicy()))
    killed_dir = tmp_path_factory.mktemp('killed')
    calls = []
    original = torch_io._atomic_save

    def dying_save(checkpoint, path):
        calls.append(path)
        if len(calls) == killed_save:
            raise SimulatedKill
        original(checkpoint, path)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch_io, '_atomic_save', dying_save)
        try:
            run_until_done(make(killed_dir, every_boundary))
            assume(False)  # Fewer saves than the kill needs.
        except SimulatedKill:
            pass
    if killed_save > 1:
        previous = torch.load(checkpoint_path(killed_dir), weights_only=True)['assimilation']
        assert previous['state'] == 'running'
    run_until_done(make(killed_dir, CheckpointPolicy()))
    assert_same_outputs(outputs(reference_dir), outputs(killed_dir))


@pytest.mark.slow
@MULTIPROCESS
@given(
    st.integers(1, 4),
    st.sets(st.integers(0, FILTER_FRAMES - 2), min_size=1, max_size=2),
    st.lists(st.sampled_from([1, 2]), min_size=3, max_size=3),
)
@example(ensemble_size=3, stops={1}, devices=[2, 1, 1])
def test_filtering_resumes_exactly_on_a_different_rank_count(tmp_path_factory, ensemble_size, stops, devices):
    reference_dir = tmp_path_factory.mktemp('reference')
    run_until_done(lambda: make_filter(reference_dir, ensemble_size=ensemble_size, frame_count=FILTER_FRAMES)[0])
    resumed_dir = tmp_path_factory.mktemp('resumed')
    policy = CheckpointPolicy(interrupt=InterruptAt(stops))
    counts = iter(devices)
    while True:
        module = make_filter(
            resumed_dir, ensemble_size=ensemble_size, frame_count=FILTER_FRAMES, checkpoint_policy=policy,
        )[0]
        count = next(counts)
        trainer = make_trainer(resumed_dir, devices=count, strategy='ddp_spawn' if count > 1 else 'auto')
        try:
            trainer.validate(module, ckpt_path=resume_checkpoint(resumed_dir, module.parameters_config))
            break
        except Exception as exc:
            if 'TaskPreempted' not in repr(exc):
                raise
    assert_same_outputs(outputs(reference_dir), outputs(resumed_dir), exact_metrics=False)


@pytest.mark.slow
@MULTIPROCESS
@given(st.sets(st.integers(1, REANALYSIS_STEPS - 1), min_size=1, max_size=2), st.sampled_from([(2, 1), (1, 2)]))
def test_reanalysis_resumes_exactly_on_a_different_rank_count(tmp_path_factory, stops, devices):
    def make(output_dir, policy):
        return make_reanalysis(
            output_dir, 'both', 2, 0.5, frame_count=4, sampling_steps=REANALYSIS_STEPS,
            checkpoint_policy=policy,
        )[0]

    reference_dir = tmp_path_factory.mktemp('reference')
    run_until_done(lambda: make(reference_dir, CheckpointPolicy()))
    resumed_dir = tmp_path_factory.mktemp('resumed')
    policy = CheckpointPolicy(interrupt=InterruptAt(stops))
    counts = iter([*devices, *devices])
    while True:
        module = make(resumed_dir, policy)
        count = next(counts)
        trainer = make_trainer(resumed_dir, devices=count, strategy='ddp_spawn' if count > 1 else 'auto')
        try:
            trainer.validate(module, ckpt_path=resume_checkpoint(resumed_dir, module.parameters_config))
            break
        except Exception as exc:
            if 'TaskPreempted' not in repr(exc):
                raise
    assert_same_outputs(outputs(reference_dir), outputs(resumed_dir), exact_metrics=False)
