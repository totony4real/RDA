"""Properties of the shared assimilation layer (migration steps 0 to 4)."""
import copy
import dataclasses
import datetime
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from hypothesis import assume, event, example, given, settings, strategies as st

import rolling_da.assimilation as assimilation
import rolling_da.filtering
import rolling_da.ml_models
import rolling_da.reanalysis
import rolling_da.utils
from rolling_da.prob_path import (
    ERDMDiffusionFrames,
    RollingDiffusionFrames,
    UniformDiffusionFrames,
    configure_diffusion_frames,
)
from rolling_da.tests.strategies import (
    LATENT_CHANNELS,
    TRAINER,
    blanket_overlap_fracs,
    experiments,
    mmps_groups,
    satellite_groups,
    seeds,
    station_groups,
    tensors_equal,
    write_synthetic_sources,
)


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    return write_synthetic_sources(tmp_path_factory.mktemp('sources'))


# Step 0 --------------------------------------------------------------------


@st.composite
def frame_parameter_dicts(draw):
    frame_count = draw(st.integers(1, 12))
    parameters = {'dataset_window': {'frame_count': frame_count}}
    kind = draw(st.sampled_from(['uniform', 'rolling', 'erdm']))
    if kind != 'uniform' and frame_count >= 2:
        clean = draw(st.integers(0, frame_count - 1))
        parameters['rolling_diffusion_frames'] = {
            'clean_frame_frac': (clean + 0.5) / frame_count,
            'noise_clean_frames': draw(st.booleans()),
        }
        if kind == 'erdm':
            parameters['diffusion_frames_erdm'] = {
                'p_mean': draw(st.floats(-3, 3)),
                'p_std': draw(st.floats(0.1, 3)),
                'noise_alpha': draw(st.floats(0, 2)),
            }
    return parameters


def frames_state(frames):
    return (type(frames), {
        key: value for key, value in vars(frames).items()
        if not key.startswith('_') and key != 'training'
    })


@given(frame_parameter_dicts())
def test_configure_diffusion_frames_leaves_its_input_unchanged(parameters):
    original = copy.deepcopy(parameters)
    first = configure_diffusion_frames(parameters)
    assert parameters == original
    second = configure_diffusion_frames(parameters)
    assert frames_state(first) == frames_state(second)
    expected_type = (
        ERDMDiffusionFrames if 'diffusion_frames_erdm' in parameters
        else RollingDiffusionFrames if 'rolling_diffusion_frames' in parameters
        else UniformDiffusionFrames
    )
    assert type(first) is expected_type


# Step 1: config ------------------------------------------------------------


def patched_sources(monkeypatch, experiment, sources):
    monkeypatch.setattr(rolling_da.utils, 'experiment_alt_id_to_dict', experiment.by_alt_id)
    monkeypatch.setattr(rolling_da.utils, 'saved_dataset_file_path', sources.saved_dataset_file_path)


@given(experiments('Filtering'), st.sampled_from(['Filtering', 'Reanalysis']))
def test_load_config_rejects_the_retired_test_group(sources, experiment, method_name):
    with pytest.MonkeyPatch.context() as monkeypatch:
        patched_sources(monkeypatch, experiment, sources)
        accepted = assimilation.load_config('exp_assimilation', method_name)
        assert accepted.parameters == experiment.parameters

        retired = copy.deepcopy(experiment)
        retired.parameters['denoiser_inference_test'] = retired.parameters.pop('denoiser_inference')
        monkeypatch.setattr(rolling_da.utils, 'experiment_alt_id_to_dict', retired.by_alt_id)
        with pytest.raises(ValueError, match='denoiser_inference_test'):
            assimilation.load_config('exp_assimilation', method_name)


class FakeAutoencoder(nn.Module):
    latent_shape = (16, 32, LATENT_CHANNELS)
    noise = 0

    def decode(self, latent, timestamp, context):
        return latent


class FakeTrainer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def validate(self, module, ckpt_path=None):
        FakeTrainer.module = module


ENTRYPOINTS = {
    'Filtering': rolling_da.filtering.filtering,
    'Reanalysis': rolling_da.reanalysis.reanalysis,
}


def run_entrypoint(monkeypatch, experiment, sources, method_name, tmp_path):
    """Run an entrypoint with model weights and Lightning mocked.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to replace dependencies.
    experiment : SyntheticExperiment
        Synthetic experiment parameters.
    sources : SyntheticSources
        Synthetic dataset paths.
    method_name : str
        Assimilation method name.
    tmp_path : pathlib.Path
        Temporary output directory.

    Returns
    -------
    object
        Assimilation module built by the entrypoint.
    """
    patched_sources(monkeypatch, experiment, sources)
    monkeypatch.setattr(
        assimilation, 'load_denoiser_weights',
        lambda parameters, prob_path, *args: rolling_da.ml_models.configure_denoiser(nn.Identity(), prob_path),
    )
    monkeypatch.setattr(rolling_da.ml_models, 'load_autoencoder', lambda *args, **kwargs: FakeAutoencoder())
    monkeypatch.setattr(assimilation.pl, 'Trainer', FakeTrainer)
    FakeTrainer.module = None
    context = SimpleNamespace(
        experiment=SimpleNamespace(alt_id='exp_assimilation'),
        output_dir=tmp_path,
        name='task',
        rng_seed=7,
    )
    kwargs = {'member_id': 0} if method_name == 'Reanalysis' else {}
    ENTRYPOINTS[method_name](context, accelerator='cpu', devices=1, **kwargs)
    return FakeTrainer.module


# Fields an entrypoint reads from the assimilation experiment.
READ_GROUPS = (
    'denoiser_inference', 'mmps', 'soft_mask', 'sampler_euler', 'trainer', 'dataset_sources',
    'denoiser_checkpoint', 'autoencoder_checkpoint', 'station_observations',
    'satellite_observations', 'reanalysis',
)
BAD_VALUES = (None, 'x', 1.5, True, [], -1)


@st.composite
def corruptions(draw, experiment):
    parameters = experiment.parameters
    groups = [group for group in READ_GROUPS if group in parameters]
    group = draw(st.sampled_from(groups))
    kind = draw(st.sampled_from(['group', 'key', 'value']))
    if kind == 'group':
        return (group, None, 'delete')
    name = draw(st.sampled_from(sorted(parameters[group])))
    if kind == 'key':
        return (group, name, 'delete')
    return (group, name, draw(st.sampled_from(BAD_VALUES)))


@TRAINER
@given(st.sampled_from(['Filtering', 'Reanalysis']).flatmap(
    lambda method: st.tuples(st.just(method), experiments(method)).flatmap(
        lambda pair: st.tuples(st.just(pair[0]), st.just(pair[1]), st.none() | corruptions(pair[1]))
    )
))
def test_entrypoints_build_a_module_or_raise_value_error(sources, tmp_path_factory, case):
    method_name, experiment, corruption = case
    corrupted = copy.deepcopy(experiment)
    if corruption is not None:
        group, name, value = corruption
        if name is None:
            del corrupted.parameters[group]
        elif value == 'delete':
            del corrupted.parameters[group][name]
        else:
            corrupted.parameters[group][name] = value

    def build(candidate):
        with pytest.MonkeyPatch.context() as monkeypatch:
            return run_entrypoint(
                monkeypatch, candidate, sources, method_name, tmp_path_factory.mktemp('entrypoint'),
            )

    try:
        module = build(corrupted)
    except ValueError as exc:
        event('raised ValueError')
        if corruption is None:
            return
        try:
            build(experiment)
        except ValueError:
            return  # Already inconsistent before the corruption.
        group, name, _ = corruption
        # The corruption made a buildable experiment fail, so the error names it.
        assert group in str(exc) or (name is not None and name in str(exc)), (corruption, str(exc))
        return
    event('built a module')
    assert type(module).__name__ == {'Filtering': 'Filter', 'Reanalysis': 'Reanalysis'}[method_name]


# Step 3: no parameter is ignored -------------------------------------------


class Denoiser(nn.Module):
    def forward(self, x, noise_level, **kwargs):
        return x


def mmps_state(mmps):
    (term,) = mmps.terms
    return (term.strength_coefficient, term.clip, mmps.tweedie_covariance, mmps.solve.keywords)


@given(mmps_groups, st.data())
def test_every_mmps_parameter_reaches_the_denoiser(group, data):
    name = data.draw(st.sampled_from(sorted(group)))
    changed = {**group, name: data.draw(mmps_groups)[name]}
    assume(changed[name] != group[name])

    def build(values):
        return assimilation.configure_mmps(
            {'mmps': values}, Denoiser(), lambda x: x, torch.zeros(1, 1), torch.ones(1, 1),
        )

    assert mmps_state(build(group)) != mmps_state(build(changed))


@given(experiments('Filtering'), st.data())
def test_every_inference_parameter_reaches_its_config(experiment, data):
    frames = configure_diffusion_frames(experiment.denoiser_parameters)
    group = experiment.parameters['denoiser_inference']
    other = data.draw(experiments('Filtering')).parameters['denoiser_inference']
    name = data.draw(st.sampled_from(sorted(group)))
    assume(other[name] != group[name])
    changed = {**experiment.parameters, 'denoiser_inference': {**group, name: other[name]}}
    assert (
        assimilation.configure_inference(experiment.parameters, frames)
        != assimilation.configure_inference(changed, frames)
    )


def operator_state(operator):
    return [
        (s.name, s.spatial_indices, s.channel_indices, s.variance, s.artifact_metadata)
        for s in operator.sources
    ]


@TRAINER
@given(
    experiments('Filtering'),
    st.sampled_from([('station_observations', station_groups()), ('satellite_observations', satellite_groups())]),
    st.data(),
)
def test_every_observation_parameter_reaches_the_operator(sources, experiment, choice, data):
    group_name, strategy = choice
    group = data.draw(strategy)
    other = data.draw(strategy)
    name = data.draw(st.sampled_from(sorted(group)))
    assume(other[name] != group[name])
    # Keep the channel range valid when only one end changes.
    changed_group = {**group, name: other[name]}
    assume(changed_group['variable_low'] <= changed_group['variable_high'])

    def build(values):
        changed = copy.deepcopy(experiment)
        changed.parameters.pop('station_observations', None)
        changed.parameters.pop('satellite_observations', None)
        changed.parameters[group_name] = values
        config = changed.config(sources, 'Filtering')
        frames = configure_diffusion_frames(config.denoiser_parameters)
        inference = assimilation.configure_inference(config.parameters, frames)
        try:
            return operator_state(rolling_da.filtering.filtering_data(config, inference, frames).observation_operator)
        except ValueError as exc:
            return str(exc)

    first, second = build(group), build(changed_group)
    assume(isinstance(first, list) and isinstance(second, list))
    assert not tensors_equal(first, second)


@given(st.integers(1, 64), st.integers(1, 12), blanket_overlap_fracs, blanket_overlap_fracs)
@example(frame_count=10, blanket_size=4, first=0.1, second=0.2)
def test_blanket_overlap_reaches_the_geometry(frame_count, blanket_size, first, second):
    # A different overlap fraction may round to the same overlap, so the property is
    # that the constructor computes the geometry from the value it was given.
    inference = SimpleNamespace(frame_count=frame_count)
    frames = SimpleNamespace(frame_count=blanket_size)
    for value in (first, second):
        assert assimilation.configure_trajectory(
            {'reanalysis': {'blanket_overlap_frac': value}}, inference, frames,
        ) == assimilation.trajectory_geometry(frame_count, blanket_size, value)


@given(st.booleans(), st.sampled_from(['mmps', 'soft_mask']), st.sampled_from([0.0, 0.01, 0.5]))
def test_initial_state_guidance_is_mmps_with_the_noise_scale_squared(guided, kind, scale):
    parameters = {'reanalysis': {'initial_state_guidance': guided}, kind: {}}
    inference = SimpleNamespace(initial_state_noise_scale=scale)
    if guided and (kind != 'mmps' or scale == 0):
        with pytest.raises(ValueError, match='initial_state_guidance'):
            assimilation.configure_initial_state_guidance(parameters, inference)
        return
    variance = assimilation.configure_initial_state_guidance(parameters, inference)
    assert variance == (scale ** 2 if guided else None)


# Step 4: shared helpers ----------------------------------------------------


@given(
    st.integers(1, 3), st.integers(1, 4),
    st.sets(st.sampled_from(['station', 'satellite']), min_size=1),
    st.sets(st.sampled_from(['station_mask.pt', 'satellite_mask.pt'])),
)
@settings(deadline=None)
def test_write_outputs_writes_the_contract_and_removes_stale_masks(
    tmp_path_factory, member_count, frame_count, source_names, stale,
):
    from rolling_da.appa.observations import ObservationOperator, ObservationSource
    output_dir = tmp_path_factory.mktemp('outputs')
    for name in stale:
        torch.save({'stale': True}, output_dir/name)
    operator = ObservationOperator(tuple(
        ObservationSource(
            name=name,
            spatial_indices=tuple(torch.tensor([0]) for _ in range(frame_count if name == 'satellite' else 1)),
            channel_indices=torch.tensor([0]),
            variance=1.0,
            frame_dependent=name == 'satellite',
        )
        for name in sorted(source_names)
    ))
    analyses = torch.randn(member_count, frame_count, 2, 2, 3)
    timestamps = torch.arange(frame_count * 4).reshape(frame_count, 4)
    assimilation.write_outputs(
        output_dir,
        member_ids=torch.arange(member_count),
        analyses=analyses,
        timestamps=timestamps,
        operator=operator,
        provenance={'seeding_version': 2, 'rng_seed': 3, 'start_seed': 2021010100},
    )
    trajectories = torch.load(output_dir/'trajectories.pt', weights_only=True)
    assert torch.equal(trajectories['member_ids'], torch.arange(member_count))
    assert torch.equal(trajectories['analyses'], analyses)
    assert torch.equal(torch.load(output_dir/'timestamps.pt', weights_only=True), timestamps)
    for name in ('station', 'satellite'):
        assert (output_dir/f'{name}_mask.pt').exists() == (name in source_names)
        if name in source_names:
            mask = torch.load(output_dir/f'{name}_mask.pt', weights_only=True)
            assert mask['seeding_version'] == 2 and mask['start_seed'] == 2021010100
    assert not list(output_dir.glob('.*.tmp'))


def test_data_subclasses_share_the_assimilation_fields():
    shared = {field.name for field in dataclasses.fields(assimilation.AssimilationData)}
    for data_type in (assimilation.FilteringData, assimilation.ReanalysisData):
        assert shared <= {field.name for field in dataclasses.fields(data_type)}
        assert issubclass(data_type, assimilation.AssimilationData)
    assert rolling_da.filtering.FilteringData is assimilation.FilteringData
    assert rolling_da.reanalysis.ReanalysisData is assimilation.ReanalysisData



# Step 5: shared observations and named seed streams ----------------------


start_keys = st.builds(
    lambda days, hour: assimilation.start_key(
        (datetime.datetime(1940, 1, 1) + datetime.timedelta(days=days, hours=hour)).isoformat()
    ),
    st.integers(0, 40000), st.sampled_from([0, 6, 12, 18]),
)


@given(seeds, st.sets(start_keys, min_size=1, max_size=3), st.sets(st.integers(0, 2**40), min_size=1, max_size=5))
def test_seed_streams_never_collide(rng_seed, starts, indices):
    keyed = [('station_mask',)] + [
        (stream, start, index)
        for stream in ('observation', 'member')
        for start in starts
        for index in indices
    ]
    drawn = [assimilation.stream_seed(rng_seed, *key) for key in keyed]
    assert len(set(drawn)) == len(keyed)
    assert all(0 <= seed < 2**63 for seed in drawn)


def small_operator(frame_count):
    from rolling_da.appa.observations import ObservationOperator, ObservationSource
    return ObservationOperator((
        ObservationSource(
            name='station', spatial_indices=(torch.tensor([0, 2]),),
            channel_indices=torch.tensor([0, 1]), variance=0.5,
        ),
        ObservationSource(
            name='satellite',
            spatial_indices=tuple(torch.tensor([frame % 4]) for frame in range(frame_count)),
            channel_indices=torch.tensor([2]), variance=0.25, frame_dependent=True,
        ),
    ))


@given(seeds, start_keys, st.integers(1, 6).flatmap(lambda n: st.permutations(range(n))))
def test_frame_observation_does_not_depend_on_request_order(rng_seed, start, order):
    frame_count = len(order)
    operator = small_operator(frame_count)
    states = torch.randn(frame_count, 4, 3, generator=torch.Generator().manual_seed(0))
    in_order = assimilation.SampledObservations(operator, rng_seed, start)
    shuffled = assimilation.SampledObservations(operator, rng_seed, start)
    expected = [in_order(frame, states[frame]) for frame in range(frame_count)]
    received = {frame: shuffled(frame, states[frame]) for frame in order}
    for frame in range(frame_count):
        assert torch.equal(expected[frame][0], received[frame][0])
        assert torch.equal(expected[frame][1], received[frame][1])


@TRAINER
@given(experiments('Filtering'), st.integers(1, 5), blanket_overlap_fracs, st.integers(0, 8))
def test_filtering_and_reanalysis_observe_identically(sources, experiment, blanket_size, overlap, other_start):
    from rolling_da.tests.strategies import synthetic_date
    filtering_config = experiment.config(sources, 'Filtering')
    reanalysis_experiment = copy.deepcopy(experiment)
    window = experiment.denoiser_parameters['dataset_window']
    reanalysis_experiment.denoiser_parameters = {
        key: value for key, value in experiment.denoiser_parameters.items()
        if key != 'rolling_diffusion_frames'
    }
    reanalysis_experiment.denoiser_parameters['dataset_window'] = {**window, 'frame_count': blanket_size}
    reanalysis_experiment.parameters['reanalysis'] = {
        'blanket_overlap_frac': overlap, 'initial_state_guidance': False,
    }
    reanalysis_config = reanalysis_experiment.config(sources, 'Reanalysis')

    def assemble(config, method, member_id=0):
        frames = configure_diffusion_frames(config.denoiser_parameters)
        try:
            inference = assimilation.configure_inference(config.parameters, frames)
            if method == 'Filtering':
                data = rolling_da.filtering.filtering_data(config, inference, frames)
            else:
                data = rolling_da.reanalysis.reanalysis_data(config, inference, frames, member_id)
        except ValueError:
            assume(False)
        return data, assimilation.sampled_observations(data)

    filtering, filtering_observations = assemble(filtering_config, 'Filtering')
    reanalysis, reanalysis_observations = assemble(reanalysis_config, 'Reanalysis')
    count = filtering.assimilation_frame_count
    assert torch.equal(filtering.dates[:count], reanalysis.dates[:count])
    assert tensors_equal(
        operator_state(filtering.observation_operator), operator_state(reanalysis.observation_operator),
    )
    states = torch.randn(count, 8 * 16, 71, generator=torch.Generator().manual_seed(1))
    for frame in reversed(range(count)):
        left = filtering_observations(frame, states[frame])
        right = reanalysis_observations(frame, states[frame])
        assert torch.equal(left[0], right[0]) and torch.equal(left[1], right[1])

    # Station locations do not depend on the start date.
    moved = copy.deepcopy(filtering_config)
    moved.parameters['denoiser_inference']['first_datetime'] = synthetic_date(other_start).isoformat()
    moved_data, _ = assemble(moved, 'Filtering')
    for source, moved_source in zip(filtering.observation_operator.sources, moved_data.observation_operator.sources):
        if source.name == 'station':
            assert torch.equal(source.spatial_indices[0], moved_source.spatial_indices[0])


key_tuples = st.lists(st.integers(0, 2**70), max_size=4).map(tuple)


@given(key_tuples, key_tuples)
def test_seed_key_encoding_is_injective(first, second):
    def encode(keys):
        return [word for key in keys for word in assimilation._words(key)]
    assert (encode(first) == encode(second)) == (first == second)


@given(
    st.integers(1, 8).flatmap(lambda members: st.tuples(
        st.lists(st.floats(-10, 10, width=32), min_size=members * 3, max_size=members * 3),
        st.lists(st.floats(-10, 10, width=32), min_size=3, max_size=3),
    )),
)
def test_latent_crps_matches_the_pairwise_fair_crps(values):
    member_values, truth_values = values
    ensemble = torch.tensor(member_values, dtype=torch.float64).reshape(-1, 3)
    truth = torch.tensor(truth_values, dtype=torch.float64)
    members = len(ensemble)
    skill = (ensemble - truth).abs().mean()
    pairs = (ensemble[:, None] - ensemble[None]).abs().sum(dim=(0, 1)).mean()
    expected = skill if members == 1 else skill - pairs / (2 * members * (members - 1))
    assert assimilation.latent_crps(ensemble, truth).item() == pytest.approx(expected.item(), abs=1e-9)
    # A tight ensemble on the truth scores zero.
    assert assimilation.latent_crps(truth.expand(members, -1), truth).item() == pytest.approx(0.0, abs=1e-12)


@settings(deadline=None)
@given(experiments('Reanalysis'), st.integers(0, 5))
def test_latent_truth_reloads_the_truth_reanalysis_members_read(sources, experiment, member_id):
    config = experiment.config(sources, 'Reanalysis')
    frames = configure_diffusion_frames(config.denoiser_parameters)
    try:
        inference = assimilation.configure_inference(config.parameters, frames)
        data = rolling_da.reanalysis.reanalysis_data(
            config, inference, frames, member_id % inference.ensemble_size,
        )
    except ValueError:
        assume(False)
    count = data.assimilation_frame_count
    loader, set_up = assimilation.setup_data_modules(
        dict(physical=data.physical_data_module, latent=data.latent_data_module),
        count, load=True, method_name='Reanalysis',
    )
    try:
        member_truth = torch.stack([
            assimilation.check_frame(batch, data.dates[frame_index], data)[2]
            for frame_index, (batch, _, _) in enumerate(loader)
        ])
    finally:
        assimilation.teardown_data_modules(set_up)

    truth, dates = assimilation.latent_truth(config, count)

    assert torch.equal(truth, member_truth)
    assert torch.equal(dates, data.dates[:count])


@given(st.none() | st.sampled_from(['highest', 'high', 'medium', 'tf32', '???']))
def test_matmul_precision_follows_the_group_and_defaults_to_full_float32(precision):
    parameters = {'trainer': {'precision': '32-true'}}
    if precision is not None:
        parameters['matmul_precision'] = {'float32_matmul_precision': precision}
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('medium')
        if precision in (None, 'highest', 'high', 'medium'):
            expected = precision or 'highest'
            assert assimilation.configure_matmul_precision(parameters) == expected
            assert torch.get_float32_matmul_precision() == expected
        else:
            with pytest.raises(ValueError, match='float32_matmul_precision'):
                assimilation.configure_matmul_precision(parameters)
    finally:
        torch.set_float32_matmul_precision(previous)
