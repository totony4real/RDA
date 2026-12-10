"""Properties of the reanalysis method on a small synthetic experiment."""
import pytest
import polars
import torch
from hypothesis import example, given, strategies as st

import rolling_da.assimilation
import rolling_da.conditioning
import rolling_da.reanalysis
from rolling_da.assimilation import (
    AssimilationModels,
    InferenceConfig,
    ReanalysisData,
    SampledObservations,
    extend_data,
    trajectory_geometry,
)
from rolling_da.prob_path import UniformDiffusionFrames
from rolling_da.reanalysis import Reanalysis
from rolling_da.tests.strategies import MULTIPROCESS, TRAINER
from rolling_da.tests.test_filtering import make_filter, make_trainer, six_hourly_dates


def make_reanalysis(
    output_dir, observation_mode, blanket_size, blanket_overlap_frac, mmps_clip=0.0, member_id=0,
    observations=None, frame_count=3, sampling_steps=3, checkpoint_policy=None, soft_mask=None,
    initial_state_guidance=False, initial_state_noise_scale=0.01,
):
    base, truth, dates, physical, latent = make_filter(
        output_dir, observation_mode=observation_mode, frame_count=frame_count, soft_mask=soft_mask,
    )
    padded, stride = trajectory_geometry(len(dates), blanket_size, blanket_overlap_frac)
    data = extend_data(
        base.data,
        ReanalysisData,
        observation_operator=base.data.observation_operator,
        seeds=base.seeds,
        member_id=member_id,
        padded_frame_count=padded,
        blanket_size=blanket_size,
        blanket_stride=stride,
    )
    data.dates = six_hourly_dates(max(padded, len(dates)))[:padded]
    parameters = {
        **base.parameters_config,
        'reanalysis': {
            'blanket_overlap_frac': blanket_overlap_frac,
            'initial_state_guidance': initial_state_guidance,
        },
    }
    if 'mmps' in parameters:
        parameters['mmps'] = {**parameters['mmps'], 'mmps_clip': mmps_clip}
    models = AssimilationModels(
        denoiser=base.denoiser,
        autoencoder=base.autoencoder,
        prob_path=base.prob_path,
        diffusion_frames=UniformDiffusionFrames(blanket_size),
    )
    inference = InferenceConfig(
        ensemble_size=member_id + 1,
        batch_size=1,
        frame_count=len(dates),
        first_datetime='2021-01-01T00:00:00',
        rng_seed=0,
        window_sampling_steps=float(sampling_steps),
        sampling_steps_per_frame=None,
        initial_state_noise_scale=initial_state_noise_scale,
    )
    if observations is None:
        observations = SampledObservations(data.observation_operator, data.seeds.rng_seed, data.seeds.start)
    module = Reanalysis(
        models, data, observations, inference, parameters, output_dir,
        checkpoint_policy=checkpoint_policy,
    )
    return module, dates, physical, latent


observation_modes = st.sampled_from(['stations', 'satellite', 'both'])
blanket_sizes = st.integers(1, 3)
overlaps = st.sampled_from([0.0, 0.25, 0.5, 0.75])


@TRAINER
@given(observation_modes, blanket_sizes, overlaps)
@example(observation_mode='both', blanket_size=2, blanket_overlap_frac=0.5)
def test_reanalysis_writes_the_output_contract(tmp_path_factory, observation_mode, blanket_size, blanket_overlap_frac):
    output_dir = tmp_path_factory.mktemp('reanalysis')
    module, dates, physical, latent = make_reanalysis(
        output_dir, observation_mode, blanket_size, blanket_overlap_frac,
    )
    make_trainer(output_dir).validate(module)

    trajectories = torch.load(output_dir/'trajectories.pt', weights_only=True)
    assert torch.equal(trajectories['member_ids'], torch.tensor([0]))

    assert trajectories['analyses'].shape == (1, len(dates), 2, 2, 3)
    assert torch.isfinite(trajectories['analyses']).all()
    assert torch.equal(torch.load(output_dir/'timestamps.pt', weights_only=True), dates)
    assert (output_dir/'station_mask.pt').exists() == (observation_mode != 'satellite')
    assert (output_dir/'satellite_mask.pt').exists() == (observation_mode != 'stations')
    assert not list(output_dir.glob('.*.tmp'))
    diagnostics = polars.read_csv(output_dir/'diagnostics.csv')
    assert diagnostics['time_index'].to_list() == list(range(len(dates)))
    assert {'latent_rmse', 'observation_residual_rmse'} <= set(diagnostics.columns)
    assert physical.teardown_called and latent.teardown_called


@TRAINER
@given(st.floats(0.0, 1.0))
def test_reanalysis_passes_mmps_clip_to_the_guidance(tmp_path_factory, clip):
    module, *_ = make_reanalysis(tmp_path_factory.mktemp('clip'), 'stations', 2, 0.5, mmps_clip=clip)
    built = []
    original = rolling_da.conditioning.MMPSConditioning.wrap_denoiser

    def spy(self, denoiser):
        built.append(original(self, denoiser))
        return built[-1]

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(rolling_da.conditioning.MMPSConditioning, 'wrap_denoiser', spy)
        make_trainer(module.output_dir).validate(module)
    assert built and all(mmps.terms[0].clip == clip for mmps in built)


@pytest.mark.slow
@MULTIPROCESS
@given(observation_modes, blanket_sizes, overlaps)
@example(observation_mode='both', blanket_size=2, blanket_overlap_frac=0.5)
def test_reanalysis_is_invariant_to_rank_count(tmp_path_factory, observation_mode, blanket_size, blanket_overlap_frac):
    outputs = []
    for devices in (1, 2):
        output_dir = tmp_path_factory.mktemp(f'reanalysis-{devices}')
        module, *_ = make_reanalysis(output_dir, observation_mode, blanket_size, blanket_overlap_frac)
        make_trainer(
            output_dir, devices=devices, strategy='ddp_spawn' if devices > 1 else 'auto',
        ).validate(module)
        outputs.append(torch.load(output_dir/'trajectories.pt', weights_only=True))
    assert torch.equal(outputs[0]['analyses'], outputs[1]['analyses'])


class RecordingObservations:
    """Wrap an observation provider and record what each frame returned.

    Parameters
    ----------
    provider : callable
        Wrapped frame observation provider.
    """

    def __init__(self, provider):
        self.provider = provider
        self.frames = {}

    def __call__(self, frame_index, state):
        observation, variance = self.provider(frame_index, state)
        self.frames[frame_index] = (observation.detach().cpu(), variance.detach().cpu())
        return observation, variance


@TRAINER
@given(observation_modes, blanket_sizes, overlaps)
def test_filtering_and_reanalysis_assimilate_the_same_observations(
    tmp_path_factory, observation_mode, blanket_size, blanket_overlap_frac,
):
    filter_dir = tmp_path_factory.mktemp('filter')
    filter_module, dates, *_ = make_filter(filter_dir, ensemble_size=2, observation_mode=observation_mode)
    filter_observations = RecordingObservations(filter_module.observations)
    filter_module.observations = filter_observations
    make_trainer(filter_dir).validate(filter_module)

    reanalysis_dir = tmp_path_factory.mktemp('reanalysis')
    shared = SampledObservations(filter_module.observation_operator.to('cpu'), 5, 2021010100)
    reanalysis_observations = RecordingObservations(shared)
    module, *_ = make_reanalysis(
        reanalysis_dir, observation_mode, blanket_size, blanket_overlap_frac,
        observations=reanalysis_observations,
    )
    make_trainer(reanalysis_dir).validate(module)

    assert sorted(filter_observations.frames) == list(range(len(dates)))
    assert sorted(reanalysis_observations.frames) == list(range(len(dates)))
    for frame in range(len(dates)):
        for left, right in zip(filter_observations.frames[frame], reanalysis_observations.frames[frame]):
            assert torch.equal(left, right)


@TRAINER
@given(st.integers(0, 3))
def test_reanalysis_records_its_member_id(tmp_path_factory, member_id):
    output_dir = tmp_path_factory.mktemp('member')
    module, *_ = make_reanalysis(output_dir, 'stations', 2, 0.5, member_id=member_id)
    make_trainer(output_dir).validate(module)
    trajectories = torch.load(output_dir/'trajectories.pt', weights_only=True)
    assert torch.equal(trajectories['member_ids'], torch.tensor([member_id]))
    station_mask = torch.load(output_dir/'station_mask.pt', weights_only=True)
    assert station_mask['seeding_version'] == 2


@TRAINER
@given(st.booleans(), blanket_sizes, overlaps, st.sampled_from([0.01, 0.1, 1.0]), st.integers(0, 2))
@example(guided=True, blanket_size=2, blanket_overlap_frac=0.5, scale=0.1, member_id=1)
def test_initial_state_guidance_observes_the_noised_first_frame(
    tmp_path_factory, guided, blanket_size, blanket_overlap_frac, scale, member_id,
):
    output_dir = tmp_path_factory.mktemp('initial-state')
    module, *_ = make_reanalysis(
        output_dir, 'stations', blanket_size, blanket_overlap_frac, member_id=member_id,
        initial_state_guidance=guided, initial_state_noise_scale=scale,
    )
    built = []
    original = rolling_da.conditioning.MMPSConditioning.wrap_denoiser

    def spy(self, denoiser):
        built.append(self)
        return original(self, denoiser)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(rolling_da.conditioning.MMPSConditioning, 'wrap_denoiser', spy)
        make_trainer(output_dir).validate(module)

    terms = [term for conditioning in built for term in conditioning.terms[1:]]
    assert bool(terms) == guided
    if not guided:
        return
    # make_filter's latent truth: frame 0 is arange(12) / 20 in shape (2, 2, 3).
    truth = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3) / 20
    expected = rolling_da.assimilation.noised_initial_state(
        truth, scale, module.seeds.initial_state(member_id),
    ).flatten()
    for term in terms:
        assert term.A == rolling_da.conditioning.SelectFrames((0,))
        assert (term.strength_coefficient, term.clip) == (1.0, 0.0)
        assert torch.equal(term.y, expected.to(term.y).expand_as(term.y))
        assert torch.allclose(term.var_y, torch.tensor(scale ** 2))
