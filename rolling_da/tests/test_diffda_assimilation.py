"""Properties of step 12: DiffDA assimilation cycles a forecast and an analysis."""
import copy

import polars
import pytest
import torch
import torch.nn as nn
from hypothesis import assume, example, given, strategies as st

from rolling_da import forecasting
from rolling_da.assimilation import AssimilationModels, CheckpointPolicy, SampledObservations, checkpoint_path
from rolling_da.conditioning import ObservedState, StateView
from rolling_da.diffda_assimilation import DiffDACycle, ForecastSettings
from rolling_da.prob_path import ElucidatedSchedule, RollingDiffusionFrames, UniformDiffusionFrames, euler_step
from rolling_da.tests.strategies import MULTIPROCESS, TRAINER, experiments, mmps_groups, soft_mask_groups
from rolling_da.tests.test_checkpointing import InterruptAt, assert_same_outputs, outputs, run_until_done
from rolling_da.tests.test_filtering import make_filter, make_trainer
from rolling_da.tests.test_reanalysis import RecordingObservations

PROB_PATH = ElucidatedSchedule(sigma_min=0.1, sigma_max=1.0, rho=1.0)


class Shrink(nn.Module):
    def __init__(self, prob_path):
        super().__init__()
        self.prob_path = prob_path
        self.anchor = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, x, noise_level, date=None):
        scale = noise_level.reshape(*noise_level.shape, *(1,) * (x.ndim - noise_level.ndim))
        return x / (1 + scale) + self.anchor


class StubDiffDA(nn.Module):
    """DiffDA test denoiser that uses its forecast condition.

    Parameters
    ----------
    prob_path : object
        Probability path exposed to the sampler.
    """

    def __init__(self, prob_path):
        super().__init__()
        self.prob_path = prob_path
        self.anchor = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, x, noise_level, date=None, condition=None):
        scale = noise_level.reshape(*noise_level.shape, *(1,) * (x.ndim - noise_level.ndim))
        return x / (1 + scale) + 0.1 * condition + self.anchor


@st.composite
def cycle_cases(draw):
    strategy = draw(st.sampled_from(['rolling', 'sliding_window', 'full_trajectory']))
    window = draw(st.integers(2, 4))
    kind = draw(st.sampled_from(['mmps', 'soft_mask']))
    return {
        'strategy': strategy,
        'window': window,
        'context': draw(st.integers(1, window - 1)),
        'steps': draw(st.integers(window, window + 2)),
        'ensemble_size': draw(st.integers(1, 3)),
        'observation_mode': draw(st.sampled_from(['stations', 'satellite', 'both'])),
        'frame_count': draw(st.integers(2, 4)),
        'conditioning': kind,
        'group': draw(mmps_groups if kind == 'mmps' else soft_mask_groups),
        'overlap': draw(st.sampled_from([0.0, 0.5])),
        'seed': draw(st.integers(0, 2**32)),
    }


def forecast_settings_for(case):
    if case['strategy'] == 'rolling':
        frames = RollingDiffusionFrames(case['window'], case['context'])
    else:
        frames = UniformDiffusionFrames(case['window'])
    model = forecasting.ForecastModel(Shrink(PROB_PATH), PROB_PATH, frames, euler_step)
    config = forecasting.ForecastConfig(
        strategy=case['strategy'], first_datetime=(2021, 1, 1, 0), last_datetime=(2021, 1, 1, 0),
        lead_frames=1, member_count=1, context_frames=case['context'],
        initial_state_noise_scale=1e-3 ** 0.5, batch_size=1, sampling_steps=case['steps'], rng_seed=0,
    )
    conditioning = None
    if case['strategy'] != 'rolling':
        conditioning = forecasting.ContextConditioning(
            'mmps',
            mmps=forecasting.rolling_da.conditioning.MMPSSettings(1.0, 0.0, False, 1),
            variance=1e-3,
        )
    steps_per_frame = forecasting.check_strategy(config, frames)
    history = torch.randn(case['context'], 2, 2, 3, generator=torch.Generator().manual_seed(case['seed']))
    return ForecastSettings(
        model, config, conditioning, steps_per_frame,
        case['overlap'] if case['strategy'] == 'full_trajectory' else None,
        torch.full((3,), 0.5), history,
    )


def make_cycle(output_dir, case, *, observations=None, checkpoint_policy=None):
    base, truth, dates, physical, latent = make_filter(
        output_dir, ensemble_size=case['ensemble_size'], observation_mode=case['observation_mode'],
        frame_count=case['frame_count'],
    )
    parameters = copy.deepcopy(base.parameters_config)
    parameters.pop('mmps', None)
    parameters[case['conditioning']] = copy.deepcopy(case['group'])
    models = AssimilationModels(
        denoiser=StubDiffDA(PROB_PATH), autoencoder=base.autoencoder, prob_path=PROB_PATH,
        diffusion_frames=UniformDiffusionFrames(1),
    )
    observations = observations or SampledObservations(base.data.observation_operator, 5, 2021010100)
    module = DiffDACycle(
        models, forecast_settings_for(case), base.data, observations, base.inference, parameters, output_dir,
        checkpoint_policy=checkpoint_policy,
    )
    return module, truth, dates


@TRAINER
@given(cycle_cases())
def test_diffda_writes_the_output_contract(tmp_path_factory, case):
    output_dir = tmp_path_factory.mktemp('diffda')
    module, truth, dates = make_cycle(output_dir, case)
    make_trainer(output_dir).validate(module)
    trajectories = torch.load(output_dir/'trajectories.pt', weights_only=True)
    analyses = trajectories['analyses']
    assert torch.equal(trajectories['member_ids'], torch.arange(case['ensemble_size']))
    assert analyses.shape == (case['ensemble_size'], len(dates), 2, 2, 3)
    assert torch.isfinite(analyses).all()
    # The first frame's analysis is the truth plus the last frame of the member generator's
    # first draw, which noises the whole history.
    scale = module.inference.initial_state_noise_scale
    expected = torch.stack([
        truth[0] + scale * torch.randn(
            case['context'], *truth[0].shape, generator=torch.Generator().manual_seed(module.seeds.member(member)),
        )[-1]
        for member in range(case['ensemble_size'])
    ])
    torch.testing.assert_close(analyses[:, 0], expected)
    assert torch.equal(torch.load(output_dir/'timestamps.pt', weights_only=True), dates)
    assert (output_dir/'station_mask.pt').exists() == (case['observation_mode'] != 'satellite')
    metrics = polars.read_csv(output_dir/'metrics.csv')
    assert metrics['step'].to_list() == list(range(len(dates)))
    assert {'latent_ensemble_mean_rmse', 'latent_forecast_mean_rmse', 'latent_spread'} <= set(metrics.columns)


@TRAINER
@given(cycle_cases())
def test_diffda_assimilates_the_shared_observations(tmp_path_factory, case):
    output_dir = tmp_path_factory.mktemp('diffda')
    module, *_ = make_cycle(output_dir, case)
    module.observations = diffda_record = RecordingObservations(module.observations)
    make_trainer(output_dir).validate(module)
    filter_dir = tmp_path_factory.mktemp('filter')
    base, *_ = make_filter(
        filter_dir, ensemble_size=case['ensemble_size'], observation_mode=case['observation_mode'],
        frame_count=case['frame_count'],
    )
    base.observations = filter_record = RecordingObservations(base.observations)
    make_trainer(filter_dir).validate(base)
    assert sorted(diffda_record.frames) == sorted(filter_record.frames) == list(range(case['frame_count']))
    for frame, (observation, variance) in diffda_record.frames.items():
        assert torch.equal(observation, filter_record.frames[frame][0])
        assert torch.equal(variance, filter_record.frames[frame][1])


@TRAINER
@given(cycle_cases(), st.data())
def test_diffda_forecasts_equal_the_forecast_strategy(tmp_path_factory, case, data):
    output_dir = tmp_path_factory.mktemp('diffda')
    module, *_ = make_cycle(output_dir, case)
    recorded = []
    original = module.forecast_batch

    def spy(history, generators, frame):
        states = [generator.get_state() for generator in generators]
        result = original(history, generators, frame)
        recorded.append((history.clone(), states, frame, result.clone()))
        return result

    module.forecast_batch = spy
    make_trainer(output_dir).validate(module)
    assert len(recorded) == (case['frame_count'] - 1) * -(-case['ensemble_size'] // 2)
    settings = module.forecast
    for history, states, frame, result in recorded:
        generators = [torch.Generator().set_state(state) for state in states]
        dates = module.frame_dates(frame - case['context'], settings.date_count)
        if case['strategy'] == 'rolling':
            expected = forecasting.rolling_forecast(
                settings.model, history, dates.expand(len(history), -1, -1), 1, generators,
                steps_per_frame=settings.steps_per_frame,
            )
        elif case['strategy'] == 'sliding_window':
            expected = forecasting.sliding_window_forecast(
                settings.model, history, dates.expand(len(history), -1, -1), 1, generators,
                sampling_steps=case['steps'], conditioning=settings.conditioning,
            )
        else:
            expected = torch.cat([
                forecasting.full_trajectory_forecast(
                    settings.model, history[index:index + 1], dates[None], 1, generator,
                    sampling_steps=case['steps'], blanket_overlap_frac=case['overlap'],
                    conditioning=settings.conditioning,
                )
                for index, generator in enumerate(generators)
            ])
        assert torch.equal(result, expected)


@TRAINER
@given(cycle_cases(), st.sets(st.integers(0, 2)))
def test_diffda_resumes_exactly(tmp_path_factory, case, stops):
    case = {**case, 'frame_count': 4}

    def make(output_dir, policy):
        return lambda: make_cycle(output_dir, case, checkpoint_policy=policy)[0]

    reference_dir = tmp_path_factory.mktemp('reference')
    assert run_until_done(make(reference_dir, CheckpointPolicy())) == 1
    resumed_dir = tmp_path_factory.mktemp('resumed')
    assert run_until_done(make(resumed_dir, CheckpointPolicy(interrupt=InterruptAt(stops)))) == len(stops) + 1
    assert_same_outputs(outputs(reference_dir), outputs(resumed_dir))
    assert not checkpoint_path(resumed_dir).parent.exists()


@given(st.integers(0, 2**32))
def test_mmps_observes_the_full_state(seed):
    generator = torch.Generator().manual_seed(seed)
    offset = torch.randn(2, 1, 2, 2, 3, generator=generator)
    scale = torch.rand(3, generator=generator) + 0.5
    window = torch.randn(2, 1, 2, 2, 3, generator=generator)
    seen = []
    observe = ObservedState(lambda state: seen.append(state) or state.flatten(1), StateView(offset, scale))
    observe(window)
    assert torch.equal(seen[0], offset + scale * window)
    view = StateView(offset, scale)
    assert torch.allclose(view.window(view.state(window)), window, atol=1e-6)


@pytest.mark.slow
@MULTIPROCESS
@given(cycle_cases(), st.sampled_from([2, 3]))
def test_diffda_does_not_depend_on_the_rank_count(tmp_path_factory, case, devices):
    def make(output_dir):
        return lambda: make_cycle(output_dir, case)[0]

    one_dir = tmp_path_factory.mktemp('one')
    run_until_done(make(one_dir))
    many_dir = tmp_path_factory.mktemp('many')
    run_until_done(make(many_dir), devices=devices)
    assert_same_outputs(outputs(one_dir), outputs(many_dir), exact_metrics=False)


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    from rolling_da.tests.strategies import write_synthetic_sources

    return write_synthetic_sources(tmp_path_factory.mktemp('sources'))


@given(st.sampled_from(['denoiser_checkpoint', 'diffda_checkpoint']), experiments('Filtering', ('mmps',)))
def test_load_config_reads_the_model_its_group_names(sources, group, experiment):
    import rolling_da.utils
    from rolling_da import assimilation
    from rolling_da.tests.strategies import DENOISER_ALT_ID

    experiment = copy.deepcopy(experiment)
    experiment.parameters[group] = experiment.parameters.pop('denoiser_checkpoint')
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(rolling_da.utils, 'experiment_alt_id_to_dict', experiment.by_alt_id)
        monkeypatch.setattr(rolling_da.utils, 'saved_dataset_file_path', sources.saved_dataset_file_path)
        config = assimilation.load_config('exp_assimilation', 'Method', model_group=group)
        assert config.denoiser_alt_id == DENOISER_ALT_ID and config.model_group == group
        other = 'diffda_checkpoint' if group == 'denoiser_checkpoint' else 'denoiser_checkpoint'
        with pytest.raises(ValueError, match=other):
            assimilation.load_config('exp_assimilation', 'Method', model_group=other)
