"""Properties of soft-mask tuning (migration step 13)."""
import json
import math
from types import SimpleNamespace

import numpy as np
import polars
import pytest
import torch
from hypothesis import assume, given, settings, strategies as st

import rolling_da.utils
from rolling_da import conditioning, soft_mask_tuning
from rolling_da.appa.observations import ObservationOperator, ObservationSource
from rolling_da.assimilation import CheckpointPolicy
from rolling_da.cobalt import InvalidWorkflow, TaskPreempted
from rolling_da.conditioning import Grid
from rolling_da.soft_mask_tuning import (
    KrigingCandidate,
    TuningConfig,
    kriging_frame_errors,
    optimal_weight_sums,
    rank_candidates,
    sigma_frame_errors,
)
from rolling_da.tests.strategies import TRAINER
from rolling_da.tests.test_checkpointing import InterruptAt
from rolling_da.tests.test_conditioning import LinearAutoencoder, observed_frames
from rolling_da.tests.test_filtering import (
    LatentFrames,
    PhysicalDataModule,
    PhysicalFrames,
    make_trainer,
    six_hourly_dates,
)

TUNING_GROUP = {
    'tuning_first_datetimes': '2020-01-21T00:00:00Z,2020-03-21T00:00:00Z',
    'tuning_frame_stride': 8,
    'tuning_kernel_sizes': '3,5',
    'tuning_kriging_ranges': '1,2.5',
    'tuning_kriging_drifts': 'constant,linear',
    'tuning_sigmas': '0,1,2.5',
    'tuning_distance_bins': '0,1,2,3',
    'tuning_top_k': 3,
}


# Parameters and the workflow ------------------------------------------------------


def test_the_tuning_group_is_parsed_and_checked():
    config = soft_mask_tuning.tuning_config({'soft_mask_tuning': TUNING_GROUP})
    assert config.first_datetimes == ('2020-01-21T00:00:00Z', '2020-03-21T00:00:00Z')
    assert config.kernel_sizes == (3, 5) and config.sigmas == (0.0, 1.0, 2.5)
    assert len(config.candidates) == 2 * 2 * 2
    assert config.scored_frames(20) == (0, 8, 16)
    for name, value in (
        ('tuning_kernel_sizes', '3,4'),
        ('tuning_kernel_sizes', '3,3'),
        ('tuning_kriging_ranges', '0,1'),
        ('tuning_kriging_drifts', 'quadratic'),
        ('tuning_sigmas', '-1'),
        ('tuning_distance_bins', '2,1'),
        ('tuning_sigmas', rolling_da.utils.PLACEHOLDER),
        ('tuning_first_datetimes', 'not a date'),
        ('tuning_top_k', 0),
        ('tuning_frame_stride', 0),
    ):
        with pytest.raises(ValueError, match=name):
            soft_mask_tuning.tuning_config({'soft_mask_tuning': {**TUNING_GROUP, name: value}})


@given(st.integers(1, 4), st.sampled_from(['ok', 'soft_mask', 'no_group', 'no_forecast', 'placeholder_forecast', 'denoiser_checkpoint', 'diffda_checkpoint']))
def test_the_builder_gives_the_two_stage_dag(date_count, kind):
    import rolling_da.workflows.soft_mask_tuning as workflow

    dates = ','.join(f'2020-0{month}-21T00:00:00Z' for month in range(1, date_count + 1))
    parameters = {
        'soft_mask_tuning': {**TUNING_GROUP, 'tuning_first_datetimes': dates},
        'dataset_sources': {'forecast_experiment_alt_id': 'exp_forecast'},
    }
    if kind == 'soft_mask':
        parameters['soft_mask'] = {}
    elif kind == 'no_group':
        parameters.pop('soft_mask_tuning')
    elif kind == 'no_forecast':
        parameters.pop('dataset_sources')
    elif kind == 'placeholder_forecast':
        parameters['dataset_sources']['forecast_experiment_alt_id'] = rolling_da.utils.PLACEHOLDER
    elif kind in ('denoiser_checkpoint', 'diffda_checkpoint'):
        # The forecast decides the model.
        parameters[kind] = {'training_experiment_alt_id': 'exp_model'}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(workflow, 'experiment_alt_id_to_dict', lambda alt_id: parameters)
        experiment = SimpleNamespace(alt_id='exp_tuning')
        if kind != 'ok':
            with pytest.raises(InvalidWorkflow):
                workflow.build(experiment)
            return
        sink = workflow.build(experiment)
    assert sink.name == 'soft_mask_tuning'
    sigma_tasks = [task for task in sink.dependencies if task.name.startswith('sigma_')]
    (kriging,) = [task for task in sink.dependencies if task.name == 'kriging']
    assert [task.name for task in sigma_tasks] == [f'sigma_{index}' for index in range(date_count)]
    assert all(task.dependencies == (kriging,) for task in sigma_tasks)
    assert [task.name for task in kriging.dependencies] == [f'kriging_{index}' for index in range(date_count)]
    assert all(task.dependencies == () for task in kriging.dependencies)


# Ranking -----------------------------------------------------------------------------


@st.composite
def score_tables(draw):
    count = draw(st.integers(1, 8))
    frames = draw(st.integers(1, 6))
    sigmas = draw(st.lists(st.sampled_from([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]), min_size=count, max_size=count, unique=True))
    labels = [soft_mask_tuning.sigma_label(sigma) for sigma in sigmas]
    scores = {
        label: draw(st.lists(st.floats(0.0, 10.0), min_size=frames, max_size=frames)) for label in labels
    }
    return scores, dict(zip(labels, sigmas)), draw(st.integers(1, 5))


@given(score_tables())
def test_the_top_k_list_brackets_the_best_and_ranks_ties_by_sigma(table):
    scores, sigmas, k = table
    ranking = rank_candidates(scores, k, sigmas=sigmas)
    labels = [entry['candidate'] for entry in ranking]
    assert 1 <= len(ranking) <= k and len(set(labels)) == len(labels)
    assert [entry['rank'] for entry in ranking] == list(range(1, len(ranking) + 1))
    means = {label: float(np.mean(values)) for label, values in scores.items()}
    reference = min(scores, key=lambda label: (means[label], sigmas[label]))
    # Tied exactly when the mean difference from the reference is within one standard error.
    for entry in ranking:
        difference = np.asarray(scores[entry['candidate']]) - np.asarray(scores[reference])
        error = difference.std(ddof=1) / math.sqrt(len(difference)) if len(difference) > 1 else 0.0
        assert entry['tied'] == (difference.mean() <= error)
    # Tied candidates come first, by increasing sigma; the first is tied with the reference.
    assert ranking[0]['tied']
    tied = [entry for entry in ranking if entry['tied']]
    assert ranking[:len(tied)] == tied
    assert [entry['sigma'] for entry in tied] == sorted(entry['sigma'] for entry in tied)
    if k >= 3:
        listed = [sigmas[label] for label in labels]
        if any(sigma < sigmas[reference] for sigma in sigmas.values()):
            assert any(sigma < sigmas[reference] for sigma in listed)
        if any(sigma > sigmas[reference] for sigma in sigmas.values()):
            assert any(sigma > sigmas[reference] for sigma in listed)


@given(st.dictionaries(st.text('abc', min_size=1, max_size=3), st.lists(st.floats(0, 5), min_size=3, max_size=3), min_size=1, max_size=6), st.integers(1, 4))
def test_kriging_candidates_rank_by_mean_score(scores, k):
    ranking = rank_candidates(scores, k)
    means = [float(np.mean(scores[entry['candidate']])) for entry in ranking]
    assert means == sorted(means) and len(ranking) == min(k, len(scores))
    assert means[0] == min(float(np.mean(values)) for values in scores.values())


# Per-frame scores ----------------------------------------------------------------------


@given(st.integers(1, 6), st.floats(0.0, 1.0), st.floats(0.05, 0.95), st.integers(0, 2**32))
def test_the_optimal_weight_estimator_recovers_the_blend_weight(channels, distance_scale, weight, seed):
    generator = torch.Generator().manual_seed(seed)
    positions = 40
    prior = torch.randn(positions, channels, generator=generator, dtype=torch.float64)
    known = torch.randn(positions, channels, generator=generator, dtype=torch.float64)
    assume(bool((prior - known).abs().min() > 1e-3))
    # The truth is exactly the blend with this weight in every bin.
    truth = weight * known + (1 - weight) * prior
    distance = torch.rand(positions, generator=generator, dtype=torch.float64) * 3 * distance_scale
    distance[:5] = 0
    sums = optimal_weight_sums(prior, known, truth, distance, torch.rand(positions, generator=generator, dtype=torch.float64) + 0.1, (0.0, 1.0, 2.0, 3.0))
    for numerator, denominator, cell_weight in sums.tolist():
        if denominator > 0:
            assert numerator / denominator == pytest.approx(weight, rel=1e-9)
    # Bin 0 is the observed cells.
    assert sums[0, 2] > 0


@given(observed_frames(), st.integers(0, 2**32))
@settings(deadline=None)  # Kriging time varies with machine load.
def test_kernel_size_1_scores_the_climatology_away_from_observed_cells(frame, seed):
    grid, channels, operator = frame
    generator = torch.Generator().manual_seed(seed)
    climatology = torch.randn(grid.size, channels, generator=generator, dtype=torch.float64)
    truth = torch.randn(grid.size, channels, generator=generator, dtype=torch.float64)
    weights = torch.rand(grid.size, generator=generator, dtype=torch.float64)
    observation = operator(truth[None], 0)[0]
    errors = kriging_frame_errors(
        [KrigingCandidate(1, 1.0, 'linear')], operator, grid, 0, observation, climatology, truth, weights,
    )
    # Away from observed cells the known field is the climatology; observed cells are exact.
    observed = torch.zeros(grid.size, channels, dtype=torch.bool)
    for source in operator.sources:
        observed[source.spatial_indices[0][:, None], source.channel_indices[None]] = True
    distance = conditioning.channel_distances(operator, grid, 0, channels)
    coincident = (distance == 0) & ~observed
    assume(not coincident.any())  # Cells at a pole coincide with observed ones.
    expected = (weights[:, None] * (climatology - truth).square() * ~observed).sum(dim=0)
    assert torch.allclose(errors[1], expected, atol=1e-9)
    assert torch.allclose(errors[0], (weights[:, None] * (climatology - truth).square()).sum(dim=0))


@given(st.integers(1, 3), st.integers(0, 2**32), st.floats(0.0, 3.0))
def test_the_hard_mask_blend_replaces_observed_cells_only(channels, seed, kernel_radius):
    generator = torch.Generator().manual_seed(seed)
    distance = torch.rand(30, channels, generator=generator, dtype=torch.float64) * 4
    distance[torch.rand(30, channels, generator=generator) < 0.3] = 0
    known = torch.randn(30, channels, generator=generator, dtype=torch.float64)
    prior = torch.randn(30, channels, generator=generator, dtype=torch.float64)
    kernel_size = 2 * int(kernel_radius) + 1
    blended = soft_mask_tuning.blend(conditioning.mask_from_distance(distance, 0, kernel_size), known, prior)
    assert torch.equal(blended, torch.where(distance == 0, known, prior))


def frame_inputs(seed, height=3, width=4, channels=3):
    generator = torch.Generator().manual_seed(seed)
    autoencoder = LinearAutoencoder(channels, seed)
    truth = torch.randn(height * width, channels, generator=generator, dtype=torch.float64)
    mean = torch.randn(channels, generator=generator, dtype=torch.float64)
    std = torch.rand(channels, generator=generator, dtype=torch.float64) + 0.5
    truth_latent = ((autoencoder.encode(truth[None], None)[0] - mean) / std).reshape(height, width, channels)
    forecast = torch.randn(height, width, channels, generator=generator, dtype=torch.float64)
    return autoencoder, truth, truth_latent, forecast, mean, std


@given(st.integers(0, 2**32), st.lists(st.floats(0.0, 4.0), min_size=1, max_size=4, unique=True))
def test_a_perfect_known_field_everywhere_scores_zero_for_every_sigma(seed, sigmas):
    autoencoder, truth, truth_latent, forecast, mean, std = frame_inputs(seed)
    distances = torch.zeros_like(truth)  # Every cell observed.
    weights = torch.ones(len(truth), dtype=torch.float64)
    date, context = torch.zeros(4, dtype=torch.int64), torch.zeros(len(truth), 1, dtype=torch.float64)
    prior, latent, count, physical = sigma_frame_errors(
        sigmas, autoencoder, forecast, truth_latent, mean, std, date, context,
        truth, distances, 3, truth, weights,
    )
    assert count == truth_latent.numel()
    expected_prior = autoencoder.decode((forecast.reshape(-1, truth.shape[1]) * std + mean)[None], None)[0]
    assert torch.allclose(prior, expected_prior)
    # The no-blend baseline scores the forecast; every blend recovers the truth.
    assert latent[0] == pytest.approx(float((forecast - truth_latent).square().sum()), rel=1e-9)
    assert torch.allclose(latent[1:], torch.zeros_like(latent[1:]), atol=1e-12)
    assert torch.allclose(physical[1:], torch.zeros_like(physical[1:]), atol=1e-12)


# Per-date passes: exact resume ----------------------------------------------------------


class Climatology:
    def __init__(self, fields, dates):
        self.fields = {tuple(date.tolist()): field for date, field in zip(dates, fields)}

    def frame(self, date):
        return self.fields[tuple(date)]


def synthetic_setup(seed, frame_count=6, stride=2):
    height, width, channels = 3, 4, 3
    generator = torch.Generator().manual_seed(seed)
    dates = six_hourly_dates(frame_count)
    latitudes, longitudes = torch.tensor([-45.0, 0.0, 45.0]), torch.tensor([0.0, 90.0, 180.0, 270.0])
    operator = ObservationOperator((
        ObservationSource(name='station', spatial_indices=(torch.tensor([0, 5, 7]),),
                          channel_indices=torch.tensor([0, 1]), variance=0.1),
        ObservationSource(name='satellite', spatial_indices=tuple(torch.tensor([frame % 12, (frame + 3) % 12]) for frame in range(frame_count)),
                          channel_indices=torch.tensor([2]), variance=0.2, frame_dependent=True),
    ))
    tuning = TuningConfig(
        first_datetimes=('2021-01-01T00:00:00Z',), frame_stride=stride, kernel_sizes=(1, 3),
        kriging_ranges=(1.0,), kriging_drifts=('constant', 'linear'), sigmas=(0.0, 1.0, 2.0),
        distance_bins=(0.0, 1.0, 2.0), top_k=3,
    )
    frames = tuning.scored_frames(frame_count)
    states = torch.randn(frame_count, height * width, channels, generator=generator)
    climatology = Climatology(torch.randn(frame_count, height * width, channels, generator=generator), dates)
    parameters = {'soft_mask_tuning': {'seed': seed}}
    setup = SimpleNamespace(
        config=None, tuning=tuning,
        inference=SimpleNamespace(first_datetime='2021-01-01T00:00:00Z', first_date=(2021, 1, 1, 0)),
        seeds=SimpleNamespace(rng_seed=seed, start=2021010100),
        data=SimpleNamespace(
            dates=dates, latitudes=latitudes, longitudes=longitudes, climatology=climatology,
            physical_grid_shape=(height, width), physical_channel_count=channels,
            latent_mean=torch.zeros(channels), latent_effective_std=torch.ones(channels),
        ),
        operator=operator, frames=frames, experiment_parameters=parameters,
    )
    scored = list(frames)
    physical = PhysicalFrames(
        states[scored].reshape(len(scored), height, width, channels).permute(0, 3, 1, 2),
        torch.zeros(len(scored), 1, height, width), dates[scored],
    )
    autoencoder = LinearAutoencoder(channels, seed).float()
    truth_latent = autoencoder.encode(states[scored], None).reshape(len(scored), height, width, channels)
    latent = LatentFrames(truth_latent, dates[scored])
    forecasts = torch.randn(len(scored), height, width, channels, generator=generator)
    return setup, parameters, physical, latent, autoencoder, forecasts


def run_pass(stage, setup, physical, latent, autoencoder, forecasts, output_dir, interrupt=(), resume=False):
    policy = CheckpointPolicy(checkpoint_every=None, interrupt=InterruptAt(interrupt), seconds_until_stop=lambda: None)
    modules = {'physical': PhysicalDataModule(physical)}
    if stage == 'kriging':
        module = soft_mask_tuning.KrigingPass(setup, output_dir, policy, data_modules=modules)
    else:
        modules['latent'] = PhysicalDataModule(latent)
        module = soft_mask_tuning.SigmaPass(
            setup, output_dir, KrigingCandidate(3, 1.0, 'linear'), policy,
            autoencoder=autoencoder, forecasts=forecasts, data_modules=modules,
        )
    make_trainer(output_dir).validate(module, ckpt_path=soft_mask_tuning.resume_path(module) if resume else None)
    return module


@TRAINER
@given(st.sampled_from(['kriging', 'sigma']), st.sets(st.integers(0, 1), max_size=2), st.integers(0, 2**32))
def test_a_pass_preempted_after_any_frame_resumes_to_the_same_outputs(tmp_path_factory, stage, interrupts, seed):
    setup, parameters, physical, latent, autoencoder, forecasts = synthetic_setup(seed)
    whole = tmp_path_factory.mktemp('whole')
    run_pass(stage, setup, physical, latent, autoencoder, forecasts, whole)
    resumed = tmp_path_factory.mktemp('resumed')
    remaining = set(interrupts)
    preemptions = 0
    while True:
        try:
            # The task's own resume rule.
            run_pass(stage, setup, physical, latent, autoencoder, forecasts, resumed, interrupt=remaining, resume=True)
            break
        except TaskPreempted:
            preemptions += 1
            remaining = {boundary for boundary in remaining if boundary > min(remaining)}
    assert preemptions == len(interrupts)
    names = [soft_mask_tuning.KRIGING_SCORES] if stage == 'kriging' else [
        soft_mask_tuning.SIGMA_SCORES, soft_mask_tuning.SIGMA_PHYSICAL, soft_mask_tuning.OPTIMAL_WEIGHTS,
    ]
    for name in [*names, soft_mask_tuning.CHANNEL_SOURCES]:
        assert (whole/name).read_text() == (resumed/name).read_text()


# Sinks --------------------------------------------------------------------------------


@given(st.integers(0, 2**32), st.permutations([0, 1, 2]), st.booleans())
@settings(deadline=None)
def test_sinks_do_not_depend_on_how_dates_are_split_or_ordered(tmp_path_factory, seed, order, merged):
    rng = np.random.default_rng(seed)
    tuning = soft_mask_tuning.tuning_config({'soft_mask_tuning': {
        **TUNING_GROUP, 'tuning_first_datetimes': '2020-01-21T00:00:00Z,2020-03-21T00:00:00Z,2020-06-21T00:00:00Z',
    }})
    sources = {'station': [0, 1], 'satellite': [2]}
    labels = [soft_mask_tuning.CLIMATOLOGY] + [candidate.label for candidate in tuning.candidates]
    kriging_rows, sigma_rows, physical_rows, optimal_rows = [], [], [], []
    sigma_labels = [soft_mask_tuning.NO_BLEND, soft_mask_tuning.HARD_MASK] + [soft_mask_tuning.sigma_label(s) for s in tuning.sigmas]
    for date in tuning.first_datetimes:
        for frame in (0, 8):
            for label in labels:
                for channel in range(3):
                    kriging_rows.append({'first_datetime': date, 'frame': frame, 'candidate': label, 'kernel_size': None,
                                         'kriging_range': None, 'kriging_drift': None, 'channel': channel,
                                         'squared_error': float(rng.random()), 'weight': 2.0})
            for label in sigma_labels:
                sigma_rows.append({'first_datetime': date, 'frame': frame, 'candidate': label, 'sigma': None,
                                   'squared_error': float(rng.random()), 'count': 10.0})
                for channel in range(3):
                    physical_rows.append({'first_datetime': date, 'frame': frame, 'candidate': label, 'sigma': None,
                                          'channel': channel, 'squared_error': float(rng.random()), 'weight': 2.0})
            for source in sources:
                optimal_rows.append({'first_datetime': date, 'frame': frame, 'source': source, 'bin_low': 0.0,
                                     'bin_high': 0.0, 'numerator': float(rng.random()), 'denominator': 1.0, 'weight': 1.0})
    tables = {
        'kriging': (soft_mask_tuning.KRIGING_SCORES, polars.DataFrame(kriging_rows, schema=soft_mask_tuning.KRIGING_SCHEMA)),
        'sigma': (soft_mask_tuning.SIGMA_SCORES, polars.DataFrame(sigma_rows, schema=soft_mask_tuning.SIGMA_SCHEMA)),
        'physical': (soft_mask_tuning.SIGMA_PHYSICAL, polars.DataFrame(physical_rows, schema=soft_mask_tuning.SIGMA_PHYSICAL_SCHEMA)),
        'optimal': (soft_mask_tuning.OPTIMAL_WEIGHTS, polars.DataFrame(optimal_rows, schema=soft_mask_tuning.OPTIMAL_SCHEMA)),
    }
    parameters = {'soft_mask_tuning': {**TUNING_GROUP, 'tuning_first_datetimes': ','.join(tuning.first_datetimes)},
                  'dataset_sources': {'forecast_experiment_alt_id': 'exp_forecast'}}

    def run(split):
        root = tmp_path_factory.mktemp('sinks')
        dirs = {'kriging': {}, 'sigma': {}}
        for index, dates in enumerate(split):
            for prefix, names in (('kriging', ['kriging']), ('sigma', ['sigma', 'physical', 'optimal'])):
                directory = root/f'{prefix}_{index}'
                directory.mkdir()
                for name in names:
                    filename, table = tables[name]
                    table.filter(polars.col('first_datetime').is_in(dates)).sample(fraction=1.0, shuffle=True, seed=seed).write_csv(directory/filename)
                (directory/soft_mask_tuning.CHANNEL_SOURCES).write_text(json.dumps(sources))
                dirs[prefix][f'{prefix}_{index}'] = directory
        experiment = SimpleNamespace(alt_id='exp_tuning')
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(rolling_da.utils, 'experiment_alt_id_to_dict', lambda alt_id: parameters)
            soft_mask_tuning.kriging_sink(SimpleNamespace(experiment=experiment, name='kriging', output_dir=root/'kriging', dependency_dirs=dirs['kriging']))
            soft_mask_tuning.sigma_sink(SimpleNamespace(experiment=experiment, name='soft_mask_tuning', output_dir=root/'result',
                                                        dependency_dirs={**dirs['sigma'], 'kriging': root/'kriging'}))
        return (
            json.loads((root/'kriging'/soft_mask_tuning.KRIGING_RESULT).read_text()),
            json.loads((root/'result'/soft_mask_tuning.RESULT).read_text()),
        )

    dates = [tuning.first_datetimes[index] for index in order]
    split = [dates] if merged else [[date] for date in dates]
    one_by_one = run([[date] for date in tuning.first_datetimes])
    other = run(split)
    assert _rounded(other) == _rounded(one_by_one)


def _rounded(value):
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return value
