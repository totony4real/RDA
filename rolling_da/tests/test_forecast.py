"""Properties of step 10: forecast strategies, the Forecast method and its store."""
import copy
import random
import shutil
from pathlib import Path

import h5py
import numpy as np
import polars
import pytest
import torch
import torch.nn as nn
import zarr
from hypothesis import assume, example, given, strategies as st

import rolling_da.utils
from rolling_da import forecasting
from rolling_da.assimilation import AssimilationModels, CheckpointPolicy, checkpoint_path, resume_checkpoint
from rolling_da.cobalt import TaskPreempted
from rolling_da.forecast import (
    FORECAST_STORE,
    RESIDUAL_STATISTICS,
    Forecast,
    finish_forecast,
    forecast_setup,
    prepare_store,
    split_chunks,
)
from rolling_da.prob_path import ElucidatedSchedule, configure_diffusion_frames
from rolling_da.tests.strategies import (
    AUTOENCODER_ALT_ID,
    DATE_COUNT,
    DENOISER_ALT_ID,
    LATENT_CHANNELS,
    MULTIPROCESS,
    TRAINER,
    SyntheticExperiment,
    mmps_groups,
    soft_mask_groups,
    synthetic_date,
    write_synthetic_sources,
)
from rolling_da.tests.test_checkpointing import InterruptAt
from rolling_da.tests.test_filtering import make_trainer


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    return write_synthetic_sources(tmp_path_factory.mktemp('sources'))


class Shrink(nn.Module):
    def __init__(self, prob_path):
        super().__init__()
        self.prob_path = prob_path
        self.anchor = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, x, noise_level, date=None):
        scale = noise_level.reshape(*noise_level.shape, *(1,) * (x.ndim - noise_level.ndim))
        return x / (1 + scale) + 0.05 * date[..., 3:4, None, None].to(x) / 24 + self.anchor


PROB_PATH = ElucidatedSchedule(sigma_min=0.1, sigma_max=1.0, rho=1.0)


@st.composite
def forecast_cases(draw, strategies=('rolling', 'sliding_window', 'full_trajectory')):
    strategy = draw(st.sampled_from(strategies))
    frame_count = draw(st.integers(2, 4))
    if strategy == 'rolling':
        context = draw(st.integers(1, frame_count - 1))
    else:
        context = draw(st.integers(1, frame_count - 1))
    lead = draw(st.integers(1, 4))
    first = draw(st.integers(context - 1 + 1, 20))
    count = draw(st.integers(1, 4))
    return {
        'strategy': strategy,
        'frame_count': frame_count,
        'context': context,
        'lead': lead,
        'first': first,
        'last': first + count - 1,
        'members': draw(st.integers(1, 3)),
        'batch': draw(st.integers(1, 3)),
        'steps': draw(st.integers(frame_count, frame_count + 3)),
        'seed': draw(st.integers(0, 2**32)),
        'overlap': draw(st.sampled_from([0.0, 0.5])),
        'conditioning': draw(st.sampled_from(['mmps', 'soft_mask'])),
        'mmps': draw(mmps_groups),
        'soft_mask': draw(soft_mask_groups),
    }


def experiment_for(case):
    frames = {'dataset_window': {
        'frame_count': case['frame_count'], 'window_stride': 1,
        'train_start': synthetic_date(0).isoformat(), 'train_end': synthetic_date(12).isoformat(),
    }}
    if case['strategy'] == 'rolling':
        frames['rolling_diffusion_frames'] = {
            'clean_frame_frac': (case['context'] + 0.5) / case['frame_count'], 'noise_clean_frames': False,
        }
    parameters = {
        'forecast': {
            'forecast_strategy': case['strategy'],
            'first_datetime': synthetic_date(case['first']).isoformat(),
            'last_datetime': synthetic_date(case['last']).isoformat(),
            'inference_frame_count': case['lead'] + 1,
            'ensemble_size': case['members'],
            'forecast_context_frames': case['context'],
            'initial_state_noise_scale': 1e-3 ** 0.5,
            'batch_size': case['batch'],
            'window_sampling_steps': float(case['steps']),
            'rng_seed': case['seed'],
        },
        case['conditioning']: copy.deepcopy(case[case['conditioning']]),
        'reanalysis': {'blanket_overlap_frac': case['overlap']},
        'sampler_euler': {'sampler_name': 'euler'},
        'trainer': {'precision': '32-true'},
        'dataset_sources': {
            f'{name}_dataset_alt_id': name
            for name in ('physical_era5', 'physical_statistics', 'latent_era5', 'latent_statistics')
        },
        'denoiser_checkpoint': {'training_experiment_alt_id': DENOISER_ALT_ID, 'training_checkpoint': 'last'},
        'autoencoder_checkpoint': {'training_experiment_alt_id': AUTOENCODER_ALT_ID, 'training_checkpoint': 'best'},
    }
    denoiser_parameters = {
        **frames,
        'prob_path_elucidated': {'sigma_min': 0.1, 'sigma_max': 1.0, 'rho': 1.0},
        'denoiser': {'in_channels': LATENT_CHANNELS},
        'autoencoder_checkpoint': {'training_experiment_alt_id': AUTOENCODER_ALT_ID},
        'dataset_sources': {'latent_statistics_dataset_alt_id': 'latent_statistics'},
    }
    autoencoder_parameters = {'autoencoder': {
        'in_channels': 71, 'autoencoder_context_channels': 5,
        'autoencoder_latent_channels': LATENT_CHANNELS, 'autoencoder_latent_noise_level': 0.0,
    }}
    return SyntheticExperiment(parameters, denoiser_parameters, autoencoder_parameters)


class Run:
    """One forecast experiment on synthetic sources, with lookups patched.

    Parameters
    ----------
    sources : SyntheticSources
        Synthetic dataset paths.
    case : mapping
        Forecast test case.
    run_dir : str or path-like
        Directory for workflow outputs.
    latent_path : str or path-like or None, optional
        Override for the latent dataset path.
    """

    def __init__(self, sources, case, run_dir, latent_path=None):
        self.case = case
        self.run_dir = Path(run_dir)
        self.experiment = experiment_for(case)
        paths = dict(sources.paths)
        if latent_path is not None:
            paths['latent_era5'] = latent_path
        self.paths = paths

    def __enter__(self):
        self.monkeypatch = pytest.MonkeyPatch()
        self.monkeypatch.setattr(rolling_da.utils, 'experiment_alt_id_to_dict', self.experiment.by_alt_id)
        self.monkeypatch.setattr(rolling_da.utils, 'saved_dataset_file_path', self.paths.__getitem__)
        self.setup = forecast_setup('exp_assimilation', self.run_dir)
        return self

    def __exit__(self, *exc):
        self.monkeypatch.undo()

    def module(self, output_dir, chunks, policy=None):
        prepare_store(self.setup)
        frames = configure_diffusion_frames(self.experiment.denoiser_parameters)
        models = AssimilationModels(
            denoiser=Shrink(PROB_PATH), prob_path=PROB_PATH, diffusion_frames=frames, autoencoder=None,
        )
        config = self.setup.config
        conditioning = (
            None if self.case['strategy'] == 'rolling'
            else forecasting.configure_context_conditioning(
                config.parameters, self.setup.forecast_config.context_variance,
            )
        )
        return Forecast(
            models, self.setup.data, self.setup.forecast_config, conditioning, config.parameters,
            output_dir, self.setup.store_path, chunks,
            blanket_overlap_frac=self.setup.blanket_overlap_frac, checkpoint_policy=policy,
        )

    def run_part(self, chunks, name, policy=None, devices=1):
        """Run one part, resuming after every preemption.

        Parameters
        ----------
        chunks : tuple of int
            Half-open range of assigned chunk indices.
        name : str
            Task output directory name.
        policy : CheckpointPolicy or None, optional
            Checkpoint policy.
        devices : int, optional
            Number of trainer devices.

        Returns
        -------
        int
            Number of runs, including preempted attempts.
        """
        output_dir = self.run_dir/name
        runs = 0
        while True:
            module = self.module(output_dir, chunks, policy)
            runs += 1
            trainer = make_trainer(output_dir, devices=devices, strategy='ddp_spawn' if devices > 1 else 'auto')
            try:
                trainer.validate(module, ckpt_path=resume_checkpoint(
                    output_dir, module.parameters_config, scope=module.checkpoint_scope,
                ))
                return runs
            except TaskPreempted:
                pass
            except Exception as exc:
                if 'TaskPreempted' not in repr(exc):
                    raise

    def run_all(self, task_count=1, order=None, policy=None, devices=1):
        splits = split_chunks(len(self.setup.data.init_indices), self.case['batch'], task_count)
        for index in order or range(len(splits)):
            self.run_part(splits[index], f'forecast_part_{index:03d}', policy, devices)

    def store(self):
        group = zarr.open_group(self.setup.store_path, mode='r')
        return {name: group[name][:] for name in ('forecasts', 'squared_error', 'written', 'init_dates')}


def assert_stores_equal(left, right, names=('forecasts', 'squared_error', 'written', 'init_dates')):
    for name in names:
        assert np.array_equal(left[name], right[name], equal_nan=True), name


def valid(case):
    """Check whether a case fits the 48 synthetic dates.

    Parameters
    ----------
    case : mapping
        Forecast test case.

    Returns
    -------
    bool
        Whether the case is valid.
    """
    if case['last'] + case['lead'] >= DATE_COUNT:
        return False
    if case['strategy'] == 'rolling' and int(case['steps'] / (case['frame_count'] - case['context'])) < 1:
        return False
    return True


# The method ----------------------------------------------------------------------


@TRAINER
@given(forecast_cases(), st.data())
def test_forecasts_do_not_depend_on_batching_or_sharding(sources, tmp_path_factory, case, data):
    assume(valid(case))
    with Run(sources, case, tmp_path_factory.mktemp('single')) as single:
        single.run_all()
        reference = single.store()
        assert reference['written'].all()
    other = {**case, 'batch': data.draw(st.integers(1, 3), label='other batch size')}
    with Run(sources, other, tmp_path_factory.mktemp('sharded')) as sharded:
        chunks = -(-len(sharded.setup.data.init_indices) // other['batch'])
        tasks = data.draw(st.integers(1, chunks), label='tasks')
        order = data.draw(st.permutations(range(tasks)), label='order')
        sharded.run_all(tasks, order)
        assert_stores_equal(reference, sharded.store())


@TRAINER
@given(forecast_cases(), st.data())
def test_tasks_writing_disjoint_slices_in_any_order_with_reruns_match_one_task(sources, tmp_path_factory, case, data):
    assume(valid(case))
    with Run(sources, case, tmp_path_factory.mktemp('single')) as single:
        single.run_all()
        reference = single.store()
    with Run(sources, case, tmp_path_factory.mktemp('parts')) as parts:
        chunks = -(-len(parts.setup.data.init_indices) // case['batch'])
        tasks = data.draw(st.integers(1, chunks), label='tasks')
        splits = split_chunks(len(parts.setup.data.init_indices), case['batch'], tasks)
        order = list(data.draw(st.permutations(range(tasks)), label='order'))
        reruns = data.draw(st.lists(st.sampled_from(range(tasks)), max_size=2), label='reruns')
        for index in order + reruns:
            # A rerun starts over: its task directory is removed, as a rerun would.
            shutil.rmtree(parts.run_dir/f'forecast_part_{index:03d}', ignore_errors=True)
            parts.run_part(splits[index], f'forecast_part_{index:03d}')
        assert_stores_equal(reference, parts.store())


@TRAINER
@given(forecast_cases(), st.data())
def test_a_forecast_resumes_exactly(sources, tmp_path_factory, case, data):
    assume(valid(case))
    with Run(sources, case, tmp_path_factory.mktemp('reference')) as reference:
        reference.run_all()
        expected = reference.store()
    stops = data.draw(st.sets(st.integers(0, 12), max_size=4), label='stops')
    with Run(sources, case, tmp_path_factory.mktemp('resumed')) as resumed:
        resumed.run_all(policy=CheckpointPolicy(interrupt=InterruptAt(stops)))
        assert_stores_equal(expected, resumed.store())
        assert not checkpoint_path(resumed.run_dir/'forecast_part_000').parent.exists()


@TRAINER
@given(forecast_cases(), st.data())
def test_a_checkpoint_resumes_only_the_chunks_it_was_saved_for(sources, tmp_path_factory, case, data):
    assume(valid(case))
    with Run(sources, case, tmp_path_factory.mktemp('scope')) as run:
        chunk_count = -(-len(run.setup.data.init_indices) // case['batch'])
        first = data.draw(st.integers(0, chunk_count - 1), label='first')
        last = data.draw(st.integers(first + 1, chunk_count), label='last')
        output_dir = run.run_dir/'forecast_part_000'
        module = run.module(output_dir, (first, last), CheckpointPolicy(interrupt=InterruptAt({0})))
        try:
            make_trainer(output_dir).validate(module)
        except TaskPreempted:
            pass
        except Exception as exc:
            if 'TaskPreempted' not in repr(exc):
                raise
        # A task with a single boundary finishes without saving.
        assume(checkpoint_path(output_dir).is_file())
        parameters = module.parameters_config
        assert resume_checkpoint(output_dir, parameters, scope=module.checkpoint_scope) == checkpoint_path(output_dir)
        other = data.draw(
            st.tuples(st.integers(0, chunk_count), st.integers(0, chunk_count)).filter(lambda c: list(c) != [first, last]),
            label='other chunks',
        )
        for scope in ({'chunks': list(other)}, None):
            with pytest.raises(ValueError, match='was saved for'):
                resume_checkpoint(output_dir, parameters, scope=scope)


@TRAINER
@given(forecast_cases(), st.integers(1, 5))
def test_forecasts_are_causal(sources, tmp_path_factory, case, shift):
    case = {**case, 'last': case['first']}
    assume(valid(case))
    with Run(sources, case, tmp_path_factory.mktemp('truth')) as truth:
        truth.run_all()
        expected = truth.store()
        init_index = truth.setup.data.init_indices[0]
    directory = tmp_path_factory.mktemp('perturbed')
    perturbed_path = directory/'latents.h5'
    shutil.copy(sources.paths['latent_era5'], perturbed_path)
    with h5py.File(perturbed_path, 'r+') as dataset:
        latents = dataset['latents'][:]
        latents[init_index + 1:] += shift
        dataset['latents'][:] = latents
    with Run(sources, case, directory/'run', latent_path=perturbed_path) as perturbed:
        perturbed.run_all()
        assert np.array_equal(expected['forecasts'], perturbed.store()['forecasts'])


@TRAINER
@given(forecast_cases())
def test_a_single_forecast_writes_the_output_contract(sources, tmp_path_factory, case):
    case = {**case, 'last': case['first']}
    assume(valid(case))
    with Run(sources, case, tmp_path_factory.mktemp('single')) as run:
        run.run_all()
        output_dir = run.run_dir/'forecast'
        finish_forecast(run.setup, output_dir)
        store = run.store()
        trajectories = torch.load(output_dir/'trajectories.pt', weights_only=True)
        assert torch.equal(trajectories['member_ids'], torch.arange(case['members']))
        assert torch.equal(trajectories['analyses'], torch.as_tensor(store['forecasts'][0]))
        timestamps = torch.load(output_dir/'timestamps.pt', weights_only=True)
        expected = [list(synthetic_date(case['first'] + lead).timetuple()[:4]) for lead in range(1, case['lead'] + 1)]
        assert timestamps.tolist() == expected
        assert not (output_dir/'station_mask.pt').exists() and not (output_dir/'satellite_mask.pt').exists()
        metrics = polars.read_csv(output_dir/'metrics.csv')
        assert metrics['lead_frame'].to_list() == list(range(1, case['lead'] + 1))


@TRAINER
@given(forecast_cases())
def test_residual_statistics_use_lead_one_over_the_training_period(sources, tmp_path_factory, case):
    assume(valid(case))
    with Run(sources, case, tmp_path_factory.mktemp('residuals')) as run:
        run.run_all()
        output_dir = run.run_dir/'forecast'
        finish_forecast(run.setup, output_dir)
        data = run.setup.data
        forecasts = torch.as_tensor(run.store()['forecasts'], dtype=torch.float64)
        residuals = []
        with h5py.File(data.latent_path) as dataset:
            for position, init_index in enumerate(data.init_indices):
                if init_index + 1 > 12:  # train_end is date 12.
                    continue
                truth = (torch.as_tensor(dataset['latents'][init_index + 1]) - data.latent_mean) / data.latent_effective_std
                residuals.append((truth.reshape(16, 32, -1) - forecasts[position, :, 0]).reshape(-1, truth.shape[-1]))
        path = output_dir/RESIDUAL_STATISTICS
        if not residuals:
            assert not path.exists()
            return
        residual = torch.cat(residuals)
        statistics = polars.read_csv(path)
        assert np.allclose(statistics['mean'], residual.mean(0).numpy(), atol=1e-5)
        assert np.allclose(statistics['std'], residual.std(0, unbiased=False).numpy(), atol=1e-5)


@given(st.sampled_from(['rolling', 'sliding_window', 'full_trajectory']), st.sampled_from(['uniform', 'rolling', 'erdm']))
def test_each_strategy_refuses_a_model_with_the_wrong_frames_type(sources, tmp_path_factory, strategy, kind):
    case = {
        'strategy': strategy, 'frame_count': 3, 'context': 1, 'lead': 2, 'first': 4, 'last': 4,
        'members': 1, 'batch': 1, 'steps': 4, 'seed': 0, 'overlap': 0.5, 'conditioning': 'mmps',
        'mmps': {'mmps_coefficient': 1.0, 'mmps_clip': 0.0, 'mmps_tweedie_covariance': False, 'mmps_iterations': 1},
        'soft_mask': {},
    }
    experiment = experiment_for(case)
    denoiser = experiment.denoiser_parameters
    denoiser.pop('rolling_diffusion_frames', None)
    if kind != 'uniform':
        denoiser['rolling_diffusion_frames'] = {'clean_frame_frac': 0.5, 'noise_clean_frames': False}
    if kind == 'erdm':
        denoiser['diffusion_frames_erdm'] = {'p_mean': 0.0, 'p_std': 1.0, 'noise_alpha': 0.0}
    run = Run(sources, case, tmp_path_factory.mktemp("frames"))
    run.experiment = experiment
    matches = (strategy == 'rolling') == (kind != 'uniform')
    if matches:
        with run:
            pass
        return
    with pytest.raises(ValueError) as error:
        with run:
            pass
    message = str(error.value)
    required = forecasting.STRATEGIES[strategy].__name__
    actual = {'uniform': 'UniformDiffusionFrames', 'rolling': 'RollingDiffusionFrames', 'erdm': 'ERDMDiffusionFrames'}[kind]
    assert strategy in message and required in message and actual in message


# The strategies as a library ---------------------------------------------------------


def library_model(frame_count, clean=None):
    if clean is None:
        frames = forecasting.STRATEGIES['sliding_window'](frame_count)
    else:
        frames = forecasting.STRATEGIES['rolling'](frame_count, clean)
    return forecasting.ForecastModel(Shrink(PROB_PATH), PROB_PATH, frames, forecasting.rolling_da.prob_path.euler_step)


def library_dates(count):
    return torch.tensor([list(synthetic_date(index).timetuple()[:4]) for index in range(count)])[None]


@given(st.integers(2, 5), st.data(), st.integers(1, 7), st.integers(1, 3), soft_mask_groups, st.integers(0, 2**32))
def test_each_sliding_window_adds_its_new_frames_and_keeps_its_context(frame_count, data, lead, steps, group, seed):
    context_count = data.draw(st.integers(1, frame_count - 1))
    model = library_model(frame_count)
    context = torch.randn(2, context_count, 16, 32, 3, generator=torch.Generator().manual_seed(seed))
    conditioning = forecasting.ContextConditioning('soft_mask', resample_count=group['soft_mask_resample_count'])
    windows, known = [], []
    original = model.diffusion_frames.sample_window

    def spy(*args, conditioning, **kwargs):
        window = original(*args, conditioning=conditioning, **kwargs)
        windows.append(window)
        known.append(conditioning.known[:, :context_count])
        return window

    model.diffusion_frames.sample_window = spy
    lengths = []
    generators = [torch.Generator().manual_seed(seed + index) for index in range(2)]
    forecast = forecasting.sliding_window_forecast(
        model, context, library_dates(40).expand(2, -1, -1), lead, generators,
        sampling_steps=steps, conditioning=conditioning,
        on_step=lambda step, state: lengths.append(state['generated'].shape[1]),
    )
    new = frame_count - context_count
    assert lengths == [new * (index + 1) for index in range(len(lengths))]
    assert forecast.shape == (2, lead, 16, 32, 3)
    # With the soft mask the context frames are held exactly.
    for window, values in zip(windows, known):
        assert torch.equal(window[:, :context_count], values)
    assert torch.equal(known[0], context)


@given(st.integers(2, 4), st.data(), st.integers(1, 6), st.integers(1, 4), st.sampled_from([0.0, 0.5]), st.integers(0, 2**32))
def test_a_full_trajectory_forecast_keeps_its_context_and_its_lead(frame_count, data, lead, steps, overlap, seed):
    context_count = data.draw(st.integers(1, frame_count - 1))
    model = library_model(frame_count)
    context = torch.randn(1, context_count, 16, 32, 3, generator=torch.Generator().manual_seed(seed))
    trajectories = []
    original = model.diffusion_frames.sample_trajectory

    def spy(*args, **kwargs):
        trajectories.append(original(*args, **kwargs))
        return trajectories[-1]

    model.diffusion_frames.sample_trajectory = spy
    padded, _ = forecasting.full_trajectory_geometry(context_count, lead, frame_count, overlap)
    forecast = forecasting.full_trajectory_forecast(
        model, context, library_dates(padded), lead, torch.Generator().manual_seed(seed),
        sampling_steps=steps, blanket_overlap_frac=overlap,
        conditioning=forecasting.ContextConditioning('soft_mask'),
    )
    assert forecast.shape == (1, lead, 16, 32, 3)
    assert torch.equal(trajectories[0][:, :context_count], context)
    assert torch.equal(forecast, trajectories[0][:, context_count:context_count + lead])


# Across processes ------------------------------------------------------------------


@pytest.mark.slow
@MULTIPROCESS
@given(forecast_cases(strategies=('sliding_window', 'full_trajectory', 'rolling')), st.sampled_from([2, 3]))
def test_forecasts_do_not_depend_on_the_process_count(sources, tmp_path_factory, case, devices):
    case = {**case, 'last': min(case['last'], case['first'] + 1)}
    assume(valid(case))
    with Run(sources, case, tmp_path_factory.mktemp('one')) as one:
        one.run_all()
        expected = one.store()
    with Run(sources, case, tmp_path_factory.mktemp('many')) as many:
        many.run_all(devices=devices)
        assert_stores_equal(expected, many.store(), names=('forecasts', 'written'))


# The workflow ------------------------------------------------------------------------


@given(forecast_cases(), st.data())
def test_the_workflow_creates_the_store_and_splits_tasks_along_chunks(sources, tmp_path_factory, case, data):
    from types import SimpleNamespace

    import rolling_da.workflows.forecast as workflow
    from rolling_da.cobalt import InvalidWorkflow

    assume(valid(case))
    run_dir = tmp_path_factory.mktemp('workflow')
    with Run(sources, case, run_dir) as run:
        run.monkeypatch.setattr(rolling_da.utils, 'RUN_DIR', run_dir)
        chunks = -(-len(run.setup.data.init_indices) // case['batch'])
        tasks = data.draw(st.integers(0, chunks + 1), label='tasks')
        experiment = SimpleNamespace(alt_id='exp_assimilation')
        if not 1 <= tasks <= chunks:
            with pytest.raises(InvalidWorkflow, match='forecast-tasks'):
                workflow.build(experiment, forecast_tasks=tasks)
            return
        sink = workflow.build(experiment, forecast_tasks=tasks)
        assert sink.name == 'forecast'
        assert [part.name for part in sink.dependencies] == [f'forecast_part_{index:03d}' for index in range(tasks)]
        covered = [part.function.keywords['chunks'] for part in sink.dependencies]
        assert covered[0][0] == 0 and covered[-1][1] == chunks
        assert all(left[1] == right[0] for left, right in zip(covered, covered[1:]))
        group = zarr.open_group(run_dir/'exp_assimilation'/'forecast'/FORECAST_STORE, mode='r')
        assert group['forecasts'].shape[:3] == (len(run.setup.data.init_indices), case['members'], case['lead'])
        assert not group['written'][:].any()
        # Rebuilding, as workers do, accepts the existing store.
        workflow.build(experiment, forecast_tasks=tasks)


@TRAINER
@given(forecast_cases())
def test_every_strategy_starts_from_the_context_noised_per_example(sources, tmp_path_factory, case):
    """Check that each strategy receives independently noised true context.

    Parameters
    ----------
    sources : SyntheticSources
        Synthetic dataset paths.
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory fixture.
    case : mapping
        Generated forecast case.
    """
    import datetime

    import rolling_da.forecast
    from rolling_da.assimilation import noised_initial_state, start_key, stream_seed

    assume(valid(case))
    noised, received = [], []

    def record_noise(frames, scale, seed):
        result = noised_initial_state(frames, scale, seed)
        noised.append((frames.cpu(), scale, seed, result.cpu()))
        return result

    def record_context(strategy):
        def wrapped(model, context, *args, **kwargs):
            received.extend(context.cpu())
            return strategy(model, context, *args, **kwargs)
        return wrapped

    with Run(sources, case, tmp_path_factory.mktemp('noised')) as run, pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(rolling_da.forecast, 'noised_initial_state', record_noise)
        for name in ('rolling_forecast', 'sliding_window_forecast', 'full_trajectory_forecast'):
            monkeypatch.setattr(forecasting, name, record_context(getattr(forecasting, name)))
        run.run_all()
        config = run.setup.forecast_config
        expected_seeds = {
            stream_seed(config.rng_seed, 'initial_state', start_key(datetime.datetime(*date.tolist())), member)
            for date in torch.as_tensor(run.setup.data.init_dates) for member in range(config.member_count)
        }

    assert {seed for _, _, seed, _ in noised} == expected_seeds
    for frames, scale, seed, result in noised:
        assert scale == config.initial_state_noise_scale
        noise = torch.randn(frames.shape, generator=torch.Generator().manual_seed(seed))
        assert torch.allclose(result, frames + scale * noise)
    outputs = [result for *_, result in noised]
    assert received and all(any(torch.equal(context, output) for output in outputs) for context in received)
