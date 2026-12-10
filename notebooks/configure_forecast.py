import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import datetime
    import enum
    import os

    import duckdb
    import h5py
    import marimo as mo
    import numpy as np
    import polars as pl

    import rolling_da.utils

    if not os.getenv("DJANGO_SETTINGS_MODULE"):
        rolling_da.utils.initialize_django_in_notebook()

    from django.db import connection as django_connection
    from django_experiment_tracker.experiment_generation import (
        build_experiment_df,
        get_or_create_experiments,
    )
    from django_experiment_tracker.models import GitCommit, Tag

    from rolling_da.models import Experiment, ExperimentParameter


@app.cell
def _():
    duckdb_conn = duckdb.connect()
    duckdb_conn.execute(
        f"ATTACH {str(django_connection.settings_dict['NAME'])!r} AS django_db (TYPE SQLITE)",
    )
    duckdb_conn.execute("SET search_path='django_db'")
    return (duckdb_conn,)


@app.cell
def _():
    class Job(enum.Enum):
        # The filtering denoiser, forecasting with its rolling frames.
        FILTERING = enum.auto()
        # The reanalysis (APPA) denoiser, forecasting by sliding window with MMPS
        # holding the context. Its lead-1 forecast is DiffDA's.
        REANALYSIS = enum.auto()
    class Split(enum.Enum):
        # Lead-1 forecasts of every train, val and test frame: DiffDA's training data.
        ALL = enum.auto()
        # Lead-1 forecasts from every val frame: check the forecast and tune the
        # context noise scale with the settings DiffDA's data will use.
        VAL = enum.auto()
        # One ensemble forecast per test analysis start date, as long as the
        # test analyses, to compare with them.
        TEST = enum.auto()
    class Strategy(enum.Enum):
        ROLLING = 'rolling'  # RollingDiffusionFrames; context = the clean frame count
        SLIDING_WINDOW = 'sliding_window'  # UniformDiffusionFrames
        FULL_TRAJECTORY = 'full_trajectory'  # UniformDiffusionFrames; reads reanalysis

    return Job, Split, Strategy


@app.cell
def _(Job, Split, Strategy):
    job = Job.REANALYSIS
    split = Split.TEST
    checkpoint = 'last'
    sampling_steps = '32'
    # rng_seed is the forecast group's default, distinct from the assimilation seeds
    # of both splits, so forecast and analysis members never share a stream.
    if job is Job.FILTERING:
        alt_id = 'exp_cff79f33'
        strategy = Strategy.ROLLING
        conditioning_group = None  # a rolling forecast keeps its clean frames
        # None: the model's clean frame count, as a rolling forecast needs.
        context_frames = None
        # The noise filtering puts on its initial ensemble (denoiser_inference default).
        noise_scales = ['1e-2']
        tags = ('RollingDA', 'Forecast')
    elif job is Job.REANALYSIS:
        alt_id = 'exp_089f0b1a'
        strategy = Strategy.SLIDING_WINDOW
        conditioning_group = 'mmps'
        # Context frames MMPS holds, of the model's 8 (at most 7). The earlier
        # forecasts (exp_93c046a0 and the val sweep) used 7.
        context_frames = 4
        # MMPS guides the context with variance scale². Lead-1 sweep on the val split
        # (bf16): 3.16e-3 exp_916f8fdb, 1e-2 exp_cb7485ce, 3.16e-2 exp_adf3607e,
        # 1e-1 exp_acbb622a. 3.16e-3 was chosen for DiffDA's data (exp_93c046a0).
        if split is Split.VAL:
            noise_scales = ['3.1622776601683794e-3', '1e-2', '3.162277660168379e-2', '1e-1']
        else:
            # noise_scales = ['3.1622776601683794e-3']
            noise_scales = ['1e-2']
        tags = ('APPA', 'Forecast')
    if split is Split.TEST:
        # Frames per forecast including the initial state, as many as the test
        # analyses: frame k of both is the same date.
        inference_frame_count = '96'
        # As many members as the analyses (denoiser_inference->ensemble_size).
        member_count = '10'
        # One initial time per experiment, so one chunk.
        batch_size = '1'
        # As the analyses run: full float32 weights with TF32 matmuls.
        precision = '32-true'
        tags = tags + ('SplitTest',)
    else:
        # DiffDA reads lead 1 of member 0.
        inference_frame_count = '2'
        member_count = '1'
        batch_size = '100'
        precision = 'bf16-mixed'
        if split is Split.ALL:
            tags = tags + ('DiffDATrainingData',)
        else:
            tags = tags + ('SplitVal', 'DiffDATuning')
    return (
        alt_id,
        batch_size,
        checkpoint,
        conditioning_group,
        context_frames,
        inference_frame_count,
        member_count,
        noise_scales,
        precision,
        sampling_steps,
        split,
        strategy,
        tags,
    )


@app.cell
def _(alt_id):
    denoiser_parameters = rolling_da.utils.experiment_alt_id_to_dict(alt_id)
    dataset_window = denoiser_parameters['dataset_window']
    with h5py.File(rolling_da.utils.saved_dataset_file_path(
        denoiser_parameters['dataset_sources']['latent_era5_dataset_alt_id']
    ), 'r') as _dataset:
        latent_dates = [datetime.datetime(*(int(v) for v in d)) for d in np.asarray(_dataset['dates'][:])]
    mo.md(
        f"Denoiser `{alt_id}`: frame_count {dataset_window['frame_count']}, "
        f"window_stride {dataset_window['window_stride']}, train {dataset_window['train_start']} .. "
        f"{dataset_window['train_end']}, val {dataset_window['val_start']} .. {dataset_window['val_end']}, "
        f"test {dataset_window['test_start']} .. {dataset_window['test_end']}; "
        f"latent dates {latent_dates[0]} .. {latent_dates[-1]}"
    )
    return dataset_window, denoiser_parameters, latent_dates


@app.cell
def _(
    Split,
    Strategy,
    context_frames,
    dataset_window,
    denoiser_parameters,
    duckdb_conn,
    latent_dates,
    split,
    strategy,
):
    def _parse(value):
        return datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00')).replace(tzinfo=None)

    def _iso(value):
        return value.strftime('%Y-%m-%dT%H:%M:%SZ')

    window_stride = int(dataset_window['window_stride'])
    frame_count = int(dataset_window['frame_count'])
    if context_frames is not None:
        context = int(context_frames)
    elif strategy is Strategy.ROLLING:
        # The context is the model's clean frames (prob_path's clean_frame_count).
        context = int(frame_count * float(denoiser_parameters['rolling_diffusion_frames']['clean_frame_frac']))
    else:
        context = frame_count - 1
    _index = {date: i for i, date in enumerate(latent_dates)}
    if split is Split.ALL:
        # Lead-1 targets from train_start to test_end (both inclusive): initial times one
        # frame earlier, but none without c frames of history.
        _start_index = _index[_parse(dataset_window['train_start'])]
        _first = max(_start_index - window_stride, (context - 1) * window_stride)
        _last = _index[_parse(dataset_window['test_end'])] - window_stride
        first_datetimes, last_datetime = [_iso(latent_dates[_first])], _iso(latent_dates[_last])
        if _first >= _start_index:
            print(
                f'Warning: the first {_first - _start_index + window_stride} latent dates of the '
                'training period lack the context for a forecast'
            )
    elif split is Split.VAL:
        # Initial times from val_start to val_end (both inclusive).
        first_datetimes, last_datetime = [dataset_window['val_start']], dataset_window['val_end']
    else:
        # One experiment per test analysis start date, forecasting from it alone.
        first_datetimes = [
            row[0] for row in duckdb_conn.execute(
                """
                select parameter_enum_value
                from django_experiment_tracker_parameterenum
                join django_experiment_tracker_parameterenumvalue using (parameter_enum_id)
                where parameter_enum_name = 'test_analysis_start_datetime'
                order by parameter_enum_value
                """
            ).fetchall()
        ]
        last_datetime = None  # each experiment's own first_datetime
    mo.md(
        f"Initial times {', '.join(first_datetimes)} .. {last_datetime or '(the same)'}, "
        f"every {window_stride} latent dates; context {context}"
    )
    return context, first_datetimes, last_datetime


@app.cell
def _(
    Strategy,
    alt_id,
    batch_size,
    checkpoint,
    conditioning_group,
    context,
    duckdb_conn,
    first_datetimes,
    inference_frame_count,
    last_datetime,
    member_count,
    noise_scales,
    precision,
    sampling_steps,
    strategy,
):
    parameter_group_names = [
        'forecast',
        'autoencoder_checkpoint',
        'dataset_sources',
        'denoiser_checkpoint',
        'sampler_euler',
        'sampler_predictor_corrector',
        'trainer',
    ]
    if precision == '32-true':
        # TF32 matmuls (float32_matmul_precision 'high', the group's default), as
        # the analyses are evaluated.
        parameter_group_names.append('matmul_precision')
    if conditioning_group is not None:
        parameter_group_names.append(conditioning_group)
    if strategy is Strategy.FULL_TRAJECTORY:
        parameter_group_names.append('reanalysis')
    derived_enums = {
        ('forecast', 'forecast_strategy'): [strategy.value],
        ('forecast', 'first_datetime'): list(first_datetimes),
        ('forecast', 'inference_frame_count'): [inference_frame_count],
        ('forecast', 'ensemble_size'): [member_count],
        ('forecast', 'forecast_context_frames'): [str(context)],
        ('forecast', 'initial_state_noise_scale'): list(noise_scales),
        ('forecast', 'batch_size'): [batch_size],
        ('forecast', 'window_sampling_steps'): [sampling_steps],
    }
    if last_datetime is not None:
        derived_enums[('forecast', 'last_datetime')] = [last_datetime]
    experiment_df = build_experiment_df(
        duckdb_conn,
        parameter_group_names,
        derived_enums=derived_enums,
    )
    _is = lambda group, name: (pl.col('parameter_group_name') == group) & (pl.col('parameter_name') == name)
    experiment_df = (
        experiment_df.with_columns(
            parameter_value=(pl
                .when(_is('denoiser_checkpoint', 'training_experiment_alt_id')).then(pl.lit(alt_id))
                .when(_is('denoiser_checkpoint', 'training_checkpoint')).then(pl.lit(checkpoint))
                .when(_is('trainer', 'precision')).then(pl.lit(precision))
                .when(_is('forecast', 'last_datetime') & pl.lit(last_datetime is None)).then(
                    pl.col('parameter_value').filter(_is('forecast', 'first_datetime')).first().over('experiment_id')
                )
                .otherwise('parameter_value')
            )
        )
        .filter(pl.col('parameter_name').is_in([
            'max_epochs', 'accumulate_grad_batches', 'gradient_clip_value',
            'forecast_context_variance',  # removed; the database keeps its membership
        ]).not_())
        .sort('experiment_id', 'parameter_group_name', 'parameter_name')
    )
    # Forecasting observes nothing, so it never reads the soft mask's climatology, and it
    # is not DiffDA, so it names no forecast experiment.
    _unset = experiment_df.filter(
        (pl.col('parameter_value') == '???')
        & pl.col('parameter_name').is_in(['physical_climatology_dataset_alt_id', 'forecast_experiment_alt_id']).not_()
    )
    if len(_unset):
        raise ValueError(f'Parameters without values: {_unset.select("parameter_group_name", "parameter_name").rows()}')
    experiment_df
    return (experiment_df,)


@app.function
def get_git_commit():
    git_commit = GitCommit.objects.order_by("-commit_time").first()
    if git_commit is None:
        raise ValueError("No GitCommit records exist. Record a commit first.")
    return git_commit


@app.cell
def _(tags):
    def get_tags():
        return [
            Tag.objects.get_or_create(value=t)[0]
            for t in tags
        ]

    return (get_tags,)


@app.cell
def _():
    generate_experiments_button = mo.ui.run_button(label="Generate experiments")
    generate_experiments_button
    return (generate_experiments_button,)


@app.cell
def _(duckdb_conn, experiment_df, generate_experiments_button, get_tags):
    mo.stop(
        not generate_experiments_button.value,
        mo.md("Click **Generate experiments** when you are ready."),
    )
    git_commit = get_git_commit()
    experiments = get_or_create_experiments(
        duckdb_conn,
        experiment_df,
        experiment_model=Experiment,
        parameter_model=ExperimentParameter,
        experiment_parameter_table=ExperimentParameter._meta.db_table,
        model_kwargs={
            "git_commit_created": git_commit,
            "git_commit_valid_for": git_commit,
        },
        tags=get_tags(),
    )
    mo.md(f"{experiments.count()} experiments created or fetched.")
    return (experiments,)


@app.cell
def _(experiments):
    # Read-only check: the same validation the forecast workflow's plan runs, without
    # creating the store or loading weights.
    from rolling_da.forecast import forecast_setup

    _rows = []
    for _alt_id in experiments.values_list('alt_id', flat=True):
        try:
            _setup = forecast_setup(_alt_id, rolling_da.utils.RUN_DIR)
            _rows.append({'alt_id': _alt_id, 'initial_times': len(_setup.data.init_indices), 'error': None})
        except ValueError as _exc:
            _rows.append({'alt_id': _alt_id, 'initial_times': None, 'error': str(_exc)})
    print(' '.join(experiments.values_list('alt_id', flat=True)))
    pl.DataFrame(_rows, schema={'alt_id': pl.String, 'initial_times': pl.Int64, 'error': pl.String})
    return


if __name__ == "__main__":
    app.run()
