import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import os

    import duckdb
    import marimo as mo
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
    # The denoiser whose architecture, optimizer, probability path and trainer settings
    # DiffDA copies (lr 5.5e-4, AdamW beta_2 0.9, clip 0.2, dropout 0.05).
    base_alt_id = 'exp_089f0b1a'
    # The lead-1 forecast store DiffDA corrects (sliding window, MMPS, member 0 of
    # base_alt_id's forecasts). Training refuses it until its store is complete and its
    # sink has written residual_statistics.csv.
    forecast_alt_id = 'exp_93c046a0'
    # Match the base in frames per step, steps and passes over
    # each frame. The base took 512 windows of 8 frames = 4096 frames per optimizer step
    # (8 per GPU x 4 accumulated batches x 16 GPUs; its checkpoint callback, then
    # 8192 samples apart, saved every 16 steps), 78 steps per epoch, 2340 steps in
    # 30 epochs, and saw each frame ~240 times (stride-1 windows overlap 8-fold).
    # DiffDA's examples are single frames, and its ~39.4k training targets match the
    # base's ~39.4k windows: 4096 examples per step for 240 epochs gives ~10 steps per
    # epoch, ~2400 steps, 4096 frames per step and 240 passes, about the base's compute.
    global_batch_size = 4096
    max_epochs = 240
    # 256 frames per micro-batch hold 4x the tokens of the base's micro-batch of 8
    # windows of 8 frames.
    # Accumulation makes up the rest (Lightning averages accumulated batches, and DDP
    # syncs gradients once per optimizer step). The global batch is batch_size x
    # accumulate x GPUs: submit with this many GPUs in total.
    gpus = 2
    batch_size = 256
    accumulate_grad_batches, _remainder = divmod(global_batch_size, gpus * batch_size)
    if _remainder:
        raise ValueError(f'{global_batch_size} examples do not split evenly into {gpus} GPUs x {batch_size}')
    # Overrides of the base experiment's values. DiffDA diffuses one frame: the
    # residual of the target frame, conditioned on its forecast.
    overrides = {
        ('dataset_window', 'frame_count'): '1',
        ('dataset_window', 'batch_size'): str(batch_size),
        ('trainer', 'accumulate_grad_batches'): str(accumulate_grad_batches),
        ('trainer', 'max_epochs'): str(max_epochs),
        ('dataset_sources', 'forecast_experiment_alt_id'): forecast_alt_id,
    }
    tags = ('APPA', 'DiffDA', 'Denoiser', f'gpus{gpus}')
    return base_alt_id, forecast_alt_id, overrides, tags


@app.cell
def _(base_alt_id, duckdb_conn):
    # The base experiment's stored values (strings, as written), by group and parameter.
    base_df = duckdb_conn.execute(
        """
        select parameter_group_name, parameter_name, parameter_value
        from rolling_da_experiment
        join rolling_da_experimentparameter using (experiment_id)
        join django_experiment_tracker_parametergroupparameter using (parameter_group_parameter_id)
        join django_experiment_tracker_parametergroup using (parameter_group_id)
        join django_experiment_tracker_parameter using (parameter_id)
        where alt_id = ?
        order by parameter_group_name, parameter_name
        """,
        [base_alt_id],
    ).pl()
    if len(base_df) == 0:
        raise ValueError(f'No parameters for {base_alt_id}')
    base_df
    return (base_df,)


@app.cell
def _(base_alt_id, base_df, duckdb_conn, forecast_alt_id, overrides):
    # Same groups as the base (no rolling_diffusion_frames: a uniform one-frame window).
    parameter_group_names = sorted(set(base_df['parameter_group_name']))
    if 'rolling_diffusion_frames' in parameter_group_names:
        raise ValueError('DiffDA needs uniform diffusion frames')
    # Every parameter takes its base value, then its override; parameters the base
    # lacks (groups gained members since) keep their defaults.
    derived_enums = {
        (row['parameter_group_name'], row['parameter_name']): [row['parameter_value']]
        for row in base_df.iter_rows(named=True)
    }
    derived_enums.update({key: [value] for key, value in overrides.items()})
    experiment_df = build_experiment_df(
        duckdb_conn,
        parameter_group_names,
        derived_enums=derived_enums,
    ).sort('experiment_id', 'parameter_group_name', 'parameter_name')
    if experiment_df['experiment_id'].n_unique() != 1:
        raise ValueError('Expected exactly one experiment')
    # Training reads only the latent datasets and the forecast experiment.
    _unset = experiment_df.filter(
        (pl.col('parameter_value') == '???')
        & pl.col('parameter_name').is_in([
            'physical_era5_dataset_alt_id',
            'physical_statistics_dataset_alt_id',
            'station_metadata_dataset_alt_id',
            'physical_climatology_dataset_alt_id',
        ]).not_()
    )
    if len(_unset):
        raise ValueError(f'Parameters without values: {_unset.select("parameter_group_name", "parameter_name").rows()}')
    # The forecast must come from the denoiser DiffDA copies, so the latent datasets agree.
    _forecast = rolling_da.utils.experiment_alt_id_to_dict(forecast_alt_id)
    if _forecast['denoiser_checkpoint']['training_experiment_alt_id'] != base_alt_id:
        raise ValueError(f'{forecast_alt_id} does not forecast with {base_alt_id}')
    _base = rolling_da.utils.experiment_alt_id_to_dict(base_alt_id)
    for _name in ('latent_era5_dataset_alt_id', 'latent_statistics_dataset_alt_id'):
        if _forecast['dataset_sources'][_name] != _base['dataset_sources'][_name]:
            raise ValueError(f'{forecast_alt_id} and {base_alt_id} differ in dataset_sources->{_name}')
    _changes = (
        experiment_df.select('parameter_group_name', 'parameter_name', 'parameter_value')
        .join(base_df, on=['parameter_group_name', 'parameter_name'], how='full', suffix='_base', coalesce=True)
        .filter(pl.col('parameter_value').ne_missing(pl.col('parameter_value_base')))
    )
    mo.vstack([mo.md(f'Changes from `{base_alt_id}`:'), _changes, experiment_df])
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
    from rolling_da import diffda, train

    _rows = []
    for _alt_id in experiments.values_list('alt_id', flat=True):
        _parameters = rolling_da.utils.experiment_alt_id_to_dict(_alt_id)
        try:
            train.check_diffda_frames(_parameters, rolling_da.prob_path.configure_diffusion_frames(_parameters))
            _source = diffda.forecast_source(_parameters)
            _noise = rolling_da.utils.experiment_alt_id_to_dict(
                _parameters['autoencoder_checkpoint']['training_experiment_alt_id']
            )['autoencoder']['autoencoder_latent_noise_level']
            diffda.check_latent_statistics(
                _source,
                rolling_da.utils.saved_dataset_file_path(_parameters['dataset_sources']['latent_statistics_dataset_alt_id']),
                _noise,
            )
            _rows.append({'alt_id': _alt_id, 'initial_times': len(_source.data.init_indices), 'error': None})
        except ValueError as _exc:
            _rows.append({'alt_id': _alt_id, 'initial_times': None, 'error': str(_exc)})
    print(' '.join(experiments.values_list('alt_id', flat=True)))
    pl.DataFrame(_rows, schema={'alt_id': pl.String, 'initial_times': pl.Int64, 'error': pl.String})
    return


if __name__ == "__main__":
    app.run()
