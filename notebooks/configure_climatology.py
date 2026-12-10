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
    from django.db import transaction
    from django_experiment_tracker.experiment_generation import (
        build_experiment_df,
        get_or_create_experiments,
    )
    from django_experiment_tracker.models import GitCommit, Tag

    import rolling_da.climatology
    from rolling_da.models import Experiment, ExperimentParameter, SavedDatasetFile, SavedDatasetFileParameter
    from rolling_da.utils import RUN_DIR
    from rolling_da.workflows.climatology import OUTPUT_NAME


@app.cell
def _():
    mo.md("""
    # Physical climatology

    The soft mask's known field is a seasonal climatology plus kriged observation
    anomalies. This notebook creates the experiment the `climatology` workflow runs:
    the mean physical ERA5 state for each day of the year and hour over the
    `dataset_window` training period (both ends inclusive), from
    `dataset_sources->physical_era5_dataset_alt_id`. Once the workflow has written
    `climatology.zarr`, register it here: that creates a `ds_` saved dataset, records
    the parameters it came from, and moves the store to `RUN_DIR/<ds_ id>/`, leaving a
    link at the task's path. Name the `ds_` id in an experiment's
    `dataset_sources->physical_climatology_dataset_alt_id`.
    """)
    return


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
    # The denoiser the assimilation runs sample (and DiffDA copies). The climatology
    # takes its physical ERA5 dataset and training period, so the known field holds
    # nothing from the validation or test years.
    base_alt_id = 'exp_089f0b1a'
    # Only these groups: the workflow reads dataset_sources->physical_era5_dataset_alt_id
    # and dataset_window->train_start/train_end.
    parameter_group_names = ['dataset_sources', 'dataset_window']
    tags = ('Climatology',)
    return base_alt_id, parameter_group_names, tags


@app.cell
def _(base_alt_id, duckdb_conn, parameter_group_names):
    # The base experiment's stored values (strings, as written) in those groups.
    base_df = duckdb_conn.execute(
        """
        select parameter_group_name, parameter_name, parameter_value
        from rolling_da_experiment
        join rolling_da_experimentparameter using (experiment_id)
        join django_experiment_tracker_parametergroupparameter using (parameter_group_parameter_id)
        join django_experiment_tracker_parametergroup using (parameter_group_id)
        join django_experiment_tracker_parameter using (parameter_id)
        where alt_id = ? and parameter_group_name in (select unnest(?))
        order by parameter_group_name, parameter_name
        """,
        [base_alt_id, parameter_group_names],
    ).pl()
    if set(base_df['parameter_group_name']) != set(parameter_group_names):
        raise ValueError(f'{base_alt_id} lacks one of {parameter_group_names}')
    base_df
    return (base_df,)


@app.cell
def _(base_df, duckdb_conn, parameter_group_names):
    # Every parameter takes the base's value; parameters the base lacks keep their defaults.
    experiment_df = build_experiment_df(
        duckdb_conn,
        parameter_group_names,
        derived_enums={
            (row['parameter_group_name'], row['parameter_name']): [row['parameter_value']]
            for row in base_df.iter_rows(named=True)
        },
    ).sort('experiment_id', 'parameter_group_name', 'parameter_name')
    if experiment_df['experiment_id'].n_unique() != 1:
        raise ValueError('Expected exactly one experiment')
    _required = experiment_df.filter(
        pl.struct('parameter_group_name', 'parameter_name').is_in([
            {'parameter_group_name': 'dataset_sources', 'parameter_name': 'physical_era5_dataset_alt_id'},
            {'parameter_group_name': 'dataset_window', 'parameter_name': 'train_start'},
            {'parameter_group_name': 'dataset_window', 'parameter_name': 'train_end'},
        ])
    )
    if len(_required) != 3 or (_required['parameter_value'] == rolling_da.utils.PLACEHOLDER).any():
        raise ValueError(f'The climatology needs these parameters set: {_required.rows()}')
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
    generate_experiments_button = mo.ui.run_button(label="Generate experiment")
    generate_experiments_button
    return (generate_experiments_button,)


@app.cell
def _(duckdb_conn, experiment_df, generate_experiments_button, get_tags):
    mo.stop(
        not generate_experiments_button.value,
        mo.md("Click **Generate experiment** when you are ready."),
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
    experiment = experiments.get()
    store_path = RUN_DIR/experiment.alt_id/'climatology'/OUTPUT_NAME
    mo.md(f"""
    `{experiment.alt_id}` created or fetched. The workflow is one task that computes on the CPU
    (it still needs one GPU slot):
    `uv run --frozen python manage.py workflow run {experiment.alt_id} --workflow climatology --gpus-per-task 1`.
    It writes `{store_path}`.
    """)
    return experiment, store_path


@app.cell
def _():
    register_button = mo.ui.run_button(label="Register climatology dataset")
    register_button
    return (register_button,)


@app.cell
def _(experiment, register_button, store_path):
    mo.stop(
        not register_button.value,
        mo.md("Once the climatology task has finished, click **Register climatology dataset**."),
    )
    if store_path.is_symlink():
        # Already registered: the store was moved to its dataset directory, and the
        # task's path links there.
        climatology_dataset = SavedDatasetFile.objects.get(path=str(store_path.resolve()))
        _created = False
    else:
        if not store_path.is_dir():
            raise FileNotFoundError(f'{store_path} does not exist yet; run the climatology workflow first')
        _parameters = rolling_da.utils.experiment_alt_id_to_dict(experiment.alt_id)
        _sources = _parameters['dataset_sources']
        _window = _parameters['dataset_window']
        # Open it as the soft mask will: every ERA5 variable, standardized with the
        # experiment's physical statistics.
        rolling_da.climatology.Climatology(
            store_path,
            rolling_da.utils.saved_dataset_file_path(_sources['physical_statistics_dataset_alt_id']),
        )
        _commit = get_git_commit()
        # The parameters the store was computed from, recorded on the dataset as the
        # latent datasets record their autoencoder.
        _provenance = [
            ('dataset_sources', 'physical_era5_dataset_alt_id'),
            ('dataset_window', 'train_start'),
            ('dataset_window', 'train_end'),
        ]
        with transaction.atomic():
            climatology_dataset = SavedDatasetFile.objects.create(
                name=f"ERA5 climatology, day of year x hour, {_window['train_start']} to {_window['train_end']}",
                path='',
                description=(
                    f"Mean of {_sources['physical_era5_dataset_alt_id']} for each day of the year and hour, "
                    f"{_window['train_start']} to {_window['train_end']} inclusive; "
                    f"climatology workflow of {experiment.alt_id}."
                ),
                git_commit_created=_commit,
                git_commit_valid_for=_commit,
            )
            climatology_dataset.refresh_from_db(fields=['alt_id'])
            for _group, _name in _provenance:
                _definition = experiment.experimentparameter_set.get(
                    definition__parameter_group__name=_group, definition__parameter__name=_name,
                ).definition
                SavedDatasetFileParameter.objects.create(
                    saved_dataset_file=climatology_dataset,
                    definition=_definition,
                    value=str(_parameters[_group][_name]),
                )
            # Like the other datasets, the store lives in a directory named by its ds_ id.
            _dataset_path = RUN_DIR/climatology_dataset.alt_id/OUTPUT_NAME
            _dataset_path.parent.mkdir()
            store_path.rename(_dataset_path)
            store_path.symlink_to(_dataset_path)
            climatology_dataset.path = str(_dataset_path)
            climatology_dataset.save(update_fields=['path'])
        _created = True
    mo.md(
        f"`{climatology_dataset.alt_id}` {'registered' if _created else 'already registered'} "
        f"at `{climatology_dataset.path}`: set `dataset_sources->physical_climatology_dataset_alt_id` "
        f"to `{climatology_dataset.alt_id}`."
    )
    return


@app.cell
def _():
    mo.md("""
    ## Climatological forecast

    The `climatological_forecast` workflow scores the climatology as a one-member
    forecast: at each of `denoiser_inference->inference_frame_count` times from
    `first_datetime`, `dataset_window->window_stride` samples apart, the forecast is the
    climatology's day-of-year and hour mean. Its one task, `decode_trajectory`, writes
    `decoded_trajectories.zarr` and `diagnostics.csv` where every decoded trajectory's
    are, so `compare_analyses.py` loads it like the assimilation methods. The paper uses
    the climatological ensemble below instead, whose CRPS is a fair ensemble CRPS. These
    experiments take the base's `dataset_sources` and `dataset_window`, and one start
    date each, matching `configure_analysis_eval.py`.
    """)
    return


@app.cell
def _():
    # ds_85c181cc's day-of-year x hour mean over 1993-2019 (the training period),
    # registered above from exp_8cd682a8's climatology workflow.
    forecast_climatology_alt_id = 'ds_a9dae48d'
    # TEST: the test_analysis_start_datetime dates (2021-01-21, 03-21, 06-21, 09-21);
    # VAL: denoiser_inference->first_datetime's own enum.
    forecast_split = 'TEST'
    # As every evaluation experiment in configure_analysis_eval.py.
    forecast_frame_count = '96'
    forecast_tags = ('Climatology', 'Forecast', f'Split{forecast_split.title()}')
    return forecast_climatology_alt_id, forecast_frame_count, forecast_split, forecast_tags


@app.cell
def _(
    base_df,
    duckdb_conn,
    forecast_climatology_alt_id,
    forecast_frame_count,
    forecast_split,
):
    _derived_enums = {
        (row['parameter_group_name'], row['parameter_name']): [row['parameter_value']]
        for row in base_df.iter_rows(named=True)
    }
    _derived_enums[('dataset_sources', 'physical_climatology_dataset_alt_id')] = [forecast_climatology_alt_id]
    _derived_enums[('denoiser_inference', 'inference_frame_count')] = [forecast_frame_count]
    if forecast_split == 'TEST':
        _derived_enums[('denoiser_inference', 'first_datetime')] = [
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
    elif forecast_split != 'VAL':
        raise ValueError(f'forecast_split must be TEST or VAL, not {forecast_split!r}')
    forecast_df = build_experiment_df(
        duckdb_conn,
        ['dataset_sources', 'dataset_window', 'denoiser_inference'],
        derived_enums=_derived_enums,
    ).sort('experiment_id', 'parameter_group_name', 'parameter_name')

    # The climatology must come from these experiments' physical ERA5 and training
    # period, so it holds nothing from the forecast years.
    _dataset = SavedDatasetFile.objects.get(alt_id=forecast_climatology_alt_id)
    _provenance = {
        (row.definition.parameter_group.name, row.definition.parameter.name): row.value
        for row in _dataset.saveddatasetfileparameter_set.select_related(
            'definition__parameter_group', 'definition__parameter',
        )
    }
    if not _provenance:
        raise ValueError(f'{forecast_climatology_alt_id} records no parameters it was computed from')
    for (_group, _name), _value in _provenance.items():
        _values = set(forecast_df.filter(
            (pl.col('parameter_group_name') == _group) & (pl.col('parameter_name') == _name)
        )['parameter_value'])
        if _values != {_value}:
            raise ValueError(
                f'{forecast_climatology_alt_id} was computed with {_group}->{_name} = {_value}, '
                f'but the forecast experiments carry {sorted(_values)}'
            )
    _first_datetimes = forecast_df.filter(pl.col('parameter_name') == 'first_datetime')
    mo.vstack([
        mo.md(
            f"{forecast_df['experiment_id'].n_unique()} experiments, starting "
            f"{', '.join(sorted(_first_datetimes['parameter_value']))}."
        ),
        forecast_df,
    ])
    return (forecast_df,)


@app.cell
def _():
    generate_forecasts_button = mo.ui.run_button(label="Generate climatological forecast experiments")
    generate_forecasts_button
    return (generate_forecasts_button,)


@app.cell
def _(duckdb_conn, forecast_df, forecast_tags, generate_forecasts_button):
    mo.stop(
        not generate_forecasts_button.value,
        mo.md("Click **Generate climatological forecast experiments** when you are ready."),
    )
    _git_commit = get_git_commit()
    _experiments = get_or_create_experiments(
        duckdb_conn,
        forecast_df,
        experiment_model=Experiment,
        parameter_model=ExperimentParameter,
        experiment_parameter_table=ExperimentParameter._meta.db_table,
        model_kwargs={
            "git_commit_created": _git_commit,
            "git_commit_valid_for": _git_commit,
        },
        tags=[Tag.objects.get_or_create(value=t)[0] for t in forecast_tags],
    )
    _rows = sorted(
        (
            rolling_da.utils.experiment_alt_id_to_dict(e.alt_id)['denoiser_inference']['first_datetime'],
            e.alt_id,
        )
        for e in _experiments
    )
    _alt_ids = ' '.join(alt_id for _, alt_id in _rows)
    mo.md(
        "\n".join(f"- `{alt_id}`: {first}" for first, alt_id in _rows)
        + f"""

    Each runs on the CPU (it still needs one GPU slot):
    `uv run --frozen python manage.py workflow run {_alt_ids} --workflow climatological_forecast --gpus-per-task 1`.
    For `compare_analyses.py`: `climatological_forecast_alt_ids = '{_alt_ids}'.split(' ')`.
    """
    )
    return


@app.cell
def _():
    mo.md("""
    ## Climatological ensemble

    The paper's climatology baseline. The `climatological_ensemble` workflow forecasts with
    one member per training year: the latent ERA5 trajectory starting at the target's
    month, day and hour in that year, decoded and scored like a sampled ensemble, so its
    CRPS is the fair ensemble CRPS like the methods'. It needs no climatology dataset. It
    reads `denoiser_inference->first_datetime` and `inference_frame_count`,
    `dataset_window`'s training period and `window_stride`, the latent and physical
    `dataset_sources` and `autoencoder_checkpoint`.

    With the test split, this fetches the paper's experiments (`exp_2effa5d7 exp_51c2ac51
    exp_97231912 exp_b90e4709`); other splits create new ones with the same settings.
    """)
    return


@app.cell
def _():
    # The paper's January experiment; its values are copied except first_datetime.
    ensemble_reference_alt_id = 'exp_2effa5d7'
    # TEST: test_analysis_start_datetime (2021-01-21, 03-21, 06-21, 09-21);
    # VAL: val_analysis_start_datetime (the same dates in 2020).
    ensemble_split = 'TEST'
    ensemble_parameter_group_names = [
        'autoencoder_checkpoint', 'dataset_sources', 'dataset_window', 'denoiser_inference',
    ]
    ensemble_tags = ('Climatology', 'Ensemble', 'Forecast', f'Split{ensemble_split.title()}')
    return (
        ensemble_parameter_group_names,
        ensemble_reference_alt_id,
        ensemble_split,
        ensemble_tags,
    )


@app.cell
def _(
    duckdb_conn,
    ensemble_parameter_group_names,
    ensemble_reference_alt_id,
    ensemble_split,
):
    _reference_df = duckdb_conn.execute(
        """
        select parameter_group_name, parameter_name, parameter_value
        from rolling_da_experiment
        join rolling_da_experimentparameter using (experiment_id)
        join django_experiment_tracker_parametergroupparameter using (parameter_group_parameter_id)
        join django_experiment_tracker_parametergroup using (parameter_group_id)
        join django_experiment_tracker_parameter using (parameter_id)
        where alt_id = ? and parameter_group_name in (select unnest(?))
        """,
        [ensemble_reference_alt_id, ensemble_parameter_group_names],
    ).pl()
    if set(_reference_df['parameter_group_name']) != set(ensemble_parameter_group_names):
        raise ValueError(f'{ensemble_reference_alt_id} lacks one of {ensemble_parameter_group_names}')
    _derived_enums = {
        (row['parameter_group_name'], row['parameter_name']): [row['parameter_value']]
        for row in _reference_df.iter_rows(named=True)
    }
    if ensemble_split not in ('TEST', 'VAL'):
        raise ValueError(f'ensemble_split must be TEST or VAL, not {ensemble_split!r}')
    _derived_enums[('denoiser_inference', 'first_datetime')] = [
        row[0] for row in duckdb_conn.execute(
            """
            select parameter_enum_value
            from django_experiment_tracker_parameterenum
            join django_experiment_tracker_parameterenumvalue using (parameter_enum_id)
            where parameter_enum_name = ?
            order by parameter_enum_value
            """,
            [f'{ensemble_split.lower()}_analysis_start_datetime'],
        ).fetchall()
    ]
    ensemble_df = build_experiment_df(
        duckdb_conn,
        ensemble_parameter_group_names,
        derived_enums=_derived_enums,
    ).sort('experiment_id', 'parameter_group_name', 'parameter_name')
    _first_datetimes = ensemble_df.filter(pl.col('parameter_name') == 'first_datetime')
    mo.vstack([
        mo.md(
            f"{ensemble_df['experiment_id'].n_unique()} experiments, starting "
            f"{', '.join(sorted(_first_datetimes['parameter_value']))}."
        ),
        ensemble_df,
    ])
    return (ensemble_df,)


@app.cell
def _():
    generate_ensembles_button = mo.ui.run_button(label="Generate climatological ensemble experiments")
    generate_ensembles_button
    return (generate_ensembles_button,)


@app.cell
def _(duckdb_conn, ensemble_df, ensemble_tags, generate_ensembles_button):
    mo.stop(
        not generate_ensembles_button.value,
        mo.md("Click **Generate climatological ensemble experiments** when you are ready."),
    )
    _git_commit = get_git_commit()
    _experiments = get_or_create_experiments(
        duckdb_conn,
        ensemble_df,
        experiment_model=Experiment,
        parameter_model=ExperimentParameter,
        experiment_parameter_table=ExperimentParameter._meta.db_table,
        model_kwargs={
            "git_commit_created": _git_commit,
            "git_commit_valid_for": _git_commit,
        },
        tags=[Tag.objects.get_or_create(value=t)[0] for t in ensemble_tags],
    )
    _rows = sorted(
        (
            rolling_da.utils.experiment_alt_id_to_dict(e.alt_id)['denoiser_inference']['first_datetime'],
            e.alt_id,
        )
        for e in _experiments
    )
    _alt_ids = ' '.join(alt_id for _, alt_id in _rows)
    mo.md(
        "\n".join(f"- `{alt_id}`: {first}" for first, alt_id in _rows)
        + f"""

    Run them with one GPU each for decoding:
    `uv run --frozen python manage.py workflow run {_alt_ids} --workflow climatological_ensemble --gpus-per-task 1`.
    For `compare_analyses.py`: `climatological_forecast_alt_ids = '{_alt_ids}'.split(' ')`.
    """
    )
    return


if __name__ == "__main__":
    app.run()
