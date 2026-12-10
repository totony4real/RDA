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
    from django_experiment_tracker.models import GitCommit, ParameterGroupParameter, Tag

    from rolling_da.models import Experiment, ExperimentParameter, SavedDatasetFile, SavedDatasetFileParameter
    from rolling_da.utils import RUN_DIR
    from rolling_da.workflows.autoencoder import ENCODING_NAME, STATISTICS_NAME


@app.cell
def _():
    mo.md("""
    # Autoencoder

    Every model works in the latent space of a convolutional autoencoder trained as Appa
    trains its own (Andry et al., arXiv:2504.18720, Sec. 3.1). This notebook creates the
    experiment the `autoencoder` workflow runs. The values below fetch the paper's
    autoencoder, `exp_0485bdcd`.

    Once the workflow has run, register the encoding and statistics here: that creates
    `ds_` saved datasets, records the autoencoder they came from, and moves the files to
    `RUN_DIR/<ds_ id>/`, leaving links at the tasks' paths. Name the `ds_` ids in
    `dataset_sources->latent_era5_dataset_alt_id` and
    `latent_statistics_dataset_alt_id`. The paper's are `ds_018e0420` and `ds_619fb7fe`.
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
    parameter_group_names = [
        'autoencoder', 'autoencoder_training', 'dataset_sources', 'dataset_window',
        'optimizer', 'optimizer_soap', 'trainer',
    ]
    # Values that differ from the parameter defaults; the defaults are the rest of the
    # paper's settings (the autoencoder architecture, validation every 43 steps on 64
    # states, SOAP's coefficients, gradients clipped to norm 1).
    # Values are written as the database stores them (floats as 2e-4, 0e0).
    values = {
        ('dataset_sources', 'physical_era5_dataset_alt_id'): 'ds_85c181cc',
        ('dataset_sources', 'physical_statistics_dataset_alt_id'): 'ds_b7d208c8',
        ('dataset_window', 'frame_count'): '1',
        ('dataset_window', 'batch_size'): '48',
        ('trainer', 'accumulate_grad_batches'): '2',
        ('trainer', 'max_epochs'): '971',
        ('trainer', 'precision'): '32-true',
        ('optimizer', 'learning_rate'): '2e-4',
        ('optimizer', 'weight_decay'): '0e0',
    }
    tags = ('Autoencoder',)
    return parameter_group_names, tags, values


@app.cell
def _(duckdb_conn, parameter_group_names, values):
    experiment_df = build_experiment_df(
        duckdb_conn,
        parameter_group_names,
        derived_enums={key: [value] for key, value in values.items()},
    ).sort('experiment_id', 'parameter_group_name', 'parameter_name')
    if experiment_df['experiment_id'].n_unique() != 1:
        raise ValueError('Expected exactly one experiment')
    experiment_df
    return (experiment_df,)


@app.function
def get_git_commit():
    git_commit = GitCommit.objects.order_by("-commit_time").first()
    if git_commit is None:
        raise ValueError("No GitCommit records exist. Record a commit first.")
    return git_commit


@app.cell
def _():
    generate_experiment_button = mo.ui.run_button(label="Generate experiment")
    generate_experiment_button
    return (generate_experiment_button,)


@app.cell
def _(duckdb_conn, experiment_df, generate_experiment_button, tags):
    mo.stop(
        not generate_experiment_button.value,
        mo.md("Click **Generate experiment** when you are ready."),
    )
    _git_commit = get_git_commit()
    experiment = get_or_create_experiments(
        duckdb_conn,
        experiment_df,
        experiment_model=Experiment,
        parameter_model=ExperimentParameter,
        experiment_parameter_table=ExperimentParameter._meta.db_table,
        model_kwargs={
            "git_commit_created": _git_commit,
            "git_commit_valid_for": _git_commit,
        },
        tags=[Tag.objects.get_or_create(value=t)[0] for t in tags],
    ).get()
    mo.md(f"`{experiment.alt_id}` created or fetched.")
    return (experiment,)


@app.cell
def _():
    register_button = mo.ui.run_button(label="Register latent datasets")
    register_button
    return (register_button,)


@app.cell
def _(experiment, register_button):
    mo.stop(
        not register_button.value,
        mo.md("Once the workflow has finished, click **Register latent datasets**."),
    )
    _outputs = [
        (
            RUN_DIR/experiment.alt_id/'encode'/ENCODING_NAME,
            'Latent ERA5 encoding',
            'latent_era5_dataset_alt_id',
        ),
        (
            RUN_DIR/experiment.alt_id/'latent_statistics'/STATISTICS_NAME,
            'Latent ERA5 encoding channel-wise statistics',
            'latent_statistics_dataset_alt_id',
        ),
    ]
    # The autoencoder each file came from, recorded as on the paper's latent datasets.
    _provenance = {
        'training_experiment_alt_id': experiment.alt_id,
        'training_checkpoint': 'best',
    }
    _lines = []
    for _path, _name, _source in _outputs:
        if _path.is_symlink():
            # Already registered: the file was moved to its dataset directory, and the
            # task's path links there.
            _dataset = SavedDatasetFile.objects.get(path=str(_path.resolve()))
            _lines.append(f"- `{_dataset.alt_id}` already registered: `dataset_sources->{_source}`.")
            continue
        if not _path.is_file():
            raise FileNotFoundError(f'{_path} does not exist yet; run the autoencoder workflow first')
        if _path.name == STATISTICS_NAME:
            # Check the statistics read as the latent datasets will read them.
            pl.read_csv(_path).select('mean', 'std')
        _commit = get_git_commit()
        with transaction.atomic():
            _dataset = SavedDatasetFile.objects.create(
                name=_name,
                path='',
                description=f"{_path.parent.name} task of the autoencoder workflow of {experiment.alt_id}.",
                git_commit_created=_commit,
                git_commit_valid_for=_commit,
            )
            _dataset.refresh_from_db(fields=['alt_id'])
            for _parameter_name, _value in _provenance.items():
                SavedDatasetFileParameter.objects.create(
                    saved_dataset_file=_dataset,
                    definition=ParameterGroupParameter.objects.get(
                        parameter_group__name='autoencoder_checkpoint', parameter__name=_parameter_name,
                    ),
                    value=_value,
                )
            # Like the other datasets, the file lives in a directory named by its ds_ id.
            _dataset_path = RUN_DIR/_dataset.alt_id/_path.name
            _dataset_path.parent.mkdir()
            _path.rename(_dataset_path)
            _path.symlink_to(_dataset_path)
            _dataset.path = str(_dataset_path)
            _dataset.save(update_fields=['path'])
        _lines.append(f"- `{_dataset.alt_id}` registered at `{_dataset.path}`: `dataset_sources->{_source}`.")
    mo.md("\n".join(_lines))
    return


if __name__ == "__main__":
    app.run()
