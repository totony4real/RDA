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

    from rolling_da import soft_mask_tuning
    from rolling_da.models import Experiment, ExperimentParameter


@app.cell
def _():
    mo.md(r"""
    # Soft-mask tuning

    Creates the experiment the `soft_mask_tuning` workflow runs. Stage 1 chooses the kriging
    (`kernel_size`, `kriging_range`, `kriging_drift`) by the error of the known field
    against the truth; stage 2 chooses `sigma` by one soft-mask blend of the lead-1
    forecast that `dataset_sources->forecast_experiment_alt_id` names, re-encoded,
    against the true latent. Every frame scored is a validation frame, with the
    observations a validation run for that date sees.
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
def _(duckdb_conn):
    # The validation start dates, as the validation runs use them.
    first_datetimes = [
        row[0] for row in duckdb_conn.execute(
            """
            select parameter_enum_value
            from django_experiment_tracker_parameterenum
            join django_experiment_tracker_parameterenumvalue using (parameter_enum_id)
            where parameter_enum_name = 'val_analysis_start_datetime'
            order by parameter_enum_value
            """
        ).fetchall()
    ]
    # The lead-1 forecasts stage 2 blends: the sliding-window forecast DiffDA
    # (exp_792a1e2e) corrects. Its model (exp_089f0b1a) is the one the autoencoder and
    # latent statistics are checked against.
    forecast_alt_id = 'exp_93c046a0'
    # ERA5 climatology, day of year x hour, 1993-2019 (from exp_8cd682a8).
    climatology_alt_id = 'ds_a9dae48d'
    # Candidate grids. Stage 1 runs every kriging candidate on every scored frame, so
    # its cost grows with their product (here 6 x 5 x 2 = 60 known fields per frame).
    overrides = {
        ('dataset_sources', 'forecast_experiment_alt_id'): forecast_alt_id,
        ('dataset_sources', 'physical_climatology_dataset_alt_id'): climatology_alt_id,
        ('trainer', 'precision'): '32-true',
        ('denoiser_inference', 'inference_frame_count'): '96',
        # Each per-date task replaces it with its own date.
        ('denoiser_inference', 'first_datetime'): first_datetimes[0],
        ('soft_mask_tuning', 'tuning_first_datetimes'): ','.join(first_datetimes),
        ('soft_mask_tuning', 'tuning_frame_stride'): '8',
        ('soft_mask_tuning', 'tuning_kernel_sizes'): '3,5,7,9,11,15',
        ('soft_mask_tuning', 'tuning_kriging_ranges'): '0.5,1,2,4,8',
        ('soft_mask_tuning', 'tuning_kriging_drifts'): 'constant,linear',
        ('soft_mask_tuning', 'tuning_sigmas'): '0,0.5,1,1.5,2,2.5,3,4',
        # Edges for the optimal-weight bins; observed cells form their own bin. The
        # last edge passes the largest kernel radius, 7 cells.
        ('soft_mask_tuning', 'tuning_distance_bins'): '0,0.5,1,1.5,2,2.5,3,4,5,6,8',
        ('soft_mask_tuning', 'tuning_top_k'): '3',
    }
    parameter_group_names = [
        'autoencoder_checkpoint',
        'dataset_sources',
        'denoiser_inference',
        # Validation runs use TF32 matmuls ('high'), as the Optuna studies did.
        'matmul_precision',
        'satellite_observations',
        'soft_mask_tuning',
        'station_observations',
        'trainer',
    ]
    tags = ('SoftMaskTuning', 'SplitVal')
    mo.md(f"Validation dates: {', '.join(first_datetimes)}")
    return overrides, parameter_group_names, tags


@app.cell
def _(duckdb_conn, overrides, parameter_group_names):
    experiment_df = build_experiment_df(
        duckdb_conn,
        parameter_group_names,
        derived_enums={key: [value] for key, value in overrides.items()},
    ).filter(
        pl.col('parameter_name').is_in(['max_epochs', 'accumulate_grad_batches', 'gradient_clip_value']).not_()
    ).sort('experiment_id', 'parameter_group_name', 'parameter_name')
    if experiment_df['experiment_id'].n_unique() != 1:
        raise ValueError('Expected exactly one experiment')
    _groups = set(experiment_df['parameter_group_name'])
    if _groups != set(parameter_group_names):
        raise ValueError(
            f'Groups missing from the database: {sorted(set(parameter_group_names) - _groups)}; '
            'run manage.py migrate to load rolling_da/parameters.json'
        )
    _unset = experiment_df.filter(pl.col('parameter_value') == rolling_da.utils.PLACEHOLDER)
    if len(_unset):
        raise ValueError(f'Parameters without values: {_unset.select("parameter_group_name", "parameter_name").rows()}')
    # The same checks the workflow builder makes.
    _parameters = {}
    for _row in experiment_df.iter_rows(named=True):
        _parameters.setdefault(_row['parameter_group_name'], {})[_row['parameter_name']] = _row['parameter_value']
    _parameters['soft_mask_tuning']['tuning_frame_stride'] = int(_parameters['soft_mask_tuning']['tuning_frame_stride'])
    _parameters['soft_mask_tuning']['tuning_top_k'] = int(_parameters['soft_mask_tuning']['tuning_top_k'])
    _tuning = soft_mask_tuning.check_experiment(_parameters)
    mo.vstack([
        mo.md(
            f"{len(_tuning.first_datetimes)} dates, "
            f"{len(_tuning.scored_frames(96))} frames each, "
            f"{len(_tuning.candidates)} kriging candidates, {len(_tuning.sigmas)} sigmas."
        ),
        experiment_df,
    ])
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
        return [Tag.objects.get_or_create(value=t)[0] for t in tags]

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
    # Read back as the workflow will.
    soft_mask_tuning.check_experiment(rolling_da.utils.experiment_alt_id_to_dict(experiment.alt_id))
    mo.md(f"`{experiment.alt_id}` created or fetched.")
    return


if __name__ == "__main__":
    app.run()
