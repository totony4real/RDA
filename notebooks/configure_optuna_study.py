import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import os
    import enum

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


@app.class_definition
class Job(enum.Enum):
    FILTERING = enum.auto()
    REANALYSIS = enum.auto()


@app.cell
def _(duckdb_conn):
    job = Job.FILTERING
    parameter_group_names = []
    if job is Job.FILTERING:
        alt_id = 'exp_cff79f33'
        tags = ("RollingDA", "Filtering")
        # Sample every member of a filtering cycle in one batch; each member keeps its
        # own random stream, so batching does not change the ensemble's statistics.
        batch_size = '10'
    elif job is Job.REANALYSIS:
        parameter_group_names.append('reanalysis')
        alt_id = 'exp_089f0b1a'
        tags = ("APPA", "Reanalysis")
        batch_size = None
    # Studies tune on the validation split. Each trial runs one experiment per
    # validation start date (replacing first_datetime) and minimizes latent CRPS
    # averaged over frames, then start dates.
    tags = tags + ('Optuna', 'SplitVal')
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
    # (min, max, log space) of each suggested mmps parameter.
    mmps_clip_range = ('0e0', '6e2', 'False')
    mmps_coefficient_range = ('1e0', '2e1', 'False')
    parameter_group_names.extend([
        'autoencoder_checkpoint',
        'dataset_sources',
        'denoiser_checkpoint',
        'denoiser_inference',
        # TF32 matmuls (float32_matmul_precision 'high'); final evaluations of the tuned
        # values should carry the same group.
        'matmul_precision',
        'mmps',
        'optuna',
        'optuna_suggest_mmps_clip',
        'optuna_suggest_mmps_coefficient',
        'sampler_euler',
        'sampler_predictor_corrector',
        'satellite_observations',
        'station_observations',
        'trainer',
    ])
    # One study: the trials, not the enum, cover the start dates.
    experiment_df = build_experiment_df(
        duckdb_conn,
        parameter_group_names,
        derived_enums={('denoiser_inference', 'first_datetime'): first_datetimes[:1]},
    )

    def is_parameter(group, name):
        return (pl.col('parameter_group_name') == group) & (pl.col('parameter_name') == name)

    overrides = {
        ('denoiser_checkpoint', 'training_experiment_alt_id'): alt_id,
        ('denoiser_checkpoint', 'training_checkpoint'): 'last',
        ('trainer', 'precision'): '32-true',
        ('denoiser_inference', 'inference_frame_count'): '24',
        ('optuna', 'optuna_direction'): 'minimize',
        ('matmul_precision', 'float32_matmul_precision'): 'high',
        ('optuna', 'optuna_first_datetimes'): ','.join(first_datetimes),
    }
    for _name, (_low, _high, _log) in (
        ('mmps_clip', mmps_clip_range),
        ('mmps_coefficient', mmps_coefficient_range),
    ):
        _group = f'optuna_suggest_{_name}'
        overrides |= {
            (_group, 'optuna_param_group_name'): 'mmps',
            (_group, 'optuna_param_name'): _name,
            (_group, 'optuna_param_type'): 'float',
            (_group, 'optuna_param_min'): _low,
            (_group, 'optuna_param_max'): _high,
            (_group, 'optuna_param_log_space'): _log,
        }
    if batch_size is not None:
        overrides[('denoiser_inference', 'batch_size')] = batch_size
    # An override of a parameter the database does not define would silently vanish.
    _defined = set(experiment_df.select('parameter_group_name', 'parameter_name').unique().iter_rows())
    _missing = sorted(set(overrides) - _defined)
    if _missing:
        raise ValueError(f'Parameters not defined in the database (run manage.py migrate?): {_missing}')

    _value = pl.col('parameter_value')
    for (_group, _parameter), _override in overrides.items():
        _value = pl.when(is_parameter(_group, _parameter)).then(pl.lit(_override)).otherwise(_value)
    experiment_df = (
        experiment_df.with_columns(parameter_value=_value)
        # optuna_n_trials_per_task was removed; the database keeps its membership.
        .filter(pl.col('parameter_name').is_in(['max_epochs', 'accumulate_grad_batches', 'gradient_clip_value', 'optuna_n_trials_per_task']).not_())
        .sort('experiment_id', 'parameter_group_name', 'parameter_name')
    )
    experiment_df
    return experiment_df, tags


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
    print(' '.join(experiments.values_list('alt_id', flat=True)))
    return


if __name__ == "__main__":
    app.run()
