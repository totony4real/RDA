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
    mo.md("""
    # Diffusion models

    Creates the two latent diffusion models the `train` workflow trains, each a ViT
    denoiser of windows of latent ERA5 states:

    1. **Uniform (APPA)**: every frame of an 8-frame window shares one noise level, as in
       Appa. The reanalysis and forecast experiments sample it, and DiffDA copies its
       settings.
    2. **Rolling diffusion (RDA)**: a 9-frame window whose noise level rises along the
       window (`rolling_diffusion_frames`), the first half clean context. The filtering
       experiments sample it.

    Both train on the latent encoding of 1993 to 2019 and validate on 2020, with the same
    architecture, optimizer and schedule. The values below fetch the paper's models,
    `exp_089f0b1a` (uniform) and `exp_cff79f33` (rolling diffusion).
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
    # Values both models share that differ from the parameter defaults; the defaults are
    # the rest of the paper's settings (the ViT architecture, the rectified probability
    # path from 1e-3 to 1e3, the latent datasets ds_018e0420 and ds_619fb7fe of the
    # autoencoder exp_0485bdcd). Values are written as the database stores them.
    common_values = {
        # Windows per GPU batch. A step sees batch_size x accumulate_grad_batches x GPUs
        # windows: the paper's checkpoints took 78 steps per epoch, about 16 GPUs and
        # 512 windows per step.
        ('dataset_window', 'batch_size'): '8',
        ('trainer', 'accumulate_grad_batches'): '4',
        ('trainer', 'max_epochs'): '30',
        ('trainer', 'precision'): 'bf16-mixed',
        ('trainer', 'gradient_clip_value'): '2e-1',
        ('optimizer', 'learning_rate'): '5.5e-4',
        ('optimizer_adamw', 'beta_2'): '9e-1',
        ('denoiser', 'dropout'): '5e-2',
        # Validate on one batch of 2020 windows per epoch.
        ('dataset_window', 'single_validation_batch'): 'True',
    }
    common_groups = [
        'autoencoder_checkpoint', 'dataset_sources', 'dataset_window', 'denoiser',
        'optimizer', 'optimizer_adamw', 'prob_path_rectified', 'trainer',
    ]
    models = {
        'uniform': {
            'groups': common_groups,
            'values': {
                ('dataset_window', 'frame_count'): '8',
            },
            'tags': ('Denoiser', 'APPA'),
        },
        'rolling': {
            'groups': [*common_groups, 'rolling_diffusion_frames'],
            'values': {
                ('dataset_window', 'frame_count'): '9',
                # int(9 x 0.5) = 4 clean context frames, at the noise level of the first
                # noisy frame.
                ('rolling_diffusion_frames', 'clean_frame_frac'): '5e-1',
                ('rolling_diffusion_frames', 'noise_clean_frames'): 'True',
            },
            'tags': ('Denoiser', 'RollingDA'),
        },
    }
    return common_values, models


@app.cell
def _(common_values, duckdb_conn, models):
    experiment_dfs = {}
    for _name, _model in models.items():
        _df = build_experiment_df(
            duckdb_conn,
            _model['groups'],
            derived_enums={
                key: [value] for key, value in {**common_values, **_model['values']}.items()
            },
        ).sort('experiment_id', 'parameter_group_name', 'parameter_name')
        if _df['experiment_id'].n_unique() != 1:
            raise ValueError(f'Expected exactly one {_name} experiment')
        _unset = _df.filter(
            (pl.col('parameter_value') == '???')
            & pl.col('parameter_name').is_in([
                'physical_climatology_dataset_alt_id',
                'forecast_experiment_alt_id',
            ]).not_()
        )
        if len(_unset):
            raise ValueError(f'{_name}: parameters without values: {_unset.select("parameter_group_name", "parameter_name").rows()}')
        experiment_dfs[_name] = _df
    mo.vstack([
        item
        for _name, _df in experiment_dfs.items()
        for item in (mo.md(f'### {_name.title()}'), _df)
    ])
    return (experiment_dfs,)


@app.function
def get_git_commit():
    git_commit = GitCommit.objects.order_by("-commit_time").first()
    if git_commit is None:
        raise ValueError("No GitCommit records exist. Record a commit first.")
    return git_commit


@app.cell
def _():
    generate_experiments_button = mo.ui.run_button(label="Generate experiments")
    generate_experiments_button
    return (generate_experiments_button,)


@app.cell
def _(duckdb_conn, experiment_dfs, generate_experiments_button, models):
    mo.stop(
        not generate_experiments_button.value,
        mo.md("Click **Generate experiments** when you are ready."),
    )
    _git_commit = get_git_commit()
    experiments = {
        _name: get_or_create_experiments(
            duckdb_conn,
            _df,
            experiment_model=Experiment,
            parameter_model=ExperimentParameter,
            experiment_parameter_table=ExperimentParameter._meta.db_table,
            model_kwargs={
                "git_commit_created": _git_commit,
                "git_commit_valid_for": _git_commit,
            },
            tags=[Tag.objects.get_or_create(value=t)[0] for t in models[_name]['tags']],
        ).get()
        for _name, _df in experiment_dfs.items()
    }
    mo.md(f"{', '.join(f'`{experiment.alt_id}` ({name})' for name, experiment in experiments.items())} created or fetched.")
    return (experiments,)


if __name__ == "__main__":
    app.run()
