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


@app.cell
def _():
    class Job(enum.Enum):
        FILTERING = enum.auto()
        REANALYSIS = enum.auto()
        DIFFDA = enum.auto()
    class Split(enum.Enum):
        VAL = enum.auto()
        TEST = enum.auto()

    return Job, Split


@app.cell
def _(Job, Split, duckdb_conn):
    job = Job.FILTERING
    split = Split.TEST
    # Every test-split experiment runs 96 frames.
    inference_frame_count = '96'
    # Members sampled together per device; results do not depend on it.
    batch_size = '10'
    forecast = True
    parameter_group_names = []
    conditioning_group = 'mmps'
    physical_climatology_alt_id = None
    soft_mask_settings = {}
    soft_mask_sigmas = []
    if job is Job.FILTERING:
        alt_id = 'exp_cff79f33'
        # Trial 3 of Optuna study exp_281c4f76 (24 frames), latent_crps 0.21358;
        # near-best on frames 0-11 of exp_07fc631e (12 frames) too.
        mmps_coefficient = '6.8431e0'
        mmps_clip = '2.4051e2'
        tags = ("RollingDA", "Filtering")
    elif job is Job.REANALYSIS:
        # Reanalysis only: guide the first frame toward the noised latent truth
        # (reanalysis->initial_state_guidance, variance
        # denoiser_inference->initial_state_noise_scale², strength 1, no clip) and
        # turn off observation guidance (MMPS coefficient 0, whose terms the solver
        # skips): a forecast from the initial state, sampled as one trajectory.
        initial_state_forecast = True
        parameter_group_names.append('reanalysis')
        alt_id = 'exp_089f0b1a'
        # Best trial (32) of Optuna study exp_60059411, latent_crps 0.22838.
        mmps_coefficient = '5.5178e0'
        mmps_clip = '4.7174e2'
        tags = ("APPA", "Reanalysis")
        if initial_state_forecast:
            tags = tags + ('InitialStateGuidance',)
    elif job is Job.DIFFDA:
        # The DiffDA model; its dataset_sources->forecast_experiment_alt_id
        # (exp_93c046a0) names the forecast it corrects, which the DiffDA
        # workflow loads itself.
        alt_id = 'exp_792a1e2e'
        # DiffDA guides its analyses by soft-mask inpainting, not MMPS. The soft
        # mask krige anomalies from the seasonal climatology: ds_85c181cc's
        # day-of-year x hour mean over 1993-2019 (the training period), from
        # exp_8cd682a8's climatology workflow.
        conditioning_group = 'soft_mask'
        physical_climatology_alt_id = 'ds_a9dae48d'
        soft_mask_sigmas = ['5e-1']
        soft_mask_settings = {
            'soft_mask_kernel_size': '11',
            'soft_mask_kriging_range': '4e0',
            'soft_mask_kriging_drift': 'constant',
        }
        tags = ("DiffDA",)
    # DiffDA assimilation samples the model named by diffda_checkpoint; the
    # other methods sample denoiser_checkpoint.
    model_group = 'diffda_checkpoint' if job is Job.DIFFDA else 'denoiser_checkpoint'
    if forecast or initial_state_forecast:
        if conditioning_group != 'mmps':
            raise ValueError('forecast zeroes MMPS guidance; it needs the mmps group')
        mmps_coefficient = '0e0'
        mmps_clip = '0e0'
        tags = tags + ('Forecast',)
    parameter_group_names.append('denoiser_inference')
    derived_enums = {}
    if soft_mask_sigmas:
        derived_enums[('soft_mask', 'soft_mask_sigma')] = soft_mask_sigmas
    if job is Job.REANALYSIS:
        derived_enums[('reanalysis', 'initial_state_guidance')] = [str(initial_state_forecast)]
    rng_seed = None
    if split is Split.VAL:
        tags = tags + ('SplitVal',)
    elif split is Split.TEST:
        derived_enums[('denoiser_inference', 'first_datetime')] = [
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
        rng_seed = '0x77550495058788061673058600070496857033'
        tags = tags + ('SplitTest',)
    parameter_group_names.extend([
        # 'dataset_window',
        'autoencoder_checkpoint',
        'dataset_sources',
        model_group,
        # The Optuna studies tuned with TF32 matmuls (float32_matmul_precision
        # 'high', this group's default); evaluate with the same setting.
        'matmul_precision',
        conditioning_group,
        'sampler_euler',
        'sampler_predictor_corrector',
        'satellite_observations',
        'station_observations',
        'trainer',
    ])
    experiment_df = build_experiment_df(
        duckdb_conn,
        parameter_group_names,
        derived_enums=derived_enums,
    )
    experiment_df = (
        experiment_df.with_columns(
            parameter_value=(pl
                .when((pl.col('parameter_group_name') == model_group) & (pl.col('parameter_name') == 'training_experiment_alt_id')).then(pl.lit(alt_id))
                .when((pl.col('parameter_group_name') == model_group) & (pl.col('parameter_name') == 'training_checkpoint')).then(pl.lit('last'))
                .when((pl.col('parameter_group_name') == 'trainer') & (pl.col('parameter_name') == 'precision')).then(pl.lit('32-true'))
                .when((pl.col('parameter_group_name') == 'denoiser_inference') & (pl.col('parameter_name') == 'inference_frame_count')).then(pl.lit(inference_frame_count))
                .when((pl.col('parameter_group_name') == 'denoiser_inference') & (pl.col('parameter_name') == 'batch_size')).then(pl.lit(batch_size))
                .when((pl.col('parameter_group_name') == 'denoiser_inference') & (pl.col('parameter_name') == 'rng_seed')).then(pl.lit(rng_seed) if rng_seed is not None else pl.col('parameter_value'))
                # .when((pl.col('parameter_group_name') == 'dataset_window') & (pl.col('parameter_name') == 'frame_count')).then(pl.lit('96'))
                # .when((pl.col('parameter_group_name') == 'denoiser_inference') & (pl.col('parameter_name') == 'window_sampling_steps')).then(pl.lit('1.6e1'))
                .otherwise('parameter_value')
            )
        )
        .with_columns(
            parameter_value=(pl
                .when((pl.col('parameter_group_name') == 'mmps') & (pl.col('parameter_name') == 'mmps_coefficient')).then(pl.lit(mmps_coefficient))
                .when((pl.col('parameter_group_name') == 'mmps') & (pl.col('parameter_name') == 'mmps_clip')).then(pl.lit(mmps_clip))
                .otherwise('parameter_value')
            ) if conditioning_group == 'mmps' else (pl
                .when((pl.col('parameter_group_name') == 'dataset_sources') & (pl.col('parameter_name') == 'physical_climatology_dataset_alt_id')).then(pl.lit(physical_climatology_alt_id))
                .when((pl.col('parameter_group_name') == 'soft_mask') & pl.col('parameter_name').is_in(list(soft_mask_settings))).then(
                    pl.col('parameter_name').replace_strict(soft_mask_settings, default=None)
                )
                .otherwise('parameter_value')
            )
        )
        .filter(pl.col('parameter_name').is_in(['max_epochs', 'accumulate_grad_batches', 'gradient_clip_value']).not_())
        .sort('experiment_id', 'parameter_group_name', 'parameter_name')
    )
    if conditioning_group == 'soft_mask' and physical_climatology_alt_id == '???':
        raise ValueError(
            'soft_mask needs dataset_sources->physical_climatology_dataset_alt_id: '
            'run the climatology workflow and register its climatology.zarr'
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
