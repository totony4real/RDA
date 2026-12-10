=========
RDA: ERA5
=========

This repository trains latent diffusion models of global ERA5 weather and uses them for data assimilation: filtering, reanalysis, forecasting with rolling, sliding-window and full-trajectory diffusion, and comparisons with DiffDA.
Observations condition the samplers through MMPS guidance or a DiffDA-style soft mask.

Acknowledgements
================

``rolling_da/appa/`` is adapted from `Appa <https://github.com/montefiore-sail/appa>`_ (Andry et al., *Appa: Bending Weather Dynamics with Latent Diffusion Models for Global Data Assimilation*, `arXiv:2504.18720 <https://arxiv.org/abs/2504.18720>`_).

Setup
=====

#. Clone the repository and install its environment:

   .. code:: bash

      git clone -b era5 https://github.com/totony4real/RDA.git
      cd RDA
      uv sync

#. Set ``RUN_DIR`` in ``rolling_da/utils.py`` to your storage location.
   Each experiment runs in ``RUN_DIR/<experiment alternative ID>/``.

Datasets, such as the ERA5 Zarr store, are registered in the database as saved dataset files with their paths.

Dataset paths
-------------

The workflows read each dataset at the path its record holds, and the download scripts below write it there.
Set these paths to where your datasets are, or are to be downloaded to.
``rolling_da/data/dataset_paths.py`` maps each saved dataset file's alternative ID to its path.
Edit the map, then record it in the database:

.. code:: bash

   uv run python -m rolling_da.data.dataset_paths

The scripts below write to the recorded path, or to an output path given on the command line.
They never overwrite an existing file.

ERA5
----

The ERA5 store (``ds_85c181cc``) is a subset of WeatherBench2's 6-hourly ERA5 at 1.5°, which Google hosts in a public bucket (`data guide <https://weatherbench2.readthedocs.io/en/latest/data-guide.html>`_).
It is about 375 GB uncompressed.
To download it to the path recorded for ``ds_85c181cc``:

.. code:: bash

   uv run python -m rolling_da.data.download_era5

ERA5 statistics
---------------

The models standardize ERA5 with its channel-wise means and standard deviations (``ds_b7d208c8``).
The paper's are in the repository, at ``rolling_da/data/era5_statistics.csv``.
To compute them from the ERA5 store and write them to the path recorded for ``ds_b7d208c8``:

.. code:: bash

   uv run python -m rolling_da.data.era5_statistics

The recomputed statistics differ slightly from the paper's, so use ``rolling_da/data/era5_statistics.csv`` to reproduce the paper's encoding exactly.

Weather stations
----------------

The station locations (``ds_6c11983d``) are in the repository, at ``rolling_da/data/station_locations.csv``.
They come from NOAA's `Global Summary of the Day <https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/2025/>`_ for 2025.
``rolling_da/data/station_locations.py`` builds the file from them and writes it to the path recorded for ``ds_6c11983d``:

.. code:: bash

   wget -r -np -nd -A '*.csv' -P gsod-2025 https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/2025/
   uv run python -m rolling_da.data.station_locations gsod-2025 --paper-order

The experiments sample 11,000 of the stations with a fixed seed, so the row order decides which stations are observed.
``--paper-order`` puts the rows in the paper's order, and fails unless the stations are exactly the paper's.

Experiments
-----------

Every run is an *experiment* in ``db.sqlite3``, identified by an alternative ID such as ``exp_aa71e88a``, whose parameter groups (``rolling_da/parameters.json``) configure the model, data, assimilation method and evaluation.
The database in this repository holds every experiment run for this project, including those in the paper.
Browse it in the Django admin (below).
The ``notebooks/configure_*.py`` marimo notebooks create the paper's experiments, but these also already exist in the database.

Browsing the experiments
------------------------

Start the development server:

.. code:: bash

   uv run python manage.py runserver

then open http://127.0.0.1:8000/admin/ and log in as user ``B`` with password ``a``.
The server listens only on this machine; on a remote one, forward the port first with ``ssh -L 8000:localhost:8000 <host>``.
To use your own login instead, run ``uv run python manage.py createsuperuser``.

Tests
-----

.. code:: bash

   uv run python manage.py check
   uv run pytest

``--hypothesis-profile thorough`` runs more examples.

Running the experiment tracker server
=====================================

.. code:: bash

   uv run uvicorn project.asgi:application --port <port> --reload

Running the Marimo notebook server
==================================

.. code:: bash

   uv run marimo edit . --headless --watch

Running workflows
=================

Every computation is a *workflow* run on one or more experiments with ``manage.py workflow run``.
It builds the workflow's task graph for each experiment and runs ready tasks in dependency order on the current machine:

.. code:: bash

   uv run python manage.py workflow run ALT_ID [ALT_ID ...] --workflow W \
       [--gpus 0,1,2,3] [--gpus-per-task K] [workflow options]

``--workflow`` is one of ``autoencoder``, ``climatological_ensemble``, ``climatological_forecast``, ``climatology``, ``diffda``, ``filter``, ``forecast``, ``optuna``, ``reanalysis``, ``soft_mask_tuning`` or ``train``.
``--gpus`` lists the GPU IDs to use (default: all visible, honoring ``CUDA_VISIBLE_DEVICES``) and ``--gpus-per-task`` sets each task's share (default: all of them).
Tasks run concurrently while GPUs are free.
For example, to train two experiments side by side on four GPUs:

.. code:: bash

   uv run python manage.py workflow run exp_a exp_b --workflow train --gpus 0,1,2,3 --gpus-per-task 2

Rerunning a command skips finished tasks and resumes interrupted ones from their checkpoints.

Workflow options
----------------

* ``--decode-trajectory`` (``filter``), ``--decode-reanalysis-trajectory`` (``reanalysis``), ``--decode-diffda-trajectory`` (``diffda``): after assimilating, decode the analyses with the autoencoder and compute physical-space diagnostics in a ``decode_trajectory`` task.
* ``--forecast-tasks N`` (``forecast``): split the experiment's forecasts, one per initial time, among ``N`` tasks (default 1), so they can run on different GPUs at once.
  The initial times are grouped in chunks of ``forecast->batch_size``, and each task forecasts a contiguous run of chunks, so ``N`` must be between 1 and the number of chunks.
  A final ``forecast`` task checks that every initial time was forecast.
* ``--optuna-tasks N`` (``optuna``): run a total of ``N`` Optuna trials (default 1), one per task.
  ``--gpus`` and ``--gpus-per-task`` set how many trials run at once.
  All trials add to the same study, so each suggestion can draw on the trials finished before it.

Outputs and status
------------------

Each task runs in its own subprocess and writes its logs, ``status.json`` and its artifacts under ``RUN_DIR/<alternative-id>/<task-name>/``.
A task's outcome comes only from ``status.json`` (``finished`` or ``preempted``); a missing file means it failed.
To rerun a finished task, delete its outputs and ``status.json``.

Reproducing the paper's results
===============================

``notebooks/compare_analyses.py`` makes the paper's tables and figures from the experiments below, all in ``db.sqlite3``.
Each method is evaluated from four start dates in the test year, 2021-01-21, 2021-03-21, 2021-06-21 and 2021-09-21 (in that order in the table), with a 10-member ensemble over 96 frames (24 days at 6-hour steps), the same station and satellite observations, and the same random seed.

=============  =======================================================  ================  =============================================
Method         Experiments                                              Model             Workflow
=============  =======================================================  ================  =============================================
RDA            ``exp_f288e238 exp_db96a37a exp_4812b83b exp_aaa35b80``  ``exp_cff79f33``  ``filter --decode-trajectory``
APPA           ``exp_67a14cd3 exp_ac1f2faa exp_105b5df0 exp_c18dfd99``  ``exp_089f0b1a``  ``reanalysis --decode-reanalysis-trajectory``
DiffDA         ``exp_67ea3811 exp_5d4af0b9 exp_e55299a2 exp_667d42d3``  ``exp_792a1e2e``  ``diffda --decode-diffda-trajectory``
RDA forecast   ``exp_16ef4668 exp_4fa23f2c exp_446dffdc exp_9d405adb``  ``exp_cff79f33``  ``filter --decode-trajectory``
APPA forecast  ``exp_18936374 exp_9dcd9612 exp_976014e1 exp_1b08ea94``  ``exp_089f0b1a``  ``reanalysis --decode-reanalysis-trajectory``
Climatology    ``exp_2effa5d7 exp_51c2ac51 exp_97231912 exp_b90e4709``  none              ``climatological_ensemble``
=============  =======================================================  ================  =============================================

1. Inputs
---------

Each input is a saved dataset file in the database; point its record at where you placed it, as in `Dataset paths`_:

===============  ================================================================
``ds_85c181cc``  ERA5, 1993-2021, 6-hourly, 240 x 121 equiangular grid with poles
``ds_b7d208c8``  ERA5 channel-wise statistics
``ds_6c11983d``  NOAA 2025 weather station locations (from the `Global Summary of the
                 Day <https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/2025/>`_)
``ds_018e0420``  ERA5 encoded by the autoencoder ``exp_0485bdcd``
``ds_619fb7fe``  Channel-wise statistics of that encoding
===============  ================================================================

The autoencoder itself, experiment ``exp_0485bdcd``, is loaded from ``RUN_DIR/exp_0485bdcd/train/checkpoints/best.pth``.
The ERA5 store comes from WeatherBench2 (see `ERA5`_), its statistics and the station locations are in this repository, and the autoencoder, the encoding and its statistics come from the ``autoencoder`` workflow below.

.. TODO: where to download these inputs and the autoencoder checkpoint.

The autoencoder (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   uv run python manage.py workflow run exp_0485bdcd --workflow autoencoder --gpus-per-task 4

``notebooks/configure_autoencoder.py`` configures ``exp_0485bdcd``.
The workflow's three tasks write to ``RUN_DIR/exp_0485bdcd/``:

#. ``train`` trains the autoencoder on ERA5 from 1993 to 2019 for ``trainer->max_epochs`` epochs.
   A step sees ``dataset_window->batch_size`` x ``trainer->accumulate_grad_batches`` x GPUs: 48 x 2 x 4 = 384 in the paper's run.
   It keeps the weights with the lowest validation loss in ``train/checkpoints/best.pth``.
   A walltime stop saves ``train/checkpoints/last.ckpt``, and rerunning resumes from it.
#. ``encode`` encodes every state from 1993 to 2021 with ``best.pth`` into ``encode/latent_era5.h5``.
#. ``latent_statistics`` computes the encoding's channel means and standard deviations into ``latent_statistics/latent_stats.csv``.

The paper's autoencoder was trained on four GPUs and stopped at its time limit after 3,784 steps, in its 37th epoch.
To reproduce the paper's numbers, either place the paper's encoding and its statistics at the paths recorded for ``ds_018e0420`` and ``ds_619fb7fe``, and skip this workflow, or place the paper's ``best.pth`` at ``RUN_DIR/exp_0485bdcd/train/checkpoints/best.pth`` and run it.
The workflow then skips training and writes the encoding and its statistics to ``encode/latent_era5.h5`` and ``latent_statistics/latent_stats.csv``, where ``rolling_da/data/dataset_paths.py`` points ``ds_018e0420`` and ``ds_619fb7fe``.

2. Train the diffusion models
-----------------------------

.. code:: bash

   uv run python manage.py workflow run exp_089f0b1a exp_cff79f33 --workflow train

``exp_089f0b1a`` is the uniform (APPA) model and ``exp_cff79f33`` the rolling diffusion (RDA) model.
``notebooks/configure_denoiser_training.py`` configures them.
Each saves ``RUN_DIR/<alt-id>/train/checkpoints/last.ckpt``, which the evaluation experiments load.
The effective batch size is ``dataset_window->batch_size`` x ``trainer->accumulate_grad_batches`` x the number of GPUs.

3. RDA, APPA and their forecast baselines
-----------------------------------------

.. code:: bash

   uv run python manage.py workflow run \
       exp_f288e238 exp_db96a37a exp_4812b83b exp_aaa35b80 \
       exp_16ef4668 exp_4fa23f2c exp_446dffdc exp_9d405adb \
       --workflow filter --decode-trajectory

   uv run python manage.py workflow run \
       exp_67a14cd3 exp_ac1f2faa exp_105b5df0 exp_c18dfd99 \
       exp_18936374 exp_9dcd9612 exp_976014e1 exp_1b08ea94 \
       --workflow reanalysis --decode-reanalysis-trajectory --gpus-per-task 1

``notebooks/configure_analysis_eval.py`` configures these experiments.
Reanalysis samples each ensemble member in its own task, so ``--gpus-per-task 1`` runs members on all GPUs at once.

4. DiffDA
---------

DiffDA needs one-step forecasts of the APPA model over 1993-2021 to train on, a model trained on their residuals, and a physical climatology for its soft mask.
``notebooks/configure_forecast.py`` configures the forecasts, ``configure_diffda_training.py`` the model, and ``configure_climatology.py`` the climatology:

.. code:: bash

   # One-step forecasts for every initial time (RUN_DIR/exp_93c046a0/forecast/forecasts.zarr).
   uv run python manage.py workflow run exp_93c046a0 --workflow forecast --forecast-tasks 8 --gpus-per-task 1

   # The DiffDA model, trained on those forecasts' residuals.
   uv run python manage.py workflow run exp_792a1e2e --workflow train

   # Day-of-year x hour climatology of ERA5 over 1993-2019.
   uv run python manage.py workflow run exp_8cd682a8 --workflow climatology

Point the climatology's saved dataset, ``ds_a9dae48d``, at ``RUN_DIR/exp_8cd682a8/climatology/climatology.zarr`` as in `step 1 <1. Inputs_>`_, then assimilate:

.. code:: bash

   uv run python manage.py workflow run \
       exp_67ea3811 exp_5d4af0b9 exp_e55299a2 exp_667d42d3 \
       --workflow diffda --decode-diffda-trajectory

``notebooks/configure_analysis_eval.py`` configures these experiments.

5. Climatology
--------------

.. code:: bash

   uv run python manage.py workflow run \
       exp_2effa5d7 exp_51c2ac51 exp_97231912 exp_b90e4709 \
       --workflow climatological_ensemble --gpus-per-task 1

``notebooks/configure_climatology.py`` configures these experiments.

6. Figures and tables
---------------------

Every evaluation writes ``RUN_DIR/<alt-id>/decode_trajectory/diagnostics.csv`` and ``decoded_trajectories.zarr``.
Open the notebook to compute the tables and draw the figures into ``notebooks/figures/``:

.. code:: bash

   uv run marimo edit notebooks/compare_analyses.py

7. Tuning (optional)
--------------------

The evaluation experiments already carry their tuned values; this step reruns the tuning that chose them.
All tuning uses the validation year, 2020, from the same four start dates as the test runs (2020-01-21, 03-21, 06-21 and 09-21), with a different random seed and shorter trajectories.

MMPS guidance (Optuna)
~~~~~~~~~~~~~~~~~~~~~~

``notebooks/configure_optuna_study.py`` configures the studies.
Each trial runs the experiment once per start date with the suggested values and is scored by latent CRPS.
Each ``optuna_<k>`` task is one trial: ``--optuna-tasks`` sets the number of trials and ``--gpus-per-task`` how many run at once.

.. list-table::
   :header-rows: 1

   * - Method
     - Study
     - Frames
     - ``mmps_coefficient``
     - ``mmps_clip``
     - Trials
     - Chosen trial
   * - APPA
     - ``exp_60059411``
     - 12
     - 1 to 20
     - 0 to 600
     - 48 (40 completed)
     - 32, the best: coefficient 5.5178, clip 471.74
   * - RDA
     - ``exp_281c4f76``
     - 24
     - 1 to 10
     - 0 to 400
     - 12 (7 completed)
     - 3: coefficient 6.8431, clip 240.51

The studies are stored in ``optuna.log`` beside ``db.sqlite3``, which holds the paper's trials; browse them with ``uv run optuna-dashboard optuna.log``.
Rerunning a study with that file in place adds trials to it, so rename the log file to start a new study.
Optuna's sampler is not seeded, so new studies suggest different values.

.. code:: bash

   mv optuna.log optuna.paper.log
   uv run python manage.py workflow run exp_60059411 --workflow optuna --optuna-tasks 48 --gpus-per-task 1
   uv run python manage.py workflow run exp_281c4f76 --workflow optuna --optuna-tasks 12 --gpus-per-task 1

Soft mask (DiffDA)
~~~~~~~~~~~~~~~~~~

``notebooks/configure_soft_mask_tuning.py`` configures ``exp_27442bc8``, which tunes the soft mask against the one-step forecasts of ``exp_93c046a0`` and the climatology ``ds_a9dae48d``, so it needs the forecast and climatology of `step 4 <4. DiffDA_>`_.
It scores every 8th frame of each start date:

.. code:: bash

   uv run python manage.py workflow run exp_27442bc8 --workflow soft_mask_tuning --gpus-per-task 1

#. **Kriging** (result in ``kriging/kriging.json``).
   The best was kernel size 11, range 4 and constant drift.
#. **Width** (result in ``soft_mask_tuning/result.json``).
   The top three ``sigma`` values were 1, 1.5 and 0.5.

Those three widths were then compared in 12-frame DiffDA runs on the validation dates, configured by ``notebooks/configure_analysis_eval.py``:

.. code:: bash

   uv run python manage.py workflow run \
       exp_8309a5c1 exp_80a79d73 exp_7eb59e28 exp_29a97fce \
       exp_78dbd69a exp_966d3dbb exp_aef65613 exp_f8b4b362 \
       exp_30eed6a5 exp_32255fa8 exp_7bbb35ff exp_3573efd0 \
       --workflow diffda --gpus-per-task 1

The rows are sigma 0.5, 1 and 1.5.
Sigma 0.5 scored best and is the value the DiffDA evaluation uses.
