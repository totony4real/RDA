"""Train the autoencoder, encode ERA5 with it, and compute the latent statistics.

``train`` writes ``train/checkpoints/best.pth``, the weights every later task loads
(``autoencoder_checkpoint->training_checkpoint`` ``best``). ``encode`` writes
``encode/latent_era5.h5``, every state from ``dataset_window->train_start`` to
``test_end``, and ``latent_statistics`` writes ``latent_statistics/latent_stats.csv``,
the channel statistics of the whole encoding. Register the last two as saved
datasets and name them in ``dataset_sources->latent_era5_dataset_alt_id`` and
``latent_statistics_dataset_alt_id``.

A run directory that already holds ``best.pth`` but no training checkpoint, such as
the paper's autoencoder downloaded into place, skips training. A walltime stop during
training saves ``train/checkpoints/last.ckpt``; rerunning resumes from it.
"""
import datetime

from rolling_da.autoencoder_training import BEST_WEIGHTS_NAME, train_autoencoder
from rolling_da.cobalt import TaskContext, TaskSpec
from rolling_da.latent_encoding import encode_era5, latent_statistics, write_latent_statistics
from rolling_da.ml_models import load_autoencoder
from rolling_da.utils import RUN_DIR, experiment_alt_id_to_dict, parameter, saved_dataset_file_path

ENCODING_NAME = 'latent_era5.h5'
STATISTICS_NAME = 'latent_stats.csv'


def run_train(context: TaskContext) -> None:
    context.require_gpus('Autoencoder training')
    checkpoint_path = context.output_dir/'checkpoints'/'last.ckpt'
    train_autoencoder(
        context.experiment.alt_id,
        accelerator=context.accelerator,
        devices=context.devices,
        num_nodes=context.num_nodes,
        output_dir=context.output_dir,
        checkpoint_path=checkpoint_path if checkpoint_path.is_file() else None,
    )


def run_encode(context: TaskContext) -> None:
    context.require_gpus('Encoding')
    parameters = experiment_alt_id_to_dict(context.experiment.alt_id)
    context.output_dir.mkdir(parents=True, exist_ok=True)
    encode_era5(
        # The run directory holding this task's, and so the training task's, directory.
        load_autoencoder(parameters, context.experiment.alt_id, 'best', run_dir=context.output_dir.parent.parent),
        saved_dataset_file_path(parameter(parameters, 'dataset_sources', 'physical_era5_dataset_alt_id', str)),
        saved_dataset_file_path(parameter(parameters, 'dataset_sources', 'physical_statistics_dataset_alt_id', str)),
        datetime.datetime.fromisoformat(parameter(parameters, 'dataset_window', 'train_start', str)),
        datetime.datetime.fromisoformat(parameter(parameters, 'dataset_window', 'test_end', str)),
        context.output_dir/ENCODING_NAME,
        num_workers=parameter(parameters, 'dataset_window', 'num_workers', int),
    )


def run_latent_statistics(context: TaskContext) -> None:
    mean, std = latent_statistics(context.dependency_dirs['encode']/ENCODING_NAME)
    context.output_dir.mkdir(parents=True, exist_ok=True)
    write_latent_statistics(mean, std, context.output_dir/STATISTICS_NAME)


def build(experiment, **kwargs) -> TaskSpec:
    run_dir = RUN_DIR/experiment.alt_id
    checkpoints = run_dir/'train'/'checkpoints'
    train = TaskSpec(
        name='train',
        function=run_train,
        skip=(checkpoints/BEST_WEIGHTS_NAME).is_file() and not (checkpoints/'last.ckpt').is_file(),
    )
    encode = TaskSpec(
        name='encode',
        function=run_encode,
        dependencies=(train,),
        skip=train.skip and (run_dir/'encode'/ENCODING_NAME).is_file(),
    )
    return TaskSpec(
        name='latent_statistics',
        function=run_latent_statistics,
        dependencies=(encode,),
        skip=encode.skip and (run_dir/'latent_statistics'/STATISTICS_NAME).is_file(),
    )
