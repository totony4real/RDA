"""Compute the seasonal climatology the soft mask krige anomalies from.

The experiment names its physical ERA5 dataset (``dataset_sources``) and training
period (``dataset_window``). The task writes ``climatology.zarr`` in its directory;
register that store as a saved dataset and name it in an assimilation experiment's
``dataset_sources->physical_climatology_dataset_alt_id``.
"""
from rolling_da.climatology import compute_climatology
from rolling_da.cobalt import TaskContext, TaskSpec
from rolling_da.utils import RUN_DIR, experiment_alt_id_to_dict, parameter, saved_dataset_file_path

OUTPUT_NAME = 'climatology.zarr'


def run(context: TaskContext) -> None:
    parameters = experiment_alt_id_to_dict(context.experiment.alt_id)
    physical_path = saved_dataset_file_path(
        parameter(parameters, 'dataset_sources', 'physical_era5_dataset_alt_id', str),
    )
    context.output_dir.mkdir(parents=True, exist_ok=True)
    compute_climatology(
        physical_path,
        parameter(parameters, 'dataset_window', 'train_start'),
        parameter(parameters, 'dataset_window', 'train_end'),
        context.output_dir/OUTPUT_NAME,
    )


def build(experiment, **kwargs) -> TaskSpec:
    return TaskSpec(
        name='climatology',
        function=run,
        skip=(RUN_DIR/experiment.alt_id/'climatology'/OUTPUT_NAME).is_dir(),
    )
