"""Score the seasonal climatology as a forecast (:mod:`rolling_da.climatological_forecast`).

The one task is named ``decode_trajectory`` so its ``decoded_trajectories.zarr`` and
``diagnostics.csv`` sit where every decoded trajectory's do.
"""
from rolling_da.climatological_forecast import climatological_forecast
from rolling_da.cobalt import TaskContext, TaskSpec
from rolling_da.utils import RUN_DIR

TASK_NAME = 'decode_trajectory'


def run(context: TaskContext) -> None:
    climatological_forecast(context.experiment.alt_id, context.output_dir)


def build(experiment, **kwargs) -> TaskSpec:
    return TaskSpec(
        name=TASK_NAME,
        function=run,
        skip=(RUN_DIR/experiment.alt_id/TASK_NAME/'decoded_trajectories.zarr').is_dir(),
    )
