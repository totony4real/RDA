"""Score climatology as an ensemble forecast (:mod:`rolling_da.climatological_ensemble`).

``climatological_ensemble`` writes the latent trajectories of the same dates in every
training year, and ``decode_trajectory`` decodes and scores them like a sampled
ensemble.
"""
from rolling_da.climatological_ensemble import climatological_ensemble
from rolling_da.cobalt import TaskContext, TaskSpec
from rolling_da.utils import RUN_DIR
from rolling_da.workflows.decode_trajectory import task as decode_trajectory_task

TASK_NAME = 'climatological_ensemble'


def run(context: TaskContext) -> None:
    climatological_ensemble(context.experiment.alt_id, context.output_dir)


def build(experiment, **kwargs) -> TaskSpec:
    ensemble_task = TaskSpec(
        name=TASK_NAME,
        function=run,
        skip=(RUN_DIR/experiment.alt_id/TASK_NAME/'trajectories.pt').is_file(),
    )
    return decode_trajectory_task(ensemble_task)
