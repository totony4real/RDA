from rolling_da.cobalt import TaskContext, TaskSpec
from rolling_da.diffda_assimilation import diffda_assimilation
from rolling_da.utils import RUN_DIR
from rolling_da.workflows.decode_trajectory import task as decode_trajectory_task


def run(context: TaskContext) -> None:
    context.require_gpus('DiffDA assimilation')
    diffda_assimilation(
        context,
        accelerator=context.accelerator,
        devices=context.devices,
        num_nodes=context.num_nodes,
    )


def add_arguments(parser) -> None:
    parser.add_argument(
        '--decode-diffda-trajectory',
        action='store_true',
        help='Decode DiffDA analyses and compute physical-space diagnostics',
    )


def build(experiment, decode_diffda_trajectory=False, **kwargs) -> TaskSpec:
    task = TaskSpec(
        name='diffda',
        function=run,
        skip=(RUN_DIR/experiment.alt_id/'diffda'/'trajectories.pt').is_file(),
    )
    if decode_diffda_trajectory:
        return decode_trajectory_task(task)
    return task
