
from rolling_da.cobalt import TaskContext, TaskSpec
from rolling_da.filtering import filtering
from rolling_da.utils import RUN_DIR
from rolling_da.workflows.decode_trajectory import task as decode_trajectory_task


def run(context: TaskContext) -> None:
    context.require_gpus('Filtering')

    filtering(
        context,
        accelerator=context.accelerator,
        devices=context.devices,
        num_nodes=context.num_nodes,
    )


def add_arguments(parser) -> None:
    parser.add_argument(
        '--decode-trajectory',
        action='store_true',
        help='Decode filtering analyses and compute physical-space diagnostics',
    )


def build(experiment, decode_trajectory=False, **kwargs) -> TaskSpec:
    filter_task = TaskSpec(
        name='filter',
        function=run,
        skip=(RUN_DIR/experiment.alt_id/'filter'/'trajectories.pt').is_file(),
    )
    if decode_trajectory:
        return decode_trajectory_task(filter_task)
    return filter_task
