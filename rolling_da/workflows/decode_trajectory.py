
from rolling_da.cobalt import TaskContext, TaskSpec
from rolling_da.trajectory_decoding import decode_trajectory


def run(context: TaskContext) -> None:
    context.require_gpus('Trajectory decoding')
    if len(context.dependency_dirs) != 1:
        raise RuntimeError('Trajectory decoding requires exactly one trajectory task dependency')

    decode_trajectory(
        context.experiment.alt_id,
        accelerator=context.accelerator,
        devices=context.devices,
        input_dir=next(iter(context.dependency_dirs.values())),
        output_dir=context.output_dir,
        num_nodes=context.num_nodes,
    )


def task(filter_or_reanalysis_task: TaskSpec) -> TaskSpec:
    return TaskSpec(
        name='decode_trajectory',
        function=run,
        dependencies=(filter_or_reanalysis_task,),
    )
