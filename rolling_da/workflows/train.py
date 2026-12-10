"""One training task, resumed from its own checkpoint after a walltime preemption.

A walltime stop saves ``train/checkpoints/last.ckpt`` and preempts the task; rerunning
it (by hand or through ``--max-resubmits``) resumes from that checkpoint. Keeping one
checkpoint directory lets ``best.ckpt`` keep its best score across resumes.
"""
from rolling_da.cobalt import TaskContext, TaskSpec
from rolling_da.train import train


def run(context: TaskContext) -> None:
    context.require_gpus('Training')
    checkpoint_path = context.output_dir/'checkpoints'/'last.ckpt'
    train(
        context.experiment.alt_id,
        accelerator=context.accelerator,
        devices=context.devices,
        num_nodes=context.num_nodes,
        output_dir=context.output_dir,
        checkpoint_path=checkpoint_path if checkpoint_path.is_file() else None,
    )


def build(experiment, **kwargs) -> TaskSpec:
    return TaskSpec(name='train', function=run)
