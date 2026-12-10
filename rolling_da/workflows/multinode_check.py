"""Dummy training that checks a (multinode) launch through the Cobalt Lightning backend.

One task, ``multinode_check``, runs :func:`rolling_da.multinode_check.check` on the task's
nodes with one process per GPU and writes ``report.json``, including the GPUs every rank
sees. It trains on the CPU (DDP over gloo) and launches no CUDA kernel, so it also runs
where the PyTorch build has no kernels for the GPUs. It reads no experiment parameters,
so any experiment can carry it:

    manage.py workflow submit ALT_ID --workflow multinode_check --queue Q --time 00:30:00 \\
        --gpus 4 --nodes-per-task 2

Rerunning a finished check needs its ``report.json``, ``status.json`` and
``checkpoints/`` deleted.
"""
from functools import partial

from rolling_da.cobalt import TaskContext, TaskSpec


def add_arguments(parser) -> None:
    parser.add_argument(
        '--multinode-check-steps', type=int, default=200,
        help='Optimizer steps of the multinode_check workflow (default 200)',
    )
    parser.add_argument(
        '--multinode-check-step-seconds', type=float, default=0.0,
        help='Seconds each multinode_check step sleeps, to exercise walltime preemption (default 0)',
    )


def run(context: TaskContext, *, steps, step_seconds) -> None:
    from rolling_da.multinode_check import check

    check(
        context.output_dir,
        # One CPU process per GPU keeps the GPU launch layout without CUDA kernels.
        accelerator='cpu',
        devices=max(1, context.devices),
        num_nodes=context.num_nodes,
        steps=steps,
        step_seconds=step_seconds,
        gpus_per_node=context.devices or None,
    )


def build(experiment, multinode_check_steps=200, multinode_check_step_seconds=0.0, **kwargs) -> TaskSpec:
    steps = 200 if multinode_check_steps is None else int(multinode_check_steps)
    if steps < 1:
        raise ValueError('--multinode-check-steps must be at least 1')
    step_seconds = float(multinode_check_step_seconds or 0.0)
    return TaskSpec(name='multinode_check', function=partial(run, steps=steps, step_seconds=step_seconds))
