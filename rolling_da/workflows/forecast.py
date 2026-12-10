"""Forecast many initial times in ``--forecast-tasks`` tasks writing one store.

Building the workflow (``plan``) creates ``RUN_DIR/<alt-id>/forecast/forecasts.zarr``
at its full size. Each ``forecast_part_<k>`` task forecasts a contiguous run of the
store's chunks; the ``forecast`` sink checks every initial time was written and
writes ``metrics.csv``, the output contract for one initial time, and
``residual_statistics.csv``.
"""
from functools import partial

from rolling_da import utils
from rolling_da.cobalt import InvalidWorkflow, TaskContext, TaskSpec
from rolling_da.forecast import forecast_part, forecast_setup, forecast_sink, prepare_store, split_chunks


def run_part(context: TaskContext, *, chunks) -> None:
    context.require_gpus('Forecasting')
    forecast_part(
        context,
        accelerator=context.accelerator,
        devices=context.devices,
        num_nodes=context.num_nodes,
        chunks=chunks,
        run_dir=utils.RUN_DIR,
    )


def run_sink(context: TaskContext) -> None:
    forecast_sink(context, run_dir=utils.RUN_DIR)


def add_arguments(parser) -> None:
    parser.add_argument(
        '--forecast-tasks', type=int, default=1,
        help='Tasks the forecast initial times are split into, along store chunks (default 1)',
    )


def build(experiment, forecast_tasks=1, **kwargs) -> TaskSpec:
    try:
        setup = forecast_setup(experiment.alt_id, utils.RUN_DIR)
        splits = split_chunks(
            len(setup.data.init_indices), setup.forecast_config.batch_size, 1 if forecast_tasks is None else int(forecast_tasks),
        )
        prepare_store(setup)
    except ValueError as exc:
        raise InvalidWorkflow(f'Forecast {experiment.alt_id}: {exc}') from exc
    parts = tuple(
        TaskSpec(name=f'forecast_part_{index:03d}', function=partial(run_part, chunks=chunks))
        for index, chunks in enumerate(splits)
    )
    return TaskSpec(name='forecast', function=run_sink, dependencies=parts)
