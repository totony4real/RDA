from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rolling_da.cobalt import TaskSpec
from rolling_da.workflows import autoencoder, climatological_ensemble, climatological_forecast, climatology, diffda, filter, forecast, multinode_check, reanalysis, soft_mask_tuning, train, optuna_


WorkflowBuilder = Callable[..., TaskSpec]
WorkflowArgumentRegistrar = Callable[[Any], None]


def _no_arguments(parser) -> None:
    pass


@dataclass(frozen=True, slots=True)
class WorkflowDefinition:
    builder: WorkflowBuilder
    add_arguments: WorkflowArgumentRegistrar = _no_arguments
    # How long before walltime a task must have exited, as HH:MM:SS.
    stop_before: str = '00:05:00'
    # A task starts only with at least this many seconds left: one checkpoint save.
    minimum_start_seconds: int = 600


WORKFLOWS: dict[str, WorkflowDefinition | WorkflowBuilder] = {
    'autoencoder': WorkflowDefinition(
        autoencoder.build, stop_before='00:15:00', minimum_start_seconds=1200,
    ),
    'climatological_ensemble': WorkflowDefinition(climatological_ensemble.build),
    'climatological_forecast': WorkflowDefinition(climatological_forecast.build),
    'climatology': WorkflowDefinition(climatology.build),
    'diffda': WorkflowDefinition(diffda.build, diffda.add_arguments),
    'filter': WorkflowDefinition(filter.build, filter.add_arguments),
    'forecast': WorkflowDefinition(forecast.build, forecast.add_arguments),
    'multinode_check': WorkflowDefinition(multinode_check.build, multinode_check.add_arguments),
    'reanalysis': WorkflowDefinition(reanalysis.build, reanalysis.add_arguments),
    'optuna': WorkflowDefinition(optuna_.build, optuna_.add_arguments),
    'soft_mask_tuning': WorkflowDefinition(soft_mask_tuning.build),
    'train': WorkflowDefinition(
        train.build, stop_before='00:15:00', minimum_start_seconds=1200,
    ),
}


def get_workflow_definition(name: str) -> WorkflowDefinition:
    try:
        workflow = WORKFLOWS[name]
    except KeyError as exc:
        raise KeyError(f'Unknown workflow {name!r}') from exc
    return workflow if isinstance(workflow, WorkflowDefinition) else WorkflowDefinition(workflow)


def get_workflow_builder(name: str) -> WorkflowBuilder:
    try:
        workflow = WORKFLOWS[name]
    except KeyError as exc:
        raise KeyError(f'Unknown workflow {name!r}') from exc
    return workflow.builder if isinstance(workflow, WorkflowDefinition) else workflow


def add_workflow_arguments(parser) -> None:
    for workflow in WORKFLOWS.values():
        if isinstance(workflow, WorkflowDefinition):
            workflow.add_arguments(parser)
