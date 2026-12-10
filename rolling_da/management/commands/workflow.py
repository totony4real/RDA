"""Plan, run and submit registered workflows.

Usage::

    manage.py workflow submit ALT_ID [ALT_ID ...] --workflow W --queue Q --time HH:MM:SS --gpus G \\
        [--tasks-per-job N] [--gpus-per-task K] [--nodes-per-task M] [--stop-before HH:MM:SS] \\
        [--checkpoint-every MINUTES] [--max-resubmits R] [--defer-dependents]
    manage.py workflow run ALT_ID [ALT_ID ...] --workflow W [--gpus 0,1,2,3] [--gpus-per-task K]
    manage.py workflow task ALT_ID TASK --options workflow-options.json    # internal
    manage.py workflow watch [--interval SECONDS]    # on the login node, for --max-resubmits
"""
import datetime
import json
import os
import sys
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from rolling_da import tasks
from rolling_da.cobalt import InvalidWorkflow
from rolling_da.workflows import WORKFLOWS, add_workflow_arguments, get_workflow_definition


COMMAND_OPTIONS = {
    'subcommand', 'alt_ids', 'workflow', 'queue', 'walltime', 'gpus', 'tasks_per_job',
    'gpus_per_task', 'nodes_per_task', 'stop_before', 'checkpoint_every', 'max_resubmits', 'defer_dependents',
    'job', 'interval', 'verbosity', 'settings', 'pythonpath', 'traceback', 'no_color', 'force_color',
    'skip_checks',
}


def builder_options(options):
    """Select parsed options passed to workflow builders.

    Parameters
    ----------
    options : mapping
        Parsed command options.

    Returns
    -------
    dict
        Workflow builder options.
    """
    return {key: value for key, value in options.items() if key not in COMMAND_OPTIONS}


def default_gpus():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        return [device.strip() for device in visible.split(',') if device.strip() not in ('', '-1')]
    import torch
    return [str(index) for index in range(torch.cuda.device_count())]


class Command(BaseCommand):
    help = 'Plan, run and submit registered workflows'
    requires_migrations_checks = True

    def add_arguments(self, parser):
        subcommands = parser.add_subparsers(dest='subcommand', required=True)

        submit = subcommands.add_parser('submit', help='Group pending tasks into Cobalt jobs and queue them')
        submit.add_argument('alt_ids', nargs='+', help='Experiment alternative IDs')
        submit.add_argument('--workflow', required=True, choices=sorted(WORKFLOWS))
        submit.add_argument('--queue', required=True, help='Cobalt queue')
        submit.add_argument('--time', required=True, dest='walltime', help='Walltime, HH:MM:SS or minutes')
        submit.add_argument('--gpus', required=True, type=int, help='GPUs per node')
        submit.add_argument('--tasks-per-job', type=int, default=1, help='Tasks sharing one job (default 1)')
        submit.add_argument('--gpus-per-task', type=int, help='GPUs per task (default: --gpus)')
        submit.add_argument('--nodes-per-task', type=int, default=1, help='Nodes per task (default 1)')
        submit.add_argument(
            '--defer-dependents', action='store_true',
            help=(
                'Submit no job that waits on another job; tasks that would need one (such as a sink '
                'whose dependencies span jobs) stay pending for a later submit'
            ),
        )
        submit.add_argument('--stop-before', help="Exit this long before walltime (default: the workflow's)")
        submit.add_argument(
            '--checkpoint-every', type=float, default=None,
            help=(
                'Backstop checkpoint interval in minutes; 0 turns it off '
                '(default: the method\'s own, 15 for training and 60 for assimilation)'
            ),
        )
        submit.add_argument(
            '--max-resubmits', type=int, default=0,
            help='Times a job with preempted tasks may resubmit itself (default 0)',
        )
        add_workflow_arguments(submit)

        run = subcommands.add_parser('run', help='Run ready tasks on this node within GPU slots')
        run.add_argument('alt_ids', nargs='*', help='Experiment alternative IDs')
        run.add_argument('--workflow', choices=sorted(WORKFLOWS))
        run.add_argument('--gpus', help='Comma-separated GPU IDs (default: all visible)')
        run.add_argument('--gpus-per-task', type=int, help='GPUs per task (default: all)')
        run.add_argument('--job', type=Path, help='Run one Cobalt job file (used by job scripts)')
        add_workflow_arguments(run)

        watch = subcommands.add_parser(
            'watch', help='On the login node, submit the resubmissions that preempted jobs request',
        )
        watch.add_argument('--interval', type=float, default=60.0, help='Seconds between polls (default 60)')

        task = subcommands.add_parser('task', help='Run one task in this process (internal)')
        task.add_argument('alt_id')
        task.add_argument('task_name')
        task.add_argument('--options', type=Path, required=True, help='workflow-options.json')

    def handle(self, *args, **options):
        try:
            getattr(self, f'_{options["subcommand"]}')(options)
        except (InvalidWorkflow, tasks.WorkflowFailed, KeyError, ValueError) as exc:
            raise CommandError(str(exc)) from exc

    def _submit(self, options):
        definition = get_workflow_definition(options['workflow'])
        settings = tasks.SubmitSettings(
            queue=options['queue'],
            walltime=options['walltime'],
            gpus=options['gpus'],
            gpus_per_task=options['gpus_per_task'] or options['gpus'],
            nodes_per_task=options['nodes_per_task'],
            stop_before=options['stop_before'] or definition.stop_before,
            checkpoint_every=options['checkpoint_every'],
            max_resubmits=options['max_resubmits'],
        )
        if settings.nodes_per_task > 1 and options['tasks_per_job'] != 1:
            raise InvalidWorkflow('--nodes-per-task above 1 requires --tasks-per-job 1')
        the_plan = tasks.plan(options['alt_ids'], options['workflow'], builder_options(options))
        if not the_plan.runnable():
            self.stdout.write('Nothing to submit: every task is finished or in an active job.')
            return
        tasks.submit(
            the_plan, settings, tasks_per_job=options['tasks_per_job'],
            defer_dependents=options['defer_dependents'], log=self.stdout.write,
        )

    def _run(self, options):
        if options['job'] is not None:
            tasks.run_job(options['job'], log=self.stdout.write)
            return
        if not options['alt_ids'] or options['workflow'] is None:
            raise InvalidWorkflow('workflow run needs experiment IDs and --workflow, or --job')
        gpus = default_gpus() if options['gpus'] is None else [
            device.strip() for device in options['gpus'].split(',') if device.strip()
        ]
        the_plan = tasks.plan(options['alt_ids'], options['workflow'], builder_options(options))
        if not the_plan.runnable():
            self.stdout.write('Nothing to run: every task is finished or in an active job.')
            return
        outcomes = tasks.run_plan(
            the_plan, gpus, options['gpus_per_task'] or max(1, len(gpus)), log=self.stdout.write,
        )
        preempted = [key for key, outcome in outcomes.items() if outcome is tasks.Outcome.PREEMPTED]
        if preempted:
            self.stdout.write(f'{len(preempted)} task(s) preempted; rerun to resume them.')

    def _watch(self, options):
        if options['interval'] <= 0:
            raise InvalidWorkflow('--interval must be positive')

        def log(message):
            self.stdout.write(f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {message}')
            self.stdout.flush()

        try:
            tasks.watch(interval=options['interval'], log=log)
        except KeyboardInterrupt:
            log('Stopped watching.')

    def _task(self, options):
        try:
            workflow_options = json.loads(options['options'].read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidWorkflow(f'Could not read workflow options: {exc}') from exc
        if not isinstance(workflow_options, dict) or 'workflow' not in workflow_options:
            raise InvalidWorkflow('Workflow options must be a JSON object naming its workflow')
        outcome = tasks.run_task(options['alt_id'], options['task_name'], workflow_options)
        self.stdout.write(f'{options["alt_id"]}/{options["task_name"]} {outcome}.')
        sys.stdout.flush()
