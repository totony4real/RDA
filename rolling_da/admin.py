import asyncio

from asgiref.sync import sync_to_async
from django.contrib import admin
from django.contrib.auth import get_user_model
from django.core.exceptions import PermissionDenied
from django.http import Http404
from django.shortcuts import render
from django.template.loader import render_to_string
from django.urls import path

from datastar_py import ServerSentEventGenerator as SSE
from datastar_py.django import DatastarResponse, read_signals
from django_experiment_tracker.admin import ParameterValueSearchAdminMixin, ParameterValueAdmin

from rolling_da import models
from rolling_da import visualization


class SavedDatasetFileTagAdmin(admin.TabularInline):
    model = models.SavedDatasetFile.tags.through
    min_num = 0
    extra = 0


class SavedDatasetFileParameterAdmin(ParameterValueAdmin):
    model = models.SavedDatasetFileParameter
    min_num = 0


@admin.register(models.SavedDatasetFile)
class SavedDatasetFileAdmin(admin.ModelAdmin):
    inlines = [
        SavedDatasetFileParameterAdmin,
        # SavedDatasetFileTagAdmin,
    ]


class ExperimentTagAdmin(admin.TabularInline):
    model = models.Experiment.tags.through
    min_num = 0
    extra = 0


class ExperimentParameterAdmin(ParameterValueAdmin):
    model = models.ExperimentParameter


@admin.register(models.Experiment)
class ExperimentAdmin(ParameterValueSearchAdminMixin, admin.ModelAdmin):
    # change_form_template = 'admin/rolling_da/experiment/change_form.html'
    # change_list_template = 'admin/rolling_da/experiment/change_list.html'
    inlines = [
        ExperimentParameterAdmin,
        # ExperimentTagAdmin,
    ]

    def get_urls(self):
        urls = [
            path(
                'rollouts/',
                self.admin_site.admin_view(self.rollout_dashboard),
                name='rolling_da_experiment_rollouts',
            ),
            path(
                '<str:alt_id>/learning-rate-finder/',
                self.admin_site.admin_view(self.learning_rate_finder),
                name='rolling_da_experiment_learning_rate_finder',
            ),
            path(
                '<path:object_id>/training/stream/',
                self.admin_site.admin_view(self.training_stream),
                name='rolling_da_experiment_training_stream',
            ),
            path(
                '<path:object_id>/training/reel/',
                self.admin_site.admin_view(self.training_reel),
                name='rolling_da_experiment_training_reel',
            ),
            path(
                '<path:object_id>/training/',
                self.admin_site.admin_view(self.training_dashboard),
                name='rolling_da_experiment_training',
            ),
        ]
        return urls + super().get_urls()

    def rollout_dashboard(self, request):
        if not self.has_view_or_change_permission(request):
            raise PermissionDenied

        experiment_choices = []
        for experiment in self.get_queryset(request).filter(
            time_completed__isnull=False,
            exit_code=0,
        ).order_by('-pk'):
            try:
                experiment.rollout_workflow = visualization.inference_workflow(
                    experiment
                )
            except visualization.ArtifactError:
                continue
            experiment_choices.append(experiment)
        selected_ids = request.GET.getlist('experiments')
        selected = []
        selection_error = None
        if selected_ids:
            try:
                selected_pks = list(dict.fromkeys(
                    int(value) for value in selected_ids
                ))
            except ValueError:
                selected_pks = []
                selection_error = 'Experiment selections must be integer IDs.'
            by_pk = {
                experiment.pk: experiment
                for experiment in experiment_choices
                if experiment.pk in selected_pks
                and self.has_view_or_change_permission(request, experiment)
            }
            if not selection_error and len(by_pk) != len(selected_pks):
                raise PermissionDenied
            selected = [by_pk[pk] for pk in selected_pks if pk in by_pk]

        try:
            channel = int(request.GET.get('channel', 0))
        except (TypeError, ValueError):
            channel = 0
        trajectory_choices = {
            str(experiment.pk): request.GET.get(
                f'trajectory_{experiment.pk}', 'mean'
            )
            for experiment in selected
        }

        reel = None
        reel_error = selection_error
        if selected and reel_error is None:
            try:
                reel = visualization.load_rollout_comparison(
                    selected,
                    channel,
                    trajectory_choices,
                )
            except visualization.ArtifactError as exc:
                reel_error = str(exc)

        context = {
            **self.admin_site.each_context(request),
            'opts': self.model._meta,
            'title': 'Rollout comparison',
            'experiment_choices': experiment_choices,
            'selected_ids': {str(experiment.pk) for experiment in selected},
            'selected_experiments': selected,
            'selected_channel': channel,
            'reel': reel,
            'reel_error': reel_error,
        }
        return render(
            request,
            'admin/rolling_da/experiment/rollout_dashboard.html',
            context,
        )

    def _get_experiment(self, request, object_id, from_field=None):
        experiment = self.get_object(request, object_id, from_field=from_field)
        if experiment is None:
            raise Http404('Experiment does not exist.')
        if not self.has_view_or_change_permission(request, experiment):
            raise PermissionDenied
        return experiment

    def learning_rate_finder(self, request, alt_id):
        experiment = self._get_experiment(
            request,
            alt_id,
            from_field='alt_id',
        )
        context = {
            **self.admin_site.each_context(request),
            **self._status_context(experiment),
            'opts': self.model._meta,
            'title': f'Learning rate finder: {experiment.alt_id}',
            'learning_rate_results': None,
            'learning_rate_error': None,
        }
        try:
            context['learning_rate_results'] = (
                visualization.load_learning_rate_finder(
                    visualization.train_dir(experiment)/'learning_rate_finder.csv'
                )
            )
        except visualization.ArtifactError as exc:
            context['learning_rate_error'] = str(exc)
        return render(
            request,
            'admin/rolling_da/experiment/learning_rate_finder.html',
            context,
        )

    @staticmethod
    def _status_context(experiment):
        if experiment.exit_code is None:
            label, kind = 'In progress', 'pending'
        elif experiment.exit_code == 0:
            label, kind = 'Successful', 'success'
        else:
            label, kind = f'Failed ({experiment.exit_code})', 'error'
        return {'experiment': experiment, 'status_label': label, 'status_kind': kind}

    def training_dashboard(self, request, object_id):
        experiment = self._get_experiment(request, object_id)
        task_dir = visualization.train_dir(experiment)
        context = {
            **self.admin_site.each_context(request),
            **self._status_context(experiment),
            'opts': self.model._meta,
            'title': f'Training dashboard: {experiment.alt_id}',
            'metrics': {'training': [], 'validation': []},
            'metrics_error': None,
            'reel': None,
            'reel_error': None,
            'stream_enabled': experiment.exit_code is None,
        }
        try:
            context['metrics'] = visualization.load_metrics(task_dir/'metrics.csv')
        except visualization.ArtifactError as exc:
            context['metrics_error'] = str(exc)
        try:
            context['reel'] = visualization.load_reel(experiment, 0)
        except visualization.ArtifactError as exc:
            context['reel_error'] = str(exc)
        return render(
            request,
            'admin/rolling_da/experiment/training_dashboard.html',
            context,
        )

    def training_reel(self, request, object_id):
        experiment = self._get_experiment(request, object_id)
        signals = read_signals(request) or {}
        try:
            channel = int(signals.get('channel', 0))
        except (TypeError, ValueError):
            channel = 0
        try:
            reel = visualization.load_reel(experiment, channel)
            html = render_to_string(
                'admin/rolling_da/experiment/_reel.html',
                {'reel': reel, 'reel_error': None},
                request=request,
            )
            limits = reel['limits']
            frame_count = len(reel['frames'])
            try:
                playhead = int(signals.get('playhead', 0))
            except (TypeError, ValueError):
                playhead = 0
            playhead = min(max(playhead, 0), frame_count - 1)
            visible_count = min(
                max(int(signals.get('visibleFrameCount', 1)), 1),
                frame_count,
            )
            events = [
                SSE.patch_signals({
                    'playing': False,
                    'playhead': playhead,
                    'channel': channel,
                    'channelCount': reel['channel_count'],
                    'frameCount': frame_count,
                    'visibleFrameCount': visible_count,
                    'colorMin': limits['color_min'],
                    'colorMax': limits['color_max'],
                    'autoColorMin': limits['color_min'],
                    'autoColorMax': limits['color_max'],
                    'colorFloor': limits['full_min'],
                    'colorCeiling': limits['full_max'],
                    'errorExtent': limits['error_extent'],
                    'autoErrorExtent': limits['error_extent'],
                    'errorCeiling': limits['full_error_extent'],
                }),
                SSE.patch_elements(html),
            ]
        except (ValueError, visualization.ArtifactError) as exc:
            html = render_to_string(
                'admin/rolling_da/experiment/_reel.html',
                {'reel': None, 'reel_error': str(exc)},
                request=request,
            )
            events = SSE.patch_elements(html)
        if hasattr(request, 'scope'):
            async def async_events():
                for event in events if isinstance(events, list) else [events]:
                    yield event

            return DatastarResponse(async_events())
        return DatastarResponse(events)

    def training_stream(self, request, object_id):
        experiment = self._get_experiment(request, object_id)
        task_dir = visualization.train_dir(experiment)
        metrics_path = task_dir/'metrics.csv'
        sample_path = task_dir/'training_loss_sample.pt'

        async def updates():
            metrics_signature = None
            sample_signature = None
            status = None
            heartbeat = 0
            while True:
                current_metrics = await asyncio.to_thread(
                    visualization.artifact_signature,
                    metrics_path,
                )
                if current_metrics != metrics_signature:
                    try:
                        metrics = await asyncio.to_thread(
                            visualization.load_metrics,
                            metrics_path,
                        )
                        html = await asyncio.to_thread(
                            render_to_string,
                            'admin/rolling_da/experiment/_metrics.html',
                            {'metrics': metrics, 'metrics_error': None},
                        )
                    except visualization.ArtifactError as exc:
                        html = await asyncio.to_thread(
                            render_to_string,
                            'admin/rolling_da/experiment/_metrics.html',
                            {'metrics': None, 'metrics_error': str(exc)},
                        )
                    else:
                        metrics_signature = current_metrics
                    yield SSE.patch_elements(html)

                current_sample = await asyncio.to_thread(
                    visualization.artifact_signature,
                    sample_path,
                )
                if current_sample != sample_signature:
                    sample_signature = current_sample
                    yield SSE.patch_signals({
                        'playing': False,
                        'sampleVersion': str(current_sample),
                    })
                    trigger = await asyncio.to_thread(
                        render_to_string,
                        'admin/rolling_da/experiment/_sample_trigger.html',
                        {
                            'reel_url': request.path.replace('stream/', 'reel/'),
                            'sample_version': (
                                current_sample[0]
                                if current_sample is not None
                                else 'missing'
                            ),
                        },
                    )
                    yield SSE.patch_elements(trigger)

                current_experiment = await models.Experiment.objects.aget(pk=experiment.pk)
                current_status = (
                    current_experiment.exit_code,
                    current_experiment.time_completed,
                )
                if current_status != status:
                    status = current_status
                    html = await asyncio.to_thread(
                        render_to_string,
                        'admin/rolling_da/experiment/_status.html',
                        self._status_context(current_experiment),
                    )
                    yield SSE.patch_elements(html)
                    if current_experiment.exit_code is not None:
                        break

                heartbeat += 2
                if heartbeat >= 15:
                    heartbeat = 0
                    try:
                        user = await get_user_model().objects.aget(pk=request.user.pk)
                    except get_user_model().DoesNotExist:
                        break
                    request.user = user
                    has_permission = await sync_to_async(
                        self.has_view_or_change_permission,
                        thread_sensitive=True,
                    )(request, current_experiment)
                    if not user.is_active or not user.is_staff or not has_permission:
                        break
                    yield ': heartbeat\n\n'

                await asyncio.sleep(2)

        return DatastarResponse(updates())
