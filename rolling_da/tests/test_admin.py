import datetime
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from django_experiment_tracker.models import (
    GitCommit,
    Parameter,
    ParameterGroup,
    ParameterGroupParameter,
    Tag,
)

from rolling_da import visualization
from rolling_da.models import Experiment, ExperimentParameter


def reel_payload():
    values = [[[[0.0] * 32 for _ in range(16)]]][0]
    return {
        'channel': 0,
        'channel_count': 2,
        'shape': [16, 32],
        't_global': 0.5,
        'x': values,
        'xt': values,
        'xhat': values,
        'frames': [{
            'index': 0,
            'datetime': '2020-01-01 00:00 UTC',
            't': 0.25,
            'noise_scale': 0.5,
            'rmse': 0.0,
            'correlation': 1.0,
        }],
        'limits': {
            'color_min': -1.0,
            'color_max': 1.0,
            'full_min': -2.0,
            'full_max': 2.0,
            'error_extent': 0.5,
            'full_error_extent': 1.0,
        },
    }


def rollout_payload():
    values = [[[0.0] * 32 for _ in range(16)]]
    return {
        'channel': 0,
        'channel_count': 2,
        'shape': [16, 32],
        'first_datetime': '2020-01-01T00:00:00+00:00',
        'end_datetime': '2020-01-01T00:00:00+00:00',
        'frames': [{
            'index': 0,
            'datetime': '2020-01-01T00:00:00+00:00',
        }],
        'ground_truth': values,
        'models': [{
            'id': '1',
            'label': 'model_a forecast',
            'workflow': 'forecast',
            'selection': 'mean',
            'member_ids': [0, 1],
            'values': values,
            'frames': [{
                'rmse': 0.0,
                'correlation': 1.0,
                'phase': 'initialized',
            }],
        }],
        'limits': {
            'color_min': -1.0,
            'color_max': 1.0,
            'full_min': -2.0,
            'full_max': 2.0,
            'error_extent': 0.5,
            'full_error_extent': 1.0,
        },
    }


class TrainingDashboardAdminTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        commit = GitCommit.objects.create(
            commit_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
            branch='main',
            commit_sha='b' * 40,
        )
        cls.experiment = Experiment.objects.create(
            git_commit_created=commit,
            git_commit_valid_for=commit,
        )
        cls.user = get_user_model().objects.create_superuser(
            username='admin',
            email='admin@example.com',
            password='password',
        )

    def dashboard_url(self):
        return reverse(
            'admin:rolling_da_experiment_training',
            args=[self.experiment.pk],
        )

    def learning_rate_finder_url(self):
        return reverse(
            'admin:rolling_da_experiment_learning_rate_finder',
            args=[self.experiment.alt_id],
        )

    def rollout_url(self):
        return reverse('admin:rolling_da_experiment_rollouts')

    def test_rollout_dashboard_requires_admin_authentication(self):
        response = self.client.get(self.rollout_url())

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse('admin:login'), response.url)

    def test_rollout_dashboard_renders_global_model_selector(self):
        self.client.force_login(self.user)

        response = self.client.get(self.rollout_url())

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Rollout comparison')
        self.assertContains(response, 'name="experiments"')
        self.assertContains(response, 'Select one or more experiments')

    @patch(
        'rolling_da.admin.visualization.inference_workflow',
        return_value='forecast',
    )
    @patch(
        'rolling_da.admin.visualization.load_rollout_comparison',
        return_value=rollout_payload(),
    )
    def test_rollout_dashboard_renders_synchronized_reel(
        self, load_comparison, inference_workflow
    ):
        self.experiment.time_completed = datetime.datetime.now(datetime.UTC)
        self.experiment.exit_code = 0
        self.experiment.save(update_fields=['time_completed', 'exit_code'])
        self.client.force_login(self.user)

        response = self.client.get(self.rollout_url(), {
            'experiments': [self.experiment.pk],
            f'trajectory_{self.experiment.pk}': '1',
            'channel': '1',
        })

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Inference tape reel')
        self.assertContains(response, 'rolling-da-rollout-reel')
        self.assertContains(response, 'Ground truth and model scale')
        self.assertContains(response, 'id="rollout-previous"')
        self.assertContains(response, 'id="rollout-play"')
        self.assertContains(response, 'id="rollout-next"')
        load_comparison.assert_called_once_with(
            [self.experiment],
            1,
            {str(self.experiment.pk): '1'},
        )

    def test_experiment_changelist_links_to_rollout_dashboard(self):
        self.client.force_login(self.user)

        response = self.client.get(reverse(
            'admin:rolling_da_experiment_changelist'
        ))

        self.assertContains(response, self.rollout_url())

    def test_dashboard_requires_admin_authentication(self):
        response = self.client.get(self.dashboard_url())

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse('admin:login'), response.url)

    @patch('rolling_da.admin.visualization.load_reel', return_value=reel_payload())
    @patch(
        'rolling_da.admin.visualization.load_metrics',
        return_value={'training': [], 'validation': []},
    )
    def test_dashboard_renders_reel_controls(self, load_metrics, load_reel):
        self.client.force_login(self.user)

        response = self.client.get(self.dashboard_url())

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Denoising tape reel')
        self.assertContains(response, 'Visible frames')
        self.assertContains(response, 'x, xt, and xhat scale')
        self.assertContains(response, 'rolling-da-training-sample-reel')
        self.assertContains(response, 'data-ignore-morph')

    @patch('rolling_da.admin.visualization.load_reel', return_value=reel_payload())
    @patch(
        'rolling_da.admin.visualization.load_metrics',
        return_value={
            'training': [{'name': 'loss', 'points': [[1, 0.0, 0.5]]}],
            'validation': [],
        },
    )
    def test_dashboard_loads_plotly_for_metrics(self, load_metrics, load_reel):
        self.client.force_login(self.user)

        response = self.client.get(self.dashboard_url())

        self.assertContains(
            response,
            'plotly.js-basic-dist-min@3.1.0/plotly-basic.min.js',
        )
        self.assertContains(
            response,
            'sha384-7U7ehGKdL5gsFu89O1kYrHLPKpTf6BJ1bIe+nke+R5+CpdiuJCH2K/TG9JuNqq5l',
        )
        self.assertContains(response, 'rolling-da-metrics')
        self.assertContains(response, 'training-metrics-data')

    @patch('rolling_da.admin.visualization.load_reel', return_value=reel_payload())
    def test_reel_endpoint_returns_datastar_events(self, load_reel):
        self.client.force_login(self.user)
        url = reverse(
            'admin:rolling_da_experiment_training_reel',
            args=[self.experiment.pk],
        )

        response = self.client.get(
            url,
            {'datastar': '{"channel": 1}'},
            headers={'Datastar-Request': 'true'},
        )
        content = b''.join(response.streaming_content).decode()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response['Content-Type'], 'text/event-stream')
        self.assertIn('event: datastar-patch-signals', content)
        self.assertIn('event: datastar-patch-elements', content)
        load_reel.assert_called_once_with(self.experiment, 1)

    @patch('rolling_da.admin.visualization.load_reel')
    def test_reel_endpoint_preserves_playhead(self, load_reel):
        payload = reel_payload()
        payload['frames'].append({**payload['frames'][0], 'index': 1})
        for name in ('x', 'xt', 'xhat'):
            payload[name].append(payload[name][0])
        load_reel.return_value = payload
        self.client.force_login(self.user)
        url = reverse(
            'admin:rolling_da_experiment_training_reel',
            args=[self.experiment.pk],
        )

        response = self.client.get(
            url,
            {'datastar': '{"channel": 0, "playhead": 1}'},
            headers={'Datastar-Request': 'true'},
        )
        content = b''.join(response.streaming_content).decode()

        self.assertIn('"playhead":1', content)

    def test_change_form_links_to_dashboard(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse(
            'admin:rolling_da_experiment_change',
            args=[self.experiment.pk],
        ))

        self.assertContains(response, self.dashboard_url())
        self.assertContains(response, self.learning_rate_finder_url())

    @patch(
        'rolling_da.admin.visualization.load_learning_rate_finder',
        return_value={
            'learning_rate': [1e-6, 1e-5],
            'loss': [2.0, 1.5],
        },
    )
    def test_learning_rate_finder_renders_plot_for_alt_id(self, load_results):
        self.client.force_login(self.user)

        response = self.client.get(self.learning_rate_finder_url())

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.experiment.alt_id)
        self.assertContains(response, 'Loss against learning rate')
        self.assertContains(response, 'rolling-da-learning-rate-finder')
        self.assertContains(response, 'learning-rate-finder-data')
        self.assertContains(response, '2 sampled learning rates')
        load_results.assert_called_once_with(
            visualization.train_dir(self.experiment)/'learning_rate_finder.csv'
        )

    def test_learning_rate_finder_returns_404_for_unknown_alt_id(self):
        self.client.force_login(self.user)
        url = reverse(
            'admin:rolling_da_experiment_learning_rate_finder',
            args=['exp_missing'],
        )

        response = self.client.get(url)

        self.assertEqual(response.status_code, 404)

    @patch(
        'rolling_da.admin.visualization.load_learning_rate_finder',
        side_effect=visualization.ArtifactError('Results are unavailable.'),
    )
    def test_learning_rate_finder_displays_artifact_error(self, load_results):
        self.client.force_login(self.user)

        response = self.client.get(self.learning_rate_finder_url())

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Results are unavailable.')


class ExperimentSearchAdminTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        commit = GitCommit.objects.create(
            commit_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
            branch='main',
            commit_sha='c' * 40,
        )
        cls.matching_experiment = Experiment.objects.create(
            git_commit_created=commit,
            git_commit_valid_for=commit,
        )
        cls.other_tag_experiment = Experiment.objects.create(
            git_commit_created=commit,
            git_commit_valid_for=commit,
        )
        cls.other_group_experiment = Experiment.objects.create(
            git_commit_created=commit,
            git_commit_valid_for=commit,
        )
        cls.other_value_experiment = Experiment.objects.create(
            git_commit_created=commit,
            git_commit_valid_for=commit,
        )

        baseline = Tag.objects.create(value='admin-search-baseline')
        candidate = Tag.objects.create(value='admin-search-candidate')
        optimizer = ParameterGroup.objects.create(
            name='admin-search-optimizer',
        )
        scheduler = ParameterGroup.objects.create(
            name='admin-search-scheduler',
        )
        learning_rate = Parameter.objects.create(
            name='admin_search_learning_rate',
            data_type='float',
        )

        cls.matching_experiment.tags.add(baseline)
        cls.other_group_experiment.tags.add(baseline)
        cls.other_value_experiment.tags.add(baseline)
        cls.other_tag_experiment.tags.add(candidate)
        for experiment, group, value in (
            (cls.matching_experiment, optimizer, '0.001'),
            (cls.other_tag_experiment, optimizer, '0.001'),
            (cls.other_group_experiment, scheduler, '0.001'),
            (cls.other_value_experiment, optimizer, '0.01'),
        ):
            membership, _ = ParameterGroupParameter.objects.get_or_create(
                parameter_group=group,
                parameter=learning_rate,
                defaults={'parameter_default_value': '0.001'},
            )
            ExperimentParameter.objects.create(
                experiment=experiment,
                definition=membership,
                value=value,
            )
        cls.user = get_user_model().objects.create_superuser(
            username='search-admin',
            email='search-admin@example.com',
            password='password',
        )

    def search(self, query):
        self.client.force_login(self.user)
        return self.client.get(
            reverse('admin:rolling_da_experiment_changelist'),
            {'q': query},
        )

    def result_ids(self, response):
        return {experiment.pk for experiment in response.context['cl'].result_list}

    def test_search_help_explains_structured_terms(self):
        response = self.search('t:admin-search-baseline')

        self.assertContains(response, 'p:&lt;name&gt;=&lt;value&gt;')

    def test_search_button_precedes_full_width_search_box(self):
        response = self.search('t:admin-search-baseline')
        content = response.content.decode()

        self.assertContains(
            response,
            'rolling_da/experiment-changelist.css',
        )
        self.assertContains(response, 'name="q"')
        self.assertLess(
            content.index('type="submit"'),
            content.index('type="text"'),
        )

    def test_search_filters_by_tag(self):
        response = self.search('t:admin-search-baseline')

        self.assertEqual(self.result_ids(response), {
            self.matching_experiment.pk,
            self.other_group_experiment.pk,
            self.other_value_experiment.pk,
        })

    def test_search_filters_by_parameter_group_presence(self):
        response = self.search('g:admin-search-optimizer')

        self.assertEqual(self.result_ids(response), {
            self.matching_experiment.pk,
            self.other_tag_experiment.pk,
            self.other_value_experiment.pk,
        })

    def test_search_filters_by_parameter_name_and_value(self):
        response = self.search('p:admin_search_learning_rate=1e-3')

        self.assertEqual(self.result_ids(response), {
            self.matching_experiment.pk,
            self.other_tag_experiment.pk,
            self.other_group_experiment.pk,
        })

    def test_search_combines_terms_with_and(self):
        response = self.search(
            't:admin-search-baseline g:admin-search-optimizer '
            'p:admin_search_learning_rate=0.001',
        )

        self.assertEqual(
            self.result_ids(response),
            {self.matching_experiment.pk},
        )
