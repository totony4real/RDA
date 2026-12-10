import datetime
import json
from pathlib import Path
from unittest.mock import patch

from django.test import TestCase

from django_experiment_tracker.models import (
    GitCommit,
    Parameter,
    ParameterGroup,
    ParameterGroupParameter,
)

from rolling_da.apps import create_parameters_and_groups
from rolling_da.models import Experiment, ExperimentParameter


class ParameterDefinitionTests(TestCase):
    def setUp(self):
        ParameterGroup.objects.all().delete()
        Parameter.objects.all().delete()
        create_parameters_and_groups()

    def test_creates_parameters_groups_and_memberships(self):
        frame_count = Parameter.objects.get(name='frame_count')
        dataset_window = ParameterGroup.objects.get(
            name='dataset_window'
        )
        denoiser = ParameterGroup.objects.get(
            name='denoiser'
        )

        self.assertEqual(frame_count.data_type, 'int')
        self.assertEqual(
            ParameterGroupParameter.objects.get(
                parameter_group=dataset_window,
                parameter=frame_count,
            ).parameter_default_value,
            '???',
        )
        self.assertTrue(dataset_window.parameters.filter(pk=frame_count.pk).exists())
        self.assertSetEqual(
            set(
                denoiser.parameters.values_list('name', flat=True)
            ),
            {
                'in_channels',
                'model_name',
                'architecture',
                'mod_features',
                'hidden_channels',
                'hidden_blocks',
                'ffn_factor',
                'attention_heads',
                'qk_norm',
                'rope',
                'patch_size_time',
                'patch_size_height',
                'patch_size_width',
                'dropout',
                'checkpointing',
            },
        )
        self.assertFalse(
            Parameter.objects.filter(
                name__in={
                    'blanket_size',
                    'shape',
                    'patch_size',
                    'window_size',
                },
            ).exists()
        )

    def test_groups_reference_top_level_parameter_definitions(self):
        with (Path(__file__).parents[1] / 'parameters.json').open() as definitions_file:
            definitions = json.load(definitions_file)

        parameter_names = [
            parameter['name'] for parameter in definitions['parameters']
        ]
        self.assertEqual(len(parameter_names), len(set(parameter_names)))
        for group in definitions['parameter_groups']:
            membership_names = [
                membership['name'] for membership in group['parameters']
            ]
            self.assertEqual(len(membership_names), len(set(membership_names)))
            self.assertLessEqual(set(membership_names), set(parameter_names))
            self.assertTrue(
                all('default' in membership for membership in group['parameters'])
            )

    def test_defaults_match_rolling_diffusion_training_configuration(self):
        with (Path(__file__).parents[1] / 'parameters.json').open() as definitions_file:
            definitions = json.load(definitions_file)

        defaults = {
            (group['name'], membership['name']): membership['default']
            for group in definitions['parameter_groups']
            for membership in group['parameters']
        }
        self.assertEqual(
            defaults['dataset_window', 'frame_count'],
            '???',
        )
        self.assertEqual(defaults['dataset_window', 'batch_size'], '64')
        self.assertEqual(defaults['dataset_window', 'num_workers'], '8')
        self.assertEqual(defaults['denoiser', 'in_channels'], '128')
        self.assertEqual(defaults['denoiser', 'architecture'], 'vit')
        self.assertEqual(defaults['trainer', 'precision'], '16-mixed')
        self.assertEqual(defaults['trainer', 'accumulate_grad_batches'], '8')
        self.assertEqual(defaults['denoiser_inference', 'window_sampling_steps'], '32')

    def test_creates_probability_path_parameter_groups(self):
        variance_preserving = ParameterGroup.objects.get(
            name='prob_path_variance_preserving'
        )
        rectified = ParameterGroup.objects.get(
            name='prob_path_rectified'
        )
        elucidated = ParameterGroup.objects.get(
            name='prob_path_elucidated'
        )

        self.assertSetEqual(
            set(variance_preserving.parameters.values_list('name', flat=True)),
            {'alpha', 'eta'},
        )
        self.assertSetEqual(
            set(rectified.parameters.values_list('name', flat=True)),
            {'sigma_min', 'sigma_max'},
        )
        self.assertSetEqual(
            set(elucidated.parameters.values_list('name', flat=True)),
            {'sigma_min', 'sigma_max', 'rho'},
        )
        sigma_min = Parameter.objects.get(name='sigma_min')
        self.assertEqual(
            ParameterGroupParameter.objects.get(
                parameter_group=rectified,
                parameter=sigma_min,
            ).parameter_default_value,
            '1e-3',
        )
        self.assertTrue(
            ParameterGroupParameter.objects.get(
                parameter_group=elucidated,
                parameter=sigma_min,
            ).parameter_default_value,
        )

    def test_creates_diffusion_and_trainer_groups(self):
        expected = {
            'rolling_diffusion_frames': {
                'clean_frame_frac', 'noise_clean_frames',
            },
            'diffusion_frames_erdm': {
                'p_mean', 'p_std', 'noise_alpha',
            },
            'optimizer': {'learning_rate', 'weight_decay'},
            'optimizer_adamw': {'beta_1', 'beta_2'},
            'trainer': {
                'max_epochs', 'precision', 'accumulate_grad_batches',
                'gradient_clip_value',
            },
        }
        for group_name, parameter_names in expected.items():
            group = ParameterGroup.objects.get(name=group_name)
            self.assertSetEqual(
                set(group.parameters.values_list('name', flat=True)),
                parameter_names,
            )

    def test_preserves_existing_records_but_adds_declared_membership(self):
        frame_count = Parameter.objects.get(name='frame_count')
        dataset_window = ParameterGroup.objects.get(
            name='dataset_window'
        )
        frame_count_membership = ParameterGroupParameter.objects.get(
            parameter_group=dataset_window,
            parameter=frame_count,
        )
        window_stride = Parameter.objects.get(name='window_stride')
        frame_count.description = 'Custom description'
        frame_count.data_type = 'str'
        frame_count.save()
        frame_count_membership.parameter_default_value = 'custom'
        frame_count_membership.save()
        dataset_window.description = 'Custom group description'
        dataset_window.save()
        ParameterGroupParameter.objects.filter(
            parameter_group=dataset_window,
            parameter=window_stride,
        ).delete()

        create_parameters_and_groups()

        frame_count.refresh_from_db()
        dataset_window.refresh_from_db()
        frame_count_membership.refresh_from_db()
        self.assertEqual(frame_count.description, 'Custom description')
        self.assertEqual(frame_count.data_type, 'str')
        self.assertEqual(frame_count_membership.parameter_default_value, 'custom')
        self.assertEqual(
            dataset_window.description,
            'Custom group description',
        )
        self.assertTrue(
            dataset_window.parameters.filter(pk=window_stride.pk).exists()
        )

    def test_adds_membership_when_parameter_is_created(self):
        Parameter.objects.get(name='frame_count').delete()

        create_parameters_and_groups()

        frame_count = Parameter.objects.get(name='frame_count')
        dataset_window = ParameterGroup.objects.get(
            name='dataset_window'
        )
        self.assertTrue(
            dataset_window.parameters.filter(pk=frame_count.pk).exists()
        )

    def test_adds_memberships_when_group_is_created(self):
        ParameterGroup.objects.get(name='trainer').delete()

        create_parameters_and_groups()

        trainer = ParameterGroup.objects.get(name='trainer')
        self.assertSetEqual(
            set(trainer.parameters.values_list('name', flat=True)),
            {
                'max_epochs', 'precision', 'accumulate_grad_batches',
                'gradient_clip_value',
            },
        )


class ExperimentParameterLoadingTests(TestCase):
    def test_loads_grouped_and_parsed_experiment_parameters(self):
        commit = GitCommit.objects.create(
            commit_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
            branch='main',
            commit_sha='a' * 40,
        )
        experiment = Experiment.objects.create(
            git_commit_created=commit,
            git_commit_valid_for=commit,
        )
        parameter = Parameter.objects.get(name='noise_clean_frames')
        group = ParameterGroup.objects.get(name='rolling_diffusion_frames')
        membership = ParameterGroupParameter.objects.get(
            parameter_group=group,
            parameter=parameter,
        )
        ExperimentParameter.objects.create(
            experiment=experiment,
            definition=membership,
            value='False',
        )

        from rolling_da.utils import experiment_alt_id_to_dict

        self.assertEqual(
            experiment_alt_id_to_dict(experiment.alt_id),
            {'rolling_diffusion_frames': {'noise_clean_frames': False}},
        )
