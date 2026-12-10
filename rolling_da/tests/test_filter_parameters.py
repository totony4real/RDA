from django.test import TestCase
from django_experiment_tracker.models import ParameterGroup

from rolling_da.apps import create_parameters_and_groups


class FilterParameterTests(TestCase):
    def test_filtering_groups_and_autoencoder_noise_source(self):
        create_parameters_and_groups()

        expected = {
            'dataset_sources': {
                'physical_era5_dataset_alt_id',
                'latent_era5_dataset_alt_id',
                'latent_statistics_dataset_alt_id',
                'physical_statistics_dataset_alt_id',
                'station_metadata_dataset_alt_id',
                'physical_climatology_dataset_alt_id',
                'forecast_experiment_alt_id',
            },
            'denoiser_inference': {
                'first_datetime',
                'inference_frame_count',
                'ensemble_size',
                'batch_size',
                'rng_seed',
                'window_sampling_steps',
                'initial_state_noise_scale',
            },
            'station_observations': {
                'num_stations',
                'variable_low',
                'variable_high',
                'observation_variance',
            },
            'satellite_observations': {
                'variable_low',
                'variable_high',
                'observation_variance',
                'orbital_altitude',
                'inclination',
                'initial_phase',
                'obs_freq',
                'fov',
            },
            'mmps': {
                'mmps_iterations', 'mmps_coefficient', 'mmps_clip',
                'mmps_tweedie_covariance',
            },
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
