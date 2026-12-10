import polars
import torch
import torch.nn as nn

import rolling_da.appa.observations as observations
from rolling_da.appa.observations import (
    ObservationOperator,
    ObservationSource,
    create_observation_mask,
    create_past_hour_satellite_masks,
    latent_window_observations,
    latent_window_station_observations,
    orbit_to_sparse,
    grid_observations,
)


def test_station_mask_seeded_selection_and_deduplication():
    # Two pairs of stations share a grid cell: (0, 179) is nearest cell 5 = (0, 180),
    # and (0, 1) is nearest cell 4 = (0, 0).
    stations = polars.DataFrame({
        'LATITUDE': [0.0, 0.0, 0.0, 0.0],
        'LONGITUDE': [179.0, 179.0, 1.0, 1.0],
    })
    latitudes = torch.tensor([90.0, 0.0, -90.0])
    longitudes = torch.tensor([-180.0, 0.0, 180.0])

    every_station = create_observation_mask(stations, latitudes, longitudes, 4, seed=7)

    assert every_station.dtype == torch.int64
    assert every_station.tolist() == [4, 5]
    assert torch.equal(create_observation_mask(stations, latitudes, longitudes, seed=7), every_station)
    subset = create_observation_mask(stations, latitudes, longitudes, 2, seed=7)
    assert torch.equal(create_observation_mask(stations, latitudes, longitudes, 2, seed=7), subset)
    assert set(subset.tolist()) <= {4, 5}


def test_station_observations_preserve_batch_dimension():
    state = torch.arange(2 * 5 * 4).reshape(2, 5, 4)

    result = grid_observations(state, torch.tensor([3, 1]), torch.tensor([2, 0]))

    assert result.shape == (2, 4)
    assert torch.equal(result, state[:, [3, 1]][:, :, [2, 0]].flatten(start_dim=1))


def test_observation_operator_composes_sources_variances_and_slices():
    operator = ObservationOperator((
        ObservationSource(
            name='station',
            spatial_indices=(torch.tensor([3, 1]),),
            channel_indices=torch.tensor([2, 0]),
            variance=0.25,
        ),
        ObservationSource(
            name='satellite',
            spatial_indices=(torch.tensor([0]), torch.tensor([2, 4])),
            channel_indices=torch.tensor([1]),
            variance=1.0,
            frame_dependent=True,
        ),
    ))
    state = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)

    result = operator(state, frame_index=1)
    variance = operator.variance(frame_index=1, reference=state)

    assert torch.equal(result, torch.cat((
        state[:, [3, 1]][:, :, [2, 0]].flatten(start_dim=1),
        state[:, [2, 4]][:, :, [1]].flatten(start_dim=1),
    ), dim=1))
    assert torch.equal(variance, torch.tensor([0.25] * 4 + [1.0] * 2))
    assert operator.source_slices(1) == {
        'station': slice(0, 4),
        'satellite': slice(4, 6),
    }


def test_observation_operator_samples_all_sources_with_one_generator():
    operator = ObservationOperator((
        ObservationSource(
            name='first',
            spatial_indices=(torch.tensor([0]),),
            channel_indices=torch.tensor([0]),
            variance=0.25,
        ),
        ObservationSource(
            name='second',
            spatial_indices=(torch.tensor([1]),),
            channel_indices=torch.tensor([0]),
            variance=1.0,
        ),
    ))
    state = torch.tensor([[[2.0], [3.0]]])
    expected_generator = torch.Generator().manual_seed(7)
    expected_noise = torch.randn((1, 2), generator=expected_generator)

    sampled, variance = operator.sample(
        state, frame_index=0, generator=torch.Generator().manual_seed(7),
    )

    assert torch.equal(variance, torch.tensor([0.25, 1.0]))
    assert torch.allclose(
        sampled, torch.tensor([[2.0, 3.0]]) + expected_noise * torch.tensor([[0.5, 1.0]]),
    )


class NonlinearDecoder(nn.Module):
    def decode(self, latent, timestamp, context):
        scale = timestamp.reshape(-1)[0]
        offset = context.reshape(-1)[0]
        return latent.square() * scale + offset


def test_latent_window_station_operator_shape_and_gradient():
    latent = torch.randn(2, 3, 2, 2, 3, requires_grad=True)
    decoder = NonlinearDecoder().eval()

    result = latent_window_station_observations(
        latent,
        first_observed_frames=2,
        autoencoder=decoder,
        latent_mean=torch.tensor([0.1, 0.2, 0.3]),
        latent_effective_std=torch.tensor([1.0, 2.0, 0.5]),
        timestamps=torch.tensor([1.0, 2.0, 3.0]),
        context=torch.tensor([0.0, 1.0, 2.0]),
        station_indices=torch.tensor([0, 3]),
        channel_indices=torch.tensor([0, 2]),
    )

    assert result.shape == (2, 8)
    result.sum().backward()
    assert latent.grad is not None
    assert torch.count_nonzero(latent.grad[:, :2]) > 0
    assert torch.count_nonzero(latent.grad[:, 2]) == 0


def test_orbit_mask_uses_supplied_grid():
    masks = orbit_to_sparse(
        torch.tensor([[[0.0, 0.0]]]),
        fov=1,
        latitudes=torch.tensor([-10.0, 0.0, 10.0]),
        longitudes=torch.tensor([0.0, 90.0]),
    )

    assert len(masks) == 1
    assert torch.equal(masks[0], torch.tensor([2]))


def test_past_hour_masks_select_hour_before_each_frame(monkeypatch):
    orbit_arguments = {}

    def fake_generate_orbit(*args, observation_time, delay, **kwargs):
        orbit_arguments.update(observation_time=observation_time, delay=delay)
        return torch.zeros(observation_time, 1, 2)

    def fake_orbit_to_sparse(orbit, *args, **kwargs):
        return [torch.tensor([index]) for index in range(len(orbit))]

    monkeypatch.setattr(observations, 'generate_orbit', fake_generate_orbit)
    monkeypatch.setattr(observations, 'orbit_to_sparse', fake_orbit_to_sparse)

    masks = create_past_hour_satellite_masks(
        frame_count=2,
        frame_interval_hours=6,
        latitudes=torch.tensor([0.0]),
        longitudes=torch.tensor([0.0]),
        orbital_altitude=800,
        inclination=75,
        initial_phase=0,
    )

    assert orbit_arguments == {'observation_time': 12, 'delay': -6}
    assert [mask.item() for mask in masks] == [5, 11]


def test_latent_window_operator_supports_variable_satellite_masks():
    latent = torch.randn(1, 2, 2, 2, 3, requires_grad=True)
    selections = (
        ((torch.tensor([0]), torch.tensor([0])),),
        ((torch.tensor([1, 3]), torch.tensor([1, 2])),),
    )

    result = latent_window_observations(
        latent,
        NonlinearDecoder().eval(),
        latent_mean=torch.zeros(3),
        latent_effective_std=torch.ones(3),
        timestamps=torch.tensor([1.0, 2.0]),
        context=torch.tensor([0.0, 1.0]),
        selections=selections,
    )

    assert result.shape == (1, 5)
    result.sum().backward()
    assert torch.count_nonzero(latent.grad[:, 0]) > 0
    assert torch.count_nonzero(latent.grad[:, 1]) > 0
