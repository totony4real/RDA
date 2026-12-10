import csv
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import h5py
import numpy as np
import torch
from einops import rearrange, repeat
from scipy.spatial import KDTree
from torch import Tensor
from torch.nn import Module
import polars

from rolling_da.appa.data.const import (
    ERA5_ATMOSPHERIC_VARIABLES,
    ERA5_SURFACE_VARIABLES,
    SUB_PRESSURE_LEVELS,
    EARTH_RADIUS,
    GEOCENTRIC_GRAV_CONST,
)
from rolling_da.appa.grid import arc_to_chord, create_N320, latlon_to_xyz, xyz_to_latlon


def process_weather_5k_metadata(data_path: Path, save_path: Path) -> None:
    r"""Processes the metadata from the Weather 5k paper dataset and saves it to a file.

    Parameters
    ----------
    data_path : pathlib.Path
        Path to ``meta_info.json`` or its parent directory.
    save_path : pathlib.Path
        Destination JSON path.

    References
    ----------
    .. [1] WEATHER-5K, https://arxiv.org/abs/2406.14399v1.
    """
    # Ensure data_path points to meta_info.json
    if data_path.name != "meta_info.json":
        data_path = data_path / "meta_info.json"

    with open(data_path, "r") as f:
        input_data = json.load(f)

    # Transform data into new format
    output_data = {}
    for station_file, metadata in input_data.items():
        station_id = station_file.replace(".csv", "")
        output_data[station_id] = {
            "lat": metadata["latitude"],
            "lon": metadata["longitude"],
            "ele": metadata["ELEVATION"],
        }

    # Save transformed data
    with open(save_path, "w") as f:
        json.dump(output_data, f, indent=4)


def process_raw_noaa_csv(data_path: Path, save_path: Path) -> None:
    r"""Processes the data from raw NOAA csv files.

    Link to the csv files: https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/2025/

    Parameters
    ----------
    data_path : pathlib.Path
        Directory containing NOAA CSV files.
    save_path : pathlib.Path
        Destination JSON path.
    """

    output_data = {}

    for csv_file in data_path.glob("*.csv"):
        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["LATITUDE"] == "" or row["LONGITUDE"] == "":
                    continue
                station_id = row["STATION"]
                output_data[station_id] = {
                    "lat": float(row["LATITUDE"]),
                    "lon": float(row["LONGITUDE"]),
                    "ele": float(row["ELEVATION"]) if row["ELEVATION"] != "" else None,
                }

    with open(save_path, "w") as f:
        json.dump(output_data, f, indent=4)


def create_observation_mask(
    station_info: polars.DataFrame,
    latitudes: Tensor,
    longitudes: Tensor,
    num_stations: Optional[int] = None,
    seed: int = 0,
) -> Tensor:
    r"""Map a seeded subset of weather stations to flattened grid cells.

    Multiple stations mapping to the same cell produce one index.

    Parameters
    ----------
    station_info : polars.DataFrame
        Station metadata with ``LATITUDE`` and ``LONGITUDE`` columns.
    latitudes, longitudes : Tensor
        Physical grid coordinates in degrees.
    num_stations : int or None, optional
        Number of stations to sample; None selects all stations.
    seed : int, optional
        Station sampling seed.

    Returns
    -------
    Tensor
        Unique flattened grid-cell indices.

    Raises
    ------
    ValueError
        If ``num_stations`` is negative or the coordinates are empty.
    """

    if num_stations is None:
        num_stations = len(station_info)
    if num_stations < 0:
        raise ValueError("num_stations must be non-negative")
    station_info = station_info.sample(num_stations, seed=seed)

    latitudes = torch.as_tensor(latitudes, dtype=torch.float64).flatten().cpu()
    longitudes = torch.as_tensor(longitudes, dtype=torch.float64).flatten().cpu()
    if latitudes.numel() == 0 or longitudes.numel() == 0:
        raise ValueError("latitude and longitude coordinates must be non-empty")

    grid_lat, grid_lon = torch.meshgrid(latitudes, longitudes, indexing="ij")
    grid_xyz = latlon_to_xyz(torch.stack((grid_lat.flatten(), grid_lon.flatten()), dim=-1))
    tree = KDTree(grid_xyz.numpy())

    station_lat_lon = station_info.select('LATITUDE', 'LONGITUDE').to_numpy()
    station_xyz = latlon_to_xyz(torch.as_tensor(station_lat_lon, dtype=torch.float64))
    flattened_indices = tree.query(station_xyz.numpy())[1]

    return torch.tensor(np.unique(flattened_indices), dtype=torch.int64)


def grid_observations(
    state: Tensor,
    station_indices: Tensor,
    channel_indices: Tensor,
) -> Tensor:
    r"""Select channels at grid cells from a physical state.

    Parameters
    ----------
    state : Tensor
        Physical state, shape ``(B, N, C)``.
    station_indices, channel_indices : Tensor
        Flattened grid positions and channel indices.

    Returns
    -------
    Tensor
        Selected values, shape ``(B, M)``.

    Raises
    ------
    ValueError
        If ``state`` does not have shape ``(B, N, C)``.
    """
    if state.ndim != 3:
        raise ValueError("state must have shape (B, N, C)")

    station_indices = torch.as_tensor(station_indices, dtype=torch.int64, device=state.device)
    channel_indices = torch.as_tensor(channel_indices, dtype=torch.int64, device=state.device)
    selected = state.index_select(1, station_indices).index_select(2, channel_indices)
    return selected.flatten(start_dim=1)


def selected_observations(state: Tensor, selections) -> Tensor:
    """Concatenate grid-cell and channel selections from a physical state.

    Parameters
    ----------
    state : Tensor
        Physical state, shape ``(B, N, C)``.
    selections : sequence of tuple
        Pairs of spatial and channel index tensors.

    Returns
    -------
    Tensor
        Concatenated observations, shape ``(B, M)``.
    """
    observations = [
        grid_observations(state, spatial_indices, channel_indices)
        for spatial_indices, channel_indices in selections
        if len(spatial_indices) and len(channel_indices)
    ]
    if not observations:
        return state.new_empty((len(state), 0))
    return torch.cat(observations, dim=1)


@dataclass(frozen=True)
class ObservationSource:
    """A named physical-space observation selection and its error model.

    Parameters
    ----------
    name : str
        Nonempty source name, also used to name its mask artifact.
    spatial_indices : tuple of Tensor
        Flattened physical-grid indices, one tensor per frame for a
        frame-dependent source or one tensor for a fixed source.
    channel_indices : Tensor
        Physical-state channels observed at each selected grid cell.
    variance : float
        Positive finite observation error variance.
    frame_dependent : bool, optional
        Whether the spatial selection varies by frame.
    artifact_metadata : mapping, optional
        Additional metadata included in the mask artifact.

    Raises
    ------
    ValueError
        If the name, selections, frame count or variance is invalid.
    TypeError
        If spatial or channel indices are not integers.
    """

    name: str
    spatial_indices: tuple[Tensor, ...]
    channel_indices: Tensor
    variance: float
    frame_dependent: bool = False
    artifact_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        def index_tensor(value, label):
            result = torch.as_tensor(value)
            if result.ndim != 1:
                raise ValueError(f'{label} must be one-dimensional')
            if (
                result.dtype == torch.bool
                or result.is_floating_point()
                or result.is_complex()
            ):
                raise TypeError(f'{label} must contain integers')
            result = result.to(dtype=torch.int64)
            if (result < 0).any():
                raise ValueError(f'{label} must be non-negative')
            return result

        if not self.name:
            raise ValueError('Observation source name must be non-empty')
        if not self.spatial_indices:
            raise ValueError(f'{self.name} observation source has no frames')
        spatial_indices = tuple(
            index_tensor(indices, f'{self.name} spatial indices')
            for indices in self.spatial_indices
        )
        channel_indices = index_tensor(
            self.channel_indices, f'{self.name} channel indices',
        )
        if not self.frame_dependent and len(spatial_indices) != 1:
            raise ValueError(
                f'Fixed {self.name} observation source must have one mask'
            )
        empty_frames = [
            index for index, indices in enumerate(spatial_indices)
            if len(indices) == 0
        ]
        if empty_frames:
            raise ValueError(
                f'{self.name.capitalize()} observation source contains no physical '
                f'grid cells for frames {empty_frames}'
            )
        if len(channel_indices) == 0:
            raise ValueError(
                f'{self.name.capitalize()} observation source has no channels'
            )
        if not math.isfinite(self.variance) or self.variance <= 0:
            raise ValueError('observation_variance must be positive')
        object.__setattr__(self, 'spatial_indices', spatial_indices)
        object.__setattr__(self, 'channel_indices', channel_indices)
        object.__setattr__(self, 'artifact_metadata', dict(self.artifact_metadata))

    @property
    def artifact_name(self):
        return f'{self.name}_mask.pt'

    def frame_spatial_indices(self, frame_index):
        if frame_index < 0:
            raise IndexError('Observation frame index must be non-negative')
        index = frame_index if self.frame_dependent else 0
        try:
            return self.spatial_indices[index]
        except IndexError as error:
            raise IndexError(
                f'{self.name} observation source has no frame {frame_index}'
            ) from error

    def selection(self, frame_index):
        return self.frame_spatial_indices(frame_index), self.channel_indices

    def size(self, frame_index):
        spatial_indices = self.frame_spatial_indices(frame_index)
        return len(spatial_indices) * len(self.channel_indices)

    def to(self, device):
        return ObservationSource(
            name=self.name,
            spatial_indices=tuple(
                indices.to(device) for indices in self.spatial_indices
            ),
            channel_indices=self.channel_indices.to(device),
            variance=self.variance,
            frame_dependent=self.frame_dependent,
            artifact_metadata=self.artifact_metadata,
        )

    def artifact_payload(self, timestamps, provenance):
        indices = (
            tuple(indices.detach().cpu() for indices in self.spatial_indices)
            if self.frame_dependent
            else self.spatial_indices[0].detach().cpu()
        )
        payload = {
            f'{self.name}_indices': indices,
            'channel_indices': self.channel_indices.detach().cpu(),
            **provenance,
        }
        if self.frame_dependent:
            payload['timestamps'] = timestamps.detach().cpu()
        payload.update(self.artifact_metadata)
        return payload


@dataclass(frozen=True)
class ObservationOperator:
    """Compose ordered observation sources into one differentiable operator.

    Parameters
    ----------
    sources : tuple of ObservationSource
        Nonempty ordered sources with unique names.

    Raises
    ------
    ValueError
        If no sources are supplied or source names are repeated.
    """

    sources: tuple[ObservationSource, ...]

    def __post_init__(self):
        if not self.sources:
            raise ValueError('At least one observation source is required')
        names = [source.name for source in self.sources]
        if len(names) != len(set(names)):
            raise ValueError('Observation source names must be unique')

    def selections(self, frame_index):
        return tuple(source.selection(frame_index) for source in self.sources)

    def __call__(self, state, frame_index):
        return selected_observations(state, self.selections(frame_index))

    def to(self, device):
        return ObservationOperator(tuple(
            source.to(device) for source in self.sources
        ))

    def validate(self, frame_count, position_count, channel_count):
        for source in self.sources:
            if source.frame_dependent and len(source.spatial_indices) != frame_count:
                raise ValueError(
                    f'{source.name.capitalize()} observation source has '
                    f'{len(source.spatial_indices)} masks for {frame_count} frames'
                )
            if any(
                indices.max().item() >= position_count
                for indices in source.spatial_indices
            ):
                raise ValueError(
                    f'{source.name.capitalize()} observation locations are outside '
                    'the physical grid'
                )
            if source.channel_indices.max().item() >= channel_count:
                raise ValueError(
                    f'{source.name.capitalize()} observation channels are outside '
                    'the physical state'
                )

    def variance(self, frame_index, reference):
        return torch.cat([
            reference.new_full((source.size(frame_index),), source.variance)
            for source in self.sources
        ])

    def sample(self, state, frame_index, generator):
        exact = self(state, frame_index)
        variance = self.variance(frame_index, exact)
        noise = torch.randn(
            exact.shape,
            generator=generator,
            dtype=exact.dtype,
            device=exact.device,
        )
        return exact + variance.sqrt()[None] * noise, variance

    def source_slices(self, frame_index):
        slices = {}
        start = 0
        for source in self.sources:
            end = start + source.size(frame_index)
            slices[source.name] = slice(start, end)
            start = end
        return slices

    def latent_window(
        self,
        latent_window,
        frame_indices,
        autoencoder,
        latent_mean,
        latent_effective_std,
        timestamps,
        context,
    ):
        return latent_window_observations(
            latent_window,
            autoencoder,
            latent_mean,
            latent_effective_std,
            timestamps,
            context,
            tuple(self.selections(frame_index) for frame_index in frame_indices),
        )

    def artifact_payloads(self, timestamps, provenance):
        return {
            source.artifact_name: source.artifact_payload(
                timestamps, provenance,
            )
            for source in self.sources
        }


def latent_window_observations(
    latent_window: Tensor,
    autoencoder: Module,
    latent_mean: Tensor,
    latent_effective_std: Tensor,
    timestamps: Tensor,
    context: Optional[Tensor],
    selections,
) -> Tensor:
    """Decode a latent window and apply each frame's physical-space selections.

    Parameters
    ----------
    latent_window : Tensor
        Normalized latent window.
    autoencoder : Module
        Autoencoder used to decode the window.
    latent_mean, latent_effective_std : Tensor
        Latent normalization statistics.
    timestamps : Tensor
        Per-frame date features.
    context : Tensor or None
        Per-frame physical context.
    selections : sequence
        Physical observation selections per frame.

    Returns
    -------
    Tensor
        Concatenated observations for each batch member.

    Raises
    ------
    ValueError
        If ``latent_window`` is not five-dimensional, the selections exceed its length
        or differ in number from the timestamps, or the autoencoder is not in
        deterministic evaluation mode.
    """
    if latent_window.ndim != 5:
        raise ValueError("latent_window must have shape (B, T, H, W, C_latent)")
    if len(selections) > latent_window.shape[1]:
        raise ValueError("observation selections exceed the latent window length")
    if len(timestamps) != len(selections):
        raise ValueError("timestamps and observation selections must have equal length")
    if autoencoder.training or getattr(autoencoder, 'noise', 0) != 0:
        raise ValueError('autoencoder must be in deterministic evaluation mode')

    batch_size = latent_window.shape[0]
    if len(selections) == 0:
        return latent_window.new_empty((batch_size, 0))

    latent = rearrange(
        latent_window[:, :len(selections)] * latent_effective_std.to(latent_window) + latent_mean.to(latent_window),
        'B T H W C -> (B T) (H W) C',
    )
    decode_timestamps = repeat(timestamps[:len(selections)], 'T ... -> (B T) ...', B=batch_size).to(latent_window.device)
    decode_context = None if context is None else repeat(
        context[:len(selections)], 'T ... -> (B T) ...', B=batch_size,
    ).to(latent_window)
    decoded = autoencoder.decode(latent, decode_timestamps, decode_context)
    decoded = rearrange(decoded, '(B T) ... -> B T ...', B=batch_size, T=len(selections))

    observations = []
    for time_index, frame_selections in enumerate(selections):
        observations.append(selected_observations(decoded[:, time_index], frame_selections))

    return torch.cat(observations, dim=1)


def latent_window_station_observations(
    latent_window: Tensor,
    first_observed_frames: int,
    autoencoder: Module,
    latent_mean: Tensor,
    latent_effective_std: Tensor,
    timestamps: Tensor,
    context: Optional[Tensor],
    station_indices: Tensor,
    channel_indices: Tensor,
) -> Tensor:
    r"""Decode and observe the first frames of a standardized latent window.

    The input has shape ``(B, K, H, W, C_latent)``. Results are concatenated in
    time-major order while retaining the batch dimension.

    Parameters
    ----------
    latent_window : Tensor
        Normalized latent window, shape ``(B, K, H, W, C_latent)``.
    first_observed_frames : int
        Number of leading frames to observe.
    autoencoder : Module
        Autoencoder used to decode the window.
    latent_mean, latent_effective_std : Tensor
        Latent normalization statistics.
    timestamps : Tensor
        Per-frame date features.
    context : Tensor or None
        Per-frame physical context.
    station_indices, channel_indices : Tensor
        Observed grid positions and channels.

    Returns
    -------
    Tensor
        Time-major concatenated observations for each batch member.

    Raises
    ------
    ValueError
        If ``latent_window`` is not five-dimensional or ``first_observed_frames`` is
        outside ``[0, K]``.
    """
    if latent_window.ndim != 5:
        raise ValueError("latent_window must have shape (B, K, H, W, C_latent)")
    if not 0 <= first_observed_frames <= latent_window.shape[1]:
        raise ValueError("first_observed_frames must be between zero and K")
    selection = ((station_indices, channel_indices),)
    return latent_window_observations(
        latent_window,
        autoencoder,
        latent_mean,
        latent_effective_std,
        timestamps[:first_observed_frames],
        None if context is None else context[:first_observed_frames],
        (selection,) * first_observed_frames,
    )


def generate_orbit(
    orbital_altitude: float,
    inclination: float,
    initial_phase: float,
    observation_time: int,
    obs_freq: int,
    delay: int = 0,
):
    r"""Generates a satellite orbit trajectory.

    Simulates a circular orbit around Earth, accounting for Earth's rotation and orbital parameters.
    The orbit is defined by its height, inclination and initial phase, and returns latitude/longitude
    coordinates over time. The total orbit time is observation_time + delay.

    The function creates a circular orbit in the equatorial plane and applies
    two rotations: one around the x-axis (inclination) and one around the z-axis (initial phase).
    After, it accounts for Earth's rotation by subtracting the corresponding angular displacement
    from the longitude coordinates.

    Parameters
    ----------
    orbital_altitude : float
        Orbit altitude above Earth's surface in kilometers.
    inclination, initial_phase : float
        Orbit inclination and initial phase in degrees.
    observation_time : int
        Observation duration in hours.
    obs_freq : int
        Observations per hour.
    delay : int, optional
        Hours of orbital motion before observations begin.

    Returns
    -------
    Tensor
        Latitude-longitude trajectory, shape ``(T, F, 2)``.
    """

    height = torch.tensor(orbital_altitude)
    inclination = torch.tensor(inclination)
    initial_phase = torch.tensor(initial_phase)
    observation_time = torch.as_tensor(observation_time)

    inclination = torch.deg2rad(90 - inclination)
    initial_phase = torch.deg2rad(initial_phase)

    R = (EARTH_RADIUS + height) * 1e3  # Earth radius in meters + height in meters

    T = 2 * torch.pi * torch.sqrt(R**3 / GEOCENTRIC_GRAV_CONST) / 3600  # in hours

    delay_distance = 360 * delay / T  # in deg as deg2rad inside latlon_to_xyz
    fly_distance = 360 * (observation_time + delay) / T  # in deg as deg2rad inside latlon_to_xyz

    earth_rotation_delay = 360 * delay / 24
    earth_rotation_end = 360 * (observation_time + delay) / 24

    num_obs = obs_freq * observation_time

    fly_distance = torch.linspace(delay_distance, fly_distance, num_obs + 1)[:-1]
    earth_rotation = torch.linspace(earth_rotation_delay, earth_rotation_end, num_obs + 1)[:-1]

    rot_x = torch.tensor([
        [1, 0, 0],
        [0, torch.cos(inclination), -torch.sin(inclination)],
        [0, torch.sin(inclination), torch.cos(inclination)],
    ])
    rot_z = torch.tensor([
        [torch.cos(initial_phase), -torch.sin(initial_phase), 0],
        [torch.sin(initial_phase), torch.cos(initial_phase), 0],
        [0, 0, 1],
    ])

    # Rotating circle around the equator
    traj = torch.tensor([[-1, 0]]) * fly_distance[..., None]

    traj = latlon_to_xyz(traj)

    # Rotation along x- and z-axis to get the desired orbit
    orbit = torch.einsum("ij,kj->ki", rot_z, torch.einsum("ij,kj->ki", rot_x, traj))

    orbit = xyz_to_latlon(orbit)
    orbit[..., 1] = (orbit[..., 1] - earth_rotation) % 360
    orbit[..., 1] -= 180
    orbit = rearrange(orbit, "(h obs) c -> h obs c", c=2, h=observation_time)

    return orbit


def orbit_to_sparse(
    orbit: Tensor,
    fov: float = 5,
    *,
    latitudes: Optional[Tensor] = None,
    longitudes: Optional[Tensor] = None,
) -> list[Tensor]:
    r"""Converts an orbit trajectory to a sparse visibility mask.

    Creates a sparse mask (i.e. indices) indicating which grid points are visible from the satellite's position,
    based on a field of view (FOV) angle. The default FOV corresponds to ~700-1400km swath width
    for typical Earth observation satellites.

    Parameters
    ----------
    orbit : Tensor
        Latitude-longitude trajectory, shape ``(T, F, 2)``.
    fov : float, optional
        Field-of-view radius in degrees.
    latitudes, longitudes : Tensor or None, optional
        Physical grid coordinates; None uses the default grid.

    Returns
    -------
    list of Tensor
        Flattened visible grid indices for each orbit segment.

    Raises
    ------
    ValueError
        If only one of ``latitudes`` and ``longitudes`` is given, or ``fov`` is outside
        ``(0, 180]``.

    References
    ----------
    .. [1] Sentinel-3 Mission Overview,
       https://sentiwiki.copernicus.eu/web/s3-mission#S3Mission-OverviewofSentinel-3Mission.
    """
    if (latitudes is None) != (longitudes is None):
        raise ValueError('latitudes and longitudes must be provided together')
    if latitudes is None:
        grid = create_N320()
    else:
        grid_latitudes, grid_longitudes = torch.meshgrid(
            torch.as_tensor(latitudes, dtype=torch.float64).flatten(),
            torch.as_tensor(longitudes, dtype=torch.float64).flatten(),
            indexing='ij',
        )
        grid = torch.stack(
            (grid_latitudes.flatten(), grid_longitudes.flatten()), dim=-1,
        )
    if not 0 < fov <= 180:
        raise ValueError('fov must be between 0 and 180 degrees')
    tree = KDTree(latlon_to_xyz(grid).cpu().numpy())
    query_radius = arc_to_chord(math.radians(fov))

    orbit = latlon_to_xyz(orbit).detach().cpu().numpy()

    masks = []
    for hourly_orbit in orbit:
        neighborhoods = tree.query_ball_point(hourly_orbit, query_radius)
        flattened = [index for neighborhood in neighborhoods for index in neighborhood]
        masks.append(torch.tensor(sorted(set(flattened)), dtype=torch.int64))
    return masks


def create_satellite_mask(
    orbital_altitude: float,
    inclination: float,
    initial_phase: float,
    observation_time: int,
    obs_freq: int = 60,
    fov: int = 5,
    delay: int = 0,
    trajectory_dt: int = 1,
    sparse: bool = True,
    latitudes: Optional[Tensor] = None,
    longitudes: Optional[Tensor] = None,
) -> list[Tensor]:
    r"""Creates a visibility mask for a satellite orbit, and returns it either sparsely or densely.

    Parameters
    ----------
    orbital_altitude : float
        Orbit altitude in kilometers.
    inclination, initial_phase : float
        Orbit inclination and initial phase in degrees.
    observation_time : int
        Observation duration in hours.
    obs_freq : int, optional
        Observations per hour.
    fov : float, optional
        Field-of-view radius in degrees.
    delay : int, optional
        Hours of orbital motion before observations begin.
    trajectory_dt : int, optional
        Hours between trajectory steps.
    sparse : bool, optional
        Whether to return flattened indices instead of a dense mask.
    latitudes, longitudes : Tensor or None, optional
        Physical grid coordinates; None uses the default grid.

    Returns
    -------
    list of Tensor or Tensor
        Sparse visible indices per segment, or a dense grid mask.

    Raises
    ------
    ValueError
        If ``trajectory_dt`` is not a positive integer or does not divide
        ``observation_time``.
    """
    if trajectory_dt < 1 or not float(trajectory_dt).is_integer():
        raise ValueError('trajectory_dt must be a positive integer')
    trajectory_dt = int(trajectory_dt)
    orbit = generate_orbit(
        orbital_altitude=orbital_altitude,
        inclination=inclination,
        initial_phase=initial_phase,
        observation_time=observation_time,
        obs_freq=obs_freq,
        delay=delay,
    )
    indices = orbit_to_sparse(
        orbit,
        fov,
        latitudes=latitudes,
        longitudes=longitudes,
    )

    if trajectory_dt > 1:
        if observation_time % trajectory_dt != 0:
            raise ValueError('observation_time must be divisible by trajectory_dt')
        indices = indices[trajectory_dt - 1 :: trajectory_dt]
        # TODO: Better satellite models & change observation time to be the number of steps.

    if sparse:
        return indices

    grid_shape = (len(latitudes), len(longitudes))
    mask = torch.zeros((len(indices), math.prod(grid_shape)), dtype=torch.bool)
    for i, idx in enumerate(indices):
        mask[i, idx] = True

    mask = rearrange(
        mask, "T (LAT LON) -> T LAT LON", LAT=grid_shape[0], LON=grid_shape[1]
    )
    return mask


def create_past_hour_satellite_masks(
    *,
    frame_count: int,
    frame_interval_hours: int,
    latitudes: Tensor,
    longitudes: Tensor,
    orbital_altitude: float,
    inclination: float,
    initial_phase: float,
    obs_freq: int = 60,
    fov: float = 5,
) -> tuple[Tensor, ...]:
    """Return the one-hour swath immediately preceding each frame timestamp.

    Parameters
    ----------
    frame_count : int
        Number of frames.
    frame_interval_hours : int
        Hours between frame timestamps.
    latitudes, longitudes : Tensor
        Physical grid coordinates.
    orbital_altitude : float
        Orbit altitude in kilometers.
    inclination, initial_phase : float
        Orbit inclination and initial phase in degrees.
    obs_freq : int, optional
        Observations per hour.
    fov : float, optional
        Field-of-view radius in degrees.

    Returns
    -------
    tuple of Tensor
        Flattened visible grid indices for each frame.

    Raises
    ------
    ValueError
        If ``frame_count`` or ``frame_interval_hours`` is not positive, or ``obs_freq``
        is not a positive integer.
    """
    if frame_count < 1:
        raise ValueError('frame_count must be positive')
    if frame_interval_hours < 1:
        raise ValueError('frame_interval_hours must be positive')
    if obs_freq < 1 or not float(obs_freq).is_integer():
        raise ValueError('obs_freq must be a positive integer')
    return tuple(create_satellite_mask(
        orbital_altitude=orbital_altitude,
        inclination=inclination,
        initial_phase=initial_phase,
        observation_time=frame_count * frame_interval_hours,
        obs_freq=int(obs_freq),
        fov=fov,
        delay=-frame_interval_hours,
        trajectory_dt=frame_interval_hours,
        latitudes=latitudes,
        longitudes=longitudes,
    ))


def create_variable_mask(idx: Tensor, num_levels: int = len(SUB_PRESSURE_LEVELS)):
    r"""Creates a variable mask for atmospheric and surface variables.

    Constructs a boolean mask for the ERA5 atmospheric and surface variables.

    Parameters
    ----------
    idx : Tensor
        Indices of variables to include.
    num_levels : int, optional
        Number of atmospheric pressure levels.

    Returns
    -------
    Tensor
        Boolean mask over the physical state channels.
    """
    n = len(ERA5_SURFACE_VARIABLES) + len(ERA5_ATMOSPHERIC_VARIABLES) * num_levels
    mask = torch.zeros(n, dtype=torch.bool)
    mask[idx] = True
    return mask


def create_masks(
    masks_config,
    num_steps,
    trajectory_dt,
    delay,
    save=None,
    split_seed=0,
):
    r"""Creates a set of masks from a configuration.

    Parameters
    ----------
    masks_config : sequence
        Mask configurations with name, type, covariance and source settings.
    num_steps : int
        Number of trajectory steps.
    trajectory_dt : int
        Hours between trajectory steps.
    delay : int
        Hours before observations begin.
    save : pathlib.Path or None, optional
        Directory in which to save masks, or None to skip saving.
    split_seed : int, optional
        Seed for splitting station masks.

    Returns
    -------
    tuple
        Satellite masks and covariances, and station assimilation and validation
        masks with their covariances.

    Raises
    ------
    ValueError
        If a mask type is unknown.
    """
    satellite_mask = [torch.empty((0,), dtype=torch.int64) for _ in range(num_steps)]
    stations_mask_assim = torch.empty((0,), dtype=torch.int64)
    stations_mask_valid = torch.empty((0,), dtype=torch.int64)

    satellite_cov = [torch.empty((0,), dtype=torch.float32) for _ in range(num_steps)]
    stations_cov = torch.empty((0,), dtype=torch.float32)

    if save:
        mask_file = h5py.File(save / "masks.h5", "w")
        mask_file.create_group("satellite_masks")
        mask_file.create_group("stations_masks")

    for mask in masks_config:
        if mask.type == "satellite":
            if save:
                mask_file["satellite_masks"].create_group(mask.name)
                for k, v in mask.config.items():
                    mask_file["satellite_masks"][mask.name].attrs[k] = v

            sat_masks = create_satellite_mask(
                observation_time=num_steps * trajectory_dt,
                delay=delay,
                trajectory_dt=trajectory_dt,
                **mask.config,
            )

            for i, sat_mask in enumerate(sat_masks):
                satellite_mask[i] = torch.cat((satellite_mask[i], sat_mask))

                cov_tensor = mask.covariance * torch.ones(len(sat_mask))
                satellite_cov[i] = torch.cat((satellite_cov[i], cov_tensor))

                if save:
                    mask_file["satellite_masks"][mask.name].create_dataset(
                        f"mask_{i}", data=satellite_mask[i]
                    )
        elif mask.type == "stations":
            stations_mask = torch.load(
                f"ground_masks/mask_{mask.config.num_stations}.pt",
                map_location="cpu",
                weights_only=True,
            )

            if stations_mask.dtype == torch.bool:
                # Convert to indices
                last_dim = stations_mask.shape[-1]
                stations_mask = stations_mask.nonzero()
                stations_mask = stations_mask[:, 0] * last_dim + stations_mask[:, 1]

            generator = torch.Generator().manual_seed(split_seed)
            stations_mask = stations_mask[torch.randperm(len(stations_mask), generator=generator)]
            assim_idx = stations_mask[mask.config.num_valid_stations :]
            valid_idx = stations_mask[: mask.config.num_valid_stations]
            stations_mask_assim = torch.cat((stations_mask_assim, assim_idx))
            stations_mask_valid = torch.cat((stations_mask_valid, valid_idx))

            cov_tensor = mask.covariance * torch.ones(len(assim_idx))
            stations_cov = torch.cat((stations_cov, cov_tensor))

            if save:
                mask_file["stations_masks"].create_group(mask.name)
                mask_file["stations_masks"][mask.name].create_dataset(
                    "assimilation", data=stations_mask_assim
                )
                mask_file["stations_masks"][mask.name].create_dataset(
                    "validation", data=stations_mask_valid
                )
                for k, v in mask.config.items():
                    mask_file["stations_masks"][mask.name].attrs[k] = v
        else:
            raise ValueError(f"Unknown mask type: {mask.type}")

    if save:
        # Save some attributes about the masks
        mask_file["satellite_masks"].attrs["blanket_size"] = num_steps
        mask_file["satellite_masks"].attrs["num_stations"] = len(stations_mask_assim)
        mask_file["satellite_masks"].attrs["num_valid_stations"] = len(stations_mask_valid)
        mask_file["satellite_masks"].attrs["num_satellite_masks"] = len(satellite_mask)
        # Save total masks
        mask_file["satellite_masks"].create_dataset("total_mask", data=torch.cat(satellite_mask))
        mask_file["stations_masks"].create_dataset("total_mask_assim", data=stations_mask_assim)
        mask_file["stations_masks"].create_dataset("total_mask_valid", data=stations_mask_valid)
        mask_file.close()

    return (
        (satellite_mask, satellite_cov),
        ((stations_mask_assim, stations_mask_valid), stations_cov),
    )


def mask_state(
    x: Tensor,
    t: int,
    stations_mask: Tensor,
    stations_cov: Tensor,
    satellite_mask: list[Tensor],
    satellite_cov: Tensor,
    stations_variables: Optional[Tensor] = None,
    satellite_variables: Optional[Tensor] = None,
):
    r"""Select physical state values for station and satellite masks.

    Parameters
    ----------
    x : Tensor
        Physical state, shape ``(batch, positions, channels)``.
    t : int
        Time index.
    stations_mask, stations_cov : Tensor
        Station position indices and covariances.
    satellite_mask : list of Tensor
        Satellite position indices per time.
    satellite_cov : sequence of Tensor
        Satellite covariances per time.
    stations_variables, satellite_variables : Tensor or None, optional
        Boolean channel masks for the respective sources.

    Returns
    -------
    values, covariance : Tensor
        Flattened selected values and corresponding covariances.
    """

    obs_list = []
    cov_list = []

    if len(stations_mask) > 0 and stations_variables is not None:
        stations_obs = x[:, stations_mask][:, :, stations_variables]
        # Covariance assumed to be the same for all pressure levels for a given observator
        stations_obs_cov = stations_cov.repeat(stations_obs.shape[-1])
        obs_list.append(stations_obs.flatten())
        cov_list.append(stations_obs_cov)
    if len(satellite_mask[t]) > 0 and satellite_variables is not None:
        satellite_obs = x[:, satellite_mask[t]][:, :, satellite_variables]
        satellite_obs_cov = satellite_cov[t].repeat(satellite_obs.shape[-1])
        obs_list.append(satellite_obs.flatten())
        cov_list.append(satellite_obs_cov)
    return torch.cat(obs_list), torch.cat(cov_list)


def observator_partial(
    blanket: Tensor,
    blanket_id: int,
    context_fn: Callable,
    timestamp_fn: Callable,
    blanket_size: int,
    blanket_stride: int,
    num_latent_channels: int,
    autoencoder: Module,
    latent_mean: Tensor,
    latent_std: Tensor,
    slice_fn: Callable = None,
    mask_fn: Callable = None,
):
    r"""Observation function for masked pixel-space assimilation.

    Parameters
    ----------
    blanket : Tensor
        Flattened latent blanket, shape ``(B, K * N * C)``.
    blanket_id : int
        Blanket index.
    context_fn, timestamp_fn : callable
        Functions returning context and timestamps for a blanket ID.
    blanket_size, blanket_stride : int
        Blanket length and stride.
    num_latent_channels : int
        Number of latent channels.
    autoencoder : Module
        Autoencoder used to decode latent frames.
    latent_mean, latent_std : Tensor
        Latent normalization statistics.
    slice_fn : callable or None, optional
        Function mapping a blanket ID to a frame slice.
    mask_fn : callable
        Function returning masked physical values and covariances for a frame.
        Required: the ``None`` default fails when the first frame is observed.

    Returns
    -------
    Tensor
        Concatenated masked observations.
    """
    blanket = rearrange(
        blanket,
        "B (K N C) -> B K N C",
        K=blanket_size,
        C=num_latent_channels,
    )
    y = []

    if slice_fn is None:
        time_indices = slice(0, blanket_size)
    else:
        time_indices = slice_fn(blanket_id)

    context = context_fn(blanket_id)
    timestamp = timestamp_fn(blanket_id)

    for i, t in enumerate(range(blanket_size)[time_indices]):
        x_p = autoencoder.decode(
            blanket[:, t]
            * latent_std.to(device=blanket.device, dtype=blanket.dtype)
            + latent_mean.to(device=blanket.device, dtype=blanket.dtype),
            timestamp[i : i + 1],
            context[i : i + 1],
        )
        observed_values, _ = mask_fn(x_p, blanket_id * blanket_stride + t)
        y.append(observed_values)
        del x_p

    return torch.cat(y)


def observator_full(
    blanket: Tensor,
    blanket_id: int,
    blanket_size: int,
    num_latent_channels: int,
    slice_fn: Callable[[int], slice] = None,
):
    r"""Observation function for full latent-space assimilation.

    Parameters
    ----------
    blanket : Tensor
        Flattened latent blanket, shape ``(B, K * N * C)``.
    blanket_id : int
        Blanket index.
    blanket_size : int
        Number of frames in the blanket.
    num_latent_channels : int
        Number of latent channels.
    slice_fn : callable or None, optional
        Function mapping a blanket ID to a frame slice.

    Returns
    -------
    Tensor
        Flattened selected latent values.
    """
    z = rearrange(blanket, "B (K N C) -> B K N C", K=blanket_size, C=num_latent_channels)

    if slice_fn is not None:
        return z[:, slice_fn(blanket_id)].flatten()
    else:
        return z.flatten()
