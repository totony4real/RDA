import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup:
    import dataclasses
    import datetime
    import os
    from pathlib import Path
    from shutil import which

    import marimo as mo
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import numpy as np
    import polars
    import torch

    from rolling_da.appa.data.const import (
        CMAPS_SURF,
        ERA5_ATMOSPHERIC_VARIABLES,
        ERA5_SURFACE_VARIABLES,
        ERA5_VARIABLES,
        PRETTY_VAR_NAMES,
        SUB_PRESSURE_LEVELS,
    )
    from rolling_da.appa.data.transforms import StandardizeTransform
    from rolling_da.appa.observations import ObservationOperator, ObservationSource
    from rolling_da.climatology import Climatology
    from rolling_da.conditioning import KRIGING_DRIFTS, Grid, SoftMaskSettings, frame_field
    from rolling_da.datasets import ERA5Dataset
    import rolling_da.utils

    if not os.getenv("DJANGO_SETTINGS_MODULE"):
        rolling_da.utils.initialize_django_in_notebook()

    import rolling_da.assimilation as assimilation

    pt = 1 / 72.27
    page_width = 397.48499 * pt * 2
    plt.style.use(Path(__file__).with_name("style.mplstyle"))
    if which("latex") is None:
        plt.rcParams["text.usetex"] = False
        plt.rcParams["font.serif"] = ["DejaVu Serif"]


@app.cell
def _():
    mo.md(r"""
    # Station and satellite observation operators

    This notebook rebuilds the observation operator of an assimilation experiment
    through the shared assimilation layer (`assimilation.load_config`,
    `configure_inference`, `prepare_data`, `build_observation_operator`), so the
    stations, swaths, channels and variances are the ones the experiment's methods
    use. The satellite controls start from the experiment's `satellite_observations`
    group; moving them overrides that group only here.

    Observations are the experiment's own realizations (`SampledObservations`, drawn on
    the CPU; a GPU run draws different noise), or exact values when noise is off.
    Values are standardized as they are during assimilation.
    """)
    return


@app.cell
def _():
    # A validation-split reanalysis run from 2020-01-21 (a trial of Optuna study
    # exp_60059411). Validation runs share its seed and observation settings, so they
    # have the same stations and swaths. Tune on validation; never look at test runs.
    experiment_alt_id = "exp_8453d01a"
    config = assimilation.load_config(experiment_alt_id, "visualize_observation_operators")
    # No sampler is built, so no diffusion frames: only the frame count, start date and
    # seed are used.
    inference = assimilation.configure_inference(config.parameters, diffusion_frames=None)
    seeds = assimilation.derive_seeds(inference.rng_seed, inference.first_datetime)
    data = assimilation.prepare_data(config, inference, inference.frame_count)
    return config, data, inference, seeds


@app.cell
def _(data, inference):
    channels = [(_variable, None) for _variable in ERA5_SURFACE_VARIABLES]
    channels.extend(
        (_variable, _level)
        for _variable in ERA5_ATMOSPHERIC_VARIABLES
        for _level in SUB_PRESSURE_LEVELS
    )
    if len(channels) != data.physical_channel_count:
        raise ValueError(
            f"{len(channels)} channel labels for {data.physical_channel_count} physical channels"
        )
    def _pretty(variable):
        # Underscores would break LaTeX labels.
        return PRETTY_VAR_NAMES.get(variable, variable.replace("_", " "))

    channel_labels = [
        _pretty(_variable) if _level is None else f"{_pretty(_variable)} at {_level} hPa"
        for _variable, _level in channels
    ]
    frame_dates = [
        datetime.datetime(*_date.tolist())
        for _date in data.dates[:inference.frame_count]
    ]
    return channel_labels, channels, frame_dates


@app.cell
def _(channels, data):
    _plot_longitudes = (data.longitudes.numpy() + 180) % 360 - 180
    _longitude_order = np.argsort(_plot_longitudes)
    _plot_longitudes = _plot_longitudes[_longitude_order]
    _latitudes = data.latitudes.numpy()

    def to_grid(values):
        """Reshape a flat field to latitude by sorted longitude.

        Parameters
        ----------
        values : array-like
            Flattened physical-grid values.

        Returns
        -------
        numpy.ndarray
            Grid with longitudes sorted for plotting.
        """
        return np.asarray(values, dtype=np.float64).reshape(
            data.physical_grid_shape
        )[:, _longitude_order]

    def draw_map(axis, values, cmap, norm):
        mesh = axis.pcolormesh(
            _plot_longitudes,
            _latitudes,
            to_grid(values),
            cmap=cmap,
            norm=norm,
            shading="auto",
            edgecolors="none",
            linewidth=0,
            antialiased=False,
            rasterized=True,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        return mesh

    def field_norm(values):
        _low, _high = np.nanpercentile(values, [1, 99])
        if _low == _high:
            _low, _high = _low - 1, _high + 1
        return mcolors.Normalize(vmin=_low, vmax=_high)

    def channel_cmap(channel_index):
        return CMAPS_SURF.get(channels[channel_index][0], "viridis")

    def add_colorbar(figure, mappable, axes, orientation="vertical"):
        """Add a thin colorbar beside or below a group of axes.

        Parameters
        ----------
        figure : matplotlib.figure.Figure
            Figure containing the axes.
        mappable : matplotlib.cm.ScalarMappable
            Mappable supplying colors and normalization.
        axes : array-like
            Axes alongside which to place the colorbar.
        orientation : {'vertical', 'horizontal'}, optional
            Colorbar orientation.

        Returns
        -------
        matplotlib.colorbar.Colorbar
            Created colorbar.
        """
        _boxes = [_axis.get_position() for _axis in np.ravel(axes)]
        _x0, _x1 = min(_box.x0 for _box in _boxes), max(_box.x1 for _box in _boxes)
        _y0, _y1 = min(_box.y0 for _box in _boxes), max(_box.y1 for _box in _boxes)
        _width, _height = figure.get_size_inches()
        _pad = 0.5 * plt.rcParams["axes.labelsize"] * pt
        if orientation == "vertical":
            _bounds = [_x1 + _pad / _width, _y0, 0.01, _y1 - _y0]
        else:
            _thickness = 0.06 / _height
            _bounds = [_x0, _y0 - _pad / _height - _thickness, _x1 - _x0, _thickness]
        return figure.colorbar(
            mappable, cax=figure.add_axes(_bounds), orientation=orientation,
        )

    return add_colorbar, channel_cmap, draw_map, field_norm


@app.cell
def _(channel_labels, config, inference):
    def _group_value(group, name, kind):
        return assimilation.parameter(config.parameters, group, name, kind)

    def _channel_options(group):
        return channel_labels[
            _group_value(group, "variable_low", int):_group_value(group, "variable_high", int) + 1
        ]

    _station_options = _channel_options("station_observations")
    _satellite_options = _channel_options("satellite_observations")
    frame_slider = mo.ui.slider(
        start=0,
        stop=inference.frame_count - 1,
        step=1,
        value=0,
        label="Assimilation frame",
        show_value=True,
        debounce=True,
    )
    station_channel = mo.ui.dropdown(
        options=_station_options, value=_station_options[0], label="Station channel",
    )
    satellite_channel = mo.ui.dropdown(
        options=_satellite_options, value=_satellite_options[0], label="Satellite channel",
    )
    observation_noise = mo.ui.checkbox(
        value=True, label="Observation noise (the experiment's realization)",
    )
    _satellite = "satellite_observations"
    orbital_altitude = mo.ui.slider(
        start=200, stop=2000, step=50,
        value=_group_value(_satellite, "orbital_altitude", float),
        label="Altitude (km)", show_value=True, debounce=True,
    )
    inclination = mo.ui.slider(
        start=0, stop=180, step=1,
        value=_group_value(_satellite, "inclination", float),
        label="Inclination (degrees)", show_value=True, debounce=True,
    )
    initial_phase = mo.ui.slider(
        start=0, stop=359, step=1,
        value=_group_value(_satellite, "initial_phase", float),
        label="Initial phase (degrees)", show_value=True, debounce=True,
    )
    observation_frequency = mo.ui.slider(
        start=1, stop=120, step=1,
        value=_group_value(_satellite, "obs_freq", int),
        label="Samples per hour", show_value=True, debounce=True,
    )
    field_of_view = mo.ui.slider(
        start=0.5, stop=20, step=0.5,
        value=_group_value(_satellite, "fov", float),
        label="FOV radius (degrees)", show_value=True, debounce=True,
    )
    return (
        field_of_view,
        frame_slider,
        inclination,
        initial_phase,
        observation_frequency,
        observation_noise,
        orbital_altitude,
        satellite_channel,
        station_channel,
    )


@app.cell
def _(
    config,
    data,
    field_of_view,
    inclination,
    inference,
    initial_phase,
    observation_frequency,
    orbital_altitude,
    seeds,
):
    # The experiment's satellite group with the controls' values, used only here.
    _satellite_group = {
        **config.parameters["satellite_observations"],
        "orbital_altitude": orbital_altitude.value,
        "inclination": inclination.value,
        "initial_phase": initial_phase.value,
        "obs_freq": observation_frequency.value,
        "fov": field_of_view.value,
    }
    _explored_config = dataclasses.replace(
        config,
        parameters={**config.parameters, "satellite_observations": _satellite_group},
    )
    observation_operator = assimilation.build_observation_operator(
        _explored_config, data, inference, seeds,
    )
    observation_operator.validate(
        frame_count=inference.frame_count,
        position_count=data.latitudes.numel() * data.longitudes.numel(),
        channel_count=data.physical_channel_count,
    )
    _sources = {_source.name: _source for _source in observation_operator.sources}
    if set(_sources) != {"station", "satellite"}:
        raise ValueError(f"Expected station and satellite sources, found {sorted(_sources)}")
    station_source = _sources["station"]
    satellite_source = _sources["satellite"]
    return observation_operator, satellite_source, station_source


@app.cell
def _(config, frame_dates, frame_slider):
    selected_datetime = frame_dates[frame_slider.value]
    _utc_datetime = selected_datetime.replace(tzinfo=datetime.UTC)
    _transform = StandardizeTransform(
        config.source_paths["physical_statistics"],
        state_variables=ERA5_VARIABLES,
        levels=SUB_PRESSURE_LEVELS,
    )
    _physical_dataset = ERA5Dataset(
        config.source_paths["physical_era5"],
        start_and_end_datetimes={"start": _utc_datetime, "end": _utc_datetime},
        frame_count=1,
        state_variables=ERA5_VARIABLES,
        context_variables=None,
        levels=SUB_PRESSURE_LEVELS,
        transform=_transform,
    )
    try:
        _state_grid = _physical_dataset[0]["state"][0]
    finally:
        _physical_dataset.close()
    physical_state = _state_grid.permute(1, 2, 0).reshape(-1, _state_grid.shape[0])
    return physical_state, selected_datetime


@app.cell
def _(
    channel_labels,
    frame_slider,
    observation_noise,
    observation_operator,
    physical_state,
    satellite_channel,
    satellite_source,
    seeds,
    station_channel,
    station_source,
):
    _frame_index = frame_slider.value
    if observation_noise.value:
        observation, _ = assimilation.SampledObservations(
            observation_operator, seeds.rng_seed, seeds.start,
        )(_frame_index, physical_state)
    else:
        observation = observation_operator(physical_state[None], _frame_index)[0]
    _slices = observation_operator.source_slices(_frame_index)

    def _channel_values(source, channel_index):
        """Select observed cells and values for one source and channel.

        Parameters
        ----------
        source : ObservationSource
            Observation source.
        channel_index : int
            Physical channel index.

        Returns
        -------
        tuple of torch.Tensor
            Flattened cell indices and corresponding values.
        """
        _matrix = observation[_slices[source.name]].reshape(-1, len(source.channel_indices))
        _column = (source.channel_indices == channel_index).nonzero().item()
        return source.frame_spatial_indices(_frame_index), _matrix[:, _column]

    station_channel_index = channel_labels.index(station_channel.value)
    satellite_channel_index = channel_labels.index(satellite_channel.value)
    # Source name -> (display label, channel index, observed cells, observed values).
    displayed_observations = {
        "Station": (
            station_channel.value,
            station_channel_index,
            *_channel_values(station_source, station_channel_index),
        ),
        "Satellite": (
            satellite_channel.value,
            satellite_channel_index,
            *_channel_values(satellite_source, satellite_channel_index),
        ),
    }
    return (displayed_observations,)


@app.cell
def _(
    add_colorbar,
    channel_cmap,
    displayed_observations,
    draw_map,
    field_norm,
    frame_slider,
    physical_state,
    selected_datetime,
):
    _n_rows, _n_cols = len(displayed_observations), 2
    _panel_aspect = 3 / 2  # Panel width / height, including labels and padding.
    _right = 0.92
    observation_figure, _axes = plt.subplots(
        _n_rows, _n_cols,
        figsize=(page_width, page_width * _n_rows / (_n_cols * _panel_aspect)),
        squeeze=False,
    )
    _meshes = []
    for _row, (_source_name, (_label, _channel, _cells, _values)) in enumerate(
        displayed_observations.items()
    ):
        _truth = physical_state[:, _channel].double().numpy()
        _cmap = channel_cmap(_channel)
        _norm = field_norm(_truth)
        _observed = np.full(_truth.shape, np.nan)
        _observed[_cells.numpy()] = _values.double().numpy()
        _mesh = draw_map(_axes[_row, 0], _truth, _cmap, _norm)
        _background = draw_map(_axes[_row, 1], _truth, "Greys", _norm)
        _background.set_alpha(0.16)
        draw_map(_axes[_row, 1], _observed, _cmap, _norm)
        _axes[_row, 0].set_ylabel(f"{_source_name}\n{_label}")
        _meshes.append(_mesh)
    _axes[0, 0].set_xlabel(rf"Truth, {selected_datetime:%B %-d %H}:00 ($n = {frame_slider.value}$)")
    _axes[0, 1].set_xlabel("Observed")
    for _axis in _axes[0]:
        _axis.xaxis.set_label_position("top")
    observation_figure.tight_layout(rect=(0, 0, _right, 1), h_pad=0.2, w_pad=0.5)
    for _row, _mesh in enumerate(_meshes):
        add_colorbar(observation_figure, _mesh, _axes[_row])
    observation_figure.savefig(
        f"{selected_datetime:%Y-%m-%dT%H}.Observations.pdf",
        bbox_inches="tight", pad_inches=0.01,
    )
    return (observation_figure,)


@app.cell
def _(
    field_of_view,
    frame_slider,
    inclination,
    initial_phase,
    observation_figure,
    observation_frequency,
    observation_noise,
    orbital_altitude,
    satellite_channel,
    satellite_source,
    seeds,
    selected_datetime,
    station_channel,
    station_source,
):
    _frame_index = frame_slider.value
    _station_cells = len(station_source.frame_spatial_indices(_frame_index))
    _satellite_cells = len(satellite_source.frame_spatial_indices(_frame_index))
    _controls = mo.vstack(
        [
            mo.md("#### Display"),
            frame_slider,
            station_channel,
            satellite_channel,
            observation_noise,
            mo.md("#### Satellite orbit"),
            orbital_altitude,
            inclination,
            initial_phase,
            observation_frequency,
            field_of_view,
        ],
        gap=0.5,
    )
    _results = mo.vstack(
        [
            observation_figure,
            mo.md(
                f"""
    **Timestamp:** `{selected_datetime:%Y-%m-%dT%H} UTC`
    **Station mask:** `{_station_cells:,}` unique cells,
    `{station_source.size(_frame_index):,}` scalar observations, seed `{seeds.station}`,
    variance `{station_source.variance:g}`
    **Satellite swath:** `{_satellite_cells:,}` unique cells,
    `{satellite_source.size(_frame_index):,}` scalar observations,
    variance `{satellite_source.variance:g}`
    """
            ),
            mo.md(
                r"""
    The operator flattens each source in spatial-major, channel-minor order,
    then concatenates station and satellite values. The station mask is fixed
    for every frame; the satellite mask is the one-hour swath immediately
    preceding the selected assimilation timestamp. Observed cells are drawn over
    a faded copy of the truth.
    """
            ),
        ],
        gap=1,
    )
    mo.hstack([_controls, _results], widths=[1, 3], align="start", gap=2)
    return


@app.cell
def _():
    mo.md(r"""
    ## Soft mask and kriged known field

    DiffDA's soft-mask conditioning blends a known field into the decoded clean
    estimate, `mask * known + (1 - mask) * decoded`, at every sampling step
    (`rolling_da.conditioning.frame_field`). The mask spreads each observed cell with a
    Gaussian of width `sigma`, cut off at `(kernel_size - 1) / 2` cells. Within that
    reach, the known field is the climatology plus observation anomalies kriged with an
    exponential covariance of range `kriging_range` and a `kriging_drift` that is
    `constant` (ordinary kriging, the default) or `linear` in local north and east
    (universal kriging); beyond it, the climatology. Distances
    are great-circle, in latitude cells (here 1.5 degrees, about 167 km).

    This experiment conditions with MMPS, so the soft-mask settings beside the figures are free
    controls rather than its parameters. For speed, the field is built only for the two
    displayed channels from the same observations as above; channels are kriged
    independently, so the values are the same as in a full run.
    """)
    return


@app.cell
def _():
    # The climatology registered from exp_8cd682a8 (ds_85c181cc, 1993-2019). The
    # experiment uses MMPS, so its physical_climatology_dataset_alt_id is unset.
    climatology_alt_id = "ds_a9dae48d"
    soft_mask_sigma = mo.ui.slider(
        start=0, stop=8, step=0.25, value=.5, debounce=True,
        label="sigma (cells)", show_value=True,
    )
    soft_mask_kernel_size = mo.ui.slider(
        start=1, stop=31, step=2, value=11, debounce=True,
        label="kernel_size (cells)", show_value=True,
    )
    soft_mask_kriging_range = mo.ui.slider(
        start=0.25, stop=15, step=0.25, value=4, debounce=True,
        label="kriging_range (cells)", show_value=True,
    )
    # The soft_mask_kriging_drift default in parameters.json.
    soft_mask_kriging_drift = mo.ui.dropdown(
        options=list(KRIGING_DRIFTS), value="constant", label="kriging_drift",
    )
    return (
        climatology_alt_id,
        soft_mask_kernel_size,
        soft_mask_kriging_drift,
        soft_mask_kriging_range,
        soft_mask_sigma,
    )


@app.cell
def _(climatology_alt_id, config, data):
    climatology = Climatology(
        rolling_da.utils.saved_dataset_file_path(climatology_alt_id),
        config.source_paths["physical_statistics"],
        data.latitudes,
        data.longitudes,
    )
    soft_mask_grid = Grid(data.latitudes, data.longitudes)
    return climatology, soft_mask_grid


@app.cell
def _(
    climatology,
    displayed_observations,
    frame_slider,
    satellite_source,
    selected_datetime,
    soft_mask_grid,
    soft_mask_kernel_size,
    soft_mask_kriging_drift,
    soft_mask_kriging_range,
    soft_mask_sigma,
    station_source,
):
    _frame_index = frame_slider.value
    # One source per displayed channel, with the full sources' cells and variances, and
    # its slice of the full observation, so the reduced operator's order matches.
    _sources = []
    _values = []
    for _source, (_label, _channel, _cells, _observed) in zip(
        (station_source, satellite_source), displayed_observations.values(), strict=True,
    ):
        _sources.append(dataclasses.replace(
            _source, channel_indices=torch.tensor([_channel]), artifact_metadata={},
        ))
        _values.append(_observed)
    climatology_frame = climatology.frame(
        (selected_datetime.year, selected_datetime.month, selected_datetime.day, selected_datetime.hour)
    )
    soft_mask_field = frame_field(
        SoftMaskSettings(
            sigma=soft_mask_sigma.value,
            kernel_size=soft_mask_kernel_size.value,
            resample_count=1,
            kriging_range=soft_mask_kriging_range.value,
            kriging_drift=soft_mask_kriging_drift.value,
        ),
        ObservationOperator(tuple(_sources)),
        soft_mask_grid,
        _frame_index,
        torch.cat(_values).double(),
        climatology_frame,
    )
    return climatology_frame, soft_mask_field


@app.cell
def _(
    add_colorbar,
    channel_cmap,
    climatology_frame,
    displayed_observations,
    draw_map,
    field_norm,
    frame_slider,
    observation_noise,
    physical_state,
    satellite_channel,
    selected_datetime,
    soft_mask_field,
    soft_mask_kernel_size,
    soft_mask_kriging_drift,
    soft_mask_kriging_range,
    soft_mask_sigma,
    station_channel,
):
    def _rmse(values, where):
        return float(np.sqrt(np.mean(values[where] ** 2))) if where.any() else float("nan")

    _n_cols = 4
    _panel_aspect = 3 / 2  # Panel width / height, including labels and padding.
    _colorbar_space = 0.45  # Inches below the maps for colorbars and their labels.
    _figure_height = page_width / (_n_cols * _panel_aspect) + _colorbar_space
    _titles = ("Soft mask", "Known field", r"Known $-$ truth", r"Mask $\times$ error")
    soft_mask_figures = []
    _display = []
    _rows = []
    for _source_name, (_label, _channel, _cells, _) in displayed_observations.items():
        _truth = physical_state[:, _channel].double().numpy()
        _mask = soft_mask_field.mask[:, _channel].double().numpy()
        _known = soft_mask_field.known[:, _channel].double().numpy()
        _climatology = climatology_frame[:, _channel].double().numpy()
        _observed = np.zeros(len(_truth), dtype=bool)
        _observed[_cells.numpy()] = True
        _reach = (_mask > 0) & ~_observed
        # Error the blend would put into a perfect estimate: blended - truth.
        _blend_error = _mask * (_known - _truth)
        _error_scale = max(np.nanpercentile(np.abs(_known - _truth), 99), 1e-6)
        _error_norm = mcolors.TwoSlopeNorm(vcenter=0, vmin=-_error_scale, vmax=_error_scale)

        _figure, _axes = plt.subplots(1, _n_cols, figsize=(page_width, _figure_height))
        _mask_mesh = draw_map(_axes[0], _mask, CMAPS_SURF["2m_temperature"], mcolors.Normalize(0, 1))
        _known_mesh = draw_map(_axes[1], _known, channel_cmap(_channel), field_norm(_truth))
        _error_mesh = draw_map(_axes[2], _known - _truth, "RdBu_r", _error_norm)
        draw_map(_axes[3], _blend_error, "RdBu_r", _error_norm)
        for _axis, _title in zip(_axes, _titles, strict=True):
            _axis.set_xlabel(_title)
            _axis.xaxis.set_label_position("top")
        _axes[0].set_ylabel(_source_name)
        _figure.tight_layout(rect=(0, _colorbar_space / _figure_height, 1, 1), w_pad=0.5)
        for _mesh, _group in ((_mask_mesh, _axes[0]), (_known_mesh, _axes[1]), (_error_mesh, _axes[2:])):
            add_colorbar(_figure, _mesh, _group, orientation="horizontal")
        _figure.savefig(
            f"{selected_datetime:%Y-%m-%dT%H}.{_source_name}.SoftMask.pdf",
            bbox_inches="tight", pad_inches=0.01,
        )
        soft_mask_figures.append(_figure)
        _display.extend([mo.md(f"**{_source_name}**: {_label}"), _figure])
        _rows.append({
            "source": _source_name,
            "channel": _label,
            "observed cells": int(_observed.sum()),
            "cells in reach": int(_reach.sum()),
            "mean mask in reach": float(_mask[_reach].mean()) if _reach.any() else float("nan"),
            "RMSE known - truth (reach)": _rmse(_known - _truth, _reach),
            "RMSE climatology - truth (reach)": _rmse(_climatology - _truth, _reach),
            "RMSE mask x (known - truth) (all cells)": _rmse(_blend_error, np.ones_like(_observed)),
        })
    soft_mask_summary = polars.DataFrame(_rows)
    _controls = mo.vstack(
        [
            mo.md("#### Display"),
            frame_slider,
            station_channel,
            satellite_channel,
            observation_noise,
            mo.md("#### Soft mask"),
            soft_mask_sigma,
            soft_mask_kernel_size,
            soft_mask_kriging_range,
            soft_mask_kriging_drift,
        ],
        gap=0.5,
    )
    _results = mo.vstack([
        mo.md(f"Frame {frame_slider.value}: `{selected_datetime:%Y-%m-%dT%H} UTC`"),
        *_display,
        soft_mask_summary,
        mo.md(
            "*Reach*: unobserved cells with a nonzero mask, where the known field is kriged. "
            "Kriging should beat the climatology there. The last column is the error the blend "
            "would add to a perfect decoded estimate."
        ),
    ])
    mo.hstack([_controls, _results], widths=[1, 3], align="start", gap=2)
    return


if __name__ == "__main__":
    app.run()
