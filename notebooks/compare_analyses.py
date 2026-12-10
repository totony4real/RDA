import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import datetime
    import enum
    from pathlib import Path
    from shutil import which

    import marimo as mo
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import matplotlib.dates
    import matplotlib.ticker
    import numpy as np
    import xarray as xr
    import polars as pl
    import seaborn as sns
    import duckdb

    from rolling_da.appa.data.const import CMAPS_SURF, PRETTY_VAR_NAMES, UNITS
    from rolling_da.utils import RUN_DIR, initialize_django_in_notebook, saved_dataset_file_path

    initialize_django_in_notebook()

    # Where the paper figures are saved.
    FIGURE_DIR = Path(__file__).resolve().parent/'figures'
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    pt = 1/72.27
    page_width = 397.48499*pt
    golden_ratio = (1 + 5**0.5) / 2
    plt.style.use(Path(__file__).with_name("style.mplstyle"))
    if which("latex") is None:
        plt.rcParams["text.usetex"] = False
        plt.rcParams["font.serif"] = ["DejaVu Serif"]


@app.class_definition
class Split(enum.Enum):
    VAL = enum.auto()
    TEST = enum.auto()


@app.cell
def _():
    split = Split.TEST
    climatological_forecast_alt_ids = []
    appa_forecast_alt_ids = []
    rda_forecast_alt_ids = []
    if split is Split.VAL:
        appa_alt_ids = 'exp_16113514 exp_9e2c2bca exp_79d05835 exp_7e68d786'.split(' ')  # last
        rda_alt_ids = 'exp_111cef76 exp_9b6533e4 exp_96e8fbb1 exp_e923f177'.split(' ')  # last
    elif split is Split.TEST:
        # Start dates 2021-01-21, 03-21, 06-21, 09-21 (configure_analysis_eval.py).
        appa_alt_ids = 'exp_67a14cd3 exp_ac1f2faa exp_105b5df0 exp_c18dfd99'.split(' ')  # exp_089f0b1a, last
        rda_alt_ids = 'exp_f288e238 exp_db96a37a exp_4812b83b exp_aaa35b80'.split(' ')  # exp_cff79f33, last
        diffda_alt_ids = 'exp_67ea3811 exp_5d4af0b9 exp_e55299a2 exp_667d42d3'.split(' ')  # exp_792a1e2e, last
        # exp_089f0b1a reanalysis without observation guidance, its first frame guided
        # toward the noised truth (configure_analysis_eval.py, initial_state_forecast).
        appa_forecast_alt_ids = 'exp_18936374 exp_9dcd9612 exp_976014e1 exp_1b08ea94'.split(' ')
        # exp_cff79f33 filtering without observation guidance (mmps_coefficient 0).
        rda_forecast_alt_ids = 'exp_16ef4668 exp_4fa23f2c exp_446dffdc exp_9d405adb'.split(' ')
        # Climatological ensemble (climatological_ensemble workflow): member y is the same
        # date and hour of training year y (27 members, 1993-2019), decoded through the
        # autoencoder, so its CRPS is the fair ensemble CRPS like the methods'.
        climatological_forecast_alt_ids = 'exp_2effa5d7 exp_51c2ac51 exp_97231912 exp_b90e4709'.split(' ')
    metric_methods = {
        "Climatology": climatological_forecast_alt_ids,
        "APPA forecast": appa_forecast_alt_ids,
        "RDA forecast": rda_forecast_alt_ids,
        "APPA": appa_alt_ids,
        "DiffDA": diffda_alt_ids,
        "RDA": rda_alt_ids,
    }
    return (
        appa_forecast_alt_ids,
        climatological_forecast_alt_ids,
        metric_methods,
        rda_forecast_alt_ids,
        split,
    )


@app.cell
def _(metric_methods):
    def _get_metrics(method, alt_ids):
        return (
            pl.scan_csv([str(RUN_DIR/alt_id/'decode_trajectory'/'diagnostics.csv')
                 for alt_id in alt_ids
            ], include_file_paths='file_path')
            .with_columns(
                alt_id=pl.col('file_path').str.split('/').list.get(-3),
                datetime=pl.col('datetime').str.to_datetime(time_zone='UTC'),
                date=pl.col('datetime').str.to_datetime(time_zone='UTC').dt.date(),
                method=pl.lit(method),
            )
            .sort('datetime')
            .drop('file_path')
            .collect()
        )
    metrics_by_method = pl.concat([
        _get_metrics(method, alt_ids)
        for method, alt_ids in metric_methods.items()
    ])
    metrics = metrics_by_method.filter(pl.col("method") == "RDA").drop("method")
    return metrics, metrics_by_method


@app.cell
def _(metrics):
    _alt_id_years = metrics.select('alt_id', year=pl.col('date').dt.year()).unique().sort('year')
    assert len(_alt_id_years['year'].unique()) == 1, _alt_id_years
    return


@app.cell
def _(metrics_by_method):
    display_metrics = pl.concat([
        metrics_by_method.filter(pl.col('level_hpa').is_null(), pl.col('variable').is_in(['2m_temperature', '10m_u_component_of_wind', '10m_v_component_of_wind'])),
        metrics_by_method.filter(pl.col('level_hpa').eq(850), pl.col('variable').is_in(['temperature'])),
    ])
    all_metric_values = duckdb.sql(r"""
    select
        method,
        case variable
            when '10m_u_component_of_wind' then '10m U wind [m/s]'
            when '10m_v_component_of_wind' then '10m V wind [m/s]'
            when '2m_temperature' then '2m temp. [K]'
            when 'temperature' then '850 hPa temp. [K]'
            else variable
        end as Channel,
        format('{:.2f}$\pm${:.2f}', mean(rmse), stddev(rmse)) as RMSE,
        format('{:.2f}$\pm${:.2f}', mean(crps), stddev(crps)) as CRPS,
    from display_metrics
    where time_index = 3 * 4 + 3 + 4 * 20
    --where time_index >= .50 * (95 + 1)
    group by method, variable, level_hpa,
    order by method, variable
    """).pl()

    metric_tables = {
        method: all_metric_values.filter(pl.col("method") == method).drop("method")
        for method in all_metric_values["method"].unique().sort().to_list()
        # if method in ('APPA', 'RDA')
    }
    mo.hstack([
        mo.vstack([mo.md(f"### {name}"), mo.ui.table(table)])
        for name, table in metric_tables.items()
    ])
    return


@app.cell
def _(metrics):
    _to_plot = pl.concat([
        metrics.filter(pl.col('level_hpa').is_null(), pl.col('variable').is_in(['2m_temperature', '10m_u_component_of_wind', '10m_v_component_of_wind'])),
        metrics.filter(pl.col('level_hpa').eq(850), pl.col('variable').is_in(['temperature'])),
    ])
    _fig_width = page_width / len(_to_plot['alt_id'].unique())
    _fig_height = _fig_width#/ golden_ratio
    _g = (
        sns.relplot(
            kind='line',
            data=_to_plot,
            x='datetime',
            y='energy_score',
            col='alt_id',
            hue='variable',
            style='variable',
            # estimator='mean',
            # errorbar=('sd', 1),
            height=_fig_height,
            aspect=1,
            linewidth=1.2,
            facet_kws=dict(
                sharex=False,
            )
        )
        .set_titles('')
        .set(
            xlabel='',
            ylabel='ES',
        )
    )
    for ax in _g.axes.flat:
        # min_n_ticks = 3
        # ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(min_n_ticks=min_n_ticks, nbins=min_n_ticks, prune='both'))
        _xticks = ax.get_xticks()[::3]
        ax.set_xticks(_xticks)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
        ax.tick_params(top=False, right=False)
    sns.move_legend(
        _g,
        'upper center',
        ncol=4,
        labels=['2m temp. [K]', '10m U wind [m/s]', '10m V wind [m/s]', '850 hPa temp. [K]'],
        title='',
        bbox_to_anchor=(.400, 1.03),
    )
    _g.set_xticklabels(rotation=20)
    _g.tight_layout(w_pad=0.00, h_pad=1.08)
    _g.savefig('CRPS.APPA.pdf')
    _g
    return


@app.cell
def _(split):
    # channel = '10m_u_component_of_wind'
    # channel = '2m_temperature'
    channel = 'temperature'
    level = None
    level = 850
    show_error = False
    if split is Split.VAL:
        start_datetime = datetime.datetime(2020, 1, 21, 0, 0, 0)
    elif split is Split.TEST:
        start_datetime = datetime.datetime(2021, 1, 21, 0, 0, 0)
    # Shifts every delta so the last one is the trajectories' last frame (index 95).
    _shift = datetime.timedelta(hours=18)
    time_deltas = [
        # datetime.timedelta(days=0) + _shift,
        datetime.timedelta(days=3) + _shift,
        datetime.timedelta(days=8) + _shift,
        datetime.timedelta(days=15) + _shift,
        datetime.timedelta(days=23) + _shift,
    ]
    with xr.open_dataset(saved_dataset_file_path('ds_85c181cc')) as _ds:
        print(_ds)
        snapshots_true = []
        for _dt in time_deltas:
            _datetime = start_datetime + _dt
            if level is None:
                snapshots_true.append(_ds.sel(time=np.datetime64(_datetime))[channel])
            else:
                snapshots_true.append(_ds.sel(time=np.datetime64(_datetime), level=level)[channel])
    snapshots_true = pl.concat([pl.DataFrame(da.to_dataframe().reset_index()) for da in snapshots_true]).with_columns(pl.col('time').dt.cast_time_unit('us'), _source=pl.lit('True'))
    snapshots_true
    return (
        channel,
        level,
        show_error,
        snapshots_true,
        start_datetime,
        time_deltas,
    )


@app.cell
def _(channel, level, start_datetime, time_deltas):
    def load_snapshots(alt_ids, method_name):
        with xr.open_mfdataset([RUN_DIR/alt_id/'decode_trajectory/decoded_trajectories.zarr' for alt_id in alt_ids], data_vars='minimal', compat='identical') as _ds:
            _channel_offset = _ds.channel_variables.index(channel)
            if level is None:
                _channel_idx = _channel_offset
            else:
                _channel_idx = _ds.channel_levels_hpa.index(level, _channel_offset)
            print(_ds.channel_variables[_channel_idx])
            print(_ds.channel_levels_hpa[_channel_idx])
            snapshots = []
            for _dt in time_deltas:
                _datetime = start_datetime + _dt
                snapshots.append(_ds.sel(time=np.datetime64(_datetime), channel=_channel_idx)['analyses'].mean('member'))
        snapshots = pl.concat([pl.DataFrame(da.to_dataframe().reset_index()).lazy() for da in snapshots]).with_columns(pl.col('analyses').alias(channel), _source=pl.lit(method_name)).drop('channel', 'analyses').collect()
        return snapshots

    return (load_snapshots,)


@app.cell
def _(climatological_forecast_alt_ids, load_snapshots):
    snapshots_climate = load_snapshots(climatological_forecast_alt_ids, 'Climatology')
    return (snapshots_climate,)


@app.cell
def _(appa_forecast_alt_ids, load_snapshots):
    snapshots_appa_forecast = load_snapshots(appa_forecast_alt_ids, 'APPA forecast')
    return (snapshots_appa_forecast,)


@app.cell
def _(load_snapshots, metric_methods):
    snapshots_appa = load_snapshots(metric_methods['APPA'], 'APPA')
    return (snapshots_appa,)


@app.cell
def _(load_snapshots, rda_forecast_alt_ids):
    snapshots_rda_forecast = load_snapshots(rda_forecast_alt_ids, 'RDA forecast')
    return (snapshots_rda_forecast,)


@app.cell
def _(load_snapshots, metric_methods):
    snapshots_rda = load_snapshots(metric_methods['RDA'], 'RDA')
    return (snapshots_rda,)


@app.cell
def _(load_snapshots, metric_methods):
    snapshots_diffda = load_snapshots(metric_methods['DiffDA'], 'DiffDA')
    return (snapshots_diffda,)


@app.cell
def _(
    snapshots_appa,
    snapshots_appa_forecast,
    snapshots_climate,
    snapshots_rda,
    snapshots_rda_forecast,
    snapshots_true,
):
    snapshots= [snapshots_true, snapshots_climate, snapshots_appa_forecast, snapshots_rda_forecast, snapshots_appa, snapshots_rda]
    return (snapshots,)


@app.cell
def _(
    channel,
    level,
    show_error,
    snapshots,
    snapshots_true,
    start_datetime,
    time_deltas,
):
    _facet_grid_layout = pl.DataFrame({str(k): list(map(str, range(len(snapshots)))) for k in range(len(time_deltas))})
    print(_facet_grid_layout)
    _g = (
        sns.FacetGrid(
            data=_facet_grid_layout.unpivot(variable_name='DateFrame', value_name='Source').with_columns(pl.col('DateFrame').cast(int), pl.col('Source').cast(int)),
            height=10,
            row='Source',
            col='DateFrame',
            sharex=False,
            despine=False,
        )
        .set_titles('')
    )
    vmin = None
    vmax = None
    def _get_df(_datetime, compute_error=False):
        _df = snapshots[row].filter(time=np.datetime64(_datetime)).with_columns((pl.col("longitude") - 180) % 360).sort('longitude')
        _df_ref = snapshots_true.filter(time=np.datetime64(_datetime)).with_columns((pl.col("longitude") - 180) % 360).sort('longitude')
        if compute_error:
            _df = _df.to_pandas().set_index(['latitude', 'longitude'])
            _df_ref = _df_ref.to_pandas().set_index(['latitude', 'longitude'])
            _df[channel] = (_df[channel] - _df_ref[channel]).abs() / _df_ref[channel].abs().clip(lower=1e-5)
            _df = pl.from_pandas(_df.reset_index())
            return _df, _df[channel].to_numpy()
        else:
            return _df, _df_ref[channel].to_numpy()
    for (row, col, hue), _ in _g.facet_data():
        _ax = _g.axes[row, col]
        _dt = time_deltas[col]
        _datetime = start_datetime + _dt
        _df, _cmap_ref = _get_df(_datetime, compute_error=show_error)

        _combined = _cmap_ref
        _finite = _combined[np.isfinite(_combined)]
        _wind_variables = [
            '10m_u_component_of_wind',
            '10m_v_component_of_wind',
        ]
        if channel in _wind_variables and not show_error:
            _limit = float(np.nanpercentile(np.abs(_finite), 99))
            if _limit == 0:
                _limit = 1.0
            if vmin is None or -_limit < vmin:
                vmin = -_limit
            if vmax is None or vmax < _limit:
                vmax = _limit
        else:
            _low, _high = np.nanpercentile(_finite, [1, 99])
            if _low == _high:
                if show_error:
                    _padding_low = 0
                    _padding_high = abs(float(_high) * 0.01)
                else:
                    _padding_low = max(abs(float(_low)) * 0.01, 1.0)
                    _padding_high = _padding_low
                _low, _high = _low - _padding_low, _high + _padding_high
            if vmin is None or _low < vmin:
                vmin = _low
            if vmax is None or vmax < _high:
                vmax = _high

    for (row, col, hue), _ in _g.facet_data():
        _ax = _g.axes[row, col]
        _dt = time_deltas[col]
        _datetime = start_datetime + _dt
        _df, _cmap_ref = _get_df(_datetime, compute_error=show_error)

        if channel in _wind_variables and not show_error:
            normalization = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        else:
            normalization = mcolors.Normalize(vmin=float(vmin), vmax=float(vmax))
        cmap = CMAPS_SURF[channel] if not show_error else CMAPS_SURF['2m_temperature']
        _to_plot = _df.pivot(on='longitude', index='latitude', values=channel)
        _ax.pcolormesh(
            np.asarray(_to_plot.drop('latitude').columns, dtype=float),
            _to_plot['latitude'].to_numpy(),
            _to_plot.drop('latitude').to_numpy(),
            cmap=cmap,
            norm=normalization,
            shading='auto',
            edgecolors="none",
            linewidth=0,
            antialiased=False,
            rasterized=True,
        )
        _ax.set_xticks([])
        _ax.set_yticks([])
        if row == 0:
            print(_datetime.strftime('%b %d'))
            if col == 0:
                _ax.set_xlabel(rf"{_datetime.strftime('%B %-d')} ($n = 0$)")
            else:
                _ax.set_xlabel(f'+{_dt.days} days')
            _ax.xaxis.set_label_position('top')
        if col == 0:
            _ax.set_ylabel(_df['_source'][0])
        # break
    _fig_width = page_width
    _fig_height = _fig_width / 1#/ golden_ratio

    _g.fig.set_figwidth(_fig_width)
    _g.fig.set_figheight(_fig_height)

    _h_pad, _w_pad = .2, .5
    _w_pad_pt = _w_pad*plt.rcParams['axes.labelsize']*pt
    _h_pad_pt = _h_pad*plt.rcParams['axes.labelsize']*pt
    _g.tight_layout(h_pad=_h_pad, w_pad=_w_pad)
    _right_adjust = 0.92
    _g.fig.subplots_adjust(right=_right_adjust)
    _cax_left = (_right_adjust*_fig_width + _w_pad_pt) / _fig_width
    _cax_bottom = _ax.get_position().y0
    _cax_width = 0.01
    _cax_height = _ax.get_position().height
    _cbar_axis = _g.fig.add_axes([_cax_left, _cax_bottom, _cax_width, len(snapshots) * (_cax_height + _h_pad_pt / _fig_height) - _h_pad_pt / _fig_height])
    import matplotlib.colorizer as colorizer
    _g.fig.colorbar(colorizer.ColorizingArtist(
        colorizer.Colorizer(norm=normalization, cmap=cmap),
    ), cax=_cbar_axis)
    _g.savefig(FIGURE_DIR/f"{start_datetime.strftime('%Y-%m-%d')}.{channel}{'_'+str(level) if level is not None else ''}{'.RelError' if show_error else ''}.pdf", bbox_inches='tight', pad_inches=0.01)
    _g
    return


@app.cell
def _(channel, snapshots_true, start_datetime):
    def get_relative_error_field(source, dt):
        timestamp = np.datetime64(start_datetime + dt)
        field = (
            source.filter(time=timestamp)
            .with_columns((pl.col("longitude") - 180) % 360)
            .sort("longitude")
        )
        truth = (
            snapshots_true.filter(time=timestamp)
            .with_columns((pl.col("longitude") - 180) % 360)
            .sort("longitude")
        )
        return (
            field.join(
                truth.select(
                    "latitude",
                    "longitude",
                    pl.col(channel).alias("truth"),
                ),
                on=["latitude", "longitude"],
                how="inner",
            )
            .with_columns(
                ((pl.col(channel) - pl.col("truth")).abs()
                / pl.col("truth").abs().clip(lower_bound=1e-5)).alias(channel)
            )
            .drop("truth")
        )

    def get_relative_error_cdf(source, dt):
        errors = np.sort(get_relative_error_field(source, dt)[channel].to_numpy())
        errors = errors[np.isfinite(errors)]
        positive_errors = errors[errors > 0]
        cdf = np.arange(1, len(errors) + 1) / len(errors)
        return pl.DataFrame({
            "relative_error": positive_errors,
            "cdf": cdf[-len(positive_errors):],
            "survival": 1 - cdf[-len(positive_errors):],
        })

    return get_relative_error_cdf, get_relative_error_field


@app.cell
def _(
    snapshots_appa,
    snapshots_appa_forecast,
    snapshots_climate,
    snapshots_diffda,
    snapshots_rda,
    snapshots_rda_forecast,
    snapshots_true,
):
    # Each row is (label, snapshots); any of these lists may be empty.
    plot_rows_state = [
        ("True", snapshots_true),
        ("Climatology", snapshots_climate),
        ("APPA\nforecast", snapshots_appa_forecast),
        ("RDA\nforecast", snapshots_rda_forecast),
        ("APPA", snapshots_appa),
        ("DiffDA", snapshots_diffda),
        ("RDA", snapshots_rda),
    ]
    plot_rows_error = [
        ("APPA", snapshots_appa),
        ("DiffDA", snapshots_diffda),
        ("RDA", snapshots_rda),
    ]
    plot_rows_quantile = [
        # ("RQ (RDA)", snapshots_rda),
        # ("RQ (APP)", snapshots_appa),
    ]
    return plot_rows_error, plot_rows_quantile, plot_rows_state


@app.cell
def _(get_relative_error_cdf, plot_rows_error, time_deltas):
    _cdf_frames = [
        get_relative_error_cdf(_source, _dt).with_columns(
            DateFrame=pl.lit(_col),
            Source=pl.lit(_name),
        )
        for _name, _source in plot_rows_error
        for _col, _dt in enumerate(time_deltas)
    ]
    cdf_data = pl.concat(_cdf_frames) if _cdf_frames else pl.DataFrame(schema={
        "relative_error": pl.Float64,
        "cdf": pl.Float64,
        "survival": pl.Float64,
        "DateFrame": pl.Int32,
        "Source": pl.String,
    })
    # Shared range of the error colormap and the CDF x-axis (None without error rows).
    if cdf_data.is_empty():
        cdf_low, cdf_high = None, None
    else:
        cdf_low, cdf_high = np.quantile(cdf_data["relative_error"].to_numpy(), [0.01, 0.99])
    cdf_data
    return cdf_data, cdf_high, cdf_low


@app.cell
def _(
    cdf_high,
    cdf_low,
    channel,
    get_relative_error_field,
    plot_rows_error,
    plot_rows_quantile,
    plot_rows_state,
    start_datetime,
    time_deltas,
):
    def _get_field(source, kind, dt):
        if kind == "state":
            return (
                source.filter(time=np.datetime64(start_datetime + dt))
                .with_columns((pl.col("longitude") - 180) % 360)
                .sort("longitude")
            )
        field = get_relative_error_field(source, dt)
        if kind == "quantile":
            # Percentile rank within the field, like pandas rank(pct=True).
            _values = pl.col(channel).fill_nan(None)
            field = field.with_columns(_values.rank() / _values.count())
        return field

    # Groups are drawn top to bottom in this order; empty groups are skipped.
    snapshot_groups = [
        dict(kind="state", rows=plot_rows_state, cmap=CMAPS_SURF[channel], colorbar=True),
        dict(kind="error", rows=plot_rows_error, cmap=CMAPS_SURF["2m_temperature"], colorbar=True),
        dict(kind="quantile", rows=plot_rows_quantile, cmap=CMAPS_SURF["2m_temperature"], colorbar=True),
    ]
    snapshot_groups = [_group for _group in snapshot_groups if _group["rows"] and _group['kind'] != 'error']

    for _group in snapshot_groups:
        _group["fields"] = [
            [_get_field(_source, _group["kind"], _dt) for _dt in time_deltas]
            for _, _source in _group["rows"]
        ]
        if _group["kind"] == "state":
            _values = np.concatenate([
                _field[channel].to_numpy() for _row in _group["fields"] for _field in _row
            ])
            _low, _high = np.nanpercentile(_values, [1, 99])
            _group["norm"] = mcolors.Normalize(vmin=_low, vmax=_high)
        elif _group["kind"] == "error":
            _group["norm"] = mcolors.Normalize(vmin=cdf_low, vmax=cdf_high, clip=True)
        else:
            _group["norm"] = mcolors.Normalize(vmin=0, vmax=1)
    return (snapshot_groups,)


@app.cell
def _(
    cdf_data,
    cdf_high,
    cdf_low,
    snapshot_groups,
    start_datetime,
    time_deltas,
):
    # Horizontal layout shared by the snapshot and CDF figures, in inches. Both figures are
    # saved at the full page width (see save_page_width), so their columns line up exactly
    # when both are included at the same width. The margins are measured from the labels
    # and colorbars actually drawn, so the panels are as wide as alignment allows.
    _font = matplotlib.font_manager.FontProperties(
        size=plt.rcParams["axes.labelsize"]
    ).get_size_in_points() * pt
    _n_cols = len(time_deltas)
    _w_space = 0.3 * _font
    _cbar_pad = 0.3 * _font
    _cbar_width = 0.01 * page_width
    _edge_pad = 0.01  # Matches save_page_width's vertical padding.
    _snapshot_aspect = 2  # Panel width / height: 360 degrees of longitude by 180 of latitude.
    _cdf_aspect = 2

    def column_title(col):
        dt = time_deltas[col]
        if col == 0:
            return rf"{(start_datetime + dt).strftime('%B %-d')} ($n = {dt.days * 4 + dt.seconds // 60 // 60 // 6}$)"
        return f"+{dt.days - time_deltas[0].days} days"

    def style_cdf_axes(ax, col):
        ax.set(
            xscale="log",
            xlim=(cdf_low, cdf_high),
            ylim=(0, 1),
            # xlabel="Abs. Rel. Error",
            xlabel="",
            ylabel="",
        )
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=8))
        ax.xaxis.set_minor_locator(
            matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=80)
        )
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
        ax.tick_params(which="minor", bottom=True, left=True)
        if col > 0:
            ax.tick_params(which="both", labelleft=False)
        ax.grid(which="both")

    def _overhang(width, height, draw):
        """Measure how far drawn content extends past the axes' horizontal edges.

        Parameters
        ----------
        width, height : float
            Axes dimensions in inches.
        draw : callable
            Function drawing into a figure and axes.

        Returns
        -------
        tuple of float
            Left and right overhang in inches.
        """
        fig = plt.figure(figsize=(3 * page_width, 3 * page_width))
        ax = fig.add_axes([
            1 / 3, 1 / 3, width / (3 * page_width), height / (3 * page_width),
        ])
        draw(fig, ax)
        tight = ax.get_tightbbox()
        frame = ax.get_window_extent()
        plt.close(fig)
        return (frame.x0 - tight.x0) / fig.dpi, (tight.x1 - frame.x1) / fig.dpi

    def _snapshot_axes(label_size, label=None, title=None):
        def draw(fig, ax):
            ax.set_xticks([])
            ax.set_yticks([])
            if label is not None:
                ax.set_ylabel(label, fontsize=label_size)
            if title is not None:
                ax.set_xlabel(title, fontsize=label_size)
                ax.xaxis.set_label_position("top")
        return draw

    def _colorbar(group):
        def draw(fig, ax):
            fig.colorbar(plt.cm.ScalarMappable(norm=group["norm"], cmap=group["cmap"]), cax=ax)
        return draw

    def _text_width(text, size):
        """Measure the width of text at a given font size.

        Parameters
        ----------
        text : str
            Text to measure.
        size : float
            Font size in points.

        Returns
        -------
        float
            Text width in inches.
        """
        fig = plt.figure()
        width = fig.text(0, 0, text, size=size).get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
        plt.close(fig)
        return width

    _row_labels = [label for group in snapshot_groups for label, _ in group["rows"]]
    _max_label_size = _font / pt

    def _fit_label_size(panel_height):
        """Find a font size at which all row labels fit beside their panels.

        Parameters
        ----------
        panel_height : float
            Panel height in inches.

        Returns
        -------
        float
            Font size in points, decreased in half-point steps.
        """
        size = _max_label_size
        while size > 4 and any(_text_width(label, size) > panel_height for label in _row_labels):
            size -= 0.5
        return size

    def _margins(panel_width, label_size):
        panel_height = panel_width / _snapshot_aspect
        left, right = [0.0], [0.0]
        if not cdf_data.is_empty():
            left.append(_overhang(panel_width, panel_width / _cdf_aspect, lambda fig, ax: style_cdf_axes(ax, 0))[0])
            right.append(_overhang(panel_width, panel_width / _cdf_aspect, lambda fig, ax: style_cdf_axes(ax, _n_cols - 1))[1])
        if snapshot_groups:
            left.append(_overhang(panel_width, panel_height, _snapshot_axes(label_size, title=column_title(0)))[0])
            right.append(_overhang(panel_width, panel_height, _snapshot_axes(label_size, title=column_title(_n_cols - 1)))[1])
        for group in snapshot_groups:
            for label, _ in group["rows"]:
                left.append(_overhang(panel_width, panel_height, _snapshot_axes(label_size, label=label))[0])
            if group["colorbar"]:
                height = len(group["rows"]) * panel_height
                right.append(_cbar_pad + _cbar_width + _overhang(_cbar_width, height, _colorbar(group))[1])
        return max(left) + _edge_pad, max(right) + _edge_pad

    # Tick choices depend weakly on the panel size, so settle the margins by iterating.
    # The row label size shrinks until the labels fit the panel height.
    _left, _right = 0.0, 0.0
    for _ in range(3):
        _panel_width = (page_width - _left - _right - (_n_cols - 1) * _w_space) / _n_cols
        _label_size = _fit_label_size(_panel_width / _snapshot_aspect)
        _left, _right = _margins(_panel_width, _label_size)
    _panel_width = (page_width - _left - _right - (_n_cols - 1) * _w_space) / _n_cols
    _label_size = _fit_label_size(_panel_width / _snapshot_aspect)

    column_layout = dict(
        font=_font,
        n_cols=_n_cols,
        cbar_width=_cbar_width,
        panel_width=_panel_width,
        snapshot_panel_height=_panel_width / _snapshot_aspect,
        snapshot_label_size=_label_size,
        cdf_panel_height=_panel_width / _cdf_aspect,
    )

    def column_left(col):
        """Calculate a column's left edge in inches.

        Parameters
        ----------
        col : int
            Column index; ``n_cols`` selects the colorbar.

        Returns
        -------
        float
            Left edge in inches.
        """
        left = _left + col * (_panel_width + _w_space)
        if col == _n_cols:
            left += _cbar_pad - _w_space
        return left

    def save_page_width(fig, path, pad_inches=_edge_pad):
        """Save a figure tightly cropped in height at full page width.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            Figure to save.
        path : str or path-like
            Output path.
        pad_inches : float, optional
            Vertical padding in inches.
        """
        tight = fig.get_tightbbox()
        if tight.x0 < 0 or tight.x1 > page_width:
            print(f"Warning: {path} has content outside the page width ({tight.x0:.3f}, {tight.x1:.3f}).")
        fig.savefig(path, bbox_inches=matplotlib.transforms.Bbox(
            [[0, tight.y0 - pad_inches], [page_width, tight.y1 + pad_inches]]
        ))

    return (
        column_layout,
        column_left,
        column_title,
        save_page_width,
        style_cdf_axes,
    )


@app.cell
def _(
    channel,
    column_layout,
    column_left,
    column_title,
    save_page_width,
    snapshot_groups,
    start_datetime,
):
    _groups = snapshot_groups
    mo.stop(not _groups, mo.md("No state, error or quantile rows to plot."))

    # Fixed layout in inches, so every panel has the same size whatever the row counts.
    _font = column_layout["font"]
    _label_space = 1.5 * column_layout["snapshot_label_size"] * pt  # Column labels on top.
    _h_space = 0.2 * _font
    _group_space = 1.0 * _font
    _panel_width = column_layout["panel_width"]
    _panel_height = column_layout["snapshot_panel_height"]
    _n_rows = sum(len(_group["rows"]) for _group in _groups)
    _fig_height = (
        _label_space + _n_rows * _panel_height
        + sum(len(_group["rows"]) - 1 for _group in _groups) * _h_space
        + (len(_groups) - 1) * _group_space + _h_space
    )
    _fig = plt.figure(figsize=(page_width, _fig_height))

    def _add_axes(left, top, width, height):
        # Position from the figure's top-left corner, in inches.
        return _fig.add_axes([
            left / page_width,
            1 - (top + height) / _fig_height,
            width / page_width,
            height / _fig_height,
        ])

    _top = _label_space
    _first_row = True
    for _group in _groups:
        _group_top = _top
        for (_label, _), _row_fields in zip(_group["rows"], _group["fields"], strict=True):
            for _col, _field in enumerate(_row_fields):
                _ax = _add_axes(column_left(_col), _top, _panel_width, _panel_height)
                _wide = _field.pivot(on="longitude", index="latitude", values=channel).sort("latitude")
                _longitudes = sorted((_c for _c in _wide.columns if _c != "latitude"), key=float)
                _ax.pcolormesh(
                    np.asarray(_longitudes, dtype=float),
                    _wide["latitude"].to_numpy(),
                    _wide.select(_longitudes).to_numpy(),
                    cmap=_group["cmap"],
                    norm=_group["norm"],
                    shading="auto",
                    edgecolors="none",
                    linewidth=0,
                    antialiased=False,
                    rasterized=True,
                )
                _ax.set_xticks([])
                _ax.set_yticks([])
                if _first_row:
                    _ax.set_xlabel(column_title(_col), fontsize=column_layout["snapshot_label_size"])
                    _ax.xaxis.set_label_position("top")
                if _col == 0:
                    _ax.set_ylabel(_label, fontsize=column_layout["snapshot_label_size"])
            _first_row = False
            _top += _panel_height + _h_space
        _top += _group_space - _h_space
        if _group["colorbar"]:
            _group_bottom = _top - _group_space
            _cax = _add_axes(
                column_left(column_layout["n_cols"]),
                _group_top,
                column_layout["cbar_width"],
                _group_bottom - _group_top,
            )
            _fig.colorbar(plt.cm.ScalarMappable(norm=_group["norm"], cmap=_group["cmap"]), cax=_cax)

    save_page_width(_fig, f"{start_datetime.strftime('%Y-%m-%d')}.{channel}.StateAndError.pdf")
    save_page_width(_fig, FIGURE_DIR/f"{start_datetime.strftime('%Y-%m-%d')}.{channel}.StateAndError.Full.pdf")
    _fig
    return


@app.cell
def _(
    cdf_data,
    channel,
    column_layout,
    column_left,
    save_page_width,
    start_datetime,
    style_cdf_axes,
    time_deltas,
):
    mo.stop(cdf_data.is_empty(), mo.md("No error rows; no relative error CDFs to plot."))
    # Columns share the snapshot figure's horizontal layout (column_layout).
    _font = column_layout["font"]
    _panel_width = column_layout["panel_width"]
    _panel_height = column_layout["cdf_panel_height"]
    _legend_space = 2.0 * _font
    _bottom_space = 3.0 * _font  # x tick labels and x label.
    _fig_height = _legend_space + _panel_height + _bottom_space
    _fig = plt.figure(figsize=(page_width, _fig_height))
    _sources = cdf_data["Source"].unique(maintain_order=True).to_list()
    # Okabe-Ito colors, chosen to differ in lightness as well as hue: RDA is the dark
    # vermillion, the baselines lighter. Other sources take the remaining Okabe-Ito colors.
    _source_colors = {
        "RDA": "#D55E00",  # Vermillion.
        "APPA": "#56B4E9",  # Sky blue.
        "DiffDA": "#E69F00",  # Orange.
    }
    _other_colors = iter(
        _color for _color in ["#009E73", "#0072B2", "#CC79A7", "#F0E442", "#000000"]
        if _color not in _source_colors.values()
    )
    _palette = {
        _source: _source_colors.get(_source) or next(_other_colors)
        for _source in _sources
    }
    _axes = []
    for _col in range(len(time_deltas)):
        _ax = _fig.add_axes([
            column_left(_col) / page_width,
            _bottom_space / _fig_height,
            _panel_width / page_width,
            _panel_height / _fig_height,
        ])
        sns.lineplot(
            data=cdf_data.filter(pl.col("DateFrame") == _col),
            x="relative_error",
            y="survival",
            hue="Source",
            style="Source",
            hue_order=_sources,
            style_order=_sources,
            palette=_palette,
            estimator=None,
            errorbar=None,
            sort=False,
            legend=_col == 0,
            ax=_ax,
            linewidth=1.2,
        )
        style_cdf_axes(_ax, _col)
        _axes.append(_ax)
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _axes[0].get_legend().remove()
    _columns_center = (column_left(0) + column_left(len(time_deltas) - 1) + _panel_width) / 2
    _fig.legend(
        _handles,
        _labels,
        loc="lower center",
        bbox_to_anchor=(_columns_center / page_width, (_bottom_space + _panel_height) / _fig_height),
        ncol=len(_sources),
    )
    save_page_width(_fig, f"{start_datetime.strftime('%Y-%m-%d')}.{channel}.RelativeErrorCDF.pdf")
    save_page_width(_fig, FIGURE_DIR/f"{start_datetime.strftime('%Y-%m-%d')}.{channel}.RelativeErrorCDF.pdf")
    _fig
    return


if __name__ == "__main__":
    app.run()
