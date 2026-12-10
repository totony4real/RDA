r"""Physical-data transformations."""

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import polars as pl
import torch
import xarray as xr
from torch import Tensor

from rolling_da.utils import write_new_file

STATISTICS_SCHEMA = {'variable': pl.String, 'level': pl.Int64, 'mean': pl.Float32, 'std': pl.Float32}


def read_statistics(path: Path) -> xr.Dataset:
    r"""Read ERA5 channel statistics from a CSV file.

    The file has one row per channel, with columns ``variable``, ``level`` (empty for
    variables without levels), ``mean`` and ``std``. Values are float32.

    Parameters
    ----------
    path : pathlib.Path
        Path to the CSV file.

    Returns
    -------
    xarray.Dataset
        One float32 variable per ERA5 variable, of dimensions ``statistic`` (``mean``,
        ``std``) and, for variables with levels, ``level``, in the file's order.

    Raises
    ------
    ValueError
        If the columns are not those above, or a variable is listed twice at a level.
    """
    table = pl.read_csv(path, schema_overrides=STATISTICS_SCHEMA)
    if table.columns != list(STATISTICS_SCHEMA):
        raise ValueError(f'{path} has columns {table.columns}, expected {list(STATISTICS_SCHEMA)}')
    if table.select('variable', 'level').is_duplicated().any():
        raise ValueError(f'{path} lists a variable twice at the same level')
    levels = table['level'].drop_nulls().unique(maintain_order=True).to_list()
    variables = {}
    for name in table['variable'].unique(maintain_order=True):
        rows = table.filter(pl.col('variable') == name)
        values = np.stack((rows['mean'].to_numpy(), rows['std'].to_numpy()))
        if rows['level'].null_count() == len(rows) == 1:
            variables[name] = ('statistic', values[:, 0])
        elif rows['level'].null_count() == 0:
            variables[name] = xr.DataArray(
                values, dims=('statistic', 'level'), coords={'level': rows['level'].to_list()},
            )
        else:
            raise ValueError(f'{path} lists {name} both with and without levels')
    coords = {'statistic': ['mean', 'std']}
    if levels:
        coords['level'] = levels
    return xr.Dataset(variables, coords=coords)


def write_statistics(statistics: xr.Dataset, path: Path) -> None:
    r"""Write ERA5 channel statistics as read by :func:`read_statistics`.

    Parameters
    ----------
    statistics : xarray.Dataset
        Variables of dimensions ``statistic`` (``mean``, ``std``) and, optionally,
        ``level``. Values are written as float32.
    path : pathlib.Path
        Destination CSV file; an existing file is not overwritten, and a failed write
        leaves no file.

    Raises
    ------
    FileExistsError
        If ``path`` exists.
    """
    rows = []
    for name, array in statistics.data_vars.items():
        mean = array.sel(statistic='mean').values.astype(np.float32)
        std = array.sel(statistic='std').values.astype(np.float32)
        levels = array['level'].values.tolist() if 'level' in array.dims else [None]
        for level, level_mean, level_std in zip(levels, np.atleast_1d(mean), np.atleast_1d(std)):
            rows.append({'variable': name, 'level': level, 'mean': level_mean, 'std': level_std})
    table = pl.DataFrame(rows, schema=STATISTICS_SCHEMA)
    write_new_file(path, table.write_csv)


class StandardizeTransform:
    r"""Standardize physical ERA5 channels using precomputed statistics.

    Parameters
    ----------
    path : pathlib.Path
        Path to the statistics CSV file (see :func:`read_statistics`).
    state_variables : sequence of str or None, optional
        State variables to select; None selects all variables.
    context_variables : sequence of str or None, optional
        Context variables to select; None disables context standardization.
    levels : sequence or None, optional
        Pressure levels to select.
    """

    def __init__(
        self,
        path: Path,
        state_variables: Optional[Sequence[str]] = None,
        context_variables: Optional[Sequence[str]] = None,
        levels: Optional[Sequence[str]] = None,
    ):
        dataset_stats = read_statistics(path)
        if levels is not None:
            dataset_stats = dataset_stats.sel(level=levels)

        self.state_mean, self.state_std = self._stats_to_tensor(dataset_stats, state_variables)
        if context_variables is not None:
            self.context_mean, self.context_std = self._stats_to_tensor(
                dataset_stats, context_variables
            )
        else:
            self.context_mean = None
            self.context_std = None

    @staticmethod
    def _stats_to_tensor(stats, variables=None):
        if variables is not None:
            stats = stats[variables]

        array = stats.to_stacked_array(
            new_dim='z_total',
            sample_dims=('statistic',),
        ).transpose('z_total', ...)
        tensor = torch.tensor(array.data)[None, :, :, None, None]
        return tensor[:, :, 0], tensor[:, :, 1]

    def __call__(self, state: Tensor, context: Tensor):
        state = (state - self.state_mean) / self.state_std
        if self.context_mean is not None:
            context = (context - self.context_mean) / self.context_std
        return state, context

    def unstandardize(self, state: Tensor, context: Optional[Tensor] = None):
        state = state * self.state_std + self.state_mean
        if context is not None and self.context_mean is not None:
            context = context * self.context_std + self.context_mean
        return state, context
