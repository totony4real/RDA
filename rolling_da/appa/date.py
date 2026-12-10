r"""Date and time helpers."""

import numpy as np
import pandas as pd
import re
import torch

from datetime import datetime, timedelta
from torch import Tensor

from rolling_da.appa.data.const import BASE_DAYS_IN_MONTH


# TODO: Could be merged with `blanket_day_to_tensor` (requires adapting usages)
def create_trajectory_timestamps(start_day: str, start_hour: int, traj_size, dt=1):
    r"""Create trajectory timestamps.

    Parameters
    ----------
    start_day : str
        Start date in ``YYYY-MM-DD`` format.
    start_hour : int
        Start hour, from 0 to 23.
    traj_size : int
        Number of timestamps.
    dt : float, optional
        Hours between timestamps.

    Returns
    -------
    Tensor
        Year, month, day and hour for each timestamp, shape ``(T, 4)``.
    """
    year, month, day = map(int, start_day.split("-"))
    start_date = datetime(year, month, day, start_hour)
    dates = [start_date]
    for i in range(1, traj_size):
        dates.append(start_date + timedelta(hours=dt * i))
    dates = [[d.year, d.month, d.day, d.hour] for d in dates]

    return torch.tensor(dates)


def format_blanket_date(date):
    r"""Format a blanket date for logging.

    Parameters
    ----------
    date : Tensor
        Blanket dates with shape ``(blanket_size, 4)`` or ``(1, blanket_size, 4)``.

    Returns
    -------
    str
        Formatted start and end dates.
    """
    import torch

    if len(date.shape) == 3:
        date = date.squeeze(0)
    start = date[0]
    end = date[-1]

    if date.shape[0] == 1:
        Y, M, D = start[:-1].int()
        return f"{D:02d}/{M:02d}/{Y} {start[-1]:02d}h"
    elif torch.all(start[:-1] == end[:-1]):
        Y, M, D = start[:-1].int()
        return f"{D:02d}/{M:02d}/{Y} {start[-1]:02d}h to {end[-1]:02d}h"
    else:
        Y1, M1, D1 = start[:-1].int()
        Y2, M2, D2 = end[:-1].int()
        return f"{D1:02d}/{M1:02d}/{Y1} {start[-1]:02d}h to {D2:02d}/{M2:02d}/{Y2} {end[-1]:02d}h"


def assert_date_format(date_string: str) -> None:
    r"""Check whether a date string matches the expected format.

    Parameters
    ----------
    date_string : str
        Date in ``YYYY-MM-DD`` or ``YYYY-MM-DDTHH`` format.

    Raises
    ------
    ValueError
        If the string does not match the date pattern.
    """

    # YYYY-MM-DD or YYYY-MM-DDTHH
    pattern = r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(T([01]\d|2[0-3]))?$"

    if not re.match(pattern, date_string):
        raise ValueError("The format is incorrect. The date should be in YYYY-MM-DD format.")


def get_date_features(date: np.datetime64) -> Tensor:
    r"""Extract year, month, day and hour from a date.

    Parameters
    ----------
    date : numpy.datetime64
        Date and time.

    Returns
    -------
    Tensor
        Year, month, day and hour.
    """
    timestamp = pd.to_datetime(date)
    return torch.as_tensor([timestamp.year, timestamp.month, timestamp.day, timestamp.hour])


def get_year_progress_encoding(date: torch.Tensor) -> torch.Tensor:
    r"""Encode progress through the year using sine and cosine.

    Parameters
    ----------
    date : Tensor
        Dates of shape ``(*, 4)`` containing year, month, day and hour.

    Returns
    -------
    Tensor
        Year-progress encodings of shape ``(*, 2)``.
    """
    year, month, day, hour = date.unbind(dim=-1)

    is_leap_year = ((year % 4 == 0) & (year % 100 != 0)) | (year % 400 == 0)
    is_after_feb = month > 2
    add_day = torch.logical_and(is_leap_year, is_after_feb)

    cumulative_days = torch.zeros(len(BASE_DAYS_IN_MONTH) + 1, device=date.device)
    cumulative_days[1:] = torch.as_tensor(BASE_DAYS_IN_MONTH, device=date.device).cumsum(-1)
    days_up_month = cumulative_days[month - 1]

    day = days_up_month + day + add_day - 1
    hour_of_year = day * 24 + hour

    total_days = is_leap_year + cumulative_days[-1]
    total_hours = total_days * 24

    angle = 2 * torch.pi * (hour_of_year / total_hours)

    sin_encoding = torch.sin(angle)
    cos_encoding = torch.cos(angle)

    encoded_dates = torch.stack([sin_encoding, cos_encoding], dim=-1)

    return encoded_dates


def get_local_time_encoding(date: Tensor, longitude: Tensor) -> torch.Tensor:
    r"""Encode local time from Greenwich hour and longitude.

    Parameters
    ----------
    date : Tensor
        Dates of shape ``(*, 4)`` containing year, month, day and Greenwich hour.
    longitude : Tensor
        Longitudes in degrees, shape ``(N,)``, shared across batch elements.

    Returns
    -------
    Tensor
        Sine and cosine encodings of shape ``(*, N, 2)``.
    """
    longitude = torch.where(longitude < 0, longitude + 360, longitude)
    normalized_longitude = longitude / 360
    hour_GMT = date[..., -1].unsqueeze(-1)
    local_hour = (hour_GMT + 24 * normalized_longitude) % 24
    local_hour_normalized = local_hour / 24

    angle = 2 * torch.pi * local_hour_normalized

    sin_encoding = torch.sin(angle)
    cos_encoding = torch.cos(angle)

    encoded_local_times = torch.stack([sin_encoding, cos_encoding], dim=-1)

    return encoded_local_times


def blanket_day_to_tensor(day, blanket_size, hour=0, year=2022, dt=1):
    r"""Create timestamps for a blanket from its start date.

    Parameters
    ----------
    day : int
        Zero-based day offset from January 1.
    blanket_size : int
        Number of timestamps.
    hour : int, optional
        Start hour, from 0 to 23.
    year : int, optional
        Start year.
    dt : float, optional
        Hours between timestamps.

    Returns
    -------
    Tensor
        Year, month, day and hour for each timestamp, shape ``(K, 4)``.
    """
    start_date = datetime(year, 1, 1, hour=hour)
    start_date = start_date + timedelta(day)
    dates = [start_date]
    for i in range(1, blanket_size):
        dates.append(start_date + timedelta(hours=dt * i))

    dates = [[d.year, d.month, d.day, d.hour] for d in dates]

    return torch.tensor(dates)


def add_hours(date: str, hour: int, offset: int) -> tuple[str, int]:
    r"""Add an hour offset to a date.

    Parameters
    ----------
    date : str
        Date in ``YYYY-MM-DD`` format.
    hour : int
        Hour of the day, from 0 to 23.
    offset : int
        Number of hours to add.

    Returns
    -------
    date : str
        Resulting date in ``YYYY-MM-DD`` format.
    hour : int
        Resulting hour of the day.
    """
    dt = datetime.strptime(date, "%Y-%m-%d")
    dt += timedelta(hours=hour)
    dt += timedelta(hours=offset)

    date = dt.strftime("%Y-%m-%d")
    hour = int(dt.hour)

    return date, hour


def interval_to_tensor(
    start_date: str, end_date: str, start_hour: int = 0, end_hour: int = 23,
    dt: timedelta = None,
) -> Tensor:
    r"""Create timestamps over an inclusive interval.

    Parameters
    ----------
    start_date, end_date : str
        Interval endpoints in ``YYYY-MM-DD`` format.
    start_hour, end_hour : int, optional
        Hours at the interval endpoints.
    dt : datetime.timedelta or None, optional
        Time between timestamps; None uses one hour.

    Returns
    -------
    Tensor
        Year, month, day and hour for each timestamp, shape ``(N, 4)``
        for a nonempty interval.
    """
    if dt is None:
        dt = timedelta(hours=1)
    start = datetime.strptime(f"{start_date} {start_hour}", "%Y-%m-%d %H")
    end = datetime.strptime(f"{end_date} {end_hour}", "%Y-%m-%d %H")

    dates = []
    while start <= end:
        dates.append([start.year, start.month, start.day, start.hour])
        start += dt

    return torch.tensor(dates)


def split_interval(
    nb_splits: int, start_date: str, end_date: str, start_hour: int = 0, end_hour: int = 23,
    dt: timedelta = None,
):
    r"""Split an interval into contiguous parts.

    Parameters
    ----------
    nb_splits : int
        Number of parts.
    start_date, end_date : str
        Interval endpoints in ``YYYY-MM-DD`` format.
    start_hour, end_hour : int, optional
        Hours at the interval endpoints.
    dt : datetime.timedelta or None, optional
        Time between timestamps; None uses one hour.

    Returns
    -------
    list of tuple
        Start date, end date, start hour and end hour for each part.
    """

    intervals = interval_to_tensor(start_date, end_date, start_hour, end_hour, dt=dt)
    intervals = torch.tensor_split(intervals, nb_splits)

    split_intervals = []
    for interval in intervals:
        start = interval[0]
        end = interval[-1]
        start_date = f"{start[0]:04d}-{start[1]:02d}-{start[2]:02d}"
        end_date = f"{end[0]:04d}-{end[1]:02d}-{end[2]:02d}"
        start_hour = start[3].item()
        end_hour = end[3].item()
        split_intervals.append((start_date, end_date, start_hour, end_hour))

    return split_intervals
