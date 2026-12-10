import csv
import os
from pathlib import Path
import typing_extensions

import lightning
import lightning.pytorch as pl


class CSVLogger(pl.loggers.CSVLogger):
    """Lightning's CSV logger writing ``name_metrics_file`` directly in ``root_dir``.

    The file is replaced on start, unless ``keep_rows_through`` is a step: then the
    existing rows up to that step are kept and written back first, so a task resumed
    from a checkpoint at that step continues its metrics without duplicated steps.

    Parameters
    ----------
    save_dir : str or path-like
        Root directory for logs.
    name : str, optional
        Logger name passed to Lightning.
    version : str or int or None, optional
        Logger version passed to Lightning.
    prefix : str, optional
        Prefix applied to metric names.
    flush_logs_every_n_steps : int, optional
        Frequency at which Lightning flushes metrics.
    name_metrics_file : str, optional
        Filename for the metrics CSV.
    keep_rows_through : int or None, optional
        Retain existing metric rows up to and including this step; None
        starts a new file.
    """

    def __init__(
        self,
        save_dir,
        name="lightning_logs",
        version=None,
        prefix="",
        flush_logs_every_n_steps=100,
        name_metrics_file='metrics.csv',
        keep_rows_through=None,
    ):
        super().__init__(
            save_dir=save_dir,
            name=name,
            version=version,
            prefix=prefix,
            flush_logs_every_n_steps=flush_logs_every_n_steps,
        )
        path = Path(self.root_dir)/name_metrics_file
        kept = [] if keep_rows_through is None else previous_rows(path, keep_rows_through)
        self.experiment.NAME_METRICS_FILE = name_metrics_file
        if not isinstance(self.experiment, lightning.fabric.loggers.logger._DummyExperiment):
            self.experiment.metrics_file_path = os.path.join(self.experiment.log_dir, self.experiment.NAME_METRICS_FILE)
            Path(self.experiment.metrics_file_path).unlink(missing_ok=True)
            self.experiment.metrics = kept + self.experiment.metrics

    @property
    @typing_extensions.override
    def log_dir(self) -> str:
        return self.root_dir


def previous_rows(path, last_step):
    """Read metrics rows up to and including a checkpoint step.

    Parameters
    ----------
    path : pathlib.Path
        Metrics CSV path.
    last_step : int
        Last step to retain.

    Returns
    -------
    list of dict
        Retained rows with empty cells removed; empty if the file is absent.
    """
    if not path.is_file():
        return []
    with open(path, newline='') as file:
        rows = [
            {key: value for key, value in row.items() if value != ''}
            for row in csv.DictReader(file)
        ]
    return [row for row in rows if int(float(row['step'])) <= last_step]
