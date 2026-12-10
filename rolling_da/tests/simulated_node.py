"""Run one simulated node of a two-node assimilation for test_multinode.py.

    python -m rolling_da.tests.simulated_node METHOD OUTPUT_DIR NUM_NODES
"""
import sys
from pathlib import Path

import lightning.pytorch as pl

from rolling_da.callbacks import LogValidationMetrics
from rolling_da.loggers import CSVLogger
from rolling_da import multinode_check
from rolling_da.tests.test_filtering import make_filter
from rolling_da.tests.test_reanalysis import make_reanalysis


def build(method, output_dir):
    if method == 'filter':
        return make_filter(output_dir, ensemble_size=3, observation_mode='both', frame_count=4)[0]
    return make_reanalysis(output_dir, 'both', 2, 0.5, frame_count=4, sampling_steps=3)[0]


def main(method, output_dir, num_nodes):
    output_dir = Path(output_dir)
    if method == 'multinode_check':
        multinode_check.check(output_dir, accelerator='cpu', devices=1, num_nodes=int(num_nodes), steps=20)
        return
    trainer = pl.Trainer(
        accelerator='cpu',
        devices=1,
        num_nodes=int(num_nodes),
        strategy='ddp' if int(num_nodes) > 1 else 'auto',
        callbacks=[LogValidationMetrics()],
        logger=CSVLogger(output_dir, name=None, flush_logs_every_n_steps=1, name_metrics_file='live.csv'),
        enable_checkpointing=False,
        inference_mode=False,
        use_distributed_sampler=False,
    )
    trainer.validate(build(method, output_dir))


if __name__ == '__main__':
    main(*sys.argv[1:])
