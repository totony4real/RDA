"""Encode ERA5 with the trained autoencoder, and compute the latent channel statistics.

These are Appa's latent dump and latent statistics (Andry et al., arXiv:2504.18720,
Sec. 3.1): the diffusion models train and sample on the encoded states, standardized
by the statistics.

The encoding is an HDF5 file with ``latents``, shape ``(N, H * W, C)`` float32, and
``dates``, shape ``(N, 4)`` int32 (year, month, day, hour). The statistics are a CSV
of ``channel_index``, ``mean`` and ``std``. These are the formats of the paper's
``ds_018e0420`` and ``ds_619fb7fe``, which name them in ``dataset_sources``.
"""
import os
from pathlib import Path

import h5py
import numpy as np
import polars
import torch
from torch.utils.data import DataLoader

import rolling_da.autoencoder_training

#: Encoded states written to the file at a time; an interrupted encoding resumes after the last write.
WRITE_EVERY = 1000

#: The statistics average chunks of ``STATISTICS_CHUNK`` states, each a running mean
#: over ``STATISTICS_SUBCHUNK`` states. This is the order Appa sums in, so float32
#: rounding matches the paper's statistics.
STATISTICS_CHUNK = 15000
STATISTICS_SUBCHUNK = 300


@torch.no_grad()
def encode_era5(autoencoder, era5_path, statistics_path, start, end, output_path, *, device='cuda', num_workers=8):
    """Encode every standardized ERA5 state from ``start`` to ``end`` inclusive.

    States are encoded one at a time in full float32 precision, as the paper's
    encoding was. The file is written as ``<output_path>.partial`` and renamed when
    complete; rerunning after an interruption resumes from the last write.

    Parameters
    ----------
    autoencoder : rolling_da.appa.nn.cae.ConvAE
        Trained autoencoder, in evaluation mode.
    era5_path, statistics_path : str or path-like
        Physical ERA5 store and its channel statistics.
    start, end : datetime.datetime
        Inclusive endpoints; both must be dates in the store.
    output_path : str or path-like
        Destination HDF5 file.
    device : str or torch.device, optional
        Device to encode on.
    num_workers : int, optional
        Data loader worker processes.
    """
    torch.set_float32_matmul_precision('highest')
    output_path = Path(output_path)
    partial_path = output_path.with_name(output_path.name + '.partial')
    dataset = rolling_da.autoencoder_training.physical_dataset(era5_path, statistics_path, start, end)
    height, width, channels = autoencoder.latent_shape
    total = len(dataset)

    mode = 'r+' if partial_path.is_file() else 'w'
    with h5py.File(partial_path, mode) as file:
        if mode == 'w':
            file.create_dataset('latents', (total, height*width, channels), 'float32')
            file.create_dataset('dates', (total, 4), 'int32')
            file.attrs['rows_written'] = 0
        elif file['latents'].shape != (total, height*width, channels):
            raise ValueError(f'{partial_path} holds a different encoding; delete it to start over')
        done = int(file.attrs['rows_written'])
        loader = DataLoader(
            torch.utils.data.Subset(dataset, range(done, total)),
            batch_size=1,
            num_workers=num_workers,
            pin_memory=True,
        )
        autoencoder.to(device).eval()
        latents, dates = [], []

        def write():
            nonlocal done, latents, dates
            if not latents:
                return
            rows = np.concatenate(latents)
            file['latents'][done:done + len(rows)] = rows
            file['dates'][done:done + len(rows)] = np.concatenate(dates)
            done += len(rows)
            file.attrs['rows_written'] = done
            file.flush()
            latents, dates = [], []

        for batch in loader:
            state, context, time = rolling_da.autoencoder_training.flatten(batch)
            z = autoencoder.encode(state.to(device), time.to(device), context.to(device))
            latents.append(z.cpu().numpy())
            dates.append(time.numpy())
            if len(latents) >= WRITE_EVERY:
                write()
        write()
    dataset.close()
    os.replace(partial_path, output_path)


def latent_statistics(latent_path):
    """Per-channel mean and standard deviation of every encoded state.

    The mean is over states and latent pixels; the standard deviation is the
    population one, ``sqrt(E[z^2] - E[z]^2)``. Sums run in float32 in Appa's order
    (see ``STATISTICS_CHUNK``).

    Parameters
    ----------
    latent_path : str or path-like
        Encoding written by :func:`encode_era5`.

    Returns
    -------
    tuple of Tensor
        Mean and standard deviation, each of shape ``(C,)``.
    """
    with h5py.File(latent_path, 'r') as file:
        latents = file['latents']
        total, _, channels = latents.shape
        chunks = torch.arange(total).split(STATISTICS_CHUNK)
        mean_x = torch.zeros(channels)
        mean_x2 = torch.zeros(channels)
        for chunk in chunks:
            chunk_mean_x = torch.zeros(channels)
            chunk_mean_x2 = torch.zeros(channels)
            accumulated = 0
            for index in chunk.split(STATISTICS_SUBCHUNK):
                values = torch.tensor(latents[index[0].item():index[-1].item() + 1])
                new = torch.prod(torch.tensor(values.shape[:-1]))
                chunk_mean_x = (
                    (accumulated/(new + accumulated))*chunk_mean_x
                    + (new/(accumulated + new))*values.mean(dim=(0, 1))
                )
                chunk_mean_x2 = (
                    (accumulated/(new + accumulated))*chunk_mean_x2
                    + (new/(accumulated + new))*values.square().mean(dim=(0, 1))
                )
                accumulated += new
            mean_x += chunk_mean_x*len(chunk)/total
            mean_x2 += chunk_mean_x2*len(chunk)/total
    return mean_x, (mean_x2 - mean_x**2).sqrt()


def write_latent_statistics(mean, std, output_path):
    """Write latent channel statistics as the CSV the latent datasets read.

    Parameters
    ----------
    mean, std : Tensor
        Per-channel statistics of shape ``(C,)``.
    output_path : str or path-like
        Destination CSV.
    """
    polars.DataFrame({
        'channel_index': np.arange(len(mean)),
        'mean': mean.numpy(),
        'std': std.numpy(),
    }).write_csv(output_path)
