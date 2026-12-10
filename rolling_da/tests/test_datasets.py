import polars
import torch

from rolling_da.datasets import WindowsDataset


def test_dataset_preserves_raw_latent_std(tmp_path):
    stats_file = tmp_path/'stats.csv'
    polars.DataFrame({'mean': [1.0, 2.0], 'std': [3.0, 4.0]}).write_csv(stats_file)

    dataset = WindowsDataset(
        tmp_path/'latents.h5',
        stats_file,
        {},
        frame_count=4,
        window_stride=1,
        batch_size=1,
        latent_noise_level=0.01,
    )

    assert torch.equal(dataset.latent_std, torch.tensor([3.0, 4.0]))
    assert torch.allclose(
        dataset.stats_std,
        (dataset.latent_std.square() + 0.01**2).sqrt(),
    )


def validation_only_dataset(single_validation_batch):
    dataset = WindowsDataset.__new__(WindowsDataset)
    dataset.val_dataset = list(range(10))
    dataset.batch_size = 4
    dataset.num_workers = 0
    dataset.sample_stride = 1
    dataset.single_validation_batch = single_validation_batch
    return dataset


def test_validation_loader_uses_one_evenly_spaced_batch():
    loader = validation_only_dataset(single_validation_batch=True).val_dataloader()

    assert len(loader) == 1
    assert next(iter(loader)).tolist() == [0, 3, 6, 9]


def test_validation_loader_uses_full_dataset_by_default():
    dataset = validation_only_dataset(single_validation_batch=False)

    loader = dataset.val_dataloader()

    assert loader.dataset is dataset.val_dataset
    assert len(loader) == 3
