from unittest.mock import Mock

import pytest
import torch

import rolling_da.ml_models as autoencoders


def autoencoder_parameters():
    return {
        'model_name': 'cae_240x121_f8c4',
        'in_channels': 3,
        'autoencoder_context_channels': 2,
        'autoencoder_latent_channels': 4,
        'autoencoder_hidden_channels': '8, 16',
        'autoencoder_hidden_blocks': '1, 2',
        'autoencoder_resize': 8,
        'autoencoder_saturation': 'softclip2',
        'autoencoder_saturation_bound': 5.0,
        'autoencoder_latent_noise_level': 0.01,
        'autoencoder_stride': 2,
        'autoencoder_pixel_shuffle': True,
        'ffn_factor': 1,
        'dropout': 0.0,
        'patch_size_height': 1,
        'patch_size_width': 1,
        'autoencoder_periodic_longitude': False,
        'checkpointing': False,
        'autoencoder_identity_init': True,
    }


def test_configure_autoencoder_parses_comma_separated_parameters(monkeypatch):
    conv_ae = Mock(return_value=object())
    monkeypatch.setattr(autoencoders, 'conv_ae', conv_ae)

    result = autoencoders.configure_autoencoder(autoencoder_parameters())

    assert result is conv_ae.return_value
    kwargs = conv_ae.call_args.kwargs
    assert kwargs['shape'] == (121, 240)
    assert kwargs['hid_channels'] == (8, 16)
    assert kwargs['hid_blocks'] == (1, 2)
    assert kwargs['patch_size'] == (1, 1)


def test_latest_task_checkpoint_uses_highest_existing_task(tmp_path):
    old = tmp_path / 'experiment' / 'train' / 'checkpoints' / 'best.ckpt'
    latest = (
        tmp_path / 'experiment' / 'train_003' / 'checkpoints' / 'best.ckpt'
    )
    missing = (
        tmp_path / 'experiment' / 'train_004' / 'checkpoints' / 'last.ckpt'
    )
    for path in (old, latest, missing):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    assert autoencoders.latest_task_checkpoint(
        'experiment', 'best', '.ckpt', run_dir=tmp_path
    ) == latest


def test_latest_task_checkpoint_validates_target(tmp_path):
    with pytest.raises(ValueError, match='target'):
        autoencoders.latest_task_checkpoint(
            'experiment', 'latest', '.ckpt', run_dir=tmp_path
        )


def test_load_autoencoder_loads_raw_state_and_disables_noise(
    monkeypatch, tmp_path
):
    ae = Mock()
    ae.noise = 0.25
    checkpoint = tmp_path / 'best.pth'
    state_dict = {'weight': torch.tensor(1)}
    monkeypatch.setattr(autoencoders, 'configure_autoencoder', Mock(return_value=ae))
    monkeypatch.setattr(
        autoencoders, 'latest_task_checkpoint', Mock(return_value=checkpoint)
    )
    load = Mock(return_value=state_dict)
    monkeypatch.setattr(autoencoders.torch, 'load', load)

    result = autoencoders.load_autoencoder(
        {'autoencoder': autoencoder_parameters()},
        'experiment',
        map_location='cuda:1',
    )

    assert result is ae
    load.assert_called_once_with(
        checkpoint, map_location='cuda:1', weights_only=True
    )
    ae.load_state_dict.assert_called_once_with(state_dict, strict=True)
    ae.eval.assert_called_once_with()
    ae.requires_grad_.assert_called_once_with(False)
    assert ae.configured_noise == 0.25
    assert ae.noise == 0
