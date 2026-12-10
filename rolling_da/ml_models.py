from pathlib import Path

import torch

from rolling_da.appa.nn.cae import conv_ae
import rolling_da.utils

import rolling_da.appa.nn.vit
import rolling_da.appa.diffusion


def configure_model(parameters):
    """Configure the ViDiT backbone for a training experiment.

    DiffDA uses a one-frame window and its forecast's latent channels as condition
    channels.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    ViDiT
        Configured backbone.
    """
    denoiser = parameters['denoiser']
    diffda = rolling_da.utils.forecast_experiment_alt_id(parameters) is not None
    return rolling_da.appa.nn.vit.ViDiT(
        in_channels=denoiser['in_channels'],
        shape=(16, 32),
        blanket_size=1 if diffda else parameters['dataset_window']['frame_count'],
        cond_channels=denoiser['in_channels'] if diffda else 0,
        name=denoiser['model_name'],
        arch=denoiser['architecture'],
        mod_features=denoiser['mod_features'],
        hid_channels=denoiser['hidden_channels'],
        hid_blocks=denoiser['hidden_blocks'],
        ffn_factor=denoiser['ffn_factor'],
        attention_heads=denoiser['attention_heads'],
        qk_norm=denoiser['qk_norm'],
        rope=denoiser['rope'],
        patch_size=(
            denoiser['patch_size_time'],
            denoiser['patch_size_height'],
            denoiser['patch_size_width'],
        ),
        window_size=None,
        dropout=denoiser['dropout'],
        checkpointing=denoiser['checkpointing'],
    )


def configure_denoiser(backbone, prob_path):
    return rolling_da.appa.diffusion.Denoiser(backbone, prob_path)


def _comma_separated_ints(value):
    return tuple(int(item.strip()) for item in value.split(','))


def configure_autoencoder(parameters):
    return conv_ae(
        name=parameters['model_name'],
        in_channels=parameters['in_channels'],
        context_channels=parameters['autoencoder_context_channels'],
        lat_channels=parameters['autoencoder_latent_channels'],
        hid_channels=_comma_separated_ints(parameters['autoencoder_hidden_channels']),
        hid_blocks=_comma_separated_ints(parameters['autoencoder_hidden_blocks']),
        shape=(121, 240),
        resize=parameters['autoencoder_resize'],
        saturation=parameters['autoencoder_saturation'],
        saturation_bound=parameters['autoencoder_saturation_bound'],
        noise_level=parameters['autoencoder_latent_noise_level'],
        stride=parameters['autoencoder_stride'],
        pixel_shuffle=parameters['autoencoder_pixel_shuffle'],
        ffn_factor=parameters['ffn_factor'],
        dropout=parameters['dropout'],
        patch_size=(parameters['patch_size_height'], parameters['patch_size_width']),
        periodic_lon=parameters['autoencoder_periodic_longitude'],
        checkpointing=parameters['checkpointing'],
        identity_init=parameters['autoencoder_identity_init'],
    )


def latest_task_checkpoint(
    experiment_alt_id,
    target,
    suffix,
    run_dir=rolling_da.utils.RUN_DIR,
):
    if target not in {'best', 'last'}:
        raise ValueError("target must be 'best' or 'last'")

    experiment_dir = Path(run_dir) / experiment_alt_id
    candidates = []
    for task_dir in experiment_dir.glob('train*'):
        if task_dir.name == 'train':
            task_number = 0
        elif (
            task_dir.name.startswith('train_')
            and len(task_dir.name) == len('train_000')
            and task_dir.name[6:].isdigit()
        ):
            task_number = int(task_dir.name[6:])
        else:
            continue

        checkpoint = task_dir / 'checkpoints' / f'{target}{suffix}'
        if checkpoint.is_file():
            candidates.append((task_number, checkpoint))

    if not candidates:
        raise FileNotFoundError(
            f'No {target}{suffix} checkpoint exists for {experiment_alt_id}'
        )
    return max(candidates, key=lambda candidate: candidate[0])[1]


def load_autoencoder(
    parameters,
    experiment_alt_id,
    checkpoint_target='best',
    run_dir=rolling_da.utils.RUN_DIR,
    map_location='cpu',
):
    ae = configure_autoencoder(parameters['autoencoder'])
    checkpoint = latest_task_checkpoint(
        experiment_alt_id,
        checkpoint_target,
        '.pth',
        run_dir=run_dir,
    )
    state_dict = torch.load(checkpoint, map_location=map_location, weights_only=True)
    ae.load_state_dict(state_dict, strict=True)
    ae.eval()
    ae.requires_grad_(False)
    ae.configured_noise = ae.noise
    ae.noise = 0
    return ae
