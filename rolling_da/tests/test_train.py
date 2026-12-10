from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn as nn

from rolling_da.prob_path import (
    ElucidatedSchedule,
    ERDMDiffusionFrames,
    RectifiedSchedule,
    UniformDiffusionFrames,
)
import rolling_da.callbacks
from rolling_da.train import Train
from rolling_da.train import train


class IdentityModel(nn.Module):
    """A denoiser returning its input; like ``Denoiser``, its weights are in ``backbone``."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(1, 1, bias=False)
        self.input_shape = None
        self.date = None

    def forward(self, x, sigma, date=None):
        del sigma
        self.input_shape = x.shape
        self.date = date
        return x


def training_parameters():
    return {
        'optimizer': {
            'learning_rate': 5e-4,
            'weight_decay': 0.0,
        },
        'optimizer_adamw': {
            'beta_1': 0.9,
            'beta_2': 0.99,
        },
        'trainer': {
            'max_epochs': 60,
        },
    }


def test_uniform_training_configures_adamw_optimizer():
    module = Train(
        training_parameters(),
        IdentityModel(),
        RectifiedSchedule(),
        UniformDiffusionFrames(2),
    )
    module._trainer = SimpleNamespace(estimated_stepping_batches=60)

    configured = module.configure_optimizers()

    assert isinstance(configured['optimizer'], torch.optim.AdamW)
    assert {
        id(parameter)
        for group in configured['optimizer'].param_groups
        for parameter in group['params']
    } == {id(parameter) for parameter in module.model.backbone.parameters()}
    assert callable(module.parameters)


def test_configures_step_one_cycle_learning_rate_schedule():
    module = Train(
        training_parameters(),
        IdentityModel(),
        RectifiedSchedule(),
        UniformDiffusionFrames(2),
    )
    module._trainer = SimpleNamespace(estimated_stepping_batches=60)

    configured = module.configure_optimizers()
    scheduler = configured['lr_scheduler']['scheduler']

    assert isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
    assert configured['lr_scheduler']['interval'] == 'step'
    assert scheduler.total_steps == 60


def test_erdm_training_step_uses_generic_path_and_frame_interfaces():
    module = Train(
        training_parameters(),
        IdentityModel(),
        ElucidatedSchedule(
            sigma_min=0.1,
            sigma_max=2.0,
            rho=-2.0,
        ),
        ERDMDiffusionFrames(3, 0),
    )
    batch = {
        'x': torch.ones(2, 3, 2, 4, 5),
        'datetime': torch.zeros(2, 3, 4),
    }

    result = module.training_step(batch, 0)

    assert result['loss'].ndim == 0
    assert result['loss_per_frame'].shape == (3,)
    assert result['mse_per_frame'].shape == (3,)
    assert result['t'].shape == (2, 3)
    assert result['t_global'].shape == (2,)
    assert result['xt'].shape == (2, 3, 2, 4, 5)
    assert result['xhat'].shape == (2, 3, 2, 4, 5)
    assert module.model.input_shape == (2, 3, 2, 4, 5)
    assert torch.isfinite(result['loss'])


def test_training_step_passes_the_batch_dates_to_the_model():
    module = Train(
        training_parameters(),
        IdentityModel(),
        RectifiedSchedule(),
        UniformDiffusionFrames(2),
    )
    dates = torch.arange(16).reshape(2, 2, 4)

    result = module.training_step({'x': torch.ones(2, 2, 1, 1, 1), 'datetime': dates}, 0)

    assert torch.isfinite(result['loss'])
    assert module.model.date is dates


def run_train(tmp_path):
    """Run :func:`train` with its data, model and trainer replaced; return the trainer mocks."""
    parameters = {
        'dataset_sources': {
            'latent_era5_dataset_alt_id': 'ds_latents',
            'latent_statistics_dataset_alt_id': 'ds_statistics',
            'forecast_experiment_alt_id': '???',
        },
        'autoencoder_checkpoint': {'training_experiment_alt_id': 'exp_autoencoder'},
    }
    experiments = {'example': parameters, 'exp_autoencoder': {'autoencoder': {'autoencoder_latent_noise_level': 0.01}}}
    datamodule = object()
    trainer = Mock()
    with (
        patch('rolling_da.train.rolling_da.utils.experiment_alt_id_to_dict', side_effect=experiments.__getitem__),
        patch('rolling_da.train.rolling_da.utils.saved_dataset_file_path', side_effect=lambda alt_id: tmp_path/alt_id),
        patch('rolling_da.train.rolling_da.prob_path.configure_prob_path', return_value=RectifiedSchedule()),
        patch('rolling_da.train.rolling_da.prob_path.configure_diffusion_frames', return_value=UniformDiffusionFrames(1)),
        patch('rolling_da.train.configure_data_module', return_value=datamodule) as configure_data_module,
        patch('rolling_da.train.rolling_da.ml_models.configure_model', return_value=nn.Linear(1, 1)),
        patch('rolling_da.train.rolling_da.ml_models.configure_denoiser', return_value=IdentityModel()),
        patch('rolling_da.train.configure_trainer', return_value=trainer) as configure_trainer,
    ):
        train('example', 'cpu', 1, 1, output_dir=tmp_path)
    configure_data_module.assert_called_once_with(
        parameters,
        {'autoencoder_latent_noise_level': 0.01},
        {'latent_era5': tmp_path/'ds_latents', 'latent_statistics': tmp_path/'ds_statistics'},
    )
    return trainer, configure_trainer, datamodule


def test_train_fits_once_and_checkpoints(tmp_path):
    trainer, configure_trainer, datamodule = run_train(tmp_path)

    module = trainer.fit.call_args.args[0]
    assert isinstance(module, Train)
    trainer.fit.assert_called_once_with(module, datamodule=datamodule, ckpt_path=None)
    callbacks = configure_trainer.call_args.kwargs['callbacks']
    assert {type(callback) for callback in callbacks} == {
        rolling_da.callbacks.LogStats,
        rolling_da.callbacks.TrainingCheckpointer,
        rolling_da.callbacks.TrainingLossSample,
        rolling_da.callbacks.ModelCheckpoint,
    }
    best = next(c for c in callbacks if isinstance(c, rolling_da.callbacks.ModelCheckpoint))
    assert (best.monitor, best.mode, best.filename) == ('val_loss', 'min', 'best')
    checkpointer = next(c for c in callbacks if isinstance(c, rolling_da.callbacks.TrainingCheckpointer))
    assert checkpointer.path == tmp_path/'checkpoints'/'last.ckpt'
