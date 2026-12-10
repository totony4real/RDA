from functools import partial

import pytest
import torch

from rolling_da.prob_path import (
    configure_solver,
    euler_step,
    heun_step,
    predictor_corrector_step,
)


@pytest.mark.parametrize(
    ('parameters', 'expected'),
    [
        ({'sampler_euler': {}}, euler_step),
        ({'sampler_heun': {}}, heun_step),
    ],
)
def test_configure_solver_selects_one_predictor(parameters, expected):
    assert configure_solver(parameters) is expected


@pytest.mark.parametrize('predictor', ['sampler_euler', 'sampler_heun'])
def test_configure_solver_wraps_selected_predictor_with_corrector(predictor):
    solver = configure_solver(
        {
            predictor: {},
            'sampler_predictor_corrector': {
                'correction_step_count': 3,
                'langevin_step_size': 0.2,
            },
        },
    )

    assert isinstance(solver, partial)
    assert solver.func is predictor_corrector_step
    assert 'diffusion_frames' not in solver.keywords
    assert solver.keywords['predictor_step'] is {
        'sampler_euler': euler_step,
        'sampler_heun': heun_step,
    }[predictor]


@pytest.mark.parametrize(
    'parameters',
    [
        {},
        {'sampler_predictor_corrector': {}},
        {'sampler_euler': {}, 'sampler_heun': {}},
        {
            'sampler_euler': {},
            'sampler_heun': {},
            'sampler_predictor_corrector': {},
        },
    ],
)
def test_configure_solver_requires_exactly_one_predictor(parameters):
    with pytest.raises(ValueError, match='exactly one predictor sampler'):
        configure_solver(parameters)


def test_predictor_corrector_scales_raw_noise_from_sampler():
    calls = []

    def noise_sampler(shape, *, device, dtype):
        calls.append((shape, device, dtype))
        return torch.ones(shape, device=device, dtype=dtype)

    result = predictor_corrector_step(
        lambda noise_level, x: torch.zeros_like(x),
        torch.ones(1, 1),
        torch.ones(1, 1),
        torch.zeros(1, 1, 1, 1, 1),
        predictor_step=lambda model, noise_level, noise_level_next, x, noise_sampler: x,
        correction_step_count=1,
        langevin_step_size=0.5,
        noise_sampler=noise_sampler,
    )

    assert torch.equal(result, torch.ones_like(result))
    assert calls == [((1, 1, 1, 1, 1), torch.device('cpu'), torch.float32)]
