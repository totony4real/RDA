"""Properties of multinode tasks (migration step 8)."""
import json
import os
import shlex
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from hypothesis import example, given, settings, strategies as st

from rolling_da import tasks
from rolling_da.cluster import CobaltEnvironment, cluster_plugins, main_port_for
from rolling_da.tests.strategies import MULTIPROCESS, TRAINER
from rolling_da.utils import BASE_DIR


hostnames = st.from_regex(r'[a-z][a-z0-9]{0,8}(-[a-z0-9]{1,4})?', fullmatch=True)


@given(
    st.lists(hostnames, min_size=1, max_size=64, unique_by=lambda name: name.split('.')[0]),
    st.data(), st.integers(1, 10**9), st.integers(1, 8),
)
@settings(deadline=None)
def test_cobalt_environment_finds_the_job_layout(tmp_path_factory, nodes, data, job_id, gpus):
    nodefile = tmp_path_factory.mktemp('cobalt')/'nodefile'
    nodefile.write_text('\n'.join(nodes) + '\n')
    position = data.draw(st.integers(0, len(nodes) - 1))
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.delenv('MASTER_PORT', raising=False)
        environment = CobaltEnvironment(nodefile=nodefile, job_id=str(job_id), hostname=nodes[position])
        environment.set_world_size(len(nodes) * gpus)
        assert environment.node_rank() == position
        assert environment.main_address == nodes[0]
        assert environment.main_port == main_port_for(job_id) == 20000 + job_id % 20000
        assert 20000 <= environment.main_port < 40000
        assert environment.world_size() == len(nodes) * gpus
        assert not environment.creates_processes_externally
        environment.validate_settings(gpus, len(nodes))
        with pytest.raises(ValueError, match='nodes'):
            environment.validate_settings(gpus, len(nodes) + 1)
        # A fully qualified hostname matches its short name in the node file.
        assert CobaltEnvironment(nodefile=nodefile, job_id=str(job_id), hostname=f'{nodes[position]}.cluster.example').node_rank() == position
        stranger = 'stranger-host'
        if stranger not in nodes:
            with pytest.raises(ValueError, match='not in Cobalt node file'):
                CobaltEnvironment(nodefile=nodefile, job_id=str(job_id), hostname=stranger)


def test_only_multinode_tasks_use_the_cobalt_environment(monkeypatch, tmp_path):
    nodefile = tmp_path/'nodefile'
    nodefile.write_text(f'{socket.gethostname()}\nother\n')
    monkeypatch.setenv('COBALT_NODEFILE', str(nodefile))
    monkeypatch.setenv('COBALT_JOBID', '1234')
    assert cluster_plugins(1) == []
    assert isinstance(cluster_plugins(2)[0], CobaltEnvironment)
    monkeypatch.delenv('COBALT_NODEFILE')
    assert cluster_plugins(2) == []


@given(
    st.integers(2, 64), st.integers(1, 8), st.integers(1, 10**6),
    st.sampled_from(['01:00:00', '12:00:00']), st.sampled_from(['00:05:00', '00:15:00']),
    st.floats(0, 120), st.text(alphabet='abc_0123', min_size=1, max_size=8),
)
@settings(deadline=None)
def test_the_per_node_command_carries_the_job_and_its_deadline(nodes, gpus, job_id, walltime, stop_before, every, alt_id):
    environment = {
        'COBALT_JOBID': str(job_id), 'COBALT_NODEFILE': '/var/tmp/cobalt nodes',
        'ROLLING_DA_COBALT_WALLTIME': walltime, 'ROLLING_DA_COBALT_STOP_BEFORE': stop_before,
        'ROLLING_DA_COBALT_BATCH_STARTED_AT': '1700000000', 'ROLLING_DA_CHECKPOINT_EVERY': str(every),
    }
    task_command = [sys.executable, str(BASE_DIR/'manage.py'), 'workflow', 'task', alt_id, 'train', '--options', '/runs/x y/options.json']
    slot = ','.join(map(str, range(gpus)))
    command = tasks.pdsh_command(task_command, nodes, slot, environment)
    assert command[:2] == ['pdsh', '-S']
    assert command[command.index('-w') + 1] == '^/var/tmp/cobalt nodes'
    remote = command[-1]
    assert subprocess.run(['bash', '-n', '-c', remote]).returncode == 0
    words = shlex.split(remote)
    assert words[:3] == ['cd', str(BASE_DIR), '&&']
    assignments = dict(word.split('=', 1) for word in words[5:] if '=' in word and not word.startswith('/'))
    for name, value in environment.items():
        assert assignments[name] == value
    assert assignments['ROLLING_DA_NODES'] == str(nodes)
    assert assignments['CUDA_VISIBLE_DEVICES'] == slot
    assert words[-len(task_command):] == task_command


def test_multinode_tasks_need_a_cobalt_job():
    with pytest.raises(tasks.InvalidWorkflow, match='Cobalt job'):
        tasks.pdsh_command(['true'], 2, '0', {})


def test_status_is_written_only_by_node_zero(tmp_path):
    nodefile = tmp_path/'nodefile'
    nodefile.write_text('node-a\nnode-b\n')
    environment = {'COBALT_NODEFILE': str(nodefile), 'ROLLING_DA_NODES': '2'}
    assert tasks.node_rank(environment, hostname='node-a') == 0
    assert tasks.node_rank(environment, hostname='node-b.cluster') == 1
    assert tasks.node_rank({**environment, 'NODE_RANK': '1'}) == 1
    assert not tasks.is_global_zero_process({**environment, 'NODE_RANK': '1', 'LOCAL_RANK': '0'})
    assert not tasks.is_global_zero_process({**environment, 'NODE_RANK': '0', 'LOCAL_RANK': '1'})


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def run_nodes(method, output_dir, num_nodes):
    port = str(free_port())
    processes = []
    for rank in range(num_nodes):
        environment = {
            **os.environ, 'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': port,
            'NODE_RANK': str(rank), 'WORLD_SIZE': str(num_nodes), 'LOCAL_RANK': '0',
        }
        if num_nodes == 1:
            for name in ('MASTER_ADDR', 'MASTER_PORT', 'NODE_RANK', 'WORLD_SIZE', 'LOCAL_RANK'):
                environment.pop(name)
        processes.append(subprocess.Popen(
            [sys.executable, '-m', 'rolling_da.tests.simulated_node', method, str(output_dir), str(num_nodes)],
            env=environment, cwd=BASE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ))
    for process in processes:
        output, _ = process.communicate(timeout=600)
        assert process.returncode == 0, output[-3000:]
    return torch.load(Path(output_dir)/'trajectories.pt', weights_only=True)


@pytest.mark.slow
@MULTIPROCESS
@given(st.sampled_from(['filter', 'reanalysis']))
@example(method='filter')
@example(method='reanalysis')
def test_outputs_do_not_depend_on_node_count(tmp_path_factory, method):
    one = run_nodes(method, tmp_path_factory.mktemp('one-node'), 1)
    two = run_nodes(method, tmp_path_factory.mktemp('two-nodes'), 2)
    assert torch.equal(one['member_ids'], two['member_ids'])
    assert torch.equal(one['analyses'], two['analyses'])


# The multinode_check workflow -----------------------------------------------


BUILD_ARCH_FLAGS = 'sm_75 sm_80 sm_86 sm_90 sm_100 sm_120 compute_120'


def inventory(gpus, *, capability=(8, 0)):
    """Build a synthetic GPU inventory for one process.

    Parameters
    ----------
    gpus : int
        Number of visible GPUs.
    capability : tuple of int, optional
        GPU compute capability.

    Returns
    -------
    dict
        Synthetic inventory.
    """
    from rolling_da.multinode_check import kernels_supported

    return {
        'cuda_visible_devices': ','.join(map(str, range(gpus))),
        'torch_cuda': '12.8',
        'arch_flags': BUILD_ARCH_FLAGS,
        'devices': [
            {'index': index, 'name': 'GPU', 'capability': f'{capability[0]}.{capability[1]}',
             'memory_gib': 16.0, 'uuid': f'GPU-{index}',
             'kernels_supported': kernels_supported(*capability, BUILD_ARCH_FLAGS)}
            for index in range(gpus)
        ],
        'error': None,
    }


def layouts(nodes, devices, gpus=None):
    """Build consistent synthetic rank layouts.

    Parameters
    ----------
    nodes, devices : int
        Number of nodes and processes per node.
    gpus : int or None, optional
        Visible GPU count per process.

    Returns
    -------
    list of dict
        Rank inventory records.
    """
    return [
        {'global_rank': node*devices + local, 'node_rank': node, 'local_rank': local,
         'world_size': nodes*devices, 'hostname': f'host{node}',
         **({} if gpus is None else {'gpus': inventory(gpus)})}
        for node in range(nodes) for local in range(devices)
    ]


@given(st.integers(1, 6), st.integers(1, 8), st.booleans(), st.data())
@settings(deadline=None)
def test_multinode_check_accepts_exactly_consistent_layouts(nodes, devices, with_gpus, data):
    from rolling_da.multinode_check import LayoutError, check_layout

    gpus = devices if with_gpus else None
    ranks = layouts(nodes, devices, gpus)
    parameters = torch.arange(3.0).expand(len(ranks), 3).clone()
    options = dict(
        devices=devices, num_nodes=nodes, cluster_environment='CobaltEnvironment', global_step=5,
        gpus_per_node=gpus,
    )
    report = check_layout(ranks, parameters, **options)
    assert report['world_size'] == nodes*devices
    assert report['nodes'] == {str(node): f'host{node}' for node in range(nodes)}
    assert report['gpu_warnings'] == []
    assert all(('gpus' in rank) == with_gpus for rank in report['ranks'])

    victim = data.draw(st.integers(0, len(ranks) - 1))
    corruption = data.draw(st.sampled_from(
        ['parameters', 'missing', 'host']
        + (['shared_host'] if nodes > 1 else [])
        + (['gpu_count'] if with_gpus else [])
    ))
    broken_ranks = [dict(rank) for rank in ranks]
    broken_parameters = parameters.clone()
    if corruption == 'parameters':
        if len(ranks) == 1:
            return
        broken_parameters[victim, 0] += 1
    elif corruption == 'missing':
        del broken_ranks[victim]
    elif corruption == 'host':
        if devices == 1 and nodes == 1:
            return
        broken_ranks[victim]['hostname'] = 'elsewhere' if devices > 1 else broken_ranks[victim - 1]['hostname']
    elif corruption == 'gpu_count':
        seen = data.draw(st.integers(0, 9).filter(lambda count: count != gpus))
        broken_ranks[victim]['gpus'] = inventory(seen)
    else:
        for rank in broken_ranks:
            rank['hostname'] = 'one-host'
    with pytest.raises(LayoutError):
        check_layout(broken_ranks, broken_parameters, **options)


@given(st.integers(1, 4), st.integers(1, 4), st.data())
@settings(deadline=None)
def test_gpus_without_kernels_are_warnings_and_failed_queries_too(nodes, devices, data):
    from rolling_da.multinode_check import check_layout

    ranks = layouts(nodes, devices, devices)
    victim = data.draw(st.integers(0, len(ranks) - 1))
    if data.draw(st.booleans()):
        ranks[victim]['gpus'] = inventory(devices, capability=(6, 0))
        expected = devices
    else:
        ranks[victim]['gpus'] = {**inventory(0), 'error': 'RuntimeError: no CUDA driver'}
        expected = 1
    report = check_layout(
        ranks, torch.zeros(len(ranks), 3), devices=devices, num_nodes=nodes,
        cluster_environment='CobaltEnvironment', global_step=1, gpus_per_node=devices,
    )
    assert len(report['gpu_warnings']) == expected
    assert all(f'global rank {victim} ' in warning for warning in report['gpu_warnings'])


# The arch flags of this lockfile's PyTorch 2.7.1+cu128, and an older-style list that
# still has Pascal and Volta machine code and no PTX.
CU128 = BUILD_ARCH_FLAGS
CU124 = 'sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90'


@pytest.mark.parametrize('capability, flags, supported', [
    ((6, 0), CU128, False),
    ((7, 0), CU128, False),
    ((7, 5), CU128, True),
    ((8, 0), CU128, True),
    ((8, 9), CU128, True),
    ((9, 0), CU128, True),
    ((10, 0), CU128, True),
    ((12, 1), CU128, True),
    ((13, 0), CU128, True),   # compute_120 PTX compiles at load time
    ((6, 0), CU124, True),
    ((10, 0), CU124, False),  # no PTX to compile for a newer major
])
def test_kernel_support_follows_cuda_compatibility(capability, flags, supported):
    from rolling_da.multinode_check import kernels_supported

    assert kernels_supported(*capability, flags) is supported


arch_flags = st.lists(
    st.builds(lambda kind, major, minor: f'{kind}_{major}{minor}',
              st.sampled_from(['sm', 'compute']), st.integers(3, 13), st.integers(0, 9)),
    max_size=8,
)


@given(arch_flags, arch_flags, st.integers(3, 13), st.integers(0, 9))
def test_more_architectures_never_lose_support(flags, more, major, minor):
    from rolling_da.multinode_check import kernels_supported

    if kernels_supported(major, minor, ' '.join(flags)):
        assert kernels_supported(major, minor, ' '.join(flags + more))
        # Machine code also runs on later minor versions of the same major.
        assert kernels_supported(major, minor + 1, ' '.join(flags))


json_values = st.recursive(
    st.none() | st.booleans() | st.integers(-10**6, 10**6) | st.text(max_size=20),
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=8), children, max_size=4),
    max_leaves=20,
)


@given(json_values)
def test_inventories_survive_the_byte_encoding_ranks_gather(value):
    from rolling_da.multinode_check import decode_json, encode_json

    assert decode_json(encode_json(value)) == value
    with pytest.raises(ValueError):
        encode_json('x' * 64, size=16)


def test_the_workflow_trains_on_the_cpu_with_one_process_per_gpu(monkeypatch, tmp_path):
    from rolling_da import multinode_check
    from rolling_da.cobalt import TaskContext
    from rolling_da.workflows import multinode_check as workflow

    calls = []
    monkeypatch.setattr(multinode_check, 'check', lambda output_dir, **kwargs: calls.append(kwargs))
    for devices in (0, 4):
        context = TaskContext(experiment=None, name='multinode_check', output_dir=tmp_path,
                              dependency_dirs={}, devices=devices, num_nodes=2)
        workflow.run(context, steps=3, step_seconds=0.0)
    assert [call['accelerator'] for call in calls] == ['cpu', 'cpu']
    assert [(call['devices'], call['gpus_per_node']) for call in calls] == [(1, None), (4, 4)]


@TRAINER
@given(st.integers(2, 12))
def test_multinode_check_resumes_after_preemption(tmp_path_factory, steps):
    from rolling_da.cobalt import TaskPreempted
    from rolling_da import multinode_check

    output_dir = tmp_path_factory.mktemp('multinode-check')
    with pytest.raises(TaskPreempted):
        multinode_check.check(output_dir, accelerator='cpu', devices=1, num_nodes=1, steps=steps, seconds_until_stop=lambda: 0)
    assert (output_dir/'checkpoints'/'last.ckpt').is_file()
    assert not (output_dir/multinode_check.REPORT_NAME).exists()
    report = multinode_check.check(output_dir, accelerator='cpu', devices=1, num_nodes=1, steps=steps)
    assert report['global_step'] == steps
    # Every rank reports what it sees, here and on a GPU node alike.
    assert all(rank['gpus'] == multinode_check.gpu_inventory() for rank in report['ranks'])
    assert json.loads((output_dir/multinode_check.REPORT_NAME).read_text()) == report


@pytest.mark.slow
@MULTIPROCESS
@given(st.just(2))
def test_multinode_check_passes_on_two_simulated_nodes(tmp_path_factory, nodes):
    output_dir = tmp_path_factory.mktemp('multinode-check')
    port = str(free_port())
    # Outside a Cobalt job, so Lightning's environment reads the simulated layout.
    outside_cobalt = {name: value for name, value in os.environ.items() if not name.startswith('COBALT_')}
    processes = [
        subprocess.Popen(
            [sys.executable, '-m', 'rolling_da.tests.simulated_node', 'multinode_check', str(output_dir), str(nodes)],
            env={**outside_cobalt, 'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': port,
                 'NODE_RANK': str(rank), 'WORLD_SIZE': str(nodes), 'LOCAL_RANK': '0'},
            cwd=BASE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for rank in range(nodes)
    ]
    for process in processes:
        output, _ = process.communicate(timeout=600)
        assert process.returncode == 0, output[-3000:]
    report = json.loads((output_dir/'report.json').read_text())
    assert report['world_size'] == nodes and sorted(report['nodes']) == ['0', '1']
