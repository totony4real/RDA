"""A dummy training run that checks a (multinode) Lightning launch and the GPUs it sees.

It trains a tiny linear model on synthetic data with the same trainer plumbing as
``train.train``: ``cluster.cluster_plugins`` (so a task spanning nodes uses
:class:`rolling_da.cluster.CobaltEnvironment`), DDP, and ``TrainingCheckpointer`` with
resume from ``checkpoints/last.ckpt``. It reads no experiment parameters or data. The
``multinode_check`` workflow runs it on the CPU (DDP over gloo) with one process per
GPU of the task, so it launches no CUDA kernel and works even where this PyTorch build
has no kernels for the GPUs.

Every rank lists the GPUs it can see (:func:`gpu_inventory`, read from the CUDA driver:
name, compute capability, memory, UUID, and whether this build has kernels for it). At
the end of training every rank gathers its layout (global, node and local rank,
hostname, world size, GPUs) and its parameters. ``check_layout`` fails unless the world
size is ``devices * num_nodes``, every global rank and node rank appears once, the ranks
of each node share one host, distinct nodes are distinct hosts (under Cobalt), a Cobalt
multinode run used ``CobaltEnvironment``, DDP kept the parameters identical on every
rank, and (when the task was given GPUs) every rank sees exactly the task's GPUs per
node. GPUs this build has no kernels for, or that the driver could not list, are
reported as warnings. Global rank zero writes ``report.json``.
"""
import json
import os
import socket
import sys
import time

import lightning.pytorch as pl
import torch

from rolling_da import cluster
from rolling_da.callbacks import TrainingCheckpointer

REPORT_NAME = 'report.json'
HOSTNAME_BYTES = 64
INVENTORY_BYTES = 8192
FEATURES = 16
SAMPLES = 4096
BATCH_SIZE = 8


class LayoutError(RuntimeError):
    pass


def environment_name(trainer):
    environment = getattr(trainer.strategy, 'cluster_environment', None)
    return 'none' if environment is None else type(environment).__name__


def encode_hostname(hostname):
    data = hostname.encode()[:HOSTNAME_BYTES]
    return torch.tensor(list(data) + [0]*(HOSTNAME_BYTES - len(data)), dtype=torch.uint8)


def decode_hostname(tensor):
    return bytes(int(value) for value in tensor.tolist() if value).decode(errors='replace')


def encode_json(value, size=INVENTORY_BYTES):
    """Encode a value as JSON in a zero-padded byte tensor for all-gather.

    Parameters
    ----------
    value : object
        JSON-serializable value.
    size : int, optional
        Size of the padded byte tensor.

    Returns
    -------
    torch.Tensor
        Encoded byte tensor.

    Raises
    ------
    ValueError
        If the encoded JSON exceeds ``size`` bytes.
    """
    data = json.dumps(value, sort_keys=True).encode()
    if len(data) > size:
        raise ValueError(f'{len(data)} bytes of JSON do not fit in {size}')
    return torch.tensor(list(data) + [0]*(size - len(data)), dtype=torch.uint8)


def decode_json(tensor):
    return json.loads(bytes(int(value) for value in tensor.tolist() if value).decode())


def kernels_supported(major, minor, arch_flags):
    """Determine whether a build has kernels for a compute capability.

    A build compiled for ``arch_flags`` (``sm_XY``/``compute_XY``) is checked against
    compute capability ``major.minor``.

    Machine code for ``sm_XY`` runs on capability ``X.y`` with ``y >= Y``; PTX for
    ``compute_XY`` is compiled at load time for any capability ``>= X.Y``.

    Parameters
    ----------
    major, minor : int
        GPU compute capability.
    arch_flags : iterable of str
        Compiled ``sm_XY`` and ``compute_XY`` architectures.

    Returns
    -------
    bool
        Whether the build supports this capability.
    """
    capability = (major, minor)
    for flag in arch_flags.split():
        kind, _, number = flag.partition('_')
        if not number.isdigit():
            continue
        target = (int(number[:-1]), int(number[-1]))
        if kind == 'sm' and target[0] == major and target[1] <= minor:
            return True
        if kind == 'compute' and target <= capability:
            return True
    return False


def gpu_inventory():
    """The GPUs this process can see, read from the CUDA driver.

    Device queries initialize CUDA but launch no kernel, so they work even when this
    build has no kernels for a GPU (PyTorch then only warns).

    Returns
    -------
    dict
        Visible devices, CUDA build information and any inventory error.
    """
    inventory = {
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'torch_cuda': torch.version.cuda,
        'arch_flags': None,
        'devices': [],
        'error': None,
    }
    if torch.version.cuda is None:
        return inventory
    try:
        inventory['arch_flags'] = torch._C._cuda_getArchFlags()
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            uuid = getattr(properties, 'uuid', None)
            inventory['devices'].append({
                'index': index,
                'name': properties.name,
                'capability': f'{properties.major}.{properties.minor}',
                'memory_gib': round(properties.total_memory / 2**30, 1),
                'uuid': None if uuid is None else str(uuid),
                'kernels_supported': kernels_supported(
                    properties.major, properties.minor, inventory['arch_flags'],
                ),
            })
    except Exception as exc:  # A broken driver is a finding to report, not a crash.
        inventory['error'] = f'{type(exc).__name__}: {exc}'
    return inventory


def describe_gpus(inventory):
    if inventory['error']:
        return f'GPU query failed ({inventory["error"]})'
    if not inventory['devices']:
        return 'no GPUs visible'
    return ', '.join(
        f'{device["index"]}: {device["name"]} (sm_{device["capability"].replace(".", "")}'
        f'{"" if device["kernels_supported"] else ", no kernels in this build"})'
        for device in inventory['devices']
    )


def synthetic_dataset():
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(SAMPLES, FEATURES, generator=generator)
    weights = torch.randn(FEATURES, 1, generator=generator)
    return torch.utils.data.TensorDataset(inputs, inputs @ weights)


class MultinodeCheck(pl.LightningModule):
    def __init__(self, step_seconds=0.0, gpus_per_node=None):
        super().__init__()
        self.step_seconds = step_seconds
        self.gpus_per_node = gpus_per_node
        self.gpus = gpu_inventory()
        self.linear = torch.nn.Linear(FEATURES, 1)
        self.report = None

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=1e-2)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(synthetic_dataset(), batch_size=BATCH_SIZE, shuffle=True)

    def training_step(self, batch, batch_idx):
        if self.step_seconds:
            time.sleep(self.step_seconds)
        inputs, targets = batch
        loss = torch.nn.functional.mse_loss(self.linear(inputs), targets)
        self.log('loss', loss, prog_bar=True)
        return loss

    def gather(self, tensor):
        gathered = self.all_gather(tensor.to(self.device))
        return gathered.unsqueeze(0) if self.trainer.world_size == 1 else gathered

    def layout(self):
        trainer = self.trainer
        ranks = torch.tensor([trainer.global_rank, trainer.node_rank, trainer.local_rank, trainer.world_size])
        ranks = self.gather(ranks).cpu()
        hostnames = [decode_hostname(row) for row in self.gather(encode_hostname(socket.gethostname())).cpu()]
        gpus = [decode_json(row) for row in self.gather(encode_json(self.gpus)).cpu()]
        return [
            {'global_rank': int(row[0]), 'node_rank': int(row[1]), 'local_rank': int(row[2]),
             'world_size': int(row[3]), 'hostname': hostname, 'gpus': inventory}
            for row, hostname, inventory in zip(ranks, hostnames, gpus)
        ]

    def on_train_start(self):
        trainer = self.trainer
        print(
            f'multinode_check: rank {trainer.global_rank}/{trainer.world_size} node {trainer.node_rank} '
            f'local {trainer.local_rank} on {socket.gethostname()} '
            f'({environment_name(trainer)}) step {trainer.global_step}; '
            f'CUDA_VISIBLE_DEVICES={self.gpus["cuda_visible_devices"]}: {describe_gpus(self.gpus)}',
            flush=True,
        )

    def on_train_end(self):
        parameters = torch.cat([parameter.detach().flatten() for parameter in self.parameters()])
        self.report = check_layout(
            self.layout(),
            self.gather(parameters).cpu(),
            devices=self.trainer.num_devices,
            num_nodes=self.trainer.num_nodes,
            cluster_environment=environment_name(self.trainer),
            global_step=self.trainer.global_step,
            gpus_per_node=self.gpus_per_node,
        )


def check_layout(ranks, parameters, *, devices, num_nodes, cluster_environment, global_step, gpus_per_node=None):
    """Validate a finished run's rank layout and construct a report.

    Parameters
    ----------
    ranks : sequence
        Per-rank inventory records.
    parameters : mapping
        Run parameters.
    devices : int
        Devices per node.
    num_nodes : int
        Number of nodes.
    cluster_environment : object
        Cluster environment information.
    global_step : int
        Completed optimizer step.
    gpus_per_node : int or None, optional
        Expected visible GPU count per rank.

    Returns
    -------
    dict
        Validated run report.

    Raises
    ------
    LayoutError
        If one or more layout checks fail.
    """
    world_size = devices*num_nodes
    problems = []
    if len(ranks) != world_size or any(rank['world_size'] != world_size for rank in ranks):
        problems.append(f'expected world size {world_size} ({num_nodes} nodes x {devices} devices), got {len(ranks)}')
    if sorted(rank['global_rank'] for rank in ranks) != list(range(len(ranks))):
        problems.append('global ranks are not 0..world_size-1 each once')
    if sorted({rank['node_rank'] for rank in ranks}) != list(range(num_nodes)):
        problems.append(f'node ranks are not 0..{num_nodes - 1}')
    hosts = {}
    for rank in ranks:
        hosts.setdefault(rank['node_rank'], set()).add(rank['hostname'])
        if not 0 <= rank['local_rank'] < devices:
            problems.append(f'global rank {rank["global_rank"]} has local rank {rank["local_rank"]}')
    if any(len(names) != 1 for names in hosts.values()):
        problems.append(f'a node rank spans several hosts: {hosts}')
    node_hosts = {node: next(iter(names)) for node, names in hosts.items() if len(names) == 1}
    if num_nodes > 1 and cluster_environment == 'CobaltEnvironment' and len(set(node_hosts.values())) != num_nodes:
        problems.append(f'node ranks do not run on distinct hosts: {node_hosts}')
    if num_nodes > 1 and cluster_environment != 'CobaltEnvironment' and cluster.CobaltEnvironment.detect():
        problems.append(f'a multinode Cobalt task used {cluster_environment}, not CobaltEnvironment')
    if not all(torch.equal(parameters[0], other) for other in parameters[1:]):
        problems.append('parameters differ between ranks after training')
    warnings = []
    for rank in sorted(ranks, key=lambda rank: rank['global_rank']):
        gpus = rank.get('gpus')
        if gpus is None:
            continue
        where = f'global rank {rank["global_rank"]} on {rank["hostname"]}'
        if gpus['error']:
            warnings.append(f'{where}: GPU query failed ({gpus["error"]})')
        elif gpus_per_node is not None and len(gpus['devices']) != gpus_per_node:
            problems.append(f'{where} sees {len(gpus["devices"])} GPUs, expected {gpus_per_node}')
        for device in gpus['devices']:
            if not device['kernels_supported']:
                warnings.append(
                    f'{where}: GPU {device["index"]} ({device["name"]}, capability {device["capability"]}) '
                    f'has no kernels in this PyTorch build ({gpus["arch_flags"]})'
                )
    if problems:
        raise LayoutError('multinode_check failed: ' + '; '.join(problems))
    return {
        'world_size': world_size,
        'num_nodes': num_nodes,
        'devices_per_node': devices,
        'cluster_environment': cluster_environment,
        'global_step': global_step,
        'gpus_per_node': gpus_per_node,
        'gpu_warnings': warnings,
        'nodes': {str(node): host for node, host in sorted(node_hosts.items())},
        'ranks': sorted(ranks, key=lambda rank: rank['global_rank']),
    }


def check(
    output_dir, *, accelerator, devices, num_nodes, steps, step_seconds=0.0, seconds_until_stop=None,
    gpus_per_node=None,
):
    """Train the dummy model, resuming from ``output_dir/checkpoints/last.ckpt``; return the report.

    ``devices`` processes run on each node. ``gpus_per_node``, when given, is how many
    GPUs every rank must see.

    Parameters
    ----------
    output_dir : str or path-like
        Checkpoint and report directory.
    accelerator : str
        Lightning accelerator.
    devices : int
        Devices per node.
    num_nodes : int
        Number of nodes.
    steps : int
        Number of optimizer steps.
    step_seconds : float, optional
        Simulated delay per step.
    seconds_until_stop : callable or None, optional
        Deadline source override.
    gpus_per_node : int or None, optional
        Expected visible GPU count per rank.

    Returns
    -------
    dict
        Validated run report.
    """
    checkpoint_path = output_dir/'checkpoints'/'last.ckpt'
    checkpointer = TrainingCheckpointer(checkpoint_path, seconds_until_stop=seconds_until_stop)
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=num_nodes,
        strategy='ddp' if devices*num_nodes > 1 else 'auto',
        plugins=cluster.cluster_plugins(num_nodes),
        max_steps=steps,
        max_epochs=-1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[checkpointer],
    )
    module = MultinodeCheck(step_seconds, gpus_per_node)
    trainer.fit(module, ckpt_path=checkpoint_path if checkpoint_path.is_file() else None)
    if trainer.is_global_zero:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir/REPORT_NAME).write_text(json.dumps(module.report, indent=2) + '\n')
        print(f'multinode_check: passed, {json.dumps(module.report["nodes"])}', file=sys.stderr, flush=True)
        for warning in module.report['gpu_warnings']:
            print(f'multinode_check: warning: {warning}', file=sys.stderr, flush=True)
    return module.report
