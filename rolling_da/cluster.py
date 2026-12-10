"""Lightning cluster environment for Cobalt jobs."""
import hashlib
import os
import socket
from pathlib import Path

from lightning.fabric.plugins.environments import ClusterEnvironment


def read_nodefile(path):
    """Distinct hostnames of a Cobalt node file, in order.

    The file named by ``COBALT_NODEFILE`` lists the job's nodes, one hostname per
    line. For a two-node job (``qsub -n 2``) on ``thing03`` and ``thing04``::

        thing03
        thing04

    gives ``['thing03', 'thing04']``: ``thing03`` is node rank 0 and Lightning's main
    address. Blank lines are ignored and repeated hostnames are kept once, at their
    first position.

    Parameters
    ----------
    path : str or path-like
        Node-file path.

    Returns
    -------
    list of str
        Distinct hostnames in first-seen order.

    Raises
    ------
    ValueError
        If the node file contains no hostnames.
    """
    nodes = []
    for line in Path(path).read_text().splitlines():
        node = line.strip()
        if node and node not in nodes:
            nodes.append(node)
    if not nodes:
        raise ValueError(f'Cobalt node file {path} lists no nodes')
    return nodes


def _short(hostname):
    return hostname.split('.')[0]


def main_port_for(job_id):
    """Derive a deterministic port from a Cobalt job ID.

    Parameters
    ----------
    job_id : str or int
        Job identifier.

    Returns
    -------
    int
        Port in the interval [20000, 40000).
    """
    job_id = str(job_id)
    number = int(job_id) if job_id.isdigit() else int(hashlib.sha256(job_id.encode()).hexdigest(), 16)
    return 20000 + number % 20000


class CobaltEnvironment(ClusterEnvironment):
    """Provide a Cobalt job's node information to Lightning.

    The node list comes from ``COBALT_NODEFILE``: its first node is the main address
    and this host's position is the node rank. The port is derived from
    ``COBALT_JOBID``, as Lightning's LSF environment does with ``LSB_JOBID``. It does
    not create processes, so Lightning starts one process per GPU on each node.

    Parameters
    ----------
    nodefile : str or path-like, optional
        Path to the Cobalt node file. Defaults to ``COBALT_NODEFILE``.
    job_id : str or int, optional
        Cobalt job identifier. Defaults to ``COBALT_JOBID``.
    hostname : str, optional
        This node's hostname. Defaults to the local hostname.

    Raises
    ------
    ValueError
        If the node file or job identifier is missing, the node file is empty,
        or the local hostname is not listed in it.
    """

    def __init__(self, nodefile=None, job_id=None, hostname=None):
        super().__init__()
        nodefile = nodefile or os.environ.get('COBALT_NODEFILE')
        job_id = job_id or os.environ.get('COBALT_JOBID')
        if not nodefile or not job_id:
            raise ValueError('CobaltEnvironment needs COBALT_NODEFILE and COBALT_JOBID')
        self.nodes = read_nodefile(nodefile)
        hostname = hostname or socket.gethostname()
        matches = [
            index for index, node in enumerate(self.nodes)
            if node == hostname or _short(node) == _short(hostname)
        ]
        if not matches:
            raise ValueError(f'Host {hostname} is not in Cobalt node file {nodefile}: {self.nodes}')
        self._node_rank = matches[0]
        self._main_port = int(os.environ['MASTER_PORT']) if 'MASTER_PORT' in os.environ else main_port_for(job_id)
        self._world_size = 1
        self._global_rank = 0

    @property
    def creates_processes_externally(self):
        return False

    @property
    def main_address(self):
        return self.nodes[0]

    @property
    def main_port(self):
        return self._main_port

    @staticmethod
    def detect():
        return 'COBALT_NODEFILE' in os.environ and 'COBALT_JOBID' in os.environ

    def world_size(self):
        return self._world_size

    def set_world_size(self, size):
        self._world_size = size

    def global_rank(self):
        return self._global_rank

    def set_global_rank(self, rank):
        self._global_rank = rank

    def local_rank(self):
        return int(os.environ.get('LOCAL_RANK', 0))

    def node_rank(self):
        return self._node_rank

    def validate_settings(self, num_devices, num_nodes):
        if num_nodes != len(self.nodes):
            raise ValueError(f'The trainer asks for {num_nodes} nodes but the Cobalt job has {len(self.nodes)}')


def cluster_plugins(num_nodes):
    """Plugins for a trainer spanning ``num_nodes``.

    Only multinode tasks use :class:`CobaltEnvironment`: single-node tasks may share
    a job's node, and Lightning's default environment gives each its own port.

    Parameters
    ----------
    num_nodes : int
        Number of nodes used by the trainer.

    Returns
    -------
    list
        One Cobalt environment when detected for a multinode task, otherwise empty.
    """
    return [CobaltEnvironment()] if num_nodes > 1 and CobaltEnvironment.detect() else []
