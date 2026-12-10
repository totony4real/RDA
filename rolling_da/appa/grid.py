r"""Grid and mesh helpers."""

import math
import torch

from scipy.spatial import KDTree
from torch import LongTensor, Tensor
from typing import Optional, Sequence


def latlon_to_xyz(grid: Tensor) -> Tensor:
    r"""Converts a latitude-longitude grid to 3D cartesian coordinates.

    Parameters
    ----------
    grid : Tensor
        Latitude and longitude in degrees, shape ``(*, 2)``.

    Returns
    -------
    Tensor
        Unit-sphere Cartesian coordinates, shape ``(*, 3)``.

    References
    ----------
    .. [1] GraphCast, https://github.com/google-deepmind/graphcast.
    """

    lat, lon = torch.deg2rad(grid).unbind(dim=-1)
    lat = torch.pi / 2 - lat

    x = torch.sin(lat) * torch.cos(lon)
    y = torch.sin(lat) * torch.sin(lon)
    z = torch.cos(lat)

    return torch.stack((x, y, z), dim=-1)


def xyz_to_latlon(grid: Tensor) -> Tensor:
    r"""Converts a 3D cartesian grid to latitude-longitude coordinates.

    Parameters
    ----------
    grid : Tensor
        Unit-sphere Cartesian coordinates, shape ``(*, 3)``.

    Returns
    -------
    Tensor
        Latitude and longitude in degrees, shape ``(*, 2)``.
    """

    x, y, z = grid.unbind(dim=-1)

    lat = torch.asin(z) * 180 / torch.pi
    lon = torch.atan2(y, x) * 180 / torch.pi

    return torch.stack((lat, lon), dim=-1)


def arc_to_chord(arc: float) -> float:
    r"""Converts arc length to chord length.

    Parameters
    ----------
    arc : float
        Arc length in radians.

    Returns
    -------
    float
        Dimensionless chord length on the unit sphere.
    """

    return 2 * math.sin(arc / 2)


def chord_to_arc(chord: float) -> float:
    r"""Converts chord length to arc length.

    Parameters
    ----------
    chord : float
        Dimensionless chord length on the unit sphere.

    Returns
    -------
    float
        Arc length in radians.
    """

    return 2 * math.asin(chord / 2)


def ORG_vertices_per_lat(latitude_idx: int) -> int:
    r"""Returns the number of longitude vertices per latitude index. The first index has to be 1.

    Parameters
    ----------
    latitude_idx : int
        One-based latitude index :math:`i`.

    Returns
    -------
    int
        Number of longitude points :math:`M_i`.
    """

    assert latitude_idx > 0
    return latitude_idx * 4 + 16


def create_ORG(N: int) -> Tensor:
    r"""Creates an approximate octahedral reduced Gaussian (ORG) grid.

    Parameters
    ----------
    N : int
        Number of latitude lines per hemisphere.

    Returns
    -------
    Tensor
        Latitude-longitude vertices, shape :math:`(2 \sum_{i=1}^N M_i, 2)`.

    References
    ----------
    .. [1] Introducing the octahedral reduced Gaussian grid,
       https://confluence.ecmwf.int/display/FCST/Introducing+the+octahedral+reduced+Gaussian+grid.
    """

    vertices = []
    latitude_lines = torch.linspace(90 / (2 * N), 90 - 90 / (2 * N), N)
    for i, lat in enumerate(latitude_lines):
        M_i = ORG_vertices_per_lat(i + 1)

        lon = torch.linspace(0, 360 - 360 / M_i, M_i)
        lon[lon > 180] = lon[lon > 180] - 360

        abs_lat = torch.abs(lat - 90)
        abs_lat = abs_lat.expand(M_i)

        vertices.append(torch.stack((abs_lat, lon), axis=-1))
        vertices.append(torch.stack((-abs_lat, lon), axis=-1))

    return torch.concatenate(vertices)


def create_N320() -> Tensor:
    r"""Creates the N320 reduced Gaussian grid.

    Returns
    -------
    Tensor
        Latitude-longitude vertices, shape ``(721 * 1440, 2)``.
    """

    lat = torch.linspace(90, -90, 721)
    lon = torch.linspace(0, 360 - 360 / 1440, 1440)
    lon[720:] = lon[720:] - 360
    coord = torch.cartesian_prod(lat, lon)

    return coord


def _project(v):
    r"""Projects a vertex onto the unit sphere.

    Parameters
    ----------
    v : sequence of float
        Cartesian coordinates of a nonzero vertex.

    Returns
    -------
    list of float
        Vertex coordinates normalized to the unit sphere.
    """

    length = sum(x**2 for x in v) ** 0.5
    return [x / length for x in v]


def _mid_point(i, j, vertices, edges):
    r"""Creates or retrieves the midpoint of an edge and adds it to the vertex list.

    Parameters
    ----------
    i, j : int
        Endpoint indices.
    vertices : list
        Vertex coordinates, appended to when the midpoint is new.
    edges : dict
        Cache mapping sorted endpoint pairs to midpoint indices.

    Returns
    -------
    int
        Midpoint vertex index.
    """

    edge = tuple(sorted([i, j]))
    if edge not in edges:
        mid_point = _project([
            (vertices[i][0] + vertices[j][0]) / 2,
            (vertices[i][1] + vertices[j][1]) / 2,
            (vertices[i][2] + vertices[j][2]) / 2,
        ])
        edges[edge] = len(vertices)
        vertices.append(mid_point)
    return edges[edge]


def _edges_from_faces(faces: Sequence[Sequence[int]]):
    r"""Creates directed edges from triangular faces.

    Parameters
    ----------
    faces : sequence of sequence of int
        Triangular faces represented by vertex indices.

    Returns
    -------
    dict
        Vertex indices mapped to sets of adjacent vertex indices.
    """

    edges = {}
    for f in faces:
        for i, j in zip(range(3), range(-1, 2)):
            edges.setdefault(f[i], set()).add(f[j])
            edges.setdefault(f[j], set()).add(f[i])

    return edges


def create_icosphere(subdivisions=6):
    r"""Creates a geodesic polyhedron by subdividing the faces of the icosahedron.

    Parameters
    ----------
    subdivisions : int, optional
        Number of iterative face subdivisions.

    Returns
    -------
    vertices : Tensor
        Latitude-longitude vertices, shape ``(N, 2)``.
    edges : Tensor
        Directed multi-mesh edges, shape ``(E, 2)``.
    """

    # Create initial icosahedron
    phi = (1 + 5**0.5) / 2
    vertices = [
        [-1, phi, 0],
        [1, phi, 0],
        [-1, -phi, 0],
        [1, -phi, 0],
        [0, -1, phi],
        [0, 1, phi],
        [0, -1, -phi],
        [0, 1, -phi],
        [phi, 0, -1],
        [phi, 0, 1],
        [-phi, 0, -1],
        [-phi, 0, 1],
    ]
    vertices = [_project(v) for v in vertices]

    faces = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]

    multimesh = _edges_from_faces(faces)

    # Subdivide each face into 4 new faces
    for _ in range(subdivisions):
        new_faces = []
        new_edges = {}

        for face in faces:
            v1, v2, v3 = face

            v12 = _mid_point(v1, v2, vertices, new_edges)
            v23 = _mid_point(v2, v3, vertices, new_edges)
            v31 = _mid_point(v3, v1, vertices, new_edges)

            new_faces.extend([[v1, v12, v31], [v2, v23, v12], [v3, v31, v23], [v12, v23, v31]])

        for k, v in _edges_from_faces(new_faces).items():
            multimesh.setdefault(k, set()).update(v)

        faces = new_faces

    # Add self connection
    for k in multimesh:
        multimesh[k].add(k)

    vertices = torch.Tensor(vertices)
    vertices = xyz_to_latlon(vertices)

    target = torch.arange(len(multimesh)).repeat_interleave(
        torch.tensor([len(nodes_idx) for nodes_idx in multimesh.values()])
    )
    source = torch.cat([torch.tensor(list(nodes_idx)) for nodes_idx in multimesh.values()])
    multimesh = torch.stack([target, source], dim=-1)

    return vertices, multimesh


def icosphere_nhops_edges(
    ico_query: Tensor,
    key: Tensor,
    n_hops: int,
) -> LongTensor:
    r"""Creates edge indices of n hops neighbors between any key points and icosphere query points.

    Parameters
    ----------
    ico_query : Tensor
        Query icosphere latitude-longitude grid, shape ``(M, 2)``.
    key : Tensor
        Key latitude-longitude grid, shape ``(N, 2)``.
    n_hops : int
        Number of hops used to delimit the neighborhood.

    Returns
    -------
    LongTensor
        Edge indices of shape ``(E, 2)``.
    """

    query_xyz = latlon_to_xyz(ico_query)
    query_kd = KDTree(query_xyz)

    if query_xyz.shape[0] > 12:
        # Remove icosahedron edges (12 first) that only have 5 direct neighbors
        # The number of neighbors in an icosphere up to n hops is 1 + 3*n*(n+1)
        hop_dist, _ = query_kd.query(query_xyz[12:], k=1 + 3 * n_hops * (n_hops + 1))
    else:
        # We are on ico-0
        hop_dist, _ = query_kd.query(query_xyz, k=1 + 2.5 * n_hops * (n_hops + 1))

    # Take the maximum will ensure that every node is at least connected to its n_hop neighbors
    hop_dist = hop_dist.max()
    hop_arc = chord_to_arc(hop_dist)

    return create_edges(ico_query, key, max_arc=hop_arc)


def create_edges(
    query: Tensor,
    key: Tensor,
    max_arc: Optional[float] = None,
    neighbors: Optional[int] = None,
) -> LongTensor:
    r"""Creates edge indices of neighborhoods between key and query points.

    Parameters
    ----------
    query, key : Tensor
        Latitude-longitude grids of shapes ``(M, 2)`` and ``(N, 2)``.
    max_arc : float or None, optional
        Maximum neighbor arc distance in radians. If supplied, radius search
        is used even when ``neighbors`` is also supplied.
    neighbors : int or None, optional
        Number of nearest neighbors when ``max_arc`` is None.

    Returns
    -------
    LongTensor
        Query and key index pairs of shape ``(E, 2)``.

    Raises
    ------
    AssertionError
        If neither ``max_arc`` nor ``neighbors`` is supplied.
    """

    M, _ = query.shape

    key_xyz = latlon_to_xyz(key)
    key_kd = KDTree(key_xyz)

    query_xyz = latlon_to_xyz(query)

    assert not (
        max_arc is None and neighbors is None
    ), "either 'max_arc' or 'neighbors' must be provided."

    if max_arc is None:
        _, key_indices = key_kd.query(query_xyz, k=neighbors, workers=-1)
        key_indices = torch.from_numpy(key_indices.flatten())
    else:
        key_indices = key_kd.query_ball_point(query_xyz, arc_to_chord(max_arc), workers=-1)
        neighbors = torch.as_tensor([len(ki) for ki in key_indices])
        key_indices = torch.cat([torch.as_tensor(ki) for ki in key_indices])

    query_indices = torch.arange(M).repeat_interleave(neighbors)

    return torch.stack((query_indices, key_indices), dim=-1).long()


def num_icosphere_vertices(icosphere_divisions: int) -> int:
    r"""Returns the number of vertices in an icosphere.

    Parameters
    ----------
    icosphere_divisions : int
        Number of subdivisions.

    Returns
    -------
    int
        Number of vertices.
    """

    return 10 * 4**icosphere_divisions + 2
