"""Structural (cycle counts) and spectral (graph Laplacian) features of the noisy graphs.
Inputs: E (bs, n, n, de) one-hot noisy bonds with zero rows on the diagonal / padding,
        node_mask (bs, n) bool.
Analogous to author's code (see in /src/diffusion/extra_features.py of original DiGress reference implementation).
Using float32 ! (no assertions as in reference implementation by authors)
Graphs are padded not to `max_atoms` but the max per batch.
"""
import torch


def _adjacency(E, node_mask):
    """0/1 adjacency of the real atoms (any bond class), float32."""
    mask = node_mask.to(torch.float32)
    return E[..., 1:].sum(dim=-1).to(torch.float32) * mask.unsqueeze(1) * mask.unsqueeze(2)


def _diag(M):
    return torch.diagonal(M, dim1=-2, dim2=-1)


def _trace(M):
    return _diag(M).sum(dim=-1)


def k_cycles(adj):
    """Node counts of 3, 4, 5-cycles (bs, n, 3) and graph counts of 3 to 6-cycles (bs, 4) (KNodeCycles)"""

    # TODO: the 5-cycle formula is incorrect. fix later today before run on cluster.
    A = adj
    d = A.sum(dim=-1)
    A2 = A @ A
    A3 = A2 @ A
    A4 = A3 @ A
    A5 = A4 @ A
    A6 = A5 @ A

    c3 = _diag(A3)
    k3x, k3y = c3 / 2, c3.sum(dim=-1) / 6

    c4 = _diag(A4) - d * (d - 1) - (A @ d.unsqueeze(-1)).sum(dim=-1)
    k4x, k4y = c4 / 2, c4.sum(dim=-1) / 8

    # fixed: not working properly (overcounting) for whenever two triangles at a node share an edge
    # (for example K4 giving 6 per node)
    #triangles = _diag(A3)
    #c5 = _diag(A5) - 2 * triangles * d - (A @ triangles.unsqueeze(-1)).sum(dim=-1) + triangles
    #k5x, k5y = c5 / 2, c5.sum(dim=-1) / 10

    # following formula by authors' code
    triangles = _diag(A3) / 2  # triangles through each node
    edge_triangles = A2 * A    # (i, j): triangles containing edge i-j
    c5 = (_diag(A5)
          - 2 * (edge_triangles @ d.unsqueeze(-1)).squeeze(-1)
          - 4 * d * triangles
          - 2 * (A @ triangles.unsqueeze(-1)).squeeze(-1)
          + 10 * triangles)
    k5x, k5y = c5 / 2, c5.sum(dim=-1) / 10

    t1 = _trace(A6)
    t2 = _trace(A3 ** 2)
    t3 = torch.sum(A * A2.pow(2), dim=[-2, -1])
    t4 = (_diag(A2) * _diag(A4)).sum(dim=-1)
    t5 = _trace(A4)
    t6 = _trace(A3)
    t7 = _diag(A2).pow(3).sum(dim=-1)
    t8 = torch.sum(A3, dim=[-2, -1])
    t9 = _diag(A2).pow(2).sum(dim=-1)
    t10 = _trace(A2)
    c6 = t1 - 3 * t2 + 9 * t3 - 6 * t4 + 6 * t5 - 4 * t6 + 4 * t7 + 3 * t8 - 12 * t9 + 4 * t10
    k6y = c6 / 12

    x = torch.stack([k3x, k4x, k5x], dim=-1)
    y = torch.stack([k3y, k4y, k5y, k6y], dim=-1)
    return x, y


def node_cycle_features(E, node_mask):
    """NodeCycleFeatures: cycle counts / 10, capped at 1. Returns (bs, n, 3) and (bs, 4), float32."""
    x, y = k_cycles(_adjacency(E, node_mask))
    x = x * node_mask.unsqueeze(-1)
    return (x / 10).clamp(max=1), (y / 10).clamp(max=1)


def compute_laplacian(adjacency):
    """Laplacian D-A (symmetric)"""
    L = torch.diag_embed(adjacency.sum(dim=-1)) - adjacency
    return (L + L.transpose(1, 2)) / 2


def get_eigenvalues_features(eigenvalues, k=5):
    """Number of connected components (eigenvalues < 1e-5) and the first k non-zero eigenvalues, padded with 2"""
    bs, n = eigenvalues.shape
    n_connected = (eigenvalues < 1e-5).sum(dim=-1)
    to_extend = int(n_connected.max()) + k - n
    if to_extend > 0:
        eigenvalues = torch.hstack((eigenvalues, 2 * eigenvalues.new_ones(bs, to_extend)))  #
    indices = torch.arange(k, device=eigenvalues.device).unsqueeze(0) + n_connected.unsqueeze(1)
    return n_connected.unsqueeze(-1), torch.gather(eigenvalues, dim=1, index=indices)


def get_eigenvectors_features(vectors, node_mask, n_connected, k=2):
    """Indicator of nodes outside the largest connected component (bs, n, 1)
    and the first k eigenvectors of non-zero eigenvalues (bs, n, k).
    `vectors` holds the eigenvectors in columns."""
    bs, n = vectors.size(0), vectors.size(1)
    first_ev = torch.round(vectors[:, :, 0], decimals=3) * node_mask
    # rndm value like in reference implementation
    first_ev = first_ev + torch.randn(bs, n, device=vectors.device, dtype=vectors.dtype) * (~node_mask)
    most_common = torch.mode(first_ev, dim=1).values
    not_lcc = (first_ev != most_common.unsqueeze(1)) & node_mask

    to_extend = int(n_connected.max()) + k - n
    if to_extend > 0:
        vectors = torch.cat((vectors, vectors.new_zeros(bs, n, to_extend)), dim=2)
    indices = torch.arange(k, device=vectors.device).view(1, 1, k) + n_connected.unsqueeze(2)
    first_k = torch.gather(vectors, dim=2, index=indices.expand(-1, n, -1)) * node_mask.unsqueeze(2)
    return not_lcc.unsqueeze(-1).to(vectors.dtype), first_k


def eigen_features(E, node_mask, mode):
    """EigenFeatures.
    mode "eigenvalues": (n_components (bs, 1), 5 eigenvalues (bs, 5));
    mode "all": additionally (outside-largest-component indicator (bs, n, 1), 2 eigenvectors (bs, n, 2))"""
    A = _adjacency(E, node_mask)
    L = compute_laplacian(A)
    n = L.shape[-1]
    real = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
    pad = (~node_mask).unsqueeze(1) & (~node_mask).unsqueeze(2)
    mask_diag = 2 * n * torch.eye(n, dtype=L.dtype, device=L.device).unsqueeze(0) * pad
    L = L * real + mask_diag
    n_real = node_mask.sum(dim=1, keepdim=True)

    if mode == "eigenvalues":
        eigvals = torch.linalg.eigvalsh(L) / n_real
        return get_eigenvalues_features(eigvals)
    if mode == "all":
        eigvals, eigvecs = torch.linalg.eigh(L)
        eigvals = eigvals / n_real
        eigvecs = eigvecs * node_mask.unsqueeze(2) * node_mask.unsqueeze(1)
        n_connected, first_eigvals = get_eigenvalues_features(eigvals)
        not_lcc, first_eigvecs = get_eigenvectors_features(eigvecs, node_mask, n_connected)
        return n_connected, first_eigvals, not_lcc, first_eigvecs
    raise ValueError(f"unknown eigen-feature mode {mode!r}")

#like reference:
class StructuralFeatures:
    """ExtraFeatures of the reference implementation for extra_features in {"cycles", "eigenvalues", "all"}

    X: cycles [k3, k4, k5] (+ "all": [outside-largest-component, eigvec 1, eigvec 2])
    y: [n / n_max, k3, k4, k5, k6] (+ "eigenvalues"/"all": [n_components, 5 smallest non-zero eigenvalues])"""

    def __init__(self, mode, max_atoms):
        if mode not in ("cycles", "eigenvalues", "all"):
            raise ValueError(f"unknown structural features {mode!r}")
        self.mode, self.max_atoms = mode, max_atoms

    def __call__(self, E, node_mask):
        n = node_mask.sum(dim=1, keepdim=True).to(torch.float32) / self.max_atoms
        x_cycles, y_cycles = node_cycle_features(E, node_mask)
        if self.mode == "cycles":
            return x_cycles, torch.hstack((n, y_cycles))
        if self.mode == "eigenvalues":
            n_connected, eigvals = eigen_features(E, node_mask, "eigenvalues")
            return x_cycles, torch.hstack((n, y_cycles, n_connected.to(n.dtype), eigvals))
        n_connected, eigvals, not_lcc, eigvecs = eigen_features(E, node_mask, "all")
        return (torch.cat((x_cycles, not_lcc, eigvecs), dim=-1),
                torch.hstack((n, y_cycles, n_connected.to(n.dtype), eigvals)))
