from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _sub_triangle(n, n_max):
    i, j = torch.triu_indices(n, n, offset=1)
    return i * n_max - i * (i + 1) // 2 + (j - i - 1)


def trim_padding(atoms, mask, edge_vec):
    n_max = mask.shape[1]
    n = min(max(int(mask.sum(dim=1).max()), 2), n_max)  # keep at least one atom pair
    if n == n_max:
        return atoms, mask, edge_vec
    return atoms[:, :n], mask[:, :n], edge_vec[:, _sub_triangle(n, n_max).to(edge_vec.device)]


def pad_graphs(atoms, mask, edge_vec, n_max):
    bs, n = mask.shape
    if n == n_max:
        return atoms, mask, edge_vec
    padded_edges = edge_vec.new_zeros(bs, n_max * (n_max - 1) // 2, *edge_vec.shape[2:])
    padded_edges[:, _sub_triangle(n, n_max).to(edge_vec.device)] = edge_vec
    return (torch.cat([atoms, atoms.new_zeros(bs, n_max - n, *atoms.shape[2:])], 1),
            torch.cat([mask, mask.new_zeros(bs, n_max - n)], 1), padded_edges)


def adj_to_edge_vector(adj):
    idx = torch.triu_indices(adj.shape[-1], adj.shape[-1], offset=1)
    return adj[..., idx[0], idx[1]]


def edge_mask_from_nodes(mask):
    node_outer = mask[:, :, None] & mask[:, None, :]
    return adj_to_edge_vector(node_outer.long()).bool()


def edge_vector_to_adj(edge_vec, n_nodes):
    idx = torch.triu_indices(n_nodes, n_nodes, offset=1)
    adj = torch.zeros(edge_vec.shape[0], n_nodes, n_nodes, dtype=edge_vec.dtype, device=edge_vec.device)
    adj[:, idx[0], idx[1]] = edge_vec
    return adj + adj.transpose(1, 2)
