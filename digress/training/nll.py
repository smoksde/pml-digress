""" Similarly to reference implmentation (Beginning T=0 already somewhat noised, we begin at T= 1 then 1...T)
    NLL(G) = -log p(N)                                   node-count prior
             + KL(m || q(z_T | G))                       kl_prior, about 0
             + T * KL(q(z_{t-1} | z_t, G) || p_theta(z_{t-1} | z_t))   one t ~ U{1..T} per graph (unbiased for sum_t L_t)
             - log p_theta(G | z_0)                      reconstruction; z_0 = one beta_0 step from G, model called at t = 0

This is not the training loss (CE of the clean-graph prediction, mean per atom / pair and bonds weighted by lambda = 5):
the "NLL" sums over atoms and pairs, has no lambda, and weights noise levels by the posterior KL div.
"""
import torch
import torch.nn.functional as F

from digress.config import DEVICE, LOSS_EVAL_BATCH_SIZE
from digress.data.graphs import edge_mask_from_nodes
from digress.training.loss import compute_loss, denoise_loss, forward_noisy, noise_classes, prepare_batch

EPS = 1e-7  # mask_distributions
NLL_PARTS = ("X_kl", "E_kl", "X_logp", "E_logp", "log_pN", "kl_prior")  # reported next to total, as `<prefix>_<part>_nll`


def _smooth(p):
    p = p + EPS
    return p / p.sum(-1, keepdim=True)


def _masked_kl(p, q, mask):
    p, q = _smooth(p), _smooth(q)
    return _weighted_sum((p * (p.log() - q.log())).sum(-1), mask)


def _weighted_sum(values, weight):
    # where() rather than a product, so that a 0/0 in a padding entry cannot turn the sum into NaN - fixed
    return torch.where(weight > 0, values * weight, torch.zeros_like(values)).sum(-1)


def _masked_logp(logits, target, mask):
    return _weighted_sum(torch.log_softmax(logits, -1).gather(-1, target.unsqueeze(-1)).squeeze(-1), mask)


def vlb_terms(atom_diffusion, bond_diffusion, count_dist, atoms0, bonds0, mask, atoms_t, bonds_t, logits_t, logits_0, t):
    """Per-graph terms of the bound (doesn't sample or call model).

    atoms0 / bonds0: clean integer classes (bs, n) / (bs, n (n - 1) / 2); mask (bs, n); atoms_t / bonds_t: z_t;
    logits_t = (atom, bond) logits predicted from z_t at t (bs,) in 1..T; logits_0 = those predicted from z_0 at t = 0.
    Returns a dict of (bs,) tensors: log_pN, kl_prior, X_kl, E_kl (one step, not times T), X_logp, E_logp."""
    mask = mask.bool()
    edge_mask = edge_mask_from_nodes(mask)
    node_w, edge_w = mask.float(), 2.0 * edge_mask.float()  # every edge term counts twice (see the module docstring)
    X0 = F.one_hot(atoms0, atom_diffusion.K).float()
    E0 = F.one_hot(bonds0, bond_diffusion.K).float()
    bs = atoms0.shape[0]

    counts = count_dist.to(atoms0.device).float()
    log_pN = torch.log(counts[mask.sum(1)] + 1e-30)

    T = torch.full((bs,), atom_diffusion.T, device=atoms0.device, dtype=torch.long)
    kl_prior = 0.0
    for d, x0, w in ((atom_diffusion, X0, node_w), (bond_diffusion, E0, edge_w)):
        probs = x0 @ d.Qbar(T)
        limit = d.m.to(x0.device).expand_as(probs)
        kl_prior = kl_prior + _masked_kl(limit, probs, w)

    t = torch.as_tensor(t, device=atoms0.device).long().expand(bs)
    kl = {}
    for name, d, x0, zt, logits, w in (("X_kl", atom_diffusion, X0, atoms_t, logits_t[0], node_w),
                                       ("E_kl", bond_diffusion, E0, bonds_t, logits_t[1], edge_w)):
        true = d.vlb_posterior(zt, x0, t)
        pred = d.vlb_posterior(zt, torch.softmax(logits, -1), t)
        kl[name] = _masked_kl(true, pred, w)

    return {"log_pN": log_pN, "kl_prior": kl_prior, **kl,
            "X_logp": _masked_logp(logits_0[0], atoms0, node_w),
            "E_logp": _masked_logp(logits_0[1], bonds0, edge_w)}


def nll_from_terms(terms, T):
    return -terms["log_pN"] + terms["kl_prior"] + T * (terms["X_kl"] + terms["E_kl"]) - (terms["X_logp"] + terms["E_logp"])


def vlb_batch(run, batch, t, edge_weight):
    """Two forward passes at t, and at t = 0 for L0. Returns (per-graph terms incl. "nll", CE triple of forward
    at t, which is the training loss on that batch)"""
    atoms0, mask0, bonds0, y0 = prepare_batch(run, batch)
    atoms_t, bonds_t = noise_classes(run, atoms0, bonds0, t)
    logits_t = forward_noisy(run, atoms_t, bonds_t, mask0, y0, t)
    ce = compute_loss(*logits_t, atoms0, bonds0, mask0, edge_mask_from_nodes(mask0.bool()), edge_weight)
    atoms_z0 = run.atom_diffusion.q_sample_alpha(atoms0, 1 - run.atom_diffusion.beta0)
    bonds_z0 = run.bond_diffusion.q_sample_alpha(bonds0, 1 - run.bond_diffusion.beta0)
    logits_0 = forward_noisy(run, atoms_z0, bonds_z0, mask0, y0, 0)
    terms = vlb_terms(run.atom_diffusion, run.bond_diffusion, run.marginals["atom_count_dist"], atoms0, bonds0, mask0,
                      atoms_t, bonds_t, logits_t, logits_0, t)
    terms["nll"] = nll_from_terms(terms, run.T)
    return terms, ce


def split_vlb(run, edge_weight, idx, prefix, by_t=False, batch_size=None):
    """One evaluation pass over a split with newly drawn t and noise (as the reference, so repeated passes over the same
    weights differ), in batches of batch_size graphs (default: the reference's val / test batch size for the dataset,
    LOSS_EVAL_BATCH_SIZE). Returns a flat dict:
    <prefix>_loss_ce / _atom_ce / _bond_ce   training loss (CE), mean over batches weighted by graphs
    <prefix>_nll                             NLL bound, per-graph mean (nat. units per molecule; selection metric)
    <prefix>_<part>_nll                      its parts; X_kl / E_kl already times T, as the reference logs them
    <prefix>_t<t>_ce                         CE at each fixed t in val_ts(T) (with by_t)"""
    from digress.training.loop import _evaluating, val_ts  # loop imports this module

    data = run.data
    batch_size = batch_size or LOSS_EVAL_BATCH_SIZE[run.info.name]
    out = {}

    def batches():
        for start in range(0, len(idx), batch_size):
            yield data.batch(idx[start : start + batch_size])

    with _evaluating(run.model):
        ce_sum, sums, count = torch.zeros(3), {}, 0
        for batch in batches():
            n = batch[0].shape[0]
            t = torch.randint(1, run.T + 1, (n,), device=DEVICE)
            terms, ce = vlb_batch(run, batch, t, edge_weight)
            ce_sum += torch.stack(ce).cpu() * n
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + v.sum().item()
            count += n
        count = max(count, 1)
        out.update(zip((f"{prefix}_loss_ce", f"{prefix}_atom_ce", f"{prefix}_bond_ce"), (ce_sum / count).tolist()))
        out[f"{prefix}_nll"] = sums.get("nll", 0.0) / count
        for part in NLL_PARTS:
            scale = run.T if part in ("X_kl", "E_kl") else 1
            out[f"{prefix}_{part}_nll"] = scale * sums.get(part, 0.0) / count

        if by_t:
            for t_fixed in val_ts(run.T):
                total, count_t = 0.0, 0
                for batch in batches():
                    n = batch[0].shape[0]
                    t = torch.full((n,), t_fixed, device=DEVICE)
                    total += denoise_loss(run, batch, t, edge_weight)[0].item() * n
                    count_t += n
                out[f"{prefix}_t{t_fixed}_ce"] = total / max(count_t, 1)
    return out
