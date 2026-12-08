"""Deliberately naive per-row reference implementation of Eq. 4, used to check lakn.batched_ig.
It runs one full forward per (layer, token, step), so it is slow.
"""
import torch


def layer_acts(model, spec, ids, attn):
    store = {}
    handles = [
        spec.ff_module(model, l).register_forward_hook(
            lambda m, i, o, l=l: store.__setitem__(l, o.detach()))
        for l in range(spec.n_layers)
    ]
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=attn)
    finally:
        for h in handles:
            h.remove()
    return [store[l][0] for l in range(spec.n_layers)]


def naive_eq4(model, spec, ids, attn, mask_positions, target_ids, base_positions, steps):
    L = spec.n_layers
    orig = layer_acts(model, spec, ids, attn)
    w = torch.stack([torch.stack([orig[l][p] for p in mask_positions]) for l in range(L)])

    base_acts = []
    for j in base_positions:
        ids_j = ids.clone()
        ids_j[0, j] = spec.mask_id
        base_acts.append(layer_acts(model, spec, ids_j, attn))
    bbar = torch.stack([
        torch.stack([torch.stack([base_acts[j][l][p] for j in range(len(base_positions))]).mean(0)
                     for p in mask_positions])
        for l in range(L)
    ])

    k = len(mask_positions)
    eq4_tok = torch.zeros(L, k, w.shape[-1], device=w.device)
    for l in range(L):
        for i, (pos, tgt) in enumerate(zip(mask_positions, target_ids)):
            grad_sum = torch.zeros(w.shape[-1], device=w.device)
            for m in range(1, steps + 1):
                z = (bbar[l, i] + (m / steps) * (w[l, i] - bbar[l, i])).clone().requires_grad_(True)

                def hook(mod, inp, out, z=z, pos=pos):
                    out = out.clone()
                    out[0, pos] = z
                    return out

                h = spec.ff_module(model, l).register_forward_hook(hook)
                try:
                    logits = model(input_ids=ids, attention_mask=attn).logits[0, pos]
                finally:
                    h.remove()
                prob = torch.softmax(logits, dim=-1)[tgt]
                grad_sum += torch.autograd.grad(prob, z)[0]
            eq4_tok[l, i] = (w[l, i] - bbar[l, i]) * grad_sum / steps
    return eq4_tok.permute(1, 0, 2), eq4_tok.mean(dim=1)


def naive_eq4_per_token_baselines(model, spec, ids, attn, mask_positions, target_ids,
                                  base_positions, steps):
    """Exact Eq. 3-5 with one baseline per query token, one full forward per path step; slow."""
    L = spec.n_layers
    orig = layer_acts(model, spec, ids, attn)
    w = torch.stack([torch.stack([orig[l][p] for p in mask_positions]) for l in range(L)])
    k = len(mask_positions)
    attr_sum = torch.zeros(L, k, w.shape[-1], device=w.device)

    for q in base_positions:
        ids_q = ids.clone()
        ids_q[0, q] = spec.mask_id
        b_q = layer_acts(model, spec, ids_q, attn)
        for l in range(L):
            for i, (pos, tgt) in enumerate(zip(mask_positions, target_ids)):
                b = b_q[l][pos]
                grad_sum = torch.zeros(w.shape[-1], device=w.device)
                for m in range(1, steps + 1):
                    z = (b + (m / steps) * (w[l, i] - b)).clone().requires_grad_(True)

                    def hook(mod, inp, out, z=z, pos=pos):
                        out = out.clone()
                        out[0, pos] = z
                        return out

                    h = spec.ff_module(model, l).register_forward_hook(hook)
                    try:
                        logits = model(input_ids=ids, attention_mask=attn).logits[0, pos]
                    finally:
                        h.remove()
                    prob = torch.softmax(logits, dim=-1)[tgt]
                    grad_sum += torch.autograd.grad(prob, z)[0]
                attr_sum[l, i] += (w[l, i] - b) * grad_sum / steps
    return attr_sum.permute(1, 0, 2), attr_sum.mean(dim=1)
