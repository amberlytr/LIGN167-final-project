"""Eq. 4 integrated-gradients attribution for a causal LM (mGPT), teacher-forced over the answer tokens."""
from __future__ import annotations

from dataclasses import dataclass

import torch

BASELINE_MODES = ("per_token", "mean")


@dataclass
class IGResult:
    eq4: torch.Tensor
    per_token: torch.Tensor


def _validate(prefix_ids, answer_ids, steps, row_chunk, baseline):
    if len(prefix_ids) < 2:
        raise ValueError("prefix_ids must have length >= 2")
    if len(answer_ids) < 1:
        raise ValueError("answer_ids must be non-empty")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if row_chunk < 1:
        raise ValueError("row_chunk must be >= 1")
    if baseline not in BASELINE_MODES:
        raise ValueError(f"baseline must be one of {BASELINE_MODES}, got {baseline!r}")


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc)


def _record_hook(store: dict, layer: int, positions: torch.Tensor):
    def hook(module, inputs, output):
        store[layer] = output[:, positions, :].detach().clone()

    return hook


def _replace_hook(rows: torch.Tensor, pos: torch.Tensor, z: torch.Tensor):
    def hook(module, inputs, output):
        return output.index_put((rows, pos), z[rows].to(output.dtype))

    return hook


def _capture(model, spec, ids: torch.Tensor, positions: list[int]) -> torch.Tensor:
    """FF activations of every layer at the given positions, shape (n_layers, batch, len(positions), n_neurons)."""
    store: dict[int, torch.Tensor] = {}
    pos_t = torch.tensor(positions, dtype=torch.long, device=ids.device)
    handles = []
    try:
        for layer in range(spec.n_layers):
            handles.append(spec.ff_module(model, layer).register_forward_hook(
                _record_hook(store, layer, pos_t)))
        with torch.no_grad():
            model.transformer(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if len(store) != spec.n_layers:
        raise RuntimeError("FF activation capture failed")
    return torch.stack([store[layer] for layer in range(spec.n_layers)], dim=0)


def _grad_chunk(model, spec, joint, rows, w, b_tab, row_layer, row_tok, row_base, row_pos,
                row_target, row_alpha):
    n = rows.numel()
    layers_r = row_layer[rows]
    toks_r = row_tok[rows]
    bases_r = row_base[rows]
    pos_r = row_pos[rows]
    target_r = row_target[rows]
    alpha_r = row_alpha[rows].unsqueeze(1)

    base = b_tab[layers_r, toks_r, bases_r]
    diff = w[layers_r, toks_r] - base
    z = (base + alpha_r * diff).detach().requires_grad_(True)

    handles = []
    try:
        for layer in torch.unique(layers_r).tolist():
            sel = (layers_r == layer).nonzero(as_tuple=True)[0]
            handles.append(spec.ff_module(model, layer).register_forward_hook(
                _replace_hook(sel, pos_r[sel], z)))
        with torch.enable_grad():
            ids = joint.repeat(n, 1)
            hidden = model.transformer(input_ids=ids, use_cache=False).last_hidden_state
            h = hidden[torch.arange(n, device=hidden.device), pos_r]
            probs = torch.softmax(model.lm_head(h).float(), dim=-1)
            probs = probs[torch.arange(n, device=hidden.device), target_r]
            grad_z = torch.autograd.grad(probs.sum(), z)[0]
    finally:
        for h in handles:
            h.remove()
    return grad_z


def gpt_eq4_attribution(model, spec, prefix_ids: list[int], answer_ids: list[int], steps: int = 20,
                        row_chunk: int = 64, baseline: str = "per_token") -> IGResult:
    """Eq. 4 neuron attribution for each answer token, teacher-forced on prefix + answer in one sequence.

    Answer token i is scored at position len(prefix_ids) - 1 + i. baseline "per_token" sums one
    integrated-gradients path per prefix token (paper Eq. 3-5); "mean" uses one path to the averaged
    baseline (AMIG-style). Returns eq4 of shape (n_layers, n_neurons) and per_token of shape
    (len(answer_ids), n_layers, n_neurons).
    """
    _validate(prefix_ids, answer_ids, steps, row_chunk, baseline)
    device = next(model.parameters()).device
    n_layers = spec.n_layers
    p = len(prefix_ids)
    k = len(answer_ids)

    joint = torch.tensor([list(prefix_ids) + list(answer_ids)], dtype=torch.long, device=device)
    positions = list(range(p - 1, p - 1 + k))
    w = _capture(model, spec, joint, positions)[:, 0].float()

    base_ids = joint.repeat(p, 1)
    diag = torch.arange(p, device=device)
    base_ids[diag, diag] = spec.eos_id
    b = _capture(model, spec, base_ids, positions).float()

    if baseline == "per_token":
        b_tab = b.permute(0, 2, 1, 3)
    else:
        b_tab = b.mean(dim=1)[:, :, None, :]
    n_bases = b_tab.shape[2]
    n_neurons = w.shape[-1]

    layer_idx = torch.arange(n_layers, device=device).repeat_interleave(k * n_bases * steps)
    tok_idx = torch.arange(k, device=device).repeat_interleave(n_bases * steps).repeat(n_layers)
    base_idx = torch.arange(n_bases, device=device).repeat_interleave(steps).repeat(n_layers * k)
    step_idx = torch.arange(1, steps + 1, device=device).repeat(n_layers * k * n_bases)
    row_pos = p - 1 + tok_idx
    row_target = torch.tensor(answer_ids, dtype=torch.long, device=device)[tok_idx]
    row_alpha = step_idx.to(torch.float32) / steps
    group_index = (layer_idx * k + tok_idx) * n_bases + base_idx

    total = n_layers * k * n_bases * steps
    G_flat = torch.zeros(n_layers * k * n_bases, n_neurons, dtype=torch.float32, device=device)

    chunk = row_chunk
    start = 0
    while start < total:
        end = min(start + chunk, total)
        rows = torch.arange(start, end, device=device)
        try:
            grad_z = _grad_chunk(model, spec, joint, rows, w, b_tab, layer_idx, tok_idx, base_idx,
                                 row_pos, row_target, row_alpha)
        except RuntimeError as exc:
            if not _is_oom(exc) or chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            continue
        G_flat.index_add_(0, group_index[rows], grad_z.float())
        start = end

    G = G_flat.view(n_layers, k, n_bases, n_neurons)
    attr = (w[:, :, None, :] - b_tab) * G / steps
    per_token = attr.sum(dim=2).permute(1, 0, 2).contiguous()
    eq4 = per_token.mean(dim=0)
    return IGResult(eq4=eq4, per_token=per_token)


def gpt_mask_free_prob(model, spec, prefix_ids: list[int], target_id: int) -> tuple[float, int]:
    """Softmax probability of target_id after the prefix, and the argmax token id."""
    device = next(model.parameters()).device
    ids = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, len(prefix_ids) - 1].float()
    prob = torch.softmax(logits, dim=-1)[target_id].item()
    return float(prob), int(logits.argmax().item())


def gpt_eq4_geomean_attribution(model, spec, prefix_ids: list[int], answer_ids: list[int], steps: int = 20,
                                row_chunk: int = 64) -> IGResult:
    """Eq. 4 attribution for the geometric-mean teacher-forced probability of the whole answer (mean baseline)."""
    _validate(prefix_ids, answer_ids, steps, row_chunk, "mean")
    device = next(model.parameters()).device
    n_layers = spec.n_layers
    p = len(prefix_ids)
    k = len(answer_ids)
    pos = p - 1

    joint = torch.tensor([list(prefix_ids) + list(answer_ids)], dtype=torch.long, device=device)
    target = torch.tensor(answer_ids, dtype=torch.long, device=device)
    w = _capture(model, spec, joint, [pos])[:, 0, 0].float()

    base_ids = joint.repeat(p, 1)
    diag = torch.arange(p, device=device)
    base_ids[diag, diag] = spec.eos_id
    bbar = _capture(model, spec, base_ids, [pos])[:, :, 0].float().mean(dim=1)
    diff = w - bbar

    rows_total = n_layers * steps
    row_layer = torch.arange(n_layers, device=device).repeat_interleave(steps)
    row_alpha = torch.arange(1, steps + 1, device=device).repeat(n_layers).to(torch.float32) / steps
    G = torch.zeros(n_layers, w.shape[-1], dtype=torch.float32, device=device)

    def chunk_grad(rows: torch.Tensor):
        layers_r = row_layer[rows]
        z = (bbar[layers_r] + row_alpha[rows].unsqueeze(1) * diff[layers_r]).detach().requires_grad_(True)
        n = rows.numel()
        handles = []
        try:
            for layer in torch.unique(layers_r).tolist():
                sel = (layers_r == layer).nonzero(as_tuple=True)[0]
                handles.append(spec.ff_module(model, layer).register_forward_hook(
                    _replace_hook(sel, torch.full_like(sel, pos), z)))
            with torch.enable_grad():
                ids = joint.repeat(n, 1)
                hidden = model.transformer(input_ids=ids, use_cache=False).last_hidden_state
                logits = model.lm_head(hidden[:, pos:pos + k]).float()
                token_logp = torch.log_softmax(logits, dim=-1).gather(
                    -1, target.expand(n, k).unsqueeze(-1)).squeeze(-1)
                T = torch.exp(token_logp.mean(dim=1))
                grad_z = torch.autograd.grad(T.sum(), z)[0]
        finally:
            for h in handles:
                h.remove()
        return layers_r, grad_z

    chunk = row_chunk
    start = 0
    while start < rows_total:
        end = min(start + chunk, rows_total)
        rows = torch.arange(start, end, device=device)
        try:
            layers_r, grad_z = chunk_grad(rows)
        except RuntimeError as exc:
            if not _is_oom(exc) or chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            continue
        G.index_add_(0, layers_r, grad_z.float())
        start = end

    eq4 = diff * G / steps
    return IGResult(eq4=eq4, per_token=eq4.unsqueeze(0))
