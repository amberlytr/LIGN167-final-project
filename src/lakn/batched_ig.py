from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class IGResult:
    eq4: torch.Tensor
    per_token: torch.Tensor


@dataclass
class TokenProbs:
    probs: list[float]
    argmax_ids: list[int]


def _validate(input_ids, mask_positions, target_ids, base_positions, steps, row_chunk=1):
    if input_ids.shape[0] != 1:
        raise ValueError("input_ids must have batch size 1")
    if len(mask_positions) != len(target_ids) or len(target_ids) < 1:
        raise ValueError("mask_positions and target_ids must have equal length >= 1")
    if len(base_positions) < 1:
        raise ValueError("base_positions must be non-empty")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if row_chunk < 1:
        raise ValueError("row_chunk must be >= 1")
    seq_len = input_ids.shape[1]
    if any(p < 0 or p >= seq_len for p in mask_positions):
        raise ValueError("mask_positions must lie in [0, seq_len)")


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
        values = z[rows].to(output.dtype)
        return output.index_put((rows, pos), values)

    return hook


def _baseline_activations(model, spec, input_ids, attention_mask, mask_positions, base_positions):
    n_layers = spec.n_layers
    ids = input_ids.repeat(1 + len(base_positions), 1)
    for j, pos in enumerate(base_positions):
        ids[1 + j, pos] = spec.mask_id
    am = attention_mask.repeat(1 + len(base_positions), 1)
    pos_t = torch.tensor(mask_positions, dtype=torch.long, device=input_ids.device)

    store: dict[int, torch.Tensor] = {}
    handles = []
    try:
        for layer in range(n_layers):
            module = spec.ff_module(model, layer)
            handles.append(module.register_forward_hook(_record_hook(store, layer, pos_t)))
        with torch.no_grad():
            model.bert(input_ids=ids, attention_mask=am)
    finally:
        for h in handles:
            h.remove()

    if len(store) != n_layers or any(store[l].shape[1] != len(mask_positions) for l in range(n_layers)):
        raise RuntimeError("FF activation capture failed")
    return torch.stack([store[l] for l in range(n_layers)], dim=0)


def _grad_chunk(model, spec, input_ids, attention_mask, rows, w, bbar, row_layer, row_tok,
                row_pos, row_target, row_alpha):
    n = rows.numel()
    layers_r = row_layer[rows]
    toks_r = row_tok[rows]
    pos_r = row_pos[rows]
    target_r = row_target[rows]
    alpha_r = row_alpha[rows].unsqueeze(1)

    base = bbar[layers_r, toks_r]
    diff = w[layers_r, toks_r] - base
    z = (base + alpha_r * diff).detach().requires_grad_(True)

    handles = []
    try:
        for layer in torch.unique(layers_r).tolist():
            sel = (layers_r == layer).nonzero(as_tuple=True)[0]
            module = spec.ff_module(model, layer)
            handles.append(
                module.register_forward_hook(_replace_hook(sel, pos_r[sel], z))
            )
        with torch.enable_grad():
            ids = input_ids.repeat(n, 1)
            am = attention_mask.repeat(n, 1)
            hidden = model.bert(input_ids=ids, attention_mask=am).last_hidden_state
            h = hidden[torch.arange(n, device=hidden.device), pos_r]
            logits = model.cls(h)
            probs = torch.softmax(logits, dim=-1)[torch.arange(n, device=hidden.device), target_r]
            objective = probs.sum()
            grad_z = torch.autograd.grad(objective, z)[0]
    finally:
        for h in handles:
            h.remove()
    return grad_z


def _capture_ff(model, spec, ids, attention_mask, mask_positions):
    store: dict[int, torch.Tensor] = {}
    pos_t = torch.tensor(mask_positions, dtype=torch.long, device=ids.device)
    handles = []
    try:
        for layer in range(spec.n_layers):
            module = spec.ff_module(model, layer)
            handles.append(module.register_forward_hook(_record_hook(store, layer, pos_t)))
        with torch.no_grad():
            model.bert(input_ids=ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()

    if len(store) != spec.n_layers:
        raise RuntimeError("FF activation capture failed")
    return torch.stack([store[l] for l in range(spec.n_layers)], dim=0)


def _per_query_token_baselines(model, spec, input_ids, attention_mask, mask_positions, base_positions):
    ids = input_ids.repeat(len(base_positions), 1)
    for j, pos in enumerate(base_positions):
        ids[j, pos] = spec.mask_id
    am = attention_mask.repeat(len(base_positions), 1)
    return _capture_ff(model, spec, ids, am, mask_positions)


def _grad_chunk_per_q(model, spec, input_ids, attention_mask, rows, w, b, row_layer, row_tok,
                      row_q, row_pos, row_target, row_alpha):
    n = rows.numel()
    layers_r = row_layer[rows]
    toks_r = row_tok[rows]
    q_r = row_q[rows]
    pos_r = row_pos[rows]
    target_r = row_target[rows]
    alpha_r = row_alpha[rows].unsqueeze(1)

    base = b[layers_r, q_r, toks_r]
    diff = w[layers_r, toks_r] - base
    z = (base + alpha_r * diff).detach().requires_grad_(True)

    handles = []
    try:
        for layer in torch.unique(layers_r).tolist():
            sel = (layers_r == layer).nonzero(as_tuple=True)[0]
            module = spec.ff_module(model, layer)
            handles.append(
                module.register_forward_hook(_replace_hook(sel, pos_r[sel], z))
            )
        with torch.enable_grad():
            ids = input_ids.repeat(n, 1)
            am = attention_mask.repeat(n, 1)
            hidden = model.bert(input_ids=ids, attention_mask=am).last_hidden_state
            h = hidden[torch.arange(n, device=hidden.device), pos_r]
            logits = model.cls(h)
            probs = torch.softmax(logits, dim=-1)[torch.arange(n, device=hidden.device), target_r]
            objective = probs.sum()
            grad_z = torch.autograd.grad(objective, z)[0]
    finally:
        for h in handles:
            h.remove()
    return grad_z


def eq4_attribution(model, spec, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                    mask_positions: list[int], target_ids: list[int],
                    base_positions: list[int], steps: int = 20,
                    row_chunk: int = 64) -> IGResult:
    """Eq. 4 knowledge-neuron attribution for each answer token, batched over path steps."""
    _validate(input_ids, mask_positions, target_ids, base_positions, steps, row_chunk)
    device = input_ids.device
    n_layers = spec.n_layers
    k = len(mask_positions)

    act = _baseline_activations(model, spec, input_ids, attention_mask, mask_positions, base_positions)
    w = act[:, 0].float()
    bbar = act[:, 1:].mean(dim=1).float()
    n_neurons = w.shape[-1]

    layer_idx = torch.arange(n_layers, device=device).repeat_interleave(k * steps)
    tok_idx = torch.arange(k, device=device).repeat_interleave(steps).repeat(n_layers)
    step_idx = torch.arange(1, steps + 1, device=device).repeat(n_layers * k)
    row_pos = torch.tensor(mask_positions, dtype=torch.long, device=device)[tok_idx]
    row_target = torch.tensor(target_ids, dtype=torch.long, device=device)[tok_idx]
    row_alpha = step_idx.to(torch.float32) / steps
    lk_index = layer_idx * k + tok_idx

    total = n_layers * k * steps
    G_flat = torch.zeros(n_layers * k, n_neurons, dtype=torch.float32, device=device)

    chunk = row_chunk
    start = 0
    while start < total:
        end = min(start + chunk, total)
        rows = torch.arange(start, end, device=device)
        try:
            grad_z = _grad_chunk(model, spec, input_ids, attention_mask, rows, w, bbar,
                                 layer_idx, tok_idx, row_pos, row_target, row_alpha)
        except RuntimeError as exc:
            if not _is_oom(exc) or chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            continue
        G_flat.index_add_(0, lk_index[rows], grad_z.float())
        start = end

    G = G_flat.view(n_layers, k, n_neurons)
    eq4_tok = (w - bbar) * G / steps
    per_token = eq4_tok.permute(1, 0, 2).contiguous()
    eq4 = per_token.mean(dim=0)
    return IGResult(eq4=eq4, per_token=per_token)


def eq4_attribution_per_token_baselines(model, spec, input_ids: torch.Tensor,
                                        attention_mask: torch.Tensor, mask_positions: list[int],
                                        target_ids: list[int], base_positions: list[int],
                                        steps: int = 20, row_chunk: int = 64) -> IGResult:
    """Exact Eq. 3-5: one integrated-gradients path per query-token baseline, summed over query tokens, averaged over answer tokens."""
    _validate(input_ids, mask_positions, target_ids, base_positions, steps, row_chunk)
    device = input_ids.device
    n_layers = spec.n_layers
    k = len(mask_positions)
    m = len(base_positions)

    w = _capture_ff(model, spec, input_ids, attention_mask, mask_positions)[:, 0].float()
    b = _per_query_token_baselines(model, spec, input_ids, attention_mask,
                                   mask_positions, base_positions).float()
    n_neurons = w.shape[-1]

    layer_idx = torch.arange(n_layers, device=device).repeat_interleave(k * m * steps)
    tok_idx = torch.arange(k, device=device).repeat_interleave(m * steps).repeat(n_layers)
    q_idx = torch.arange(m, device=device).repeat_interleave(steps).repeat(n_layers * k)
    step_idx = torch.arange(1, steps + 1, device=device).repeat(n_layers * k * m)
    row_pos = torch.tensor(mask_positions, dtype=torch.long, device=device)[tok_idx]
    row_target = torch.tensor(target_ids, dtype=torch.long, device=device)[tok_idx]
    row_alpha = step_idx.to(torch.float32) / steps
    group_index = (layer_idx * k + tok_idx) * m + q_idx

    total = n_layers * k * m * steps
    G_flat = torch.zeros(n_layers * k * m, n_neurons, dtype=torch.float32, device=device)

    chunk = row_chunk
    start = 0
    while start < total:
        end = min(start + chunk, total)
        rows = torch.arange(start, end, device=device)
        try:
            grad_z = _grad_chunk_per_q(model, spec, input_ids, attention_mask, rows, w, b,
                                       layer_idx, tok_idx, q_idx, row_pos, row_target, row_alpha)
        except RuntimeError as exc:
            if not _is_oom(exc) or chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            continue
        G_flat.index_add_(0, group_index[rows], grad_z.float())
        start = end

    G = G_flat.view(n_layers, k, m, n_neurons)
    attr = (w[:, :, None, :] - b.permute(0, 2, 1, 3)) * G / steps
    per_token_lk = attr.sum(dim=2)
    per_token = per_token_lk.permute(1, 0, 2).contiguous()
    eq4 = per_token.mean(dim=0)
    return IGResult(eq4=eq4, per_token=per_token)


def mask_token_probs(model, spec, input_ids, attention_mask, mask_positions, target_ids) -> TokenProbs:
    """Softmax probability of each target token and argmax id at each answer mask position."""
    _validate(input_ids, mask_positions, target_ids, [0], 1)
    pos = torch.tensor(mask_positions, dtype=torch.long, device=input_ids.device)
    tgt = torch.tensor(target_ids, dtype=torch.long, device=input_ids.device)
    with torch.no_grad():
        hidden = model.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = hidden[0, pos]
        logits = model.cls(h)
        probs = torch.softmax(logits, dim=-1)[torch.arange(len(pos), device=pos.device), tgt]
        argmax = logits.argmax(dim=-1)
    return TokenProbs(
        probs=[float(p) for p in probs.tolist()],
        argmax_ids=[int(a) for a in argmax.tolist()],
    )
