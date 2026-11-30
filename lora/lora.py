"""LoRA for MiniMind with several named adapters mixed at chosen strengths (30 Nov 2026).

The base model stays frozen and unchanged. Each wrapped nn.Linear computes

    y = W x + sum_i  s_i(layer) * (alpha_i / r_i) * B_i (A_i dropout(x))

where i runs over the loaded adapters, r_i/alpha_i are the adapter's rank and alpha, and s_i is the strength set at
mixing time: a float, or a per-layer list (one value per transformer block), or 0 to switch the adapter off. Negative
strengths are allowed (subtract an adapter's effect). Mixing is the plain weighted sum of low-rank deltas, which is
exactly what merging would produce, so `merged_state_dict` gives the same model as the live mix.

Typical use

    import lora as L
    L.attach(model)                                   # wrap the projections once (all 14 blocks by default)
    L.add_adapter(model, 'bible', rank=32, alpha=64)  # new adapter, B = 0 so the model is unchanged at start
    params = L.train_only(model, 'bible')             # freeze everything else; returns the adapter's parameters
    ...train...
    L.save_adapter(model, 'bible', 'out/bible', parent_sha256=...)
    L.load_adapter(model, 'out/style', name='style')
    L.set_strengths(model, {'bible': 1.0, 'style': 0.5})        # mix
    L.set_strengths(model, {'bible': [0]*7 + [1.0]*7})           # per layer: only the upper half
    sd = L.merged_state_dict(model)                    # plain MiniMind weights with the current mix baked in

Not wrapped: embeddings and the tied lm_head (a delta there would also change the embeddings), the norms, and the MoE
router `gate`. Adapter weights are kept in FP32; the delta is computed in the input dtype, so it works under autocast.
"""
import json
import math
import re
from pathlib import Path

import torch
from torch import nn

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
_LAYER = re.compile(r'(?:^|\.)layers\.(\d+)\.')


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus any number of named low-rank adapters."""

    def __init__(self, base: nn.Linear, layer: int, path: str):
        super().__init__()
        self.base = base
        self.layer, self.path = layer, path
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.meta = {}       # name -> dict(rank, alpha, dropout)
        self.strength = {}   # name -> float (this module's layer value)
        self.drop = nn.ModuleDict()
        base.weight.requires_grad_(False)

    @property
    def weight(self):  # code that reads .weight (e.g. tied-weight checks) still sees the base matrix
        return self.base.weight

    def add(self, name, rank, alpha, dropout=0.0):
        dev = self.base.weight.device
        a = torch.empty(rank, self.base.in_features, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_A[name] = nn.Parameter(a)
        self.lora_B[name] = nn.Parameter(torch.zeros(self.base.out_features, rank, device=dev, dtype=torch.float32))
        self.meta[name] = dict(rank=rank, alpha=alpha, dropout=dropout)
        self.drop[name] = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.strength[name] = 1.0

    def remove(self, name):
        for d in (self.lora_A, self.lora_B, self.drop):
            del d[name]
        self.meta.pop(name)
        self.strength.pop(name)

    def delta(self, name):
        """The dense weight change this adapter makes at strength 1."""
        m = self.meta[name]
        return (self.lora_B[name] @ self.lora_A[name]) * (m['alpha'] / m['rank'])

    def forward(self, x):
        y = self.base(x)
        for name, s in self.strength.items():
            if s == 0:
                continue
            m = self.meta[name]
            a, b = self.lora_A[name].to(x.dtype), self.lora_B[name].to(x.dtype)
            y = y + (self.drop[name](x) @ a.t() @ b.t()) * (s * m['alpha'] / m['rank'])
        return y


def _wrapped(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def attach(model, targets=TARGETS, layers=None):
    """Wrap the target projections (in the given block indices, default all). Idempotent."""
    if _wrapped(model):
        return model
    todo = []
    for name, mod in model.named_modules():
        for child_name, child in mod.named_children():
            full = f'{name}.{child_name}' if name else child_name
            if child_name in targets and isinstance(child, nn.Linear):
                hit = _LAYER.search(full + '.')
                if hit is None:
                    continue
                layer = int(hit.group(1))
                if layers is None or layer in layers:
                    todo.append((mod, child_name, child, layer, full))
    for parent, child_name, child, layer, full in todo:
        setattr(parent, child_name, LoRALinear(child, layer, full))
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def add_adapter(model, name, rank=16, alpha=None, dropout=0.0):
    alpha = alpha if alpha is not None else 2 * rank
    mods = _wrapped(model)
    assert mods, 'call attach(model) first'
    assert name not in mods[0][1].meta, f'adapter {name} exists'
    for _, m in mods:
        m.add(name, rank, alpha, dropout)
    return model


def remove_adapter(model, name):
    for _, m in _wrapped(model):
        m.remove(name)


def adapters(model):
    mods = _wrapped(model)
    return list(mods[0][1].meta) if mods else []


def set_strengths(model, strengths, others=None):
    """strengths: {name: float or per-layer list}. Adapters not named keep their strength, or get `others` if given."""
    n_layers = 1 + max(m.layer for _, m in _wrapped(model))
    for name in strengths:
        assert name in adapters(model), f'unknown adapter {name}'
    for _, m in _wrapped(model):
        for name in m.meta:
            if name in strengths:
                s = strengths[name]
                if isinstance(s, (list, tuple)):
                    assert len(s) == n_layers, f'{name}: need {n_layers} per-layer strengths, got {len(s)}'
                    s = s[m.layer]
                m.strength[name] = float(s)
            elif others is not None:
                m.strength[name] = float(others)


def strengths(model):
    """Current strengths per adapter as per-layer lists."""
    out = {}
    for _, m in sorted(_wrapped(model), key=lambda t: t[1].layer):
        for name, s in m.strength.items():
            per = out.setdefault(name, {})
            per[m.layer] = s
    return {k: [v[i] for i in sorted(v)] for k, v in out.items()}


def train_only(model, name):
    """Freeze everything except adapter `name`; other adapters still act at their strengths (frozen)."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for _, m in _wrapped(model):
        for d in (m.lora_A, m.lora_B):
            d[name].requires_grad_(True)
            params.append(d[name])
    return params


def adapter_state(model, name):
    sd = {}
    for path, m in _wrapped(model):
        sd[f'{path}.A'] = m.lora_A[name].detach().float().cpu()
        sd[f'{path}.B'] = m.lora_B[name].detach().float().cpu()
    return sd


def save_adapter(model, name, out_dir, **info):
    """Write adapter.pt (A/B per module) and adapter.json (rank, alpha, targets, layers, plus any info such as the parent sha)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mods = _wrapped(model)
    meta = dict(mods[0][1].meta[name])
    meta.update(name=name, modules=[p for p, _ in mods], format='minimind-lora-v1', **info)
    torch.save(adapter_state(model, name), out / 'adapter.tmp')
    (out / 'adapter.tmp').replace(out / 'adapter.pt')
    (out / 'adapter.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return out


def load_adapter(model, in_dir, name=None, strength=1.0, parent_sha256=None):
    """Load a saved adapter under `name` (default: its saved name). Wraps the model if needed. Checks the parent if given."""
    d = Path(in_dir)
    meta = json.loads((d / 'adapter.json').read_text())
    if parent_sha256 is not None and meta.get('parent_sha256') not in (None, parent_sha256):
        raise ValueError(f"adapter was trained on parent {meta['parent_sha256']}, not {parent_sha256}")
    name = name or meta['name']
    if not _wrapped(model):
        targets = sorted({p.rsplit('.', 1)[1] for p in meta['modules']})
        layers = sorted({int(_LAYER.search(p + '.').group(1)) for p in meta['modules']})
        attach(model, targets=targets, layers=layers)
    mods = dict(_wrapped(model))
    assert set(meta['modules']) == set(mods), 'adapter modules do not match the wrapped model'
    add_adapter(model, name, rank=meta['rank'], alpha=meta['alpha'], dropout=meta.get('dropout', 0.0))
    sd = torch.load(d / 'adapter.pt', map_location='cpu', weights_only=True)
    with torch.no_grad():
        for path, m in mods.items():
            m.lora_A[name].copy_(sd[f'{path}.A'])
            m.lora_B[name].copy_(sd[f'{path}.B'])
    set_strengths(model, {name: strength})
    return name


@torch.no_grad()
def merged_state_dict(model, strengths_override=None):
    """Plain MiniMind state dict (original key names) with the current (or given) mix added into the base weights."""
    saved = None
    if strengths_override is not None:
        saved = strengths(model)
        set_strengths(model, strengths_override)
    deltas = {}
    for path, m in _wrapped(model):
        w = m.base.weight.detach().float().clone()
        for name, s in m.strength.items():
            if s != 0:
                w += s * m.delta(name).float()
        deltas[path] = w.to(m.base.weight.dtype)
    sd = {}
    for k, v in model.state_dict().items():
        if '.lora_A.' in k or '.lora_B.' in k:
            continue
        key = k.replace('.base.weight', '.weight')
        mod = key[:-len('.weight')] if key.endswith('.weight') else None
        sd[key] = deltas[mod].cpu() if mod in deltas else v.detach().cpu()
    if saved is not None:
        set_strengths(model, saved)
    return sd
