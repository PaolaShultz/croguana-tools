"""CPU self-test for lora.py on the real MiniMind (v8.3-anneal base weights; read only).

python test_lora.py   -> prints each check; exits non-zero on failure. Uses ~1 GB RAM, a few CPU threads, no GPU.
"""
import copy
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'minimind-hr-en-base-v8.3-anneal/base'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))
import json  # noqa: E402
from model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402
import lora as L  # noqa: E402

torch.set_num_threads(2)
torch.manual_seed(0)


def fresh():
    m = MiniMindForCausalLM(MiniMindConfig(**json.loads((BASE / 'config.json').read_text())))
    m.load_state_dict(torch.load(BASE / 'weights.pt', map_location='cpu', weights_only=True))
    return m.eval()


def logits(m, x):
    with torch.no_grad():
        return m(x).logits.float()


def close(a, b, tol, what):
    err = (a - b).abs().max().item()
    ok = err <= tol
    print(f"{'OK ' if ok else 'FAIL'} {what}: max abs diff {err:.2e} (tol {tol:.0e})", flush=True)
    if not ok:
        sys.exit(1)


def randomise(m, name, scale=0.02):
    with torch.no_grad():
        for _, mod in L._wrapped(m):
            mod.lora_B[name].normal_(0, scale)


ref = fresh()
x = torch.randint(10, 24000, (2, 48))
y0 = logits(ref, x)

m = fresh()
L.attach(m)
n_wrapped = len(L._wrapped(m))
print('wrapped modules', n_wrapped, flush=True)
assert n_wrapped == 14 * 7
close(logits(m, x), y0, 0, 'attach without adapters = base')

L.add_adapter(m, 'a', rank=8, alpha=16)
close(logits(m, x), y0, 0, 'new adapter (B=0) = base')

params = L.train_only(m, 'a')
assert all(p.requires_grad for p in params) and sum(p.requires_grad for p in m.parameters()) == len(params)
out = m(x).logits.float().log_softmax(-1)
loss = -out[:, :-1].gather(2, x[:, 1:, None]).mean()
loss.backward()
gB = sum(p.grad.abs().sum().item() for p in params if p.grad is not None)
print(f"{'OK ' if gB > 0 else 'FAIL'} gradients reach the adapter (sum |grad| {gB:.3e}); base frozen:",
      all(not p.requires_grad for n, p in m.named_parameters() if 'lora_' not in n), flush=True)
assert gB > 0
m.zero_grad(set_to_none=True)

randomise(m, 'a')
ya = logits(m, x)
assert (ya - y0).abs().max() > 1e-3, 'adapter had no effect'
L.set_strengths(m, {'a': 0})
close(logits(m, x), y0, 0, 'strength 0 = base')
L.set_strengths(m, {'a': 1})

L.add_adapter(m, 'b', rank=4, alpha=4)
randomise(m, 'b')
L.set_strengths(m, {'a': 0.7, 'b': -0.4})
ymix = logits(m, x)
merged = fresh()
merged.load_state_dict(L.merged_state_dict(m))
close(logits(merged, x), ymix, 2e-3, 'mix a*0.7 + b*(-0.4) == merged plain model')

per = [0.0] * 7 + [1.0] * 7
L.set_strengths(m, {'a': per, 'b': 0})
assert L.strengths(m)['a'] == per
yper = logits(m, x)
merged.load_state_dict(L.merged_state_dict(m))
close(logits(merged, x), yper, 2e-3, 'per-layer strengths == merged plain model')

L.set_strengths(m, {'a': 1, 'b': 0})
y_a = logits(m, x)
with tempfile.TemporaryDirectory() as t:
    L.save_adapter(m, 'a', t, parent_sha256='test')
    m2 = fresh()
    name = L.load_adapter(m2, t, parent_sha256='test')
    close(logits(m2, x), y_a, 1e-5, f'save/load round trip (adapter {name})')
    try:
        L.load_adapter(fresh(), t, name='x', parent_sha256='other')
        print('FAIL parent check'); sys.exit(1)
    except ValueError:
        print('OK  wrong parent refused', flush=True)

# two adapters saved to disk, loaded into one fresh model, mixed (added 30 Nov 2026)
L.set_strengths(m, {'a': 0.7, 'b': -0.4})
ymix2 = logits(m, x)
with tempfile.TemporaryDirectory() as ta, tempfile.TemporaryDirectory() as tb:
    L.save_adapter(m, 'a', ta, parent_sha256='test')
    L.save_adapter(m, 'b', tb, parent_sha256='test')
    m3 = fresh()
    L.load_adapter(m3, ta, parent_sha256='test', strength=0.7)
    L.load_adapter(m3, tb, parent_sha256='test', strength=-0.4)
    assert sorted(L.adapters(m3)) == ['a', 'b']
    close(logits(m3, x), ymix2, 1e-5, 'two adapters from disk, mixed 0.7 / -0.4 == in-memory mix')
    L.set_strengths(m3, {'a': 0, 'b': 0})
    close(logits(m3, x), y0, 0, 'both from disk at strength 0 = base')
    # train a third adapter with the other two active and frozen
    L.set_strengths(m3, {'a': 0.7, 'b': -0.4})
    L.add_adapter(m3, 'c', rank=4, alpha=8)
    close(logits(m3, x), ymix2, 0, 'new adapter on top of a mix (B=0) = the mix')
    pc = L.train_only(m3, 'c')
    out = m3(x).logits.float().log_softmax(-1)
    (-out[:, :-1].gather(2, x[:, 1:, None]).mean()).backward()
    ok_c = all(p.grad is not None for p in pc)
    assert any(n.endswith('.a') and 'lora_' in n for n, _ in m3.named_parameters()), 'adapter parameter names changed'
    ok_ab = all(p.grad is None for n, p in m3.named_parameters() if n.endswith(('.a', '.b')) and 'lora_' in n)
    print(f"{'OK ' if ok_c and ok_ab else 'FAIL'} training 'c' with 'a','b' loaded: only c gets gradients", flush=True)
    assert ok_c and ok_ab
L.set_strengths(m, {'a': 1, 'b': 0})

with torch.autocast('cpu', dtype=torch.bfloat16):
    yb = logits(m, x)
close(yb, y_a, 0.5, 'bf16 autocast runs (loose tolerance)')

L.remove_adapter(m, 'b')
assert L.adapters(m) == ['a']
print('ALL OK', flush=True)
