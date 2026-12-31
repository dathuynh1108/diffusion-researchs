"""Post-hoc intervention on the adapter gradient before clipping, no checkpoint outputs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .adapter import batches, build, fork, objective, optimizer, train_block
from .benchmark import cutoff, rates, write
from .cfp import load, unit

ARMS = ("A3", "KL", "reverse", "front", "profile", "wrong", "joint")


def train_step(m, opt, z, ids, arm):
    opt.zero_grad(set_to_none=True)
    a, g, e = objective(m, z, ids, "A5v2" if arm in ("KL", "reverse") else arm)
    w = m["map"].weight
    if arm in ("KL", "reverse"):
        # Same input, normalized kernel and mask. Only the graph term changes.
        _, base, _ = objective(m, z, ids, "A3")
        e = (g - base) * (1 if arm == "KL" else -1)
        g = base
    before = a + 0.05 * g
    if arm != "A3":
        direction = torch.autograd.grad(e, w, retain_graph=True)[0]
    before.backward()
    norm = w.grad.norm()
    size = norm.new_zeros(())
    if arm != "A3":
        size = direction.norm()
        w.grad.add_(direction * (0.25 * norm / size.clamp_min(1e-12)))
    raw = torch.nn.utils.clip_grad_norm_(m.parameters(), 5, foreach=False)
    opt.step()
    return torch.stack([before.detach(), norm, size, raw])


def evaluate(z, w, model, seed, arm, refs):
    mapped = unit(z @ w.T)
    for tag, a, b in [
        ("both", mapped, mapped),
        ("enroll", mapped, z),
        ("probe", z, mapped),
    ]:

        def matrix(x, y):
            return y[:, 10:].swapaxes(0, 1)[None, ...] @ x[:, :4].swapaxes(0, 1)[
                :, None
            ].swapaxes(-1, -2)

        cal = matrix(a[100:304], b[100:304])
        test = matrix(a[304:], b[304:])
        for rule, source in (("transfer", cal), ("roc", test)):
            limit = cutoff(source, 10000)
            ok = test > limit
            if arm == "A3":
                refs[tag, rule] = ok
            orig = refs[tag, rule]
            stats = rates(ok, np.diagonal(orig, axis1=-2, axis2=-1))
            yield dict(
                encoder=model,
                seed=seed,
                arm=arm,
                side=tag,
                rule=rule,
                threshold=limit,
                fa_new=int((ok & ~orig).sum()) - stats["fixed"],
                fa_gone=int((orig & ~ok).sum()) - stats["lost"],
                mean_genuine=np.diagonal(test, axis1=-2, axis2=-1).mean(),
                **stats,
            )


def initial(z, seed, device):
    x = torch.tensor(z[:100], dtype=torch.float32, device=device)
    groups = batches(seed, device)
    model = build(seed, device)
    opt = optimizer(model)
    train_block(model, opt, x, groups, 1, 2, "A0")
    return model, opt, x, groups


def parity(init):
    model, opt, x, groups = init
    out = []
    for arm in ("KL", "profile", "joint"):

        def one(dev, arm=arm):
            m, o = fork(model, opt)
            m.to(dev)
            assert {id(p) for p in m.parameters()} == {
                id(p) for g in o.param_groups for p in g["params"]
            }
            for state in o.state.values():
                state["momentum_buffer"] = state["momentum_buffer"].to(dev)
            v = train_step(m, o, x.to(dev), groups[2, 0].to(dev), arm)
            return v.cpu().numpy(), m["map"].weight.detach().cpu().numpy()

        a, w = one(x.device)
        b, u = one("cpu")
        np.testing.assert_allclose(w, u, atol=1e-5, rtol=1e-5)
        cos = abs(a - b).max()
        out.append(
            {"arm": arm, "max_log_delta": cos, "max_map_delta": abs(w - u).max()}
        )
    return out


def run(panel, device):
    results, steps, checks = [], [], []
    for name, data in panel.items():
        z = data.z
        for seed in (42, 43, 44):
            init = initial(z, seed, device)
            model, opt, x, groups = init
            if seed == 42:
                checks.extend(dict(encoder=name, **r) for r in parity(init))
            refs = {}
            for arm in ARMS:
                m, o = fork(model, opt)
                rows = []
                for e in range(2, 12):
                    o.param_groups[0]["lr"] = 0.01 if e < 8 else 0.001
                    rows.extend(train_step(m, o, x, ids, arm) for ids in groups[e])
                history = torch.stack(rows).cpu().numpy()
                if not np.isfinite(history).all():
                    raise ArithmeticError("Nonfinite")
                w = m["map"].weight.detach().cpu().numpy().astype(float)
                if arm == "A3":
                    base = w
                diff = w - base
                steps.append(
                    {
                        "encoder": name,
                        "seed": seed,
                        "arm": arm,
                        "norm_base": history[:, 1].mean(),
                        "norm_extra": history[:, 2].mean(),
                        "min_norm_extra": history[:, 2].min(),
                        "clip_steps": (history[:, 3] > 5).sum(),
                        "fro_delta": np.linalg.norm(diff),
                        "fro_skew": np.linalg.norm((diff - diff.T) / 2),
                        "fro_gram_delta": np.linalg.norm(w.T @ w - base.T @ base),
                    }
                )
                results.extend(evaluate(z, w, name, seed, arm, refs))
            print(name, seed, "done", flush=True)
    return {"scores": results, "steps": steps, "parity": checks}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = p.parse_args()
    torch.set_num_threads(2)
    tables = run(load(args.cache), args.device)
    for key, rows in tables.items():
        write(args.output / (key + ".csv"), rows)
