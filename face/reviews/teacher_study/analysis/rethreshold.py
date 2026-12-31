"""Give controls test-label thresholds at the proposed method's actual error counts."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .agreement import contexts
from .benchmark import cutoff, write
from .cfp import load


def compare(score, pos, tp, fa, mismatch=None):
    imp = score[~pos]
    genuine = score[pos]
    if not 0 <= tp <= len(genuine) or not 0 <= fa <= len(imp):
        raise ValueError("Invalid operating point")
    # Highest threshold meeting a minimum number of genuine accepts.
    keep = np.partition(genuine, -tp)[-tp] if tp else np.inf
    # Lowest conservative threshold meeting the false-accept cap.
    cut = np.partition(imp, -fa - 1)[-fa - 1] if fa < len(imp) else -np.inf
    result = {
        "tp_at_fa": int((genuine > cut).sum()),
        "fa_used": int((imp > cut).sum()),
        "fa_at_tp": int((imp >= keep).sum()),
        "tp_used": int((genuine >= keep).sum()),
    }
    if mismatch is not None:
        one_side = score[..., mismatch]
        result["fa_cov1_at_fa"] = int((one_side > cut).sum())
        result["fa_cov1_at_tp"] = int((one_side >= keep).sum())
    return result


def run(panel):
    rng = np.random.default_rng(18071)
    for trial in range(10):
        idx = rng.permutation(474)
        for enc, data in panel.items():
            for case, m, cal, (obs, _) in contexts(data.z[idx], extra=True):
                pos = np.broadcast_to(np.eye(len(m), dtype=bool), obs["cosine"].shape)
                mismatch = m[:, None] != m[None, :]
                for denom in (1000, 10000):
                    for method in (
                        "cross_second",
                        "cosine",
                        "cross",
                        "only_f",
                        "nonlinear",
                        "cross_shuffled",
                    ):
                        z = obs[method]
                        t = max(cutoff(s[method], denom) for s, _ in cal.values())
                        decision = z > t
                        tp = int(decision[pos].sum())
                        fa = int(decision[~pos].sum())
                        if method == "cross_second":
                            target_tp, target_fa = tp, fa
                        yield {
                            "trial": trial,
                            "encoder": enc,
                            "coverage": case,
                            "denom": denom,
                            "method": method,
                            "tp": tp,
                            "fa": fa,
                            "fa_cov1": int(decision[..., mismatch].sum()),
                            "target_tp": target_tp,
                            "target_fa": target_fa,
                            **compare(z, pos, target_tp, target_fa, mismatch),
                        }
            print(trial, enc, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "rethreshold.csv", list(run(load(args.cache))))
