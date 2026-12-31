"""Aggregate audit of support.run at matched ROC or full-gallery transfer cutoffs.

Axes are probe slot, frontal slot, probe person, enrolled person. Coverage is
actual gallery membership. Gate counts describe the two second-neighbor tests,
even when a control ignores one or both. No identities or scores are exported.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .benchmark import cutoff, rates, write
from .cfp import load
from .support import measures, prepare

METHODS = ("cosine", "independent", "only_f", "both", "always")


def _table(groups, selected, prefix):
    """Rows count covered people, columns count endpoints passing the gate."""
    cells = np.bincount(groups[selected], minlength=9).reshape(3, 3)
    return {
        **{f"{prefix}_cov{i}": int(cells[i].sum()) for i in range(3)},
        **{f"{prefix}_gate{j}": int(cells[:, j].sum()) for j in range(3)},
        **{f"{prefix}_cov{i}_gate{j}": int(cells[i, j]) for i, j in np.ndindex(3, 3)},
    }


def _concentration(fa):
    directed = fa.sum(axis=(0, 1))
    unordered = directed + directed.T
    probes = directed.sum(1)
    enrolled = directed.sum(0)
    return {
        "active_pairs": int(np.count_nonzero(directed)),
        "active_unordered_pairs": int(np.count_nonzero(unordered) // 2),
        "active_subjects": int(np.count_nonzero(probes + enrolled)),
        "max_pair": int(directed.max()),
        "max_unordered_pair": int(unordered.max()),
        "max_probe": int(probes.max()),
        "max_enrolled": int(enrolled.max()),
        "max_subject": int((probes + enrolled).max()),
    }


def _counts(accepted):
    tp = int(accepted.diagonal(axis1=-2, axis2=-1).sum())
    return tp, int(accepted.sum()) - tp


def audit(base, candidate, base_cut, threshold, mask, side):
    """Partition impostors and false accepts; cross thresholds descriptively."""
    actual = mask[:, None].astype(int) + mask[None, :]
    gates = np.array([0, 1, 1, 2])[side]
    groups = 3 * actual + gates
    different = np.broadcast_to(~np.eye(len(mask), dtype=bool), side.shape)
    before = base > base_cut
    after = candidate > threshold
    fa = after & different
    old_fa = before & different
    tp_base, fa_base = _counts(before)
    tp_at_base, fa_at_base = _counts(candidate > base_cut)
    tp_base_at_new, fa_base_at_new = _counts(base > threshold)
    # For one covered person and one passing gate they need not be the same.
    p = (side[fa] & 1) != 0
    f = (side[fa] & 2) != 0
    _, _, i, j = np.nonzero(fa)
    return {
        "threshold": float(threshold),
        "base_cut": float(base_cut),
        "tp_base": tp_base,
        "fa_base": fa_base,
        "tp_at_base": tp_at_base,
        "fa_at_base": fa_at_base,
        "tp_base_at_new": tp_base_at_new,
        "fa_base_at_new": fa_base_at_new,
        "fa_new": int((fa & ~old_fa).sum()),
        "fa_gone": int((old_fa & ~fa).sum()),
        "fa_gate_p_only": int((p & ~f).sum()),
        "fa_gate_f_only": int((f & ~p).sum()),
        "fa_pass_covered": int((p & mask[i]).sum() + (f & mask[j]).sum()),
        "fa_pass_outside": int((p & ~mask[i]).sum() + (f & ~mask[j]).sum()),
        **rates(after, before.diagonal(axis1=-2, axis2=-1)),
        **_table(groups, different, "imp"),
        **_table(groups, fa, "fa"),
        **_concentration(fa),
    }


def run(panel):
    rows = []
    for encoder, data in panel.items():
        cal, donors, test, outsiders = np.split(data.z[:472], 4)
        full = np.ones(len(cal), dtype=bool)
        half = np.arange(len(cal)) < len(cal) // 2
        settings = {"full": full, "half": half, "complement": ~half, "external": ~full}
        external = prepare(cal, donors, ~full)[-1].ravel()
        limit = np.sort(external)[-(len(external) // 100) - 1]
        source, _ = measures(prepare(cal, donors, full), limit)
        for coverage, mask in settings.items():
            scores, side = measures(prepare(test, outsiders, mask), limit)
            for denom in (1000, 10000):
                for rule, calibration in (("transfer", source), ("roc", scores)):
                    cuts = {k: cutoff(calibration[k], denom) for k in METHODS}
                    for method in METHODS:
                        result = audit(
                            scores["cosine"],
                            scores[method],
                            cuts["cosine"],
                            cuts[method],
                            mask,
                            side,
                        )
                        rows.append(
                            {
                                "encoder": encoder,
                                "coverage": coverage,
                                "rule": rule,
                                "method": method,
                                "denom": denom,
                                "gate_cut": float(limit),
                                **result,
                            }
                        )
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output / "coverage.csv", run(load(args.cache)))
