"""Paired transfer diagnostics. Return aggregate statistics only."""

import numpy as np

from .benchmark import cutoff
from .transfer import fit_heads, matrices


def decompose(base, candidate, base_cut, candidate_cut):
    """Compare aligned [..., query owner, enrolled owner] score arrays.

    Only the matched (score, own cutoff) cells are verification results. Crossing
    scores and cutoffs gives two descriptive paths, sensitive to score scale.
    Each margin_*_part is a contribution to the overall nearest-rival margin
    difference, divided by the full number of genuine trials.
    """
    if (
        base.shape != candidate.shape
        or base.ndim < 2
        or base.shape[-1] != base.shape[-2]
        or base.shape[-1] < 2
        or not base.size
    ):
        raise ValueError("Expected paired nonempty square score matrices")
    if not all(
        np.isfinite(x).all() for x in (base, candidate, base_cut, candidate_cut)
    ):
        raise ValueError("Nonfinite scores or thresholds")
    n = base.shape[-1]
    same = np.eye(n, dtype=bool)

    def unpack(z):
        true = z.diagonal(axis1=-2, axis2=-1).reshape(-1, n)
        rival = np.where(same, -np.inf, z).max(-1).reshape(-1, n)
        return true, true - rival

    g0, m0 = unpack(base)
    g1, m1 = unpack(candidate)
    hit0 = g0 > base_cut
    hit1 = g1 > candidate_cut
    fixed = ~hit0 & hit1
    lost = hit0 & ~hit1
    net = hit1.sum(0) - hit0.sum(0)
    margin_delta = m1 - m0
    out = {
        "genuine": g0.size,
        "impostors": base.size - g0.size,
        "base_cut": base_cut,
        "candidate_cut": candidate_cut,
        "delta_avg_true": float((g1 - g0).mean()),
        "delta_avg_margin": float(margin_delta.mean()),
        "delta_avg_clearance": float(((g1 - candidate_cut) - (g0 - base_cut)).mean()),
        "tp_base": int(hit0.sum()),
        "tp_candidate": int(hit1.sum()),
        "tp_candidate_at_base": int((g1 > base_cut).sum()),
        "tp_base_at_candidate": int((g0 > candidate_cut).sum()),
        "fixed": int(fixed.sum()),
        "lost": int(lost.sum()),
        "lost_despite_score_up": int((lost & (g1 > g0)).sum()),
        "lost_despite_margin_up": int((lost & (m1 > m0)).sum()),
        "lost_still_beating_rival": int((lost & (m1 > 0)).sum()),
        "owners_better": int((net > 0).sum()),
        "owners_worse": int((net < 0).sum()),
    }
    for name, mask in (
        ("kept", hit0 & hit1),
        ("missed", ~hit0 & ~hit1),
        ("fixed", fixed),
        ("lost", lost),
    ):
        out[f"margin_{name}_part"] = float(margin_delta[mask].sum() / g0.size)

    # Collapse repeated comparisons only for the distinct ordered-pair counts.
    fa0 = ((base > base_cut) & ~same).reshape(-1, n, n)
    fa1 = ((candidate > candidate_cut) & ~same).reshape(-1, n, n)
    out.update(
        fa_base=int(fa0.sum()),
        fa_candidate=int(fa1.sum()),
        fa_candidate_at_base=int(((candidate > base_cut) & ~same).sum()),
        fa_base_at_candidate=int(((base > candidate_cut) & ~same).sum()),
        fa_new=int((fa1 & ~fa0).sum()),
        fa_removed=int((fa0 & ~fa1).sum()),
        fa_base_pairs=int(fa0.any(0).sum()),
        fa_candidate_pairs=int(fa1.any(0).sum()),
    )
    return out


def run(panel):
    """Use the original transfer split and enrollment/probe ordering for both arms."""
    rows = []
    for model, views in panel.items():
        z = views.z
        if z.shape[:2] != (474, 14):
            raise ValueError("Expected the locked roster of 474 owners and 14 views")
        heads = fit_heads(z[:100])
        calibration = dict(matrices(z[100:304], heads))
        for case, test in matrices(z[304:], heads):
            contrasts = (
                [("profile", "baseline"), ("profile", "front")]
                if case == "linear"
                else [("add_profile", "add_front")]
            )
            for rule, source in (("roc", test), ("transfer", calibration[case])):
                for denom in (10000, 1000):
                    for method, base in contrasts:
                        rows.append(
                            dict(
                                encoder=model,
                                case=case,
                                rule=rule,
                                denom=denom,
                                method=method,
                                base=base,
                                **decompose(
                                    test[base],
                                    test[method],
                                    cutoff(source[base], denom),
                                    cutoff(source[method], denom),
                                ),
                            )
                        )
    return rows
