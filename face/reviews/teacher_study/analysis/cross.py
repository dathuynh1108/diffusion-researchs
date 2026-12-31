"""Test the interaction of two displacements using an equal-dose control."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .benchmark import cutoff, rates, write
from .cfp import load
from .support import measures, prepare


def contrast(base):
    raw = base["cosine"]
    both = base["independent"]
    linear = base["only_f"] + base["only_p"]
    return {
        "cosine": raw,
        "independent": both,
        "only_f": base["only_f"],
        "only_p": base["only_p"],
        "dose": (both + raw) / 2,
        "cross": linear / 2,
        "no_interaction": linear - raw,
    }


def cases(z):
    cal, donors, test, outsiders = np.split(z[:472], 4)
    full = np.ones(len(cal), dtype=bool)
    half = np.arange(len(cal)) < len(cal) // 2
    settings = {"full": full, "half": half, "complement": ~half, "external": ~full}
    ext = prepare(cal, donors, ~full)[-1].ravel()
    limit = np.sort(ext)[-(len(ext) // 100) - 1]

    def calc(a, b, m):
        return contrast(measures(prepare(a, b, m), limit)[0])

    reference = [calc(cal, donors, m) for m in settings.values()]
    for case, m in settings.items():
        yield case, reference, calc(test, outsiders, m)


def decisions(cal, scores, denom, rule):
    for method, z in scores.items():
        if rule == "roc":
            t = cutoff(z, denom)
        elif rule == "transfer":
            t = cutoff(cal[0][method], denom)
        elif rule == "worst_cal":
            t = max(cutoff(batch[method], denom) for batch in cal)
        else:
            raise ValueError(rule)
        yield method, t, z > t


def run(panel):
    rows = []
    for name, data in panel.items():
        for case, cal, scores in cases(data.z):
            interaction = 2 * (scores["dose"] - scores["cross"])
            neg = ~np.eye(interaction.shape[-1], dtype=bool)
            for denom in (1000, 10000):
                for rule in ("transfer", "worst_cal", "roc"):
                    chosen = {
                        k: (t, b) for k, t, b in decisions(cal, scores, denom, rule)
                    }
                    ref = np.diagonal(chosen["cosine"][1], axis1=-2, axis2=-1)
                    dose = chosen["dose"][1]
                    for method, (t, a) in chosen.items():
                        fa = a & neg
                        rows.append(
                            dict(
                                encoder=name,
                                coverage=case,
                                rule=rule,
                                denom=denom,
                                method=method,
                                threshold=t,
                                **rates(a, ref),
                                new_fa_vs_dose=int((fa & ~dose).sum()),
                                lost_fa_vs_dose=int((~a & dose & neg).sum()),
                                ta_plus_vs_dose=int((a & ~dose & ~neg).sum()),
                                ta_minus_vs_dose=int((~a & dose & ~neg).sum()),
                                mean_interaction_fa=float(interaction[fa].mean())
                                if fa.any()
                                else None,
                            )
                        )
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "cross.csv", run(load(args.cache)))
