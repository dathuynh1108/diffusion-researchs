"""Post hoc audit that holds false accepts fixed within enrollment-similarity groups."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import axis_model, axis_panel, motion_templates
from .axis_intervals import Tail
from .axis_study import changes
from .connectivity_eval import _write
from .motion_bootstrap import _draw
from .motion_data import REPLICA
from .score import require

TARGET = 1e-4
METHODS = ("mean", "spread", "direction", "full")


class GroupTail(Tail):
    """Aggregate the original impostor prefix on the claimed enrollment side."""

    def __init__(self, n, probes=8):
        super().__init__(n, probes, TARGET)
        self._keep = min(self.total, max(self._keep, 10 * (1 + int(self.total * TARGET))))

    def partition(self, groups):
        self._ready()
        return [np.flatnonzero(groups[self._j] == k) for k in range(groups.max() + 1)]

    def local_cuts(self, budgets, parts):
        cuts = []
        for budget, ix in zip(budgets, parts, strict=True):
            require(len(ix) > budget, "Insufficient group tail")
            cutoff = -self._cost[ix[budget]]
            require(not budget or -self._cost[ix[budget - 1]] > cutoff, "Group boundary tie")
            cuts.append(cutoff)
        return np.array(cuts)

    def totals(self, groups, cuts):
        parts = self.partition(groups)
        for k, ix in enumerate(parts):
            self._prefix(cuts[k])
            yield int(np.sum(-self._cost[ix] > cuts[k]))


def collect(g, device):
    tables = {k: GroupTail(len(g.center), len(g.queries)) for k in METHODS}
    center = torch.as_tensor(g.center, device=device, dtype=torch.float64)
    axis = torch.as_tensor(g.axis, device=device, dtype=torch.float64)
    adjust = 0.1 * torch.as_tensor(g.similarity, device=device, dtype=torch.float64)
    for view in g.queries:
        q = torch.as_tensor(view, device=device, dtype=torch.float64)
        m = q @ center.T
        d2 = (q @ axis.T).square()
        for k, x in zip(METHODS, (m, m - adjust, m + d2, m - adjust + d2), strict=True):
            tables[k].add(x.cpu().numpy())
    return tables


def bins(tables, groups):
    mean = tables["mean"]
    budgets = np.bincount(groups, weights=mean.by_template(mean.cut())).astype(int)
    require(budgets.sum() == int(TARGET * mean.total), "Mean budget tie")
    single = {k: np.full(len(budgets), t.cut()) for k, t in tables.items()}
    # Retain the common baseline cutoff. Several thresholds can spend the same budget.
    matched = {
        k: (single[k] if k == "mean" else t.local_cuts(budgets, t.partition(groups)))
        for k, t in tables.items()
    }
    return single, matched


def rows(mode, tables, groups, cuts):
    before = tables["mean"].genuine > cuts["mean"][groups]
    for k, t in tables.items():
        for i, fa in enumerate(t.totals(groups, cuts[k])):
            ix = groups == i
            hits = t.genuine[:, ix] > cuts[k][i]
            yield dict(
                mode=mode,
                method=k,
                quintile=i + 1,
                labels=int(ix.sum()),
                queries=hits.size,
                impostors=hits.size * (t.n - 1),
                cut=cuts[k][i],
                fa=fa,
                **changes(hits, before[:, ix]),
            )


def paired(tables, groups, draws=2000, seed=801):
    """Conditional on the empirical enrollment bands, jointly resample both axes."""
    mean = tables["mean"]
    parts = {k: t.partition(groups) for k, t in tables.items() if k != "mean"}
    columns = [np.flatnonzero(groups == i) for i in range(groups.max() + 1)]
    rng = np.random.default_rng(seed)
    out = {k: np.empty((draws, len(columns) + 1)) for k in parts}
    for d in range(draws):
        w, pairs = _draw(rng, mean.n)
        cut, _ = mean._boundary(w, pairs)
        stop = mean._prefix(cut)
        budgets = np.bincount(
            groups[mean._j[:stop]],
            weights=w[mean._i[:stop]] * w[mean._j[:stop]],
            minlength=len(columns),
        ).astype(int)
        base = (mean.genuine > cut).sum(0)
        for k, ixs in parts.items():
            t = tables[k]
            diff = np.zeros(len(columns))
            for i, (ix, cols) in enumerate(zip(ixs, columns, strict=True)):
                if not w[cols].sum():
                    continue
                mass = np.cumsum(w[t._i[ix]] * w[t._j[ix]])
                require(
                    len(mass) > 0 and mass[-1] > budgets[i], "Insufficient group bootstrap tail"
                )
                edge = -t._cost[ix[np.searchsorted(mass, budgets[i], side="right")]]
                diff[i] = ((t.genuine[:, cols] > edge).sum(0) - base[cols]) @ w[cols]
            out[k][d, 0] = diff.sum() / mean.genuine.size
            out[k][d, 1:] = [
                delta / (mean.probes * w[c].sum()) if w[c].sum() else np.nan
                for c, delta in zip(columns, diff, strict=True)
            ]
    for k, matrix in out.items():
        for i, vec in enumerate(matrix.T):
            lo, hi = np.nanquantile(vec, [0.025, 0.975])
            yield {"method": k, "quintile": i, "draws": draws, "seed": seed, "low": lo, "high": hi}


def run(output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    _, g, x = motion_templates.load(REPLICA, replica=True)
    cal = axis_model.gallery(x["mbf"], g)
    _, g, x = axis_panel.load()
    test = axis_model.gallery(x["mbf"], g)
    edges = np.arange(1, 5) / 5
    bounds = np.quantile(cal.similarity, edges)
    cal_groups = np.searchsorted(bounds, cal.similarity)
    fixed = bins(collect(cal, device), cal_groups)
    test_groups = np.searchsorted(np.quantile(test.similarity, edges), test.similarity)
    tables = collect(test, device)
    roc = bins(tables, test_groups)
    result = []
    for mode, groups, cuts in [
        ("roc", test_groups, roc),
        ("transfer", np.searchsorted(bounds, test.similarity), fixed),
    ]:
        for label, rule in zip(("global", "group"), cuts, strict=True):
            vals = list(rows(mode + "_" + label, tables, groups, rule))
            print(
                mode,
                label,
                [
                    (
                        k,
                        sum(r["correct"] for r in vals if r["method"] == k),
                        sum(r["fa"] for r in vals if r["method"] == k),
                    )
                    for k in METHODS
                ],
                flush=True,
            )
            result.extend(vals)
    limits = list(paired(tables, test_groups))
    output.mkdir(parents=True)
    _write(output / "groups.csv", result)
    _write(output / "intervals.csv", limits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs/face-local-v1/budget"))
    run(**vars(p.parse_args()))
