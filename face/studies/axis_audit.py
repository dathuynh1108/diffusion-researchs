"""Independent two-photo audit with pooled, transferred and template-specific cutoffs."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..artifacts import write_json
from . import axis_model, axis_panel, motion_templates
from .axis_intervals import Tail, compare
from .axis_risk import Conditional
from .axis_study import changes
from .connectivity_eval import _write
from .motion_data import REPLICA
from .score import require

PREVIOUS = Path(__file__).resolve().parents[1] / "reviews/local/axis/decisions.csv"
TARGET = 1e-4
RATES = (1e-5, TARGET, 1e-3)
CORE = ("mean", "spread", "full")
PRIMARY = (("spread", "mean"), ("full", "spread"))
DRAWS = 4000


def moments(center, cohort, device):
    """Population moments of independent single-photo impostors against each template."""
    ref = torch.as_tensor(center, device=device, dtype=torch.float64)
    first = ref.new_zeros(len(ref))
    second = ref.new_zeros(len(ref))
    for block in cohort:
        values = torch.as_tensor(block, device=device, dtype=torch.float64) @ ref.T
        first += values.sum(0)
        second += values.square().sum(0)
    count = cohort.shape[0] * cohort.shape[1]
    mu, m2 = first / count, second / count
    var = m2 - mu.square()
    require(bool(torch.all(var > 0)), "Degenerate cohort variance")
    scale = float((m2.mean() - mu.mean().square()).sqrt())
    return mu, var.sqrt(), scale


def matrices(g, device, cohort=None, scale=None):
    """No term depends on any other test label or on the query's identity."""
    center = torch.as_tensor(g.center, device=device, dtype=torch.float64)
    axis = torch.as_tensor(g.axis, device=device, dtype=torch.float64)
    cosine = torch.as_tensor(g.similarity, device=device, dtype=torch.float64)
    if cohort is not None:
        mu, sigma, _ = moments(g.center, cohort, device)
        require(scale is not None and scale > 0, "Expected fixed calibration scale")
    for view in g.queries:
        q = torch.as_tensor(view, device=device, dtype=torch.float64)
        mean = q @ center.T
        spread = mean - 0.1 * cosine
        yield "mean", mean.cpu().numpy()
        yield "spread", spread.cpu().numpy()
        yield "full", (spread + (q @ axis.T).square()).cpu().numpy()
        if cohort is not None:
            z = (mean - mu) / sigma * scale
            yield "z", z.cpu().numpy()
            yield "z_spread", (z - 0.1 * cosine).cpu().numpy()
            yield "endpoint_average", (mean * ((1 + cosine) / 2).sqrt()).cpu().numpy()


def collect(g, device, *, cohort=None, scale=None, details=False):
    n, k = len(g.center), len(g.queries)
    tables, conditional, rank = {}, {}, {}
    for name, scores in matrices(g, device, cohort, scale):
        if name not in tables:
            tables[name] = Tail(n, k, max(RATES) if details and name in CORE else TARGET)
            rank[name] = 0
            if details and name in CORE:
                conditional[name] = Conditional(n, probes=k, far=TARGET)
        tables[name].add(scores)
        rank[name] += int((scores.argmax(1) == np.arange(n)).sum())
        if name in conditional:
            conditional[name].add(scores)
    return tables, conditional, rank


def risk_rows(t, cut, c, before, parts=5):
    """Split by enrollment similarity alone. Equal exposures per enrolled label."""
    n, k = t.n, t.probes
    admitted = t.by_template(cut)
    hits = t.genuine > cut
    for i, ix in enumerate(np.array_split(np.argsort(c, kind="stable"), parts), 1):
        h = hits[:, ix]
        fa = int(admitted[ix].sum())
        impostors = len(ix) * k * (n - 1)
        yield dict(
            quintile=i,
            c_min=c[ix].min(),
            c_max=c[ix].max(),
            labels=len(ix),
            queries=h.size,
            impostors=impostors,
            fa=fa,
            far=fa / impostors,
            tar=h.mean(),
            **changes(h, before[:, ix]),
        )


def decisions(t, cut, before):
    mask = t.genuine > cut
    fa = t.by_template(cut)
    top = max(1, int(np.ceil(t.n / 100)))
    count = int(fa.sum())
    return dict(
        cut=cut,
        queries=mask.size,
        impostors=t.total,
        fa=count,
        far=count / t.total,
        tar=mask.mean(),
        max_fa=int(fa.max()),
        no_fa=int((fa == 0).sum()),
        top_labels=top,
        top_fa=int(np.sort(fa)[-top:].sum()),
        **changes(mask, before),
    )


def conditional_rows(tables):
    observations = {key: t.result() for key, t in tables.items()}
    before = observations["mean"][0]
    for key, (hits, fa, budget) in observations.items():
        if key == "spread":
            require(np.array_equal(hits, before), "Scalar bias changed within-template decisions")
        require(fa == budget * hits.shape[1], "Conditional budget tie")
        yield dict(
            method=key,
            queries=hits.size,
            per_template=budget,
            fa=fa,
            tar=hits.mean(),
            **changes(hits, before),
        )


def frozen_cutoffs(tags, calibration):
    with PREVIOUS.open(encoding="utf-8", newline="") as f:
        cuts = {
            r["method"]: float(r["cut"])
            for r in csv.DictReader(f)
            if r["rule"] == "cal" and all(r[k] == v for k, v in tags.items())
        }
    for name in CORE:
        require(abs(calibration[name].cut() - cuts[name]) < 1e-10, "Calibration replay failed")
    return {k: cuts[k] if k in CORE else t.cut() for k, t in calibration.items()}


def report(tags, cal, test, sim, out, *, details):
    wide, conditional, rank = test
    narrow = {name: t.narrower(TARGET) for name, t in wide.items()}
    cuts = frozen_cutoffs(tags, cal)
    for name, t in wide.items():
        for rule, rate in [
            ("cal", TARGET),
            *(("roc", v) for v in (RATES if t.far > TARGET else (TARGET,))),
        ]:
            cut = cuts[name] if rule == "cal" else t.narrower(rate).cut()
            ref = cuts["mean"] if rule == "cal" else wide["mean"].narrower(rate).cut()
            before = wide["mean"].genuine > ref
            row = decisions(t, cut, before)
            if rule == "roc":
                require(row["fa"] == int(t.total * rate), "Unmatched ROC budget")
            key = dict(**tags, method=name, rule=rule, target=rate)
            out["decisions"].append({**key, "rank_one": rank[name], **row})
            if details and rate == TARGET:
                out["risk"].extend({**key, **r} for r in risk_rows(t, cut, sim, before))
    if not details:
        return
    out["conditional"].extend(conditional_rows(conditional))
    for alt, ref in [*PRIMARY, ("full", "mean"), ("z", "mean"), ("z_spread", "z"), ("spread", "z")]:
        a, b = narrow[alt], narrow[ref]
        alpha = 0.025 if (alt, ref) in PRIMARY else 0.05
        point = changes(a.genuine > a.cut(), b.genuine > b.cut())
        print(alt, ref, point, flush=True)
        interval = compare(cal[ref], cal[alt], b, a, repeats=DRAWS, seed=317, alpha=alpha)
        out["paired"].append(
            dict(
                method=alt,
                reference=ref,
                coverage=1 - alpha,
                roc_change=(point["fix"] - point["broken"]) / a.genuine.size,
                **point,
                **interval,
            )
        )


def run(output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    metadata, g, emb = axis_panel.load()
    first, g0, x = motion_templates.load()
    second, g1, y = motion_templates.load(REPLICA, replica=True)
    require(
        metadata["prior_ordered_rgb_sha256"][:2]
        == [first["ordered_rgb_sha256"], second["ordered_rgb_sha256"]],
        "Unexpected prior panels",
    )
    cohort = axis_model.gallery(x["mbf"], g0).queries
    del x
    out = {k: [] for k in ("decisions", "conditional", "paired", "risk")}
    for model, selection in (("mbf", "extent"), ("mbf", "random"), ("a0", "extent")):
        tags = {"model": model, "selection": selection}
        cal = axis_model.gallery(y[model], g1, selection)
        test = axis_model.gallery(emb[model], g, selection)
        details = model == "mbf" and selection == "extent"
        opts = {}
        if details:
            scale = moments(cal.center, cohort, device)[2]
            opts = {"cohort": cohort, "scale": scale}
        print(tags, len(test.center), flush=True)
        calibration = collect(cal, device, **opts)[0]
        result = collect(test, device, **opts, details=details)
        report(tags, calibration, result, test.similarity, out, details=details)
        del result, calibration
    output.mkdir(parents=True)
    write_json(
        output / "metadata.json",
        {
            "source": metadata,
            "cohort_labels": cohort.shape[1],
            "calibration_scale": scale,
            "bootstrap_draws": DRAWS,
            "seed": 317,
            "device": device,
        },
    )
    for name, rows in out.items():
        _write(output / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/face-local-v1/audit_scores"))
    run(**vars(parser.parse_args()))
