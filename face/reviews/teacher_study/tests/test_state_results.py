"""Independent checks of released state tables. No scoring or private inputs."""

import csv
import json
from itertools import product
from math import isclose, isfinite
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "results" / "state"
ENCODERS = ("cnn", "vit")
DENOMS = ("1000", "10000")
PANELS = (("half", "2"), ("half", "1"), ("full", "2"), ("full", "1"), ("external", "0"))
PRIMARY = "diffuse_bounded"
CONTROLS = {
    "cross",
    "cosine",
    "only_f",
    "hard",
    "unconditional",
    "binary_bounded",
    "center_bounded",
    "degree_bounded",
    "overlap_bounded",
    "shuffled_bounded",
    "direct_bounded",
    "link_bounded",
}


def _index(file, fields):
    indexed = {}
    with (ROOT / file).open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in fields.split())
            assert key not in indexed, (file, key)
            indexed[key] = row
    return indexed


@pytest.fixture(scope="module")
def heads():
    models = json.loads((ROOT / "heads.json").read_text())
    assert set(models) == set(ENCODERS)
    methods = set(models["cnn"]["thresholds"]["1000"])
    assert len(methods) == 27 and methods >= CONTROLS | {PRIMARY, "binary"}
    for model in models.values():
        thresholds = model["thresholds"]
        assert set(thresholds) == set(DENOMS)
        assert all(set(cuts) == methods for cuts in thresholds.values())
        for name in methods:
            assert thresholds["1000"][name] <= thresholds["10000"][name]
    return models


def _counts(row, cross, owners, slots, covered):
    genuine = slots * owners
    impostors = genuine * (owners - 1)
    assert int(row["genuine"]) == genuine and int(row["impostors"]) == impostors
    tp, fa = int(row["tp"]), int(row["fa"])
    assert isclose(float(row["tar"]), tp / genuine, rel_tol=1e-12)
    assert isclose(float(row["far"]), fa / impostors, rel_tol=1e-12)
    assert isfinite(float(row["threshold"]))
    absent = owners - covered
    assert 0 <= int(row["tp_in"]) <= slots * covered
    assert 0 <= int(row["tp_out"]) <= slots * absent
    assert tp == int(row["tp_in"]) + int(row["tp_out"])
    capacities = (absent * (absent - 1), 2 * absent * covered, covered * (covered - 1))
    split = [int(row[f"fa{k}"]) for k in range(3)]
    assert fa == sum(split)
    assert all(
        0 <= count <= slots * cap for count, cap in zip(split, capacities, strict=True)
    )
    ref = int(cross["tp"])
    fixed, lost = int(row["fixed"]), int(row["lost"])
    assert 0 <= fixed <= genuine - ref and 0 <= lost <= ref
    assert tp == ref + fixed - lost
    if row["method"] == "cross":
        assert fixed == lost == 0


def test_cfp_development_complete_splits_and_shared_cuts(heads):
    rows = _index("development.csv", "trial encoder probe coverage denom rule method")
    masks = {"half": 39, "other": 40, "full": 79, "external": 0}
    methods = heads["cnn"]["thresholds"]["1000"]
    cuts = {}
    grid = product(
        map(str, range(10)), ENCODERS, ("F", "P"), masks, DENOMS, ("fixed", "roc")
    )
    for key in grid:
        trial, enc, _, mask, d, rule = key
        cross = rows[*key, "cross"]
        for name in methods:
            row = rows.pop((*key, name))
            _counts(row, cross, 79, 16, masks[mask])
            if rule == "fixed":
                cut = cuts.setdefault((trial, enc, d, name), row["threshold"])
                assert row["threshold"] == cut
            else:
                assert int(row["fa"]) == 79 * 78 * 16 // int(d)
    assert not rows


@pytest.fixture(scope="module", params=ENCODERS)
def tables(request):
    enc = request.param
    transfer = _index(f"transfer_{enc}.csv", "coverage shots denom rule method")
    paired = _index(f"paired_{enc}.csv", "coverage shots denom reference")
    equal = _index(f"equal_{enc}.csv", "coverage shots denom reference")
    for table in (transfer, paired, equal):
        assert {row["encoder"] for row in table.values()} == {enc}
    return enc, transfer, paired, equal


def test_lfw_all_panels_budgets_frozen_cuts_and_ties(heads, tables):
    enc, rows, _, _ = tables
    cuts = heads[enc]["thresholds"]
    assert len(rows) == len(PANELS) * len(DENOMS) * 3 * len(cuts["1000"])
    shortfalls = []
    for panel, d in product(PANELS, DENOMS):
        coverage, _ = panel
        slots = 12 if coverage == "half" else 6
        covered = {"half": 305, "full": 610, "external": 0}[coverage]
        base = rows[*panel, d, "fixed", "cross"]
        for rule, name in product(("fixed", "roc", "equal_tar"), cuts[d]):
            row = rows[*panel, d, rule, name]
            _counts(row, rows[*panel, d, rule, "cross"], 610, slots, covered)
            for event in ("fixed", "lost"):
                n = int(row[f"owners_{event}"])
                assert 0 <= n <= 610 and n <= int(row[event]) <= slots * n
            if rule == "fixed":
                assert float(row["threshold"]) == cuts[d][name]
            elif rule == "roc":
                budget = slots * 610 * 609 // int(d)
                shortfalls.append(budget - int(row["fa"]))
            else:
                # No point overshoot in these tables. The inclusive cut is the last TP.
                fixed = rows[*panel, d, "fixed", name]
                assert row["tp"] == base["tp"]
                enough = int(fixed["tp"]) >= int(base["tp"])
                assert (float(row["threshold"]) > float(fixed["threshold"])) == enough
                if enough:
                    assert int(row["fa"]) <= int(fixed["fa"])
                else:
                    assert int(row["fa"]) >= int(fixed["fa"])
    # Strict ROC cuts exclude boundary ties. A universal equality check would be wrong.
    assert set(shortfalls) == {0, 1} and shortfalls.count(1) == 6


def _delta(row, key, numerator, denominator, scale):
    if not denominator:
        assert all(row[key + suffix] == "" for suffix in ("", "_lo", "_hi"))
        return
    assert isclose(float(row[key]), numerator * scale / denominator, abs_tol=1e-10)
    # Percentile intervals need not contain the point estimate.
    assert -scale <= float(row[key + "_lo"]) <= float(row[key + "_hi"]) <= scale


def test_lfw_intervals_match_transfer_and_equal_tar_counts(tables):
    _, rows, paired, equal = tables
    expected = {
        (*panel, d, control)
        for panel, d in product(PANELS, DENOMS)
        for control in (CONTROLS if panel[1] == "2" and d == "1000" else {"cross"})
    }
    assert paired.keys() == equal.keys() == expected
    for key, pair in paired.items():
        cov, shots, d, control = key
        setting = (cov, shots, d)
        match = equal[key]
        slots = 12 if cov == "half" else 6
        genuine, impostors = slots * 610, slots * 610 * 609
        mixed = slots * 2 * 305**2 if cov == "half" else 0
        for result in (pair, match):
            assert result["method"] == PRIMARY
            assert result["owners"] == "610" and int(result["slots"]) == slots
            assert (
                int(result["genuine"]) == genuine
                and int(result["impostors"]) == impostors
            )
            assert int(result["impostors1"]) == mixed
            assert result["seed"] == "17309" and result["reps"] == "1000"
            assert result["redrawn"] == "0"
            assert int(result["fa1_reps"]) == (1000 if mixed else 0)
        assert int(pair["budget"]) == impostors // int(d)
        base = rows[*setting, "fixed", "cross"]
        assert (
            match["target_tp"] == base["tp"] and match["base_cut"] == base["threshold"]
        )
        assert match["inclusive"] == "True" and match["interpolated"] == "False"
        model = rows[*setting, "fixed", PRIMARY]
        if control == "cross" and model["fixed"] == model["lost"] == "0":
            # Identical genuine decisions imply zero paired TAR change for every draw.
            assert float(pair["fixed_tar_pp_lo"]) == float(pair["fixed_tar_pp_hi"]) == 0
        for side in ("a", "b"):
            assert match[f"excess_tp_{side}"] == match[f"tied_draws_{side}"] == "0"
            assert match[f"max_excess_{side}"] == "0"
        for rule in ("fixed", "roc", "equal_tar"):
            result, prefix = (match, "") if rule == "equal_tar" else (pair, rule + "_")
            for side, name in (("a", PRIMARY), ("b", control)):
                r = rows[*setting, rule, name]
                if rule != "fixed":
                    assert result[f"{prefix}cut_{side}"] == r["threshold"]
                for count in ("tp", "fa", "fa1"):
                    assert result[f"{prefix}{count}_{side}"] == r[count]
            for metric, field, n, scale in (
                ("tar_pp", "tp", genuine, 100),
                ("far_ppm", "fa", impostors, 1e6),
                ("fmr1_ppm", "fa1", mixed, 1e6),
            ):
                if rule == "equal_tar" and field == "tp":
                    continue
                diff = int(result[f"{prefix}{field}_a"]) - int(
                    result[f"{prefix}{field}_b"]
                )
                _delta(result, prefix + metric, diff, n, scale)


def test_locked_screen_and_separate_ranking_evidence(tables):
    enc, _, paired, equal = tables
    primary = ("half", "2", "1000")
    r = paired[*primary, "cross"]
    assert int(r["fixed_fa_a"]) * 5 <= int(r["fixed_fa_b"]) * 4
    assert int(r["fixed_tp_b"]) - int(r["fixed_tp_a"]) <= 21
    assert float(r["fixed_far_ppm_hi"]) < 0 and float(r["fixed_tar_pp_lo"]) > -0.30
    assert r["roc_fa_a"] == r["roc_fa_b"] == "4457"
    assert all(float(r["roc_tar_pp" + suffix]) == 0 for suffix in ("", "_lo", "_hi"))
    upper = float(equal[*primary, "cross"]["far_ppm_hi"])
    assert upper < 0 if enc == "cnn" else upper == 0
    assert float(paired[*primary, "binary_bounded"]["fixed_far_ppm_hi"]) < 0
    for control in ("degree_bounded", "overlap_bounded", "shuffled_bounded"):
        assert float(paired[*primary, control]["fixed_far_ppm_hi"]) >= 0
    # The stricter operating point reverses the fixed FMR effect on CNN only.
    strict = paired["half", "2", "10000", "cross"]
    assert (
        float(strict["fixed_far_ppm_lo"]) > 0
        if enc == "cnn"
        else float(strict["fixed_far_ppm_hi"]) < 0
    )


def test_secondary_controls_and_gallery_repeats():
    def load(name):
        with (ROOT / name).open() as f:
            return list(csv.DictReader(f))

    replay = load("repeat.csv")
    assert len(replay) == 100
    reverse = load("reverse.csv")
    assert len(reverse) == 630
    heads = json.loads((ROOT / "reverse_heads.json").read_text())
    for e in ENCODERS:
        main = [
            r
            for r in load(f"transfer_{e}.csv")
            if (r["coverage"], r["shots"], r["denom"]) == ("half", "2", "1000")
        ]
        index = {(r["method"], r["rule"]): r for r in main}
        for r in reverse:
            if r["encoder"] != e:
                continue
            k = r["method"], r["rule"]
            if r["test"] == "LFW" and k in index:
                for col in ("tp", "fa", "fa0", "fa1", "fa2", "threshold"):
                    assert index[k][col] == r[col]
            if r["test"] == "CFP":
                mult = 2 if r["coverage"] == "pooled" else 1
                assert int(r["genuine"]) == 3792 * mult
                assert int(r["impostors"]) == 894912 * mult
                if r["rule"] == "fixed":
                    assert (
                        float(r["threshold"])
                        == heads[e]["thresholds"]["1000"][r["method"]]
                    )
                if r["rule"] == "roc":
                    assert int(r["fa"]) <= int(r["impostors"]) // 1000
            assert int(r["fa"]) == sum(int(r[f"fa{i}"]) for i in range(3))
            assert int(r["tp"]) == int(r["tp_in"]) + int(r["tp_out"])
        for seed in range(17341, 17351):
            methods = {
                r["method"]: r
                for r in replay
                if r["encoder"] == e and int(r["seed"]) == seed
            }
            assert len(methods) == 5
            for name, r in methods.items():
                assert r["outside"] == r["inside"] == "7320"
                assert r["owners_missed"] == "2"
                assert r["lost"] == r["fixed"] == "0"
                assert int(r["tp"]) == 7308
                if seed == 17341:
                    for col in ("tp", "fa", "fa0", "fa1", "fa2"):
                        assert r[col] == index[name, "fixed"][col]
            assert (
                int(methods["degree_bounded"]["fa"])
                <= int(methods[PRIMARY]["fa"])
                < int(methods["cross"]["fa"])
            )
