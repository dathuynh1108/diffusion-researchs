"""Summarize how much of A5v2's auxiliary loss comes from conditional KL."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def components(rows):
    """The default one-hop teacher is exactly the conditional student."""

    def avg(key):
        return mean(r[key] for r in rows)

    conditional = 10 * sum(avg(f"t{i}/conditional_kl") for i in (2, 3, 4)) / 4
    total = avg("auxiliary")
    return {
        "auxiliary": total,
        "conditional_x10": conditional,
        "conditional_share": conditional / total if total else None,
        "conditional_kl4": avg("t4/conditional_kl"),
        "leak1": avg("t1/leak"),
        "leak4": avg("t4/leak"),
        "return4": avg("t4/first_exit") - avg("t4/leak"),
        "self4": avg("t4/self_mass"),
        "other_positive4": avg("t4/nonself_positive"),
    }


def series(root):
    seeds = (42, 43, 44)
    for seed in seeds:
        cfg = json.loads((root / "A5v2" / f"seed-{seed}" / "run.json").read_text(encoding="utf-8"))[
            "config"
        ]
        g = cfg["graph"]
        if not (
            cfg["experiment"] == "A5v2"
            and cfg["seed"] == seed
            and cfg["train"]["epochs"] == 77
            and g["steps"] == [1, 2, 3, 4]
            and g["weights"] == [0.25] * 4
            and g["gamma"] == g["alpha"] == 0
            and not g["lazy"]
            and g["conditional_multiplier"] == 10
        ):
            raise ValueError("Expected the matched 77-epoch A5v2 recipe")
    for epoch in range(3, 78):
        logs = []
        for seed in seeds:
            path = root / "A5v2" / f"seed-{seed}" / f"epoch-{epoch:04d}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["epoch"] != epoch:
                raise ValueError(f"Epoch mismatch in {path}")
            logs.append(record["train"])
        yield {"epoch": epoch, **components(logs)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = list(series(args.root))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
