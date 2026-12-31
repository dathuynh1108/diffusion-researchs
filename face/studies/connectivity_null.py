"""Gaussian controls for matched ranking, verification and gallery coverage."""

import numpy as np

from .connectivity import evaluate, matched, reference_scores
from .connectivity_rates import PANELS, RateCheck
from .connectivity_swap import crossover

SEED = 7103
METHODS = ("cosine", "weighted_centroid", "h2", "h3", "reverse_h3")


def panel(seed, rho, people=80, dim=64):
    """Before unit normalization, views share correlation rho only within identity."""
    if not 0 <= rho <= 1 or people < 2 or people % 2:
        raise ValueError("Expected a correlation in [0, 1] and an even identity count")
    rng = np.random.default_rng(seed)
    prototypes = rng.standard_normal((2 * people, 1, dim))
    noise = rng.standard_normal((2 * people, 20, dim))
    z = np.sqrt(rho) * prototypes + np.sqrt(1 - rho) * noise
    z /= np.linalg.norm(z, axis=2, keepdims=True)
    query = z[:people, :12].reshape(-1, dim)
    covered, external = np.split(z[:, 12:], 2)
    left, right = np.split(covered, 2)
    donors = external[: people // 2]
    galleries = (covered, external, np.vstack((left, donors)), np.vstack((right, donors)))
    return query, [r.reshape(-1, dim) for r in galleries], np.repeat(np.arange(people), 12)


def scores(query, reference, seed):
    values, _ = reference_scores(query, reference, seed)
    # Detailed balance for reciprocal weights. Within each anchor the transpose
    # ranks candidates by H3(a,b) / degree(b).
    values["reverse_h3"] = values["h3"].T
    return values


def run(rho):
    checks = [RateCheck(), RateCheck()]
    ranks, swaps, counts = [], [], []
    for i in range(PANELS):
        q, galleries, labels = panel(SEED + i, rho)
        nearest = matched(q @ q.T, labels)["nearest"]
        counts.append(nearest.shape[1])
        halves = []
        pair = []
        for j, ref in enumerate(galleries):
            full = scores(q, ref, 4 * i + j)
            selected = {key: full[key] for key in METHODS}
            if j < 2:
                checks[j].add(i, full, labels)
                _, rows = evaluate(selected, nearest)
                pair.append([row["accuracy"] for row in rows])
            else:
                halves.append(selected)
            del full
        ranks.append(pair)
        swaps.append(list(crossover(nearest, labels < 40, *halves)))

    rates = [{row["method"]: row for row in check.results()} for check in checks]
    print(f"rho={rho}, nearest={sum(counts)}, crossover={sum(x[0]['triples'] for x in swaps)}")
    print("method  covered  external  difference(SE)  genuine-only  impostor-only  follows")
    for index, method in enumerate(METHODS):
        covered, external = np.asarray(ranks)[:, :, index].T
        diff = covered - external
        group = [rows[index] for rows in swaps]
        genuine, impostor = (
            np.mean([row[k] for row in group]) for k in ("genuine_only", "impostor_only")
        )
        follows = sum(row["follows_coverage"] for row in group) / sum(
            row["triples"] for row in group
        )
        print(
            f"{method} {covered.mean():.3%} {external.mean():.3%} "
            f"{diff.mean():.3%} ({diff.std(ddof=1) / np.sqrt(PANELS):.3%}) "
            f"{genuine:.3%} {impostor:.3%} {follows:.3%}"
        )
    for method in METHODS[:-1]:
        print(
            method,
            "TAR/FAR covered then external",
            *(f"{r[method]['tar']:.4%}/{r[method]['far']:.4%}" for r in rates),
        )


if __name__ == "__main__":
    for signal in (0.0, 0.45):
        run(signal)
