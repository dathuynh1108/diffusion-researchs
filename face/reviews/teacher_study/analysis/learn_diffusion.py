"""Cross-fitted graph filter for one frontal enrollment and a profile probe.

Only the dictionary of 100 fit identities ever forms a graph. Learn signed
coefficients by predicting the tangent component of held-out profile means.
All kernel settings and the ridge penalty are fixed across encoders and arms.
"""

import numpy as np

from .benchmark import cutoff, rates
from .cfp import Panel, unit

NEIGHBORS = 8
TEMPERATURE = 0.07
RIDGE = 0.001
GAINS = ("pooled_gain", "entry_gain", "hop2_gain", "hop3_gain")


def _neighbors(similarity: np.ndarray, k: int) -> np.ndarray:
    """Directed top-k softmax, with stable ties in dictionary order."""
    top = np.argsort(-similarity, axis=-1, kind="stable")[..., :k]
    values = np.take_along_axis(similarity, top, axis=-1)
    weights = np.exp((values - values[..., :1]) / TEMPERATURE)
    out = np.zeros_like(similarity)
    np.put_along_axis(out, top, weights / weights.sum(-1, keepdims=True), axis=-1)
    return out


def _project(x: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return vector - (x * vector).sum(-1, keepdims=True) * x


def _features(fit: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
    """x has shape (front slot, owner, dimension). No probe enters the map."""
    centers = unit(fit[:, :8].mean(1))
    sim = centers @ centers.T
    np.fill_diagonal(sim, -np.inf)
    graph = _neighbors(sim, NEIGHBORS)
    order = np.random.default_rng(4507).permutation(len(fit))
    shuffled = graph[np.ix_(order, order)]
    similarity = x @ centers.T
    entry = _neighbors(similarity, NEIGHBORS)
    wide = _neighbors(similarity, 4 * NEIGHBORS)
    residual = fit[:, 10:12].mean(1) - fit[:, 8:10].mean(1)
    mean = residual.mean(0)
    centered = residual - mean
    pooled = _project(x, mean)

    def polynomial(g: np.ndarray, r: np.ndarray, outside: bool = False) -> np.ndarray:
        second = entry @ g
        third = second @ g
        if outside:
            # Remove walk endpoints already present at entry. Keep exit mass.
            second = second * (entry == 0)
            third = third * (entry == 0)
        hops = [_project(x, w @ r) for w in (entry, second, third)]
        return np.stack([pooled, *hops])

    full = polynomial(graph, centered)
    return {
        "pooled": full[:1],
        "one_hop": full[:2],
        "wide": np.stack([pooled, _project(x, wide @ centered)]),
        "diffusion": full,
        "outside": polynomial(graph, centered, outside=True),
        "shuffled": polynomial(shuffled, centered),
        "wrong_owner": polynomial(graph, np.roll(centered, 1, axis=0)),
    }


def _fit(z: np.ndarray) -> dict[str, np.ndarray]:
    """Five folds by owner. Minimize mean squared vector error plus ridge."""
    grams, targets = {}, {}
    for held in np.split(np.arange(len(z)), 5):
        x = z[held, :4].swapaxes(0, 1)
        y = _project(x, z[held, 10:12].mean(1))
        dictionary = np.delete(z, held, axis=0)
        for name, features in _features(dictionary, x).items():
            a = features.reshape(len(features), -1)
            grams[name] = grams.get(name, 0) + a @ a.T
            targets[name] = targets.get(name, 0) + a @ y.ravel()
    return {
        name: np.linalg.solve(
            gram + 4 * len(z) * RIDGE * np.eye(len(gram)), targets[name]
        )
        for name, gram in grams.items()
    }


def _scores(z: np.ndarray, fit: np.ndarray, gains: dict[str, np.ndarray]) -> dict:
    x = z[:, :4].swapaxes(0, 1)
    p = z[:, 10:].swapaxes(0, 1)

    def score(enroll):
        return p[None, ...] @ unit(enroll)[:, None].swapaxes(-1, -2)

    scores = {"baseline": score(x)}
    for name, features in _features(fit, x).items():
        delta = np.tensordot(gains[name], features, axes=1)
        scores[name] = score(x + delta)
    return scores


def run(panel: dict[str, Panel]) -> list[dict]:
    """Return aggregates only, using the exact verification trials of transfer.py."""
    rows = []
    for encoder, views in panel.items():
        z = views.z
        if z.ndim != 3 or z.shape[:2] != (474, 14):
            raise ValueError("Expected 474 owners with 10 frontal and 4 profile slots")
        fit = z[:100]
        gains = _fit(fit)
        cal = _scores(z[100:304], fit, gains)
        test = _scores(z[304:], fit, gains)
        impostor = ~np.eye(len(z[304:]), dtype=bool)
        for rule, source in (("roc", test), ("transfer", cal)):
            for den in (10000, 1000):
                ref = test["baseline"] > cutoff(source["baseline"], den)
                for name, s in test.items():
                    threshold = cutoff(source[name], den)
                    accepted = s > threshold
                    true = np.diagonal(s, axis1=-2, axis2=-1)
                    best = np.where(impostor, s, -np.inf).max(-1)
                    coefficients = np.zeros(len(GAINS))
                    if name in gains:
                        coefficients[: len(gains[name])] = gains[name]
                    rows.append(
                        dict(
                            encoder=encoder,
                            case="learn_diffusion",
                            rule=rule,
                            denom=den,
                            method=name,
                            avg_true=true.mean(),
                            avg_nearest=best.mean(),
                            margin=(true - best).mean(),
                            threshold=threshold,
                            **rates(accepted, np.diagonal(ref, axis1=-2, axis2=-1)),
                            new_fa=int((accepted & ~ref & impostor).sum()),
                            removed_fa=int((ref & ~accepted & impostor).sum()),
                            **dict(zip(GAINS, coefficients)),
                        )
                    )
    return rows
