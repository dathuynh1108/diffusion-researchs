"""Post hoc three-slot enrollment comparison, using the extra arm of transfer.

Lock before the first replay: 100 fit / 204 calibration / 170 evaluation owners.
For each frontal anchor x project the two enrollment profiles onto its tangent
space. With independent equal-variance errors around a shared residual, the
squared half-difference estimates the noise energy in the half-sum. Shrink the
latter by the nonnegative signal fraction, with zero weight for a zero sum.
This is a model of agreement given x, not a claim of independent pose errors.

Compare local shrinkage to 3F (reference for all changes), FPP, 2:1:1, one
anchor, no shrinkage and one pooled factor fitted on the first 100 owners.
Focus on transferred TAR and achieved FAR at 1e-4 against 3F and 2:1:1.
The ROC, 1e-3 and score changes conditional on 3F are diagnostic only.
No probe metadata, coefficient search, score export or encoder updates.
"""

import numpy as np

from .benchmark import cutoff, rates
from .cfp import unit


def run(panel):
    """Return aggregate rows for benchmark.write. All slots below are zero based."""

    def residuals(z):
        # Axes: anchor, enrolled profile half, owner, feature.
        x = z[:, :4].swapaxes(0, 1)[:, None]
        a, b = z[:, 10:14:2].swapaxes(0, 1), z[:, 11:14:2].swapaxes(0, 1)
        total = a + b
        tangent = total - (total * x).sum(-1, keepdims=True) * x
        diff = a - b
        noise = diff - (diff * x).sum(-1, keepdims=True) * x
        energy = (tangent**2).sum(-1, keepdims=True)
        signal = energy - (noise**2).sum(-1, keepdims=True)
        return x, total, tangent / 2, energy, signal

    def scores(z, pooled):
        x, total, residual, energy, signal = residuals(z)
        local = np.divide(
            signal.clip(min=0), energy, out=np.zeros_like(energy), where=energy > 0
        )
        # Profiles 12,13 query the template using 10,11 and vice versa.
        probes = z[:, [12, 13, 10, 11]].transpose(1, 0, 2).reshape(2, 2, len(z), -1)
        gallery = {
            "baseline": x,
            "add_front": x + z[:, 8:10].sum(1),
            "add_profile": x + total,
            "weighted": x + total / 2,
            "tangent": x + residual,
            "pooled": x + pooled * residual,
            "shrunk": x + local * residual,
        }
        return {
            key: (probes @ unit(g)[:, :, None].swapaxes(-1, -2)).reshape(
                4, 4, len(z), len(z)
            )
            for key, g in gallery.items()
        }, float(local.mean())

    rows = []
    for encoder, views in panel.items():
        z = views.z
        if z.ndim != 3 or z.shape[:2] != (474, 14):
            raise ValueError("Expected 474 owners with 14 slots")
        _, _, _, energy, signal = residuals(z[:100])
        total_energy = energy.sum()
        pooled = max(0.0, float(signal.sum() / total_energy)) if total_energy else 0.0
        calibration, _ = scores(z[100:304], pooled)
        test, mean_local = scores(z[304:], pooled)
        base = test["add_front"]
        same = np.eye(base.shape[-1], dtype=bool)
        for rule, source in (("transfer", calibration), ("roc", test)):
            high = None
            for den in (10000, 1000):
                low = cutoff(source["add_front"], den)
                accepted = base > low
                # Disjoint baseline regions: above strict, then loose to strict.
                band = accepted if high is None else accepted & (base <= high)
                high = low
                genuine, impostor = band & same, band & ~same
                ref = np.diagonal(accepted, axis1=-2, axis2=-1)
                for key, s in test.items():
                    t = cutoff(source[key], den)
                    hit = s > t
                    true = np.diagonal(s, axis1=-2, axis2=-1)
                    best = np.where(same, -np.inf, s).max(-1)
                    delta = s - base
                    rows.append(
                        dict(
                            encoder=encoder,
                            case="extra",
                            rule=rule,
                            denom=den,
                            method=key,
                            reference="add_front",
                            threshold=t,
                            avg_true=true.mean(),
                            avg_nearest=best.mean(),
                            margin=(true - best).mean(),
                            pooled_factor=pooled,
                            mean_local_factor=mean_local,
                            **rates(hit, ref),
                            new_fa=int((hit & ~accepted & ~same).sum()),
                            removed_fa=int((~hit & accepted & ~same).sum()),
                            band_genuine=int(genuine.sum()),
                            band_impostors=int(impostor.sum()),
                            delta_genuine=delta[genuine].mean()
                            if genuine.any()
                            else None,
                            delta_impostor=delta[impostor].mean()
                            if impostor.any()
                            else None,
                        )
                    )
    return rows
