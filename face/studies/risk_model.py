"""Fixed calibration-only predictors for the held-out-pair risk study."""

import numpy as np


def _design(cal, test):
    # Translate first so even a repeated, non-binary decimal centers exactly.
    shifted = cal - cal[0]
    center = shifted.mean(0)
    centered = shifted - center
    scale = np.sqrt(np.mean(centered**2, axis=0))

    def transform(x):
        z = np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)
        return np.column_stack((np.ones(len(x)), z))

    return transform(centered), transform((test - cal[0]) - center)


def _penalty(p):
    penalty = np.eye(p)
    penalty[0, 0] = 0
    return penalty


def _sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def _logistic(x, y):
    """Newton steps with backtracking for summed NLL plus half the squared slopes."""
    penalty = _penalty(x.shape[1])
    beta = np.zeros(x.shape[1])
    positives = y.sum()
    beta[0] = np.log(positives / (len(y) - positives))
    sign = 1 - 2 * y

    def objective(eta, coef):
        return np.logaddexp(0, sign * eta).sum() + 0.5 * (coef[1:] @ coef[1:])

    for _ in range(80):
        eta = x @ beta
        p = _sigmoid(eta)
        gradient = x.T @ (p - y) + penalty @ beta
        hessian = x.T @ ((p * (1 - p))[:, None] * x) + penalty
        step = np.linalg.solve(hessian, gradient)
        decrease = gradient @ step
        if decrease <= 1e-16:
            return beta - step
        # Near the optimum a loss comparison can be dominated by roundoff.
        if decrease < 1e-8:
            beta -= step
            continue
        before = objective(eta, beta)
        change = x @ step
        rate = 1.0
        while rate > 1e-12:
            candidate = beta - rate * step
            if (
                objective(eta - rate * change, candidate)
                <= before - 1e-4 * rate * decrease
            ):
                beta = candidate
                break
            rate *= 0.5
        else:
            raise ArithmeticError("Logistic backtracking did not find a descent step")
    raise ArithmeticError("Logistic calibration did not converge")


def predict(
    calibration: np.ndarray, rejected: np.ndarray, heldout: np.ndarray
) -> dict[str, np.ndarray]:
    """Predict rejection probabilities and high-risk masks for held-out rows.

    Inputs have nine columns in IMAGE_RISK_PLAN order. Column nine is raw
    log KL, used as a standardized logistic feature but in original units for
    ridge residuals. Only calibration data determine fits and 80th percentiles.
    Both rejection classes must be observed. Constant calibration columns
    carry zero weight even when the held-out values vary.
    """
    cal, y, test = map(np.asarray, (calibration, rejected, heldout))
    if any(a.dtype.kind not in "biuf" for a in (cal, y, test)):
        raise ValueError("Expected real numeric inputs")
    if cal.ndim != 2 or test.ndim != 2 or cal.shape[1] != 9 or test.shape[1] != 9:
        raise ValueError("Expected calibration and heldout arrays with nine columns")
    if y.shape != (len(cal),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected one binary rejection label per row and both classes")
    cal, y, test = (np.asarray(a, dtype=np.float64) for a in (cal, y, test))
    if not np.isfinite(cal).all() or not np.isfinite(test).all():
        raise ValueError("Expected finite predictors")

    x, z = _design(cal, test)
    result = {}
    for name, count in (("geometry", 4), ("base", 8), ("full", 9)):
        beta = _logistic(x[:, : count + 1], y)
        result[name] = _sigmoid(z[:, : count + 1] @ beta)

    # Shift the raw target by a constant absorbed by the unpenalized intercept.
    base = x[:, :9]
    target = cal[:, 8] - cal[0, 8]
    ridge = np.linalg.solve(base.T @ base + _penalty(9), base.T @ target)
    train_residual = target - base @ ridge
    residual = (test[:, 8] - cal[0, 8]) - z[:, :9] @ ridge
    result["residual"] = residual
    result["raw_high"] = test[:, 8] > np.quantile(cal[:, 8], 0.8)
    result["residual_high"] = residual > np.quantile(train_residual, 0.8)
    return result
