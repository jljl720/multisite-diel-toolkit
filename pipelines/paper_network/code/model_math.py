"""Numerical routines for fixed-penalty count modelling."""

import numpy as np
import pandas as pd

DIEL_RIDGE_LAMBDA = 200.0


def nb2_deviance(y, mu, alpha: float = 1.0) -> float:
    from scipy.special import xlogy  # noqa: PLC0415
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("nb2_deviance: y 含 NaN/Inf（须在任何 nan_to_num 之前检查）")
    if not np.isfinite(mu).all():
        raise ValueError("nb2_deviance: mu 含 NaN/Inf（须在任何 nan_to_num 之前检查）")
    if (y < 0).any():
        raise ValueError("nb2_deviance: y 存在负值")
    if (mu <= 0).any():
        raise ValueError("nb2_deviance: mu 存在非正值（对数链接下 μ>0）")
    if not (alpha > 0):
        raise ValueError("nb2_deviance: alpha 必须 > 0")
    r = 1.0 / float(alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = xlogy(y, y / mu) - (y + r) * np.log((y + r) / (mu + r))
    return float(2.0 * np.sum(term))


def nb2_nll(y, mu, alpha: float = 1.0) -> float:
    from scipy.special import gammaln  # noqa: PLC0415
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if not (np.isfinite(y).all() and np.isfinite(mu).all()) or (mu <= 0).any():
        raise ValueError("nb2_nll: 输入非法（须先检查，不得先 nan_to_num）")
    r = 1.0 / float(alpha)
    return float(-np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
                         + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))


def diel_terms(t: np.ndarray, order: int, prefix: str = "h") -> dict:
    out = {}
    for k in range(1, order + 1):
        ang = 2.0 * np.pi * k * np.asarray(t, float) / 24.0
        out[f"{prefix}{k}s"] = np.sin(ang)
        out[f"{prefix}{k}c"] = np.cos(ang)
    return out


def annual_terms(doy: np.ndarray, order: int, prefix: str = "a") -> dict:
    out = {}
    for k in range(1, order + 1):
        ang = 2.0 * np.pi * k * np.asarray(doy, float) / 365.25
        out[f"{prefix}{k}s"] = np.sin(ang)
        out[f"{prefix}{k}c"] = np.cos(ang)
    return out


def penalized_glm(y: np.ndarray, X: pd.DataFrame, penalty_diag: np.ndarray,
                  alpha: float = 1.0, lam: float = DIEL_RIDGE_LAMBDA,
                  family: str = "nb", max_iter: int = 300, tol: float = 1e-10) -> dict:
    y = np.asarray(y, float)
    Xv = np.asarray(X, float)
    n, k = Xv.shape
    pen = np.asarray(penalty_diag, float)
    if pen.shape[0] != k:
        raise ValueError("penalty_diag 长度必须等于设计矩阵列数")
    if family not in ("nb", "poisson", "binomial"):
        raise ValueError(f"未知 family：{family}")
    beta = np.zeros(k)
    if family == "binomial":
        p0 = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        beta[0] = float(np.log(p0 / (1 - p0)))
    else:
        beta[0] = np.log(max(y.mean(), 1e-6))
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        eta = np.clip(Xv @ beta, -30.0, 30.0)
        if family == "binomial":
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = np.clip(mu * (1.0 - mu), 1e-10, None)
            z = eta + (y - mu) / w
        elif family == "nb":
            mu = np.exp(eta)
            V = mu + alpha * mu ** 2
            w = np.clip(mu ** 2 / V, 1e-12, None)
            z = eta + (y - mu) / np.clip(mu, 1e-12, None)
        else:                                                  # poisson
            mu = np.exp(eta)
            w = np.clip(mu, 1e-12, None)
            z = eta + (y - mu) / np.clip(mu, 1e-12, None)
        A = Xv.T @ (Xv * w[:, None]) + lam * np.diag(pen)
        b = Xv.T @ (w * z)
        try:
            new = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            new = np.linalg.lstsq(A, b, rcond=None)[0]
        if not np.isfinite(new).all():
            return dict(ok=False, reason="non_finite_params", n_iter=it)
        step = float(np.max(np.abs(new - beta)))
        beta = new
        if step < tol:
            converged = True
            break
    eta = np.clip(Xv @ beta, -30.0, 30.0)
    if family == "binomial":
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-10, None)
        llf = float(np.sum(y * np.log(np.clip(mu, 1e-300, None))
                           + (1 - y) * np.log(np.clip(1 - mu, 1e-300, None))))
        dev = float(-2.0 * llf)
    elif family == "nb":
        mu = np.exp(eta)
        Vv = mu + alpha * mu ** 2
        w = np.clip(mu ** 2 / Vv, 1e-12, None)
        dev = nb2_deviance(y, mu, alpha)
        llf = -nb2_nll(y, mu, alpha)
    else:
        mu = np.exp(eta)
        w = np.clip(mu, 1e-12, None)
        dev = float(2.0 * np.sum(
            np.where(y > 0, y * np.log(np.clip(y, 1e-300, None) / mu), 0.0) - (y - mu)))
        llf = float(np.sum(y * np.log(np.clip(mu, 1e-300, None)) - mu))
    A_all = Xv.T @ (Xv * w[:, None]) + lam * np.diag(pen)
    try:
        Ainv = np.linalg.inv(A_all)
    except np.linalg.LinAlgError:
        Ainv = np.linalg.pinv(A_all)
    if not (np.isfinite(beta).all() and np.isfinite(Ainv).all()):
        return dict(ok=False, reason="non_finite_cov", n_iter=it)
    llf_pen = llf - 0.5 * lam * float(beta @ (pen * beta))
    return dict(ok=True, params=pd.Series(beta, index=list(X.columns)),
                cov=Ainv, converged=bool(converged), n_iter=int(it),
                fittedvalues=mu, deviance=float(dev), llf=float(llf),
                llf_penalized=float(llf_pen), alpha=float(alpha), family=family,
                penalty_diag=pen, lam=float(lam),
                cov_kind=("penalized_hessian" if lam > 0 else "model_hessian"))


def ridge_penalty_diag(columns: list[str], lam_scale: float = 1.0) -> np.ndarray:
    return np.array([lam_scale if "__h" in c else 0.0 for c in columns], float)
