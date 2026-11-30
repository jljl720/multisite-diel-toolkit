"""Design matrices and response-scale reference curves."""

import numpy as np
import pandas as pd

import model_math as C

MAIN_DIEL_ORDER = 4
MAIN_ANNUAL_ORDER = 2
MAIN_STATION_PHASE = True
MAIN_RIDGE_LAMBDA = 200.0


def diel_means(d: pd.DataFrame, diel_order: int, solar: bool = False) -> pd.DataFrame:
    t = d["hfs_phase" if solar else "time_of_day"].to_numpy(float)
    H = pd.DataFrame(C.diel_terms(t, diel_order), index=d.index)
    means = H.groupby(d["site_id_std"].astype(str)).mean()
    means.attrs['season_levels'] = sorted(d['season'].unique()) if 'season' in d else []
    return means


def annual_means(d: pd.DataFrame, annual_order: int) -> pd.DataFrame:
    A = pd.DataFrame(C.annual_terms(d["day_of_year"].to_numpy(float), annual_order),
                     index=d.index)
    return A.groupby(d["site_id_std"].astype(str)).mean()


def normalize_annual_columns(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for c in out.columns:
        s = out[c].std(ddof=0)
        if s > 0:
            out[c] = out[c] / s
    return out


def build_design(d: pd.DataFrame, diel_order: int = MAIN_DIEL_ORDER,
                 annual_order: int = MAIN_ANNUAL_ORDER,
                 station_phase: bool = MAIN_STATION_PHASE,
                 solar: bool = False,
                 means: pd.DataFrame | None = None,
                 season_dummies: bool = False,
                 site_fe: bool = True,
                 annual_means_: pd.DataFrame | None = None) -> pd.DataFrame:
    d = d.reset_index(drop=True)
    t = d["hfs_phase" if solar else "time_of_day"].to_numpy(float)
    H = pd.DataFrame(C.diel_terms(t, diel_order), index=d.index)
    if means is not None:
        site = d["site_id_std"].astype(str)
        for c in H.columns:
            H[c] = H[c].to_numpy(float) - site.map(means[c]).fillna(0.0).to_numpy(float)
    X = pd.DataFrame({"const": np.ones(len(d))}, index=d.index)
    X = pd.concat([X, H], axis=1)
    if annual_order > 0:
        A = pd.DataFrame(C.annual_terms(d["day_of_year"].to_numpy(float), annual_order),
                         index=d.index)
        if annual_means_ is not None:
            site = d["site_id_std"].astype(str)
            for c in A.columns:
                A[c] = A[c].to_numpy(float) - site.map(annual_means_[c]).fillna(0.0).to_numpy(float)
        X = pd.concat([X, A], axis=1)
    if season_dummies:
        seasons = d['season']
        if means is not None and means.attrs.get('season_levels'):
            seasons = pd.Series(pd.Categorical(seasons,categories=means.attrs['season_levels']),index=d.index)
        X = pd.concat([X, pd.get_dummies(seasons, prefix="se", drop_first=True,
                                         dtype=float)], axis=1)
    sd = None
    if site_fe:
        site_values = d["site_id_std"]
        if means is not None:
            site_values = pd.Series(pd.Categorical(site_values, categories=sorted(means.index)), index=d.index)
        sd = pd.get_dummies(site_values, prefix="s", drop_first=True, dtype=float)
        X = pd.concat([X, sd], axis=1)
    if station_phase:
        if sd is None:
            raise ValueError("station_phase=True requires site_fe=True")
        add = {}
        for c in sd.columns:
            for k in range(1, diel_order + 1):
                add[f"{c}__h{k}s"] = sd[c].to_numpy(float) * H[f"h{k}s"].to_numpy(float)
                add[f"{c}__h{k}c"] = sd[c].to_numpy(float) * H[f"h{k}c"].to_numpy(float)
        X = pd.concat([X, pd.DataFrame(add, index=d.index)], axis=1)
    return X.astype(float)


def fit_spec(d: pd.DataFrame, spec: dict, means: pd.DataFrame | None = None,
             alpha: float = 1.0, response: str = "candidate_label_richness",
             site_ridge: float = 0.0, annual_means_: pd.DataFrame | None = None,
             family: str = "nb", solver_tol: float = 1e-10) -> dict:
    d = d.reset_index(drop=True)
    X = build_design(d, diel_order=spec["diel"], annual_order=spec["annual"],
                     station_phase=spec["station"], solar=spec.get("solar", False),
                     means=means, season_dummies=spec.get("season_dummies", False),
                     site_fe=spec.get("site_fe", True), annual_means_=annual_means_)
    pen = C.ridge_penalty_diag(list(X.columns))
    if site_ridge > 0:
        for j, c in enumerate(X.columns):
            if (c.startswith(("s_", "a", "h")) and c != "const") or "__h" in c:
                pen[j] = max(pen[j], 1.0)
    lam = max(spec.get("lam", 0.0) if spec["station"] else 0.0, float(site_ridge))
    pen_scale = spec.get("pen_scale", 1.0)
    f = C.penalized_glm(d[response].to_numpy(float), X, pen * pen_scale, alpha=alpha, lam=lam,
                        family=family, tol=solver_tol)
    f["X"] = X
    f["columns"] = list(X.columns)
    f["site_ridge"] = float(site_ridge)
    return f


def curve_basis_fixed(columns: list[str], spec: dict, d_ref: pd.DataFrame,
                      grid: np.ndarray, weight: str = "equal_site_season"):
    sites = sorted(d_ref["site_id_std"].unique())
    seasons = sorted(d_ref["season"].unique())
    idx = {c: i for i, c in enumerate(columns)}
    K = len(columns)
    n_comp = len(seasons) if weight == "equal_site_season" else 1
    wt = 1.0 / n_comp
    n_site_row = len(sites) * n_comp
    branch = np.zeros((n_site_row, K))
    for si, site in enumerate(sites):
        g = d_ref[d_ref.site_id_std == site]
        if weight == "equal_site_season":
            doys = [(float(g.loc[g["season"] == s, "day_of_year"].mean())
                     if (g["season"] == s).any() else float(g["day_of_year"].mean()))
                    for s in seasons]
        else:
            doys = [float(g["day_of_year"].mean())]
        for ci, doy in enumerate(doys):
            row = branch[si * n_comp + ci]
            row[idx["const"]] = 1.0
            for k in range(1, spec["annual"] + 1):
                ang = 2.0 * np.pi * k * doy / 365.25
                row[idx[f"a{k}s"]] = np.sin(ang)
                row[idx[f"a{k}c"]] = np.cos(ang)
            if spec.get("season_dummies", False):
                for s in seasons:
                    c = f"se_{s}"
                    if c in idx:
                        row[idx[c]] = wt
            if site != sites[0] and f"s_{site}" in idx:
                row[idx[f"s_{site}"]] = 1.0
    out = np.zeros((n_site_row * len(grid), K))
    site_lab, t_lab, wl, cpos, pos_site = [], [], [], [], []
    p = 0
    for si, site in enumerate(sites):
        for gi, t in enumerate(grid):
            for ci in range(n_comp):
                row = out[p]
                row += branch[si * n_comp + ci]
                for k in range(1, spec["diel"] + 1):
                    ang = 2.0 * np.pi * k * float(t) / 24.0
                    hs, hc = np.sin(ang), np.cos(ang)
                    row[idx[f"h{k}s"]] = hs
                    row[idx[f"h{k}c"]] = hc
                    if spec["station"] and site != sites[0]:
                        cs, cc = f"s_{site}__h{k}s", f"s_{site}__h{k}c"
                        if cs in idx:
                            row[idx[cs]] = hs
                            row[idx[cc]] = hc
                if means_needs_centering(spec):
                    for k in range(1, spec["diel"] + 1):
                        cpos.append((p, idx[f"h{k}s"], site, f"h{k}s"))
                        cpos.append((p, idx[f"h{k}c"], site, f"h{k}c"))
                        for trig in ("s", "c"):
                            inter = f"s_{site}__h{k}{trig}"
                            if inter in idx:
                                cpos.append((p, idx[inter], site, f"h{k}{trig}"))
                pos_site.append(site)
                site_lab.append(site); t_lab.append(float(t)); wl.append(wt)
                p += 1
    return out[:p], site_lab, t_lab, np.asarray(wl, float), cpos, pos_site


def means_needs_centering(spec: dict) -> bool:
    return True


def curve_basis(columns: list[str], spec: dict, d_ref: pd.DataFrame,
                means: pd.DataFrame | None, grid: np.ndarray,
                weight: str = "equal_site_season") -> tuple[np.ndarray, list, list, np.ndarray]:
    X, site_lab, t_lab, wts, cpos, _ = curve_basis_fixed(columns, spec, d_ref, grid, weight)
    if means is None or not cpos:
        return X, site_lab, t_lab, wts
    X = X.copy()
    for p, j, site, col in cpos:
        v = means[col].get(site, 0.0) if col in means.columns else 0.0
        if v:
            X[p, j] -= float(v)
    return X, site_lab, t_lab, wts


def curve_from_basis(basis: tuple, params) -> tuple[pd.DataFrame, pd.Series]:
    Xg, site_lab, t_lab, wts = basis
    lp = Xg @ np.asarray(params, float)
    pred = np.exp(np.clip(lp, -50, 50))
    cr = pd.DataFrame(dict(site_id_std=site_lab, t=t_lab, wgt=wts, pred=pred))
    per_site = (cr.assign(wp=cr.pred * cr.wgt)
                  .groupby(["site_id_std", "t"], as_index=False)[["wp", "wgt"]].sum())
    per_site["pred"] = per_site["wp"] / per_site["wgt"]
    return per_site, per_site.groupby("t")["pred"].mean()


def standardized_curve(params, columns: list[str], spec: dict, d_ref: pd.DataFrame,
                       means: pd.DataFrame | None, grid: np.ndarray,
                       weight: str = "equal_site_season") -> tuple[pd.DataFrame, pd.Series]:
    return curve_from_basis(curve_basis(columns, spec, d_ref, means, grid, weight), params)
