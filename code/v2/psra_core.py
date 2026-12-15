"""Authoritative core implementation for Phase-Aware Seasonal Residual Allocation (PSRA).

Key design guarantees:
1. Circular ISO calendar-week distance (handles Dec W50-53 <-> Jan W1-3 wraparound).
2. Unified sharpness-preserving operator `apply_floor_log`: keeps median m and log 95%
   width W = log1p(u) - log1p(l) exact by reflecting any deficit below 0 to the upper tail.
3. Exact empirical fixed-width log-WIS minimizer (primary `exact_wis`) alongside
   closed-form 95% quantile-ratio plug-in (`qratio`).
4. Causal origin-observable shift safeguards (`level_guard`, `cov_guard`) and member-model
   relative-width ceiling guard (`W <= w_max`).
5. Same-panel baseline recalibrators (Rumack seasonal/global PIT, Rolling causal PIT,
   Separate-tail CQR, PID scorecaster).
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import revlib as r  # noqa: E402
from revlib import LEV  # noqa: E402


LAM_GRID = np.linspace(0.30, 0.70, 41)


def add_calendar_and_residuals(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Attach ISO calendar week and log residual r_log = log1p(y) - log1p(median)."""
    Q0 = df[r.QC].to_numpy(float)
    y = df['y'].to_numpy(float)
    out = df.copy()
    out['week'] = pd.to_datetime(out['reference_date']).dt.isocalendar().week.astype(int)
    out['rlog'] = np.log1p(y) - np.log1p(Q0[:, 11])
    return out, Q0, y


def circular_week_mask(source_weeks: np.ndarray, target_week: int, k: int, period: int = 52) -> np.ndarray:
    """Boolean mask for circular week distance min(|dw|, period - |dw|) <= k (maps ISO W53 -> W52)."""
    tw = min(int(target_week), period)
    sw = np.minimum(source_weeks, period)
    diff = np.abs(sw - tw)
    return np.minimum(diff, period - diff) <= int(k)


def apply_floor_log(Q: np.ndarray, lam: np.ndarray | float) -> np.ndarray:
    """Keep median and exact 95% log width W by reflecting negative lower-bound deficit upward."""
    lam = np.asarray(lam, float)
    L = np.log1p(np.maximum(Q, 0.0))
    med = L[:, 11]
    lo = L[:, 1]
    hi = L[:, 21]
    W = hi - lo
    new_lo = np.maximum(0.0, med - lam * W)
    low = med - new_lo
    up = W - low
    den_lo = np.maximum(med - lo, 1e-9)
    den_hi = np.maximum(hi - med, 1e-9)
    out = L.copy()
    out[:, :11] = med[:, None] - (med[:, None] - L[:, :11]) * (low / den_lo)[:, None]
    out[:, 12:] = med[:, None] + (L[:, 12:] - med[:, None]) * (up / den_hi)[:, None]
    return np.maximum.accumulate(np.clip(np.expm1(out), 0.0, 1e6), axis=1)


def reallocate_nofloor(Q: np.ndarray, lam: np.ndarray | float) -> np.ndarray:
    """Naive reallocation without upper reflection when lower bound clips at 0 (sensitivity variant)."""
    lam = np.asarray(lam, float)
    L = np.log1p(np.maximum(Q, 0.0))
    med = L[:, 11]
    lo = L[:, 1]
    hi = L[:, 21]
    W = hi - lo
    den_lo = np.maximum(med - lo, 1e-9)
    den_hi = np.maximum(hi - med, 1e-9)
    out = L.copy()
    out[:, :11] = med[:, None] - (med[:, None] - L[:, :11]) * (lam * W / den_lo)[:, None]
    out[:, 12:] = med[:, None] + (L[:, 12:] - med[:, None]) * ((1.0 - lam) * W / den_hi)[:, None]
    return np.maximum.accumulate(np.clip(np.expm1(out), 0.0, 1e6), axis=1)


def _fast_lwis_mean(L: np.ndarray, yl: np.ndarray, lam_grid: np.ndarray) -> float:
    """Find grid minimizer of mean fixed-width log-WIS over lam_grid for pre-logged rows L, yl."""
    med = L[:, 11]
    lo95 = L[:, 1]
    hi95 = L[:, 21]
    W = hi95 - lo95
    den_lo = np.maximum(med - lo95, 1e-9)
    den_hi = np.maximum(hi95 - med, 1e-9)
    lev_lo = LEV[:11][None, :]
    med_err = 0.5 * np.abs(yl - med)
    best_lam, best_score = 0.5, float('inf')
    for lam in lam_grid:
        new_lo = np.maximum(0.0, med - lam * W)
        low = med - new_lo
        up = W - low
        L_lo = med[:, None] - (med[:, None] - L[:, :11]) * (low / den_lo)[:, None]
        L_hi = med[:, None] + (L[:, 12:][:, ::-1] - med[:, None]) * (up / den_hi)[:, None]
        pen = np.maximum(L_lo - yl[:, None], 0.0).sum(1) + np.maximum(yl[:, None] - L_hi, 0.0).sum(1)
        wis = (med_err + (lev_lo * (L_hi - L_lo)).sum(1) + pen) / 11.5
        sc = float(wis.mean())
        if sc < best_score - 1e-12:
            best_score, best_lam = sc, float(lam)
    return best_lam


def build_lambda_table(
    source: pd.DataFrame,
    estimator: str = 'exact_wis',
    k: int = 3,
    min_n: int = 100,
    horizons: tuple[int, ...] = (0, 1, 2, 3),
    test_seasons: tuple[int, ...] = (2023, 2024, 2025, 2026),
    chronological: bool = False,
) -> dict[tuple[int, int, int], float]:
    """Build (test_season, horizon, calendar_week) -> lambda lookup table using circular distance.

    When `chronological=True`, calibration for season `ts` uses strictly earlier seasons (`season < ts`),
    falling back to `0.5` if no prior seasons exist.
    """
    out: dict[tuple[int, int, int], float] = {}
    for ts in test_seasons:
        if chronological:
            src = source[source['season'] < ts]
        else:
            src = source if ts == 2026 else source[source['season'] != ts]
        for h in horizons:
            sh = src[src['horizon'] == h]
            if len(sh) == 0:
                for w in range(1, 54):
                    out[(int(ts), int(h), int(w))] = 0.5
                continue
            sw = sh['week'].to_numpy(int)
            for w in range(1, 54):
                mask = circular_week_mask(sw, w, k)
                sub = sh.loc[mask]
                rr = sub['rlog'].to_numpy(float)
                ok = np.isfinite(rr)
                rr = rr[ok]
                if len(rr) < min_n:
                    out[(int(ts), int(h), int(w))] = 0.5
                    continue
                if estimator == 'qratio':
                    qlo, qhi = np.quantile(rr, [0.025, 0.975])
                    width = qhi - qlo
                    lam = float(np.clip((0.0 - qlo) / width, 0.3, 0.7)) if width > 1e-8 else 0.5
                    out[(int(ts), int(h), int(w))] = lam
                elif estimator == 'exact_wis':
                    Lsub = np.log1p(np.maximum(sub[r.QC].to_numpy(float)[ok], 0.0))
                    ylsub = np.log1p(sub['y'].to_numpy(float)[ok])
                    out[(int(ts), int(h), int(w))] = _fast_lwis_mean(Lsub, ylsub, LAM_GRID)
                else:
                    raise ValueError(f'Unknown estimator: {estimator}')
    return out


def compute_psra_lambda(
    df: pd.DataFrame,
    tab: dict[tuple[int, int, int], float],
    lambda_down: float = 0.7,
    ed_col: str = 'ged0',
    use_ed_switch: bool = True,
) -> np.ndarray:
    """Resolve PSRA lambda vector from seasonal table and causal ED decline switch."""
    lam = np.array(
        [tab.get((int(s), int(h), int(w)), 0.5) for s, h, w in zip(df['season'], df['horizon'], df['week'])],
        dtype=float,
    )
    if use_ed_switch and ed_col in df.columns:
        ed = df[ed_col].to_numpy(float)
        lam = np.where(np.isfinite(ed) & (ed < 0.0), float(lambda_down), lam)
    return lam


def apply_psra(
    df: pd.DataFrame,
    Q0: np.ndarray,
    tab: dict[tuple[int, int, int], float],
    lambda_down: float = 0.7,
    ed_col: str = 'ged0',
    use_ed_switch: bool = True,
    use_floor: bool = True,
    w_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply PSRA and optionally revert rows exceeding relative-width ceiling w_max."""
    lam = compute_psra_lambda(df, tab, lambda_down=lambda_down, ed_col=ed_col, use_ed_switch=use_ed_switch)
    Q = apply_floor_log(Q0, lam) if use_floor else reallocate_nofloor(Q0, lam)
    if w_max is not None:
        L0 = np.log1p(np.maximum(Q0, 0.0))
        W = L0[:, 21] - L0[:, 1]
        wide = W > float(w_max)
        Q = np.where(wide[:, None], Q0, Q)
    return Q, lam


# ------------------------------------------------------------------------------ Causal Shift Safeguards
def attach_lagged_us_hosp(df: pd.DataFrame, hosp_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly 7-day lagged US hospital admissions available at forecast origin."""
    hu = hosp_df[hosp_df['location'] == 'US'].sort_values('date').copy()
    hu['reference_date'] = pd.to_datetime(hu['date']) + pd.Timedelta(days=7)
    hu = hu.rename(columns={'value': 'us_hosp_lag1'})[['reference_date', 'us_hosp_lag1']].drop_duplicates('reference_date')
    out = df.copy()
    if 'us_hosp_lag1' in out.columns:
        out = out.drop(columns=['us_hosp_lag1'])
    out = out.merge(hu, on='reference_date', how='left')
    return out


def level_shift_guard(
    df: pd.DataFrame,
    cal_df: pd.DataFrame,
    mult: float = 1.5,
    k: int = 3,
    chronological: bool = False,
) -> np.ndarray:
    """Return boolean revert mask where lagged US admissions > mult * calibration-window max."""
    us_ref: dict[tuple[int, int], float] = {}
    for ts in sorted(df['season'].astype(int).unique()):
        src = cal_df[cal_df['season'] < ts] if chronological else (
            cal_df if ts == 2026 else cal_df[cal_df['season'] != ts]
        )
        src_u = src[['reference_date', 'week', 'us_hosp_lag1']].drop_duplicates()
        sw = src_u['week'].to_numpy(int)
        for w in range(1, 54):
            vals = src_u.loc[circular_week_mask(sw, w, k), 'us_hosp_lag1'].dropna().to_numpy(float)
            us_ref[(int(ts), int(w))] = float(np.max(vals)) if len(vals) else float('nan')

    rev = np.zeros(len(df), dtype=bool)
    for i, (ts, w, uval) in enumerate(zip(df['season'], df['week'], df['us_hosp_lag1'])):
        mval = us_ref.get((int(ts), int(w)), float('nan'))
        if np.isfinite(uval) and np.isfinite(mval) and uval > mult * mval:
            rev[i] = True
    return rev


def recent_cov_guard(
    df: pd.DataFrame,
    Q0: np.ndarray,
    y: np.ndarray,
    thresh: float = 0.97,
    lookback_days: int = 28,
    min_n: int = 100,
) -> np.ndarray:
    """Return boolean revert mask where trailing observed 95% coverage >= thresh (target_end_date <= rd - 7d)."""
    cov = r.score_rows(Q0, y)['cov']
    ref_d = pd.to_datetime(df['reference_date']).values.astype('datetime64[D]').astype(np.int64)
    tgt_d = pd.to_datetime(df['target_end_date']).values.astype('datetime64[D]').astype(np.int64)
    seas = df['season'].to_numpy(int)
    rev = np.zeros(len(df), dtype=bool)
    for s_val in np.unique(seas):
        sm = seas == s_val
        for rd in np.unique(ref_d[sm]):
            obs = sm & (tgt_d <= rd - 7) & (tgt_d >= rd - 7 - lookback_days)
            if obs.sum() >= min_n and cov[obs].mean() >= thresh:
                rev[sm & (ref_d == rd)] = True
    return rev


# ------------------------------------------------------------------------------ Same-Panel Baselines
def compute_pit(Q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Piecewise-linear Probability Integral Transform (PIT) from 23 forecast quantiles."""
    n = len(y)
    pit = np.empty(n, dtype=float)
    for i in range(n):
        qi = Q[i]
        yi = y[i]
        if yi <= qi[0]:
            pit[i] = LEV[0] * (yi / max(qi[0], 1e-9)) if qi[0] > 0 else 0.0
        elif yi >= qi[-1]:
            pit[i] = 1.0
        else:
            pit[i] = float(np.interp(yi, qi, LEV))
    return pit


def _apply_pit(Q: np.ndarray, pit_train: np.ndarray) -> np.ndarray:
    q_levels = np.quantile(pit_train, LEV)
    out = np.empty_like(Q)
    for i in range(len(Q)):
        out[i] = np.interp(q_levels, LEV, Q[i])
    return np.maximum.accumulate(np.clip(out, 0.0, 1e6), axis=1)


def run_rumack_pit(df: pd.DataFrame, Q0: np.ndarray, y: np.ndarray, k: int | None = 3, min_n: int = 100) -> np.ndarray:
    """Rumack et al. (2022) nonparametric PIT recalibration (seasonal w+/-k or global per-horizon, LOSO)."""
    pit = compute_pit(Q0, y)
    out = Q0.copy()
    seasons = sorted(df['season'].astype(int).unique())
    for ts in seasons:
        src_mask = (df['season'] != ts) if len(seasons) > 1 else np.ones(len(df), dtype=bool)
        for h in (0, 1, 2, 3):
            sh_mask = src_mask & (df['horizon'] == h)
            if k is None:
                tr = pit[sh_mask.to_numpy()] if hasattr(sh_mask, 'to_numpy') else pit[sh_mask]
                idx = df.index[(df['season'] == ts) & (df['horizon'] == h)].to_numpy()
                if len(tr) >= min_n:
                    out[idx] = _apply_pit(Q0[idx], tr)
            else:
                sh_w = df.loc[sh_mask, 'week'].to_numpy(int)
                sh_p = pit[sh_mask.to_numpy() if hasattr(sh_mask, 'to_numpy') else sh_mask]
                test_h = df[(df['season'] == ts) & (df['horizon'] == h)]
                for w in test_h['week'].unique():
                    tr = sh_p[circular_week_mask(sh_w, int(w), k)]
                    idx = test_h.index[test_h['week'] == w].to_numpy()
                    if len(tr) >= min_n:
                        out[idx] = _apply_pit(Q0[idx], tr)
    return out


def run_rolling_pit(df: pd.DataFrame, Q0: np.ndarray, y: np.ndarray, window_days: int = 28, min_n: int = 100) -> np.ndarray:
    """Strictly causal trailing-window PIT recalibration per season and horizon."""
    pit = compute_pit(Q0, y)
    out = Q0.copy()
    ref_d = pd.to_datetime(df['reference_date']).values.astype('datetime64[D]').astype(np.int64)
    tgt_d = pd.to_datetime(df['target_end_date']).values.astype('datetime64[D]').astype(np.int64)
    seas = df['season'].to_numpy(int)
    hs = df['horizon'].to_numpy(int)
    for s_val in np.unique(seas):
        for h in (0, 1, 2, 3):
            sh = (seas == s_val) & (hs == h)
            for rd in np.unique(ref_d[sh]):
                obs = sh & (tgt_d <= rd - 7) & (tgt_d >= rd - 7 - window_days)
                if obs.sum() >= min_n:
                    idx = np.flatnonzero(sh & (ref_d == rd))
                    out[idx] = _apply_pit(Q0[idx], pit[obs])
    return out


def run_cqr_tails(df: pd.DataFrame, Q0: np.ndarray, y: np.ndarray, window_days: int = 28, min_n: int = 100) -> np.ndarray:
    """Causal separate-tail conformal quantile recalibration on log scale (additive residual shifts)."""
    L0 = np.log1p(np.maximum(Q0, 0.0))
    yl = np.log1p(y)
    out = L0.copy()
    ref_d = pd.to_datetime(df['reference_date']).values.astype('datetime64[D]').astype(np.int64)
    tgt_d = pd.to_datetime(df['target_end_date']).values.astype('datetime64[D]').astype(np.int64)
    seas = df['season'].to_numpy(int)
    hs = df['horizon'].to_numpy(int)
    for s_val in np.unique(seas):
        for h in (0, 1, 2, 3):
            sh = (seas == s_val) & (hs == h)
            for rd in np.unique(ref_d[sh]):
                obs = sh & (tgt_d <= rd - 7) & (tgt_d >= rd - 7 - window_days)
                if obs.sum() < min_n:
                    continue
                idx = np.flatnonzero(sh & (ref_d == rd))
                # Separate signed residual quantiles at each tau on trailing window
                for j, tau in enumerate(LEV):
                    if j == 11:
                        continue
                    res = yl[obs] - L0[obs, j]
                    adj = float(np.quantile(res, tau))
                    out[idx, j] = L0[idx, j] + np.clip(adj, -1.5, 1.5)
    return np.maximum.accumulate(np.clip(np.expm1(out), 0.0, 1e6), axis=1)


def run_pid_scorecaster(df: pd.DataFrame, Q0: np.ndarray, y: np.ndarray, lr: float = 0.05) -> np.ndarray:
    """Causal per-horizon asymmetric online quantile tracker (adaptive scorecaster proxy on log scale)."""
    L0 = np.log1p(np.maximum(Q0, 0.0))
    yl = np.log1p(y)
    out = L0.copy()
    ref_d = pd.to_datetime(df['reference_date']).values.astype('datetime64[D]').astype(np.int64)
    tgt_d = pd.to_datetime(df['target_end_date']).values.astype('datetime64[D]').astype(np.int64)
    seas = df['season'].to_numpy(int)
    hs = df['horizon'].to_numpy(int)
    for s_val in np.unique(seas):
        for h in (0, 1, 2, 3):
            sh = (seas == s_val) & (hs == h)
            theta = np.zeros(23, dtype=float)
            pending: list[tuple[int, np.ndarray]] = []
            for rd in sorted(np.unique(ref_d[sh])):
                # Apply matured targets (target_end_date <= rd - 7)
                still = []
                for td, row_idx in pending:
                    if td <= rd - 7:
                        # Batch update from matured origin using pinball subgradient
                        q_issued = L0[row_idx] + theta[None, :]
                        grad = (q_issued > yl[row_idx, None]).astype(float) - LEV[None, :]
                        theta = np.clip(theta - lr * grad.mean(0), -1.5, 1.5)
                    else:
                        still.append((td, row_idx))
                pending = still
                idx = np.flatnonzero(sh & (ref_d == rd))
                out[idx] = L0[idx] + theta[None, :]
                for td_val in np.unique(tgt_d[idx]):
                    pending.append((int(td_val), idx[tgt_d[idx] == td_val]))
    return np.maximum.accumulate(np.clip(np.expm1(out), 0.0, 1e6), axis=1)
