"""Additional robustness checks:
1. Horizon x signed-distance (h, d) disaggregation of pre-peak forecasts.
2. Calibrated null simulation for offline peak-selection conditioning bias.
3. Population-normalised (per 100k) WIS and log-WIS robustness across arms and gate LOSO.

Outputs: out/robustness_extra.json
"""
import json
import numpy as np
import pandas as pd

from paths import P
from events import build_events
from causal_aci import QC, run as run_aci, wis_vec, logwis_vec

REV = P('out/rev.pkl')
TRUTH = P('hub/target-data/target-hospital-admissions.csv')
LOCS = P('hub/auxiliary-data/locations.csv')
OUT = P('out/robustness_extra.json')


def hd_disaggregation(e):
    pk = e[e.ph4 == 'turn_peak'].copy()
    pk['d_signed'] = ((pd.to_datetime(pk.target_end_date) - pd.to_datetime(pk.event_date)).dt.days / 7.0).round().astype(int)
    pk['r'] = np.log1p(pk.y) - pk.med_log

    cells = []
    for (h, d_s), g in pk.groupby(['horizon', 'd_signed']):
        cells.append({
            'horizon': int(h),
            'd_signed': int(d_s),
            'n': int(len(g)),
            'raw_cov': float(g.orig_cov95.mean()),
            'above_upper': float((g.y > g.q975).mean()),
            'raw_wis': float(g.orig_wis.mean()),
            'corr_cov': float(g.logshift_cov95.mean()),
            'corr_wis': float(g.logshift_wis.mean()),
            'median_b56': float(g.b56.median()),
            'median_r': float(g.r.median()),
        })

    # Fixed d = 0 (exact peak week) across horizons h = 1, 2, 3
    d0 = [c for c in cells if c['d_signed'] == 0]
    # Strict pre-peak excluding d = +1
    strict = pk[pk.d_signed <= 0]
    strict_res = {
        'n': int(len(strict)),
        'raw_cov': float(strict.orig_cov95.mean()),
        'above_upper': float((strict.y > strict.q975).mean()),
        'below_lower': float((strict.y < strict.q025).mean()),
        'raw_wis': float(strict.orig_wis.mean()),
        'corr_cov': float(strict.logshift_cov95.mean()),
        'corr_wis': float(strict.logshift_wis.mean()),
    }
    return {'cells': cells, 'fixed_d0': d0, 'strict_d_le_0': strict_res}


def calibrated_peak_null(e, truth, n_sim=100, seed=20261214):
    """Calibrated null baseline with exact 95% marginal coverage on empirical trajectories."""
    tr = truth[(truth.location != 'US')].copy()
    tr['date'] = pd.to_datetime(tr['date'])
    tr = tr.sort_values(['location', 'date'])
    tr['season'] = tr.date.dt.year.where(tr.date.dt.month >= 8, tr.date.dt.year - 1)
    tr = tr[tr.season.isin([2023, 2024, 2025])].copy()

    # Estimate empirical log-scale forecast standard deviation from stable ensemble 90% log-width
    st = e[e.ph4 == 'stable']
    wlog90 = np.log1p(st.q95.to_numpy(float)) - np.log1p(st.q05.to_numpy(float))
    sigma = float(np.median(wlog90) / (2.0 * 1.6448536))

    # Smoothed latent trajectories per (location, season)
    tr['mu'] = tr.groupby(['location', 'season'])['value'].transform(
        lambda s: s.rolling(3, center=True, min_periods=2).mean()
    )
    ref_pairs = e[['reference_date', 'target_end_date', 'location', 'horizon']].drop_duplicates().copy()
    ref_pairs['reference_date'] = pd.to_datetime(ref_pairs['reference_date'])
    ref_pairs['target_end_date'] = pd.to_datetime(ref_pairs['target_end_date'])

    rng = np.random.default_rng(seed)
    z95 = 1.959963984540054
    turn_covs, turn_above, turn_below, post_covs, stable_covs = [], [], [], [], []

    base_tr = tr[['date', 'location', 'season', 'mu']].reset_index(drop=True)
    for _ in range(n_sim):
        eps = rng.normal(0.0, sigma, size=len(base_tr))
        y_sim = np.expm1(np.maximum(0.0, np.log1p(base_tr['mu'].to_numpy()) + eps))
        sim_df = base_tr[['date', 'location']].copy()
        sim_df['value'] = y_sim
        ev = build_events(sim_df, prominence=0.20, distance=4)
        ev['season'] = ev['season'].astype(int)

        # Merge simulated truth onto ensemble target schedule
        sim_truth_map = sim_df.assign(
            mu_log=np.log1p(base_tr['mu'].to_numpy()),
            y_sim=y_sim
        )[['date', 'location', 'mu_log', 'y_sim']].rename(columns={'date': 'target_end_date'})

        m = ref_pairs.merge(sim_truth_map, on=['target_end_date', 'location'], how='inner')
        m['season'] = m.target_end_date.dt.year.where(m.target_end_date.dt.month >= 8, m.target_end_date.dt.year - 1)
        m = m.merge(ev[['location', 'season', 'event_date', 'type']], on=['location', 'season'], how='inner')
        m['dist'] = (m.target_end_date - m.event_date).dt.days.abs() / 7.0
        key = ['reference_date', 'target_end_date', 'location', 'horizon']
        m = m.sort_values(key + ['dist', 'type'], kind='stable').drop_duplicates(key, keep='first')

        lead = (m.event_date - m.reference_date).dt.days
        te = (m.target_end_date - m.event_date).dt.days
        re = (m.reference_date - m.event_date).dt.days
        is_turn_pk = (m.dist <= 1) & (lead >= 7) & (m.type == 'peak')
        is_post_pk = (~is_turn_pk) & (m.type == 'peak') & (te > 0) & (te <= 21) & (re >= -7)
        is_stable = (~is_turn_pk) & (~is_post_pk) & (m.dist >= 4)

        lo = np.expm1(np.maximum(0.0, m.mu_log.to_numpy() - z95 * sigma))
        hi = np.expm1(m.mu_log.to_numpy() + z95 * sigma)
        yv = m.y_sim.to_numpy()
        cov = (lo <= yv) & (yv <= hi)
        abv = yv > hi
        blw = yv < lo

        if is_turn_pk.any():
            turn_covs.append(float(cov[is_turn_pk].mean()))
            turn_above.append(float(abv[is_turn_pk].mean()))
            turn_below.append(float(blw[is_turn_pk].mean()))
        if is_post_pk.any():
            post_covs.append(float(cov[is_post_pk].mean()))
        if is_stable.any():
            stable_covs.append(float(cov[is_stable].mean()))

    return {
        'n_sim': n_sim,
        'sigma_log': sigma,
        'turn_peak_cov_mean': float(np.mean(turn_covs)),
        'turn_peak_cov_sd': float(np.std(turn_covs)),
        'turn_peak_above_mean': float(np.mean(turn_above)),
        'turn_peak_below_mean': float(np.mean(turn_below)),
        'post_peak_cov_mean': float(np.mean(post_covs)),
        'stable_cov_mean': float(np.mean(stable_covs)),
    }


def scale_free_robustness(e, truth, locs):
    e = e.copy()
    e['reference_date'] = pd.to_datetime(e['reference_date'])
    e = e.sort_values(['reference_date', 'location', 'horizon']).reset_index(drop=True)
    pop_map = {str(r.location): float(r.population) for r in locs.itertuples(index=False)}
    pops = np.array([pop_map[str(loc)] for loc in e.location], float)
    per100k_factor = 100000.0 / pops

    Q0 = e[QC].to_numpy(float)
    Y = e['y'].to_numpy(float)
    m = e['median'].to_numpy(float)
    b = e['b56'].to_numpy(float)
    dl = e['d56'].to_numpy(float)

    arms = {
        'orig': Q0,
        'fixed_add': np.clip(Q0 + dl[:, None], 0, None),
        'logshift': np.expm1(np.log1p(Q0) + b[:, None]),
        'aci_scalar_0.3': run_aci(e, 'scalar', 0.30),
        'aci_quant_0.3': run_aci(e, 'quant', 0.30),
        'aci_add_quant_0.3': run_aci(e, 'add_quant', 0.30),
    }

    summary = {}
    for k, Q in arms.items():
        w, c = wis_vec(Q, Y)
        lw = logwis_vec(Q, Y)
        pw = w * per100k_factor
        entry = {
            'all': {'wis': float(w.mean()), 'per100k_wis': float(pw.mean()), 'lwis': float(lw.mean()), 'cov': float(c.mean())}
        }
        for ph in ['turn_peak', 'post_peak', 'stable']:
            msk = (e.ph4 == ph).to_numpy()
            entry[ph] = {
                'wis': float(w[msk].mean()),
                'per100k_wis': float(pw[msk].mean()),
                'lwis': float(lw[msk].mean()),
                'cov': float(c[msk].mean()),
            }
        summary[k] = entry

    # Causal lag-1 growth gate LOSO under count WIS, per-100k WIS, and log WIS
    tr = truth.copy()
    tr['date'] = pd.to_datetime(tr['date'])
    tr['location'] = tr['location'].astype(str)
    tr = tr[['date', 'location', 'value']].drop_duplicates(['date', 'location']).sort_values(['location', 'date'])
    tr['l'] = np.log1p(tr['value'])
    tr['g_raw'] = tr.groupby('location')['l'].diff()
    tr['g0'] = tr.groupby('location')['g_raw'].shift(1)
    e = e.merge(tr[['date', 'location', 'g0']], left_on=['reference_date', 'location'], right_on=['date', 'location'], how='left')

    w0, _ = wis_vec(arms['orig'], Y)
    ws, _ = wis_vec(arms['logshift'], Y)
    lw0 = logwis_vec(arms['orig'], Y)
    lws = logwis_vec(arms['logshift'], Y)
    pw0 = w0 * per100k_factor
    pws = ws * per100k_factor

    taus = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    gate_scale_free = {}
    for metric_name, v0, vs in [('count_wis', w0, ws), ('per100k_wis', pw0, pws), ('log_wis', lw0, lws)]:
        loso = {}
        for s in sorted(e.season.unique()):
            mtr = (e.season != s).to_numpy()
            mte = (e.season == s).to_numpy()
            t_star = min(taus, key=lambda t: np.where((e.g0 > t).to_numpy()[mtr], vs[mtr], v0[mtr]).mean())
            vg = np.where((e.g0 > t_star).to_numpy()[mte], vs[mte], v0[mte])
            loso[str(int(s))] = {
                'tau_star': float(t_star),
                'orig': float(v0[mte].mean()),
                'gated': float(vg.mean()),
                'delta': float((vg - v0[mte]).mean()),
            }
        gate_scale_free[metric_name] = loso

    return {'n_locs': len(set(e.location)), 'arms': summary, 'gate_loso_by_metric': gate_scale_free}


def main():
    d = pd.read_pickle(REV)
    e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
    truth = pd.read_csv(TRUTH)
    truth['location'] = truth['location'].astype(str)
    locs = pd.read_csv(LOCS)

    R = {
        'hd_disaggregation': hd_disaggregation(e),
        'calibrated_peak_null': calibrated_peak_null(e, truth),
        'scale_free_robustness': scale_free_robustness(e, truth, locs),
    }
    json.dump(R, open(OUT, 'w'), indent=1)
    print('saved', OUT)
    print('HD fixed d=0:', R['hd_disaggregation']['fixed_d0'])
    print('HD strict d<=0:', R['hd_disaggregation']['strict_d_le_0'])
    print('Calibrated peak null:', R['calibrated_peak_null'])
    print('Scale-free LOSO:', R['scale_free_robustness']['gate_loso_by_metric'])


if __name__ == '__main__':
    main()
