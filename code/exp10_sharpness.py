"""Count-scale sharpness and paired WIS comparisons on the Exp 4 common panel."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp4_selection_null import build_panel, coverage_table, scored_quantiles
from revlib import LEV, PHASES, RES, TABLE12, apply_spec, np, pd, score_rows


def symmetric(q, focal):
    """Split each added width equally up to the zero floor, preserving the median."""
    lo, hi = q[:, :11], q[:, :11:-1]
    extra = focal[:, :11:-1] - hi
    lower = np.maximum(0, lo - extra / 2)
    alt = q.copy()
    alt[:, :11] = lower
    alt[:, :11:-1] = focal[:, :11:-1] - (lo - lower)
    alt = scored_quantiles(alt)
    np.testing.assert_allclose(alt[:, :11:-1] - alt[:, :11], focal[:, :11:-1] - focal[:, :11], atol=1e-10)
    np.testing.assert_allclose(alt[:, 11], focal[:, 11], rtol=1e-14, atol=1e-12)
    return alt, (extra / 2 > lo).any(axis=1)


def components(q, y):
    lo, hi = q[:, :11], q[:, :11:-1]
    scores = score_rows(q, y)
    parts = dict(dispersion=((hi - lo) * LEV[:11]).sum(1) / 11.5,
                 penalty_above=np.maximum(y[:, None] - hi, 0).sum(1) / 11.5,
                 penalty_below=np.maximum(lo - y[:, None], 0).sum(1) / 11.5,
                 median_error=np.abs(y - q[:, 11]) / 23)
    np.testing.assert_allclose(sum(parts.values()), scores['wis'], atol=1e-10)
    return dict(**scores, **parts, width95=hi[:, 1] - lo[:, 1],
                logwidth95=np.log1p(hi[:, 1]) - np.log1p(lo[:, 1]))


def main():
    p = build_panel()
    cv = coverage_table(p.FORE, p.keep, p.SC, p.bootk, p.ek, p.phk, p.seasonk)
    dest = RES / 'exp4_coverage_by_phase.csv'
    if dest.exists():
        old = pd.read_csv(dest)
        fixed = [c for c in cv if not c.startswith('width95')]
        pd.testing.assert_frame_equal(old[fixed], cv[fixed], atol=1e-10, rtol=1e-12)
        print('Exp4 max absolute changes', (cv.iloc[:, 3:] - old.iloc[:, 3:]).abs().max())
    forecasts = {k: scored_quantiles(v[p.keep]) for k, v in p.FORE.items()}
    base = 'FluSight-ensemble'
    original = forecasts[base]
    focal, on = apply_spec(p.ek, original, **TABLE12['ed_accel_upper'])
    forecasts['focal'] = scored_quantiles(focal)
    forecasts['symmetric'], floor = symmetric(original, forecasts['focal'])
    np.testing.assert_array_equal(forecasts['symmetric'][~on], original[~on])
    scores = {name: components(q, p.yk) for name, q in forecasts.items()}
    scopes = {'all': np.ones(len(on), bool), **{s: p.phk == s for s in PHASES},
              'not_turn_peak': p.phk != 'turn_peak', 'triggered': on}
    rows, pairs = [], []
    for scope, mask in scopes.items():
        info = dict(scope=scope, n=int(mask.sum()), n_triggered=int(on[mask].sum()),
                    n_floor_limited=int(floor[mask].sum()))
        for name, score in scores.items():
            rows.append(dict(forecaster=name, **info, **{k: v[mask].mean() for k, v in score.items()}))
            for ref in ([base, 'symmetric'] if name == 'focal' else [base]):
                if name == ref:
                    continue
                diff = score['wis'] - scores[ref]['wis']
                for scheme in ('week', 'mbb4'):
                    ci = p.bootk.ratio(scheme, diff, mask=mask)
                    pairs.append(dict(forecaster=name, reference=ref, scheme=scheme, **info,
                                      **{k: ci[k] for k in ['est', 'lo', 'hi', 'n_draws']}))
    cv.to_csv(dest, index=False)
    pd.DataFrame(rows).to_csv(RES / 'exp10_sharpness.csv', index=False)
    pd.DataFrame(pairs).to_csv(RES / 'exp10_paired.csv', index=False)


if __name__ == '__main__':
    main()
