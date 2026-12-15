"""W7. Delayed, matched ensemble recalibration. Run from the paper project root."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('FLUSIGHT_STUDY', str(Path.cwd() / '.study'))
import revlib as r
from revlib import np, pd, QC, LEV, RES
from build_scoring_table import causal_b56, growth_table
from hub_io import season_of
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

NAMES = {'focal': 'ED upper', 'pit': 'Rolling PIT', 'cqr': 'Two-tail CQR',
         'pid': 'PID + ridge', 'trees': 'Pooled trees'}


def panel():
    dev = r.ensemble_panel()
    f = pd.read_parquet(r.P('out/forecasts_all.parquet'), filters=[('model', '=', 'FluSight-ensemble')])
    f = f[(f.location != 'US') & (season_of(f.target_end_date) == 2026)].copy()
    truth = r.hosp_series().rename(columns={'date': 'target_end_date', 'value': 'y'})
    f = f.merge(truth, on=['location', 'target_end_date'], validate='many_to_one').dropna(subset=['y']).reset_index(drop=True)
    f['season'] = 2026
    f['ph4'] = 'unlabelled'
    f['r'] = np.log1p(f.y) - np.log1p(f[QC[11]])
    f['b56'] = np.clip(causal_b56(f), -1.5, 1.5)
    for signal in (r.ed_growth(1e-3), growth_table(r.hosp_series(), np.log1p)):
        f = f.merge(signal, on=['location', 'reference_date'], how='left', validate='many_to_one')
    d = r.prep_panel(pd.concat([dev, f], ignore_index=True))
    assert not d.duplicated(['location', 'reference_date', 'horizon']).any()
    assert ((d.target_end_date - d.reference_date).dt.days == 7 * d.horizon).all()
    return d


def midpit(z, y):
    # Midpoint of the inverse image of ties on the reported grid.
    return np.array([.5 * (np.interp(v, q, LEV) + np.interp(-v, -q[::-1], LEV[::-1]))
                     for q, v in zip(z, y)])


def predict(d):
    q = d[QC].to_numpy(float)
    assert (np.diff(q, axis=1) >= 0).all()
    z, y = np.log1p(q), np.log1p(d.y.to_numpy(float))
    residual = y - z[:, 11]
    pit = midpit(z, y)
    out = {k: q.copy() for k in NAMES}
    out['focal'], _ = r.apply_spec(d, q)
    ref = d.reference_date.to_numpy(dtype='datetime64[D]').astype(int)
    target = d.target_end_date.to_numpy(dtype='datetime64[D]').astype(int)
    h = d.horizon.to_numpy(int)
    series, keys = pd.factorize(pd.MultiIndex.from_frame(d[['location', 'horizon']]))
    error = np.zeros((len(keys), len(LEV)))
    count = np.zeros(len(keys))
    x = np.column_stack([d[['b56', 'ged0', 'ged1', 'g0', 'g1']].fillna(0),
                         d.ged0.isna() | d.ged1.isna(), h, z[:, 11], z[:, 21] - z[:, 1]])
    previous = -np.inf
    audit = []
    for t in np.unique(ref):
        now = np.flatnonzero(ref == t)
        train = np.flatnonzero(target <= t - 7)
        new = train[target[train] > previous]
        previous = t - 7
        assert (ref[train] < t).all()
        # Feedback refers to issued, rearranged bounds. Several releases can arrive across a gap.
        np.add.at(error, series[new], LEV - (d.y.to_numpy()[new, None] <= out['pid'][new]))
        np.add.at(count, series[new], 1)
        if len(train) >= 100:
            scaler = StandardScaler().fit(x[train])
            ridge = Ridge(alpha=100).fit(scaler.transform(x[train]), residual[train])
            forecast = ridge.predict(scaler.transform(x[now]))
            trees = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=50, random_state=r.SEED, n_jobs=2)
            trees.fit(x[train], residual[train])
            shift = np.clip(trees.predict(x[now]), -1.5, 1.5)
            out['trees'][now] = np.maximum(0, np.expm1(z[now] + shift[:, None]))
            ids = series[now]
            integral = .1 * np.tanh(error[ids] / np.sqrt(1 + count[ids, None]))
            delta = np.clip(forecast[:, None] + .05 * error[ids] + integral, -1.5, 1.5)
            out['pid'][now] = np.maximum(0, np.expm1(np.sort(z[now] + delta, axis=1)))
        for horizon in np.unique(h[now]):
            ix = now[h[now] == horizon]
            hist = train[(h[train] == horizon) & (target[train] >= t - 56)]
            audit.append(dict(origin=d.ref_key.iloc[ix[0]], horizon=horizon, n=len(ix), n_train=len(train),
                              last_target=d.target_end_date.iloc[train].max(), n_rolling=len(hist)))
            if len(hist) < 99:
                continue
            levels = np.quantile(pit[hist], LEV)
            out['pit'][ix] = np.expm1([np.interp(levels, LEV, row) for row in z[ix]])
            # Separate signed nonconformity scores. Use both finite-sample ranks at median.
            scores = np.sort(y[hist, None] - z[hist], axis=0)
            rank = (len(hist) + 1) * LEV
            low = scores[np.floor(rank + 1e-10).astype(int) - 1, np.arange(len(LEV))]
            high = scores[np.ceil(rank - 1e-10).astype(int) - 1, np.arange(len(LEV))]
            margin = np.where(LEV < .5, low, high)
            margin[11] = (low[11] + high[11]) / 2
            out['cqr'][ix] = np.maximum(0, np.expm1(np.sort(z[ix] + margin, axis=1)))
    pd.DataFrame(audit).to_csv(RES / 'exp8_history.csv', index=False)
    out['original'] = q
    for a in out.values():
        assert np.isfinite(a).all() and (np.diff(a, axis=1) >= 0).all() and a.max() <= 1e6
    return {k: r.score_rows(a, d.y) for k, a in out.items()}


def evaluate(d, scores):
    rows = []
    for partial in (False, True):
        idx = (d.season.to_numpy() == 2026) == partial
        part = d.loc[idx].reset_index(drop=True)
        boot = r.Boot(part)
        scopes = {'2026-27': np.ones(len(part), bool)} if partial else r.std_scopes(part)
        for name in NAMES:
            for base in ('original', 'focal'):
                if base == name:
                    continue
                for metric in ('wis', 'lwis', 'cov'):
                    a, b = (scores[k][metric][idx] for k in (name, base))
                    for scope, mask in scopes.items():
                        for scheme in ('week', 'mbb2', 'mbb4', 'mbb8'):
                            rows.append(dict(arm=name, base=base, metric=metric, scope=scope, scheme=scheme,
                                             n=mask.sum(), weeks=part.loc[mask, 'ref_key'].nunique(),
                                             mean=a[mask].mean(), base_mean=b[mask].mean(),
                                             **boot.ratio(scheme, a-b, mask=mask)))
    stats = pd.DataFrame(rows)
    stats.to_csv(RES / 'exp8_stats.csv', index=False)
    return stats


def table(stats):
    s = stats[(stats.metric == 'wis') & stats.scope.isin(['all', 'phase:post_peak', '2026-27'])]
    print(s[s.scheme.isin(['week', 'mbb4'])][['arm','base','scope','scheme','n','est','lo','hi']].round(3).to_string(index=False))
    data = s.set_index(['arm', 'base', 'scope', 'scheme'])
    lines = []
    for arm, label in NAMES.items():
        cells = [label]
        for scope in ('all', 'phase:post_peak', '2026-27'):
            v = data.loc[arm, 'original', scope, 'week']
            cells.append(f'${v.est:+.2f}$')
        base = 'original' if arm == 'focal' else 'focal'
        for scheme in ('week', 'mbb4'):
            v = data.loc[arm, base, 'all', scheme]
            cells.append(f'$[{v.lo:+.2f},{v.hi:+.2f}]$')
        lines.append(' & '.join(cells) + r' \\')
    body = '\n'.join(lines) + '\n'
    (RES / 'exp8_rows.tex').write_text(body, encoding='utf8')
    section = r.REPO.parent / 'paper' / 'sections_src' / 'benchmarks.tex'
    if section.is_file():
        text = section.read_text(encoding='utf8')
        before, rest = text.split('% exp8 begin\n')
        old, after = rest.split('% exp8 end\n')
        if old != body:
            section.write_text(before + '% exp8 begin\n' + body + '% exp8 end\n' + after, encoding='utf8')


if __name__ == '__main__':
    frame = panel()
    table(evaluate(frame, predict(frame)))
