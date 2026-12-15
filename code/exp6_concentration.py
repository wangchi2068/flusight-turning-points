"""W1: concentration, temporal dependence and a grid-conditional Reality Check."""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revlib import Boot, QC, REPO, RES, SEED, apply_spec, ed_growth, ensemble_panel, score_rows
from build_scoring_table import causal_b56
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

B = 10000
FIGURE = REPO.parent / 'paper/figures/fig_12_week_concentration.png'


def concentration(e, delta, on, suffix=''):
    wk = (e.assign(delta=delta).groupby(['season', 'ref_key']).delta
          .agg(n='size', sum_delta='sum', mean_delta='mean').reset_index()
          .rename(columns={'ref_key': 'ref'}).sort_values('sum_delta', kind='stable', ignore_index=True))
    total = delta.sum()
    wk['share'] = wk.sum_delta / total
    wk['cum_share'] = wk.share.cumsum()
    wk['rank'] = np.arange(1, len(wk) + 1)
    wk.to_csv(RES / f'exp6_week_contributions{suffix}.csv', index=False)
    leave = []
    for k in range(11):
        rem = wk.iloc[k:]
        leave.append(dict(k_dropped=k, n_rows=int(rem.n.sum()), n_weeks=len(rem),
                          sum_delta=rem.sum_delta.sum(), mean_delta=rem.sum_delta.sum()/rem.n.sum()))
    pd.DataFrame(leave).to_csv(RES / f'exp6_leave_k_weeks{suffix}.csv', index=False)
    tr = delta[on]
    n1 = int(np.ceil(len(e)*.01))
    out = dict(n_rows=len(e), n_weeks=len(wk), total_delta_sum=total, mean_delta=delta.mean(),
               top5_share=wk.share.iloc[:5].sum(), top10_share=wk.share.iloc[:10].sum(),
               top1pct_rows_n=n1, top1pct_rows_share=np.sort(delta)[:n1].sum()/total,
               triggered_n=len(tr), triggered_improved=int((tr < 0).sum()), triggered_worsened=int((tr > 0).sum()),
               triggered_same=int((tr == 0).sum()), triggered_median=np.median(tr), triggered_mean=tr.mean(),
               leave_k=leave, top_weeks=wk.iloc[:10][['ref','n','sum_delta','share','cum_share']].to_dict('records'))
    return out, wk


def timing(e, on):
    pre = e.assign(triggered=on).query("ph4 == 'turn_peak' and event_type == 'peak'")
    lead = (pd.to_datetime(pre.event_date) - pre.reference_date).dt.days
    hit = lead[pre.triggered]
    events = pre.groupby(['season','location','event_date'], observed=True).triggered.any()
    return dict(n_prepeak_rows=len(pre), n_prepeak_triggered=len(hit), lead_days_median_all=lead.median(),
                lead_days_median_triggered=hit.median(), lead_days_q25_triggered=hit.quantile(.25),
                lead_days_q75_triggered=hit.quantile(.75), n_peak_events_with_prepeak_rows=len(events),
                n_peak_events_any_trigger=int(events.sum()), peak_event_hit_rate=events.mean())


def dependence(wk):
    ordered = wk.sort_values(['season','ref'])
    seasons = ordered.groupby('season')
    sums = [g.sum_delta.to_numpy() for _, g in seasons]
    winter = seasons[['sum_delta','n']].sum()
    assert len(winter) == 3
    draws = []
    for ids in itertools.product(winter.index, repeat=3):
        sample = winter.loc[list(ids)]
        draws.append(dict(zip(['first','second','third'], ids), n=int(sample.n.sum()),
                          mean_delta=sample.sum_delta.sum()/sample.n.sum()))
    winter_draws = pd.DataFrame(draws)
    winter_draws.to_csv(RES / 'exp6_whole_winter.csv', index=False)
    descriptive = dict(n_winters=3, ordered_draws=len(draws), minimum=winter_draws.mean_delta.min(),
                       maximum=winter_draws.mean_delta.max(), median=winter_draws.mean_delta.median(),
                       interpretation='Descriptive only. Three observed winters cannot resolve future winter uncertainty.')
    # Start each partition at the first observed origin of its own winter. Keep partial tails.
    obs = abs(wk.sum_delta.sum())
    def flip(x, seed):
        exact = len(x) <= 12
        if exact:
            signs = np.array(list(itertools.product([-1,1], repeat=len(x))))
        else:
            signs = 2*np.random.default_rng(seed).integers(2, size=(B,len(x))) - 1
        hits = int((np.abs(signs @ x) >= obs - 1e-10).sum())
        return dict(n_blocks=len(x), exact=exact, draws=len(signs),
                    p=hits/len(signs) if exact else (hits+1)/(B+1))
    blocks = {}
    for size in [1,2,4,8, 'winter']:
        x = np.concatenate([np.add.reduceat(s, np.arange(0,len(s),len(s) if size=='winter' else size)) for s in sums])
        blocks[str(size)] = flip(x, SEED + len(x))
    centered = ordered.sum_delta.to_numpy() - ordered.sum_delta.mean()
    return dict(whole_winter=descriptive, block_signflip=blocks, signflip_p=blocks['1']['p'],
                wild_cluster_p=flip(centered, SEED)['p'])


def reality_check(e, grid, gains):
    # Same within-winter moving blocks for all columns. Recompute the row denominator
    # in each draw, then impose the least-favourable null separately for each rule.
    boot = Boot(e, B=B)
    n = np.bincount(boot.wk_cid)
    observed = gains.sum(axis=0)/len(e)
    best = int(observed.argmax())
    focal = int(grid.index[grid.is_focal][0])
    error = np.max(np.abs(observed + grid.d_all.to_numpy()))
    np.testing.assert_allclose(-observed, grid.d_all, rtol=0, atol=1e-5)
    result = dict(n_specs=len(grid), best_spec_id=best, best_gain=observed[best], focal_gain=observed[focal],
                  max_abs_difference_exp3=error, draws=B, schemes={})
    for scheme in ['mbb2','mbb4','mbb8']:
        _, weights = boot.scheme(scheme)
        centered = (weights @ gains)/(weights @ n)[:,None] - observed
        maxima = centered.max(axis=1)
        result['schemes'][scheme] = dict(global_p=(1+int((maxima >= observed[best]).sum()))/(B+1),
                                        focal_adjusted_p=(1+int((maxima >= observed[focal]).sum()))/(B+1),
                                        null_max_q95=np.quantile(maxima,.95))
    return result


def plot(wk, leave):
    fig = Figure(figsize=(9,3.35), layout='constrained')
    a, b = fig.subplots(1,2)
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', color='#dce3e6', linewidth=.7)
        ax.set_axisbelow(True)
    a.axhline(1, color='#757575', ls='--', lw=1)
    a.plot(np.r_[0,wk['rank']], np.r_[0,wk.cum_share], color='#12677b', lw=2)
    a.scatter([5,10,len(wk)], wk.cum_share.iloc[[4,9,-1]], color='#bc4928', zorder=3)
    a.set(xlim=(-1,len(wk)+2), ylim=(0,1.09*max(1,wk.cum_share.max())), xticks=[0,10,25,40,55,70,85],
          xlabel='Weeks ranked by WIS reduction', ylabel='Cumulative share of net gain')
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.axhline(0, color='#757575', ls='--', lw=1)
    b.plot(range(len(leave)), [v['mean_delta'] for v in leave], 'o-', color='#12677b', ms=4)
    b.set(xlabel='Most favourable weeks removed', ylabel='Mean WIS change on remaining rows', xticks=range(11))
    fig.savefig(FIGURE, dpi=300, bbox_inches='tight')


def main():
    e = ensemble_panel()
    assert e.ref_key.nunique() == 85
    e['b28'] = np.clip(causal_b56(e, window=28), -1.5, 1.5)
    by_h = e.assign(model=e.model.astype(str) + '|' + e.horizon.astype(str))
    e['bh'] = np.clip(causal_b56(by_h), -1.5, 1.5)
    q, y = e[QC].to_numpy(float), e.y.to_numpy(float)
    base = score_rows(q,y)['wis']
    grid = pd.read_csv(RES / 'exp3_grid_results.csv').sort_values('spec_id').reset_index(drop=True)
    assert grid.spec_id.tolist() == list(range(384)) and grid.is_focal.sum() == 1
    keys = ['reference_date','location']
    ed = {None:(None,None)}
    for eps in grid.eps.dropna().unique():
        g = e[keys].merge(ed_growth(eps), on=keys, how='left', validate='m:1')
        ed[eps] = (g.ged0.to_numpy(float), g.ged1.to_numpy(float))
    boot = Boot(e)
    gains = np.empty((len(boot.wk_keys), len(grid)))
    for sp in grid.itertuples():
        g0, g1 = ed[None if pd.isna(sp.eps) else sp.eps]
        qt, on = apply_spec(e,q,sp.gate,sp.ramp,sp.bpos,f'b{sp.win}',g0,g1)
        delta = score_rows(qt,y)['wis'] - base
        gains[:,sp.spec_id] = np.bincount(boot.wk_cid, weights=-delta)
        if sp.is_focal:
            out, wk = concentration(e,delta,on)
            out.update(timing=timing(e,on), seed=SEED, **dependence(wk))
    out['reality_check'] = reality_check(e,grid,gains)
    out['alternatives'] = {}
    for col in ['bh','b28']:
        qt, on = apply_spec(e,q,bcol=col)
        delta = score_rows(qt,y)['wis'] - base
        out['alternatives'][col], _ = concentration(e,delta,on,'_'+col)
    plot(wk,out['leave_k'])
    (RES/'exp6_concentration.json').write_text(json.dumps(out,indent=2,allow_nan=False), encoding='utf-8')
    for key in ['whole_winter','block_signflip','reality_check']:
        print(key,out[key])
    for result in [out,*out['alternatives'].values()]:
        print(result['mean_delta'], result['top5_share'], result['top10_share'],result['leave_k'][10]['mean_delta'])


if __name__ == '__main__':
    main()
