"""Directional diagnostics and archived trained forecasts on the common panel."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from revlib import Boot, QC, RES, P, apply_spec, ensemble_panel, np, pd, score_rows

panel = ensemble_panel()
q = panel[QC].to_numpy(float)
y = panel.y.to_numpy(float)
qf, triggered = apply_spec(panel, q)
raw, focal = (score_rows(x, y) for x in (q, qf))
delta = focal['wis'] - raw['wis']
assert len(panel) == 17674 and np.isclose(delta.mean(), -2.95346168)
pre = panel.ph4.eq('turn_peak')
post = panel.ph4.eq('post_peak')
boot = Boot(panel)
records = []
for label, sel in [('pre', pre), ('strict', pre & (panel.target_end_date < panel.event_date)),
                   ('crest', pre & (panel.target_end_date == panel.event_date)),
                   ('following', pre & (panel.target_end_date > panel.event_date)), ('post', post),
                   ('high', panel.ged0 > .15), ('flat', (panel.ged0 > -.05) & (panel.ged0 <= .05))]:
    m = sel.to_numpy(bool)
    entry = dict(group=label, n=int(m.sum()), above_n=int(raw['above'][m].sum()), below_n=int(raw['below'][m].sum()))
    for name, v in [('coverage', raw['cov']), ('above', raw['above']), ('below', raw['below']), ('change', delta)]:
        ci = boot.ratio('week', v, mask=m)
        entry.update({name: ci['est'], name+'_lo': ci['lo'], name+'_hi': ci['hi']})
    records.append(entry)
summary = pd.DataFrame(records)
summary.to_csv(RES / 'exp14_direction.csv', index=False)
print(summary[['group','n','above_n','below_n','coverage','above','below','change']].round(4))
cell = panel.assign(delta=delta, original=raw['wis']).groupby(['location','season'])[['delta','original']].mean()
cell['skill'] = -cell.delta / cell.original
cell.to_csv(RES / 'exp14_cells.csv')
cell.quantile([.25,.5,.75]).to_csv(RES / 'exp14_cell_quantiles.csv', index_label='fraction')
print(cell.quantile([.25,.5,.75]))
keys = ['reference_date','target_end_date','location','horizon']
models = ['FluSight-trained_mean','FluSight-trained_med']
archive = pd.read_parquet(sys.argv[1] if len(sys.argv)>1 else P('out/forecasts_all.parquet'), filters=[('model','in',models)])
joined = panel[keys + ['season','ph4','y','ref_key']].assign(raw=raw['wis'], focal=focal['wis'])
for i, name in enumerate(models):
    joined = joined.merge(archive.loc[archive.model==name, keys+QC],on=keys, validate='1:1')
    joined[f'trained{i}'] = score_rows(joined[QC].to_numpy(float),joined.y)['wis']
    joined = joined.drop(columns=QC)
assert len(joined) > 0
print(joined.groupby('season').reference_date.nunique())
boot_common = Boot(joined)
results = []
for group in ['all','turn_peak','post_peak']:
    m = np.ones(len(joined),bool) if group=='all' else joined.ph4.eq(group).to_numpy(bool)
    for col, name in zip(['raw','focal','trained0','trained1'], ['original','focal'] + models):
        d = (joined[col]-joined.focal).to_numpy(float)
        ci = boot_common.ratio('week',d,mask=m)
        results.append(dict(group=group,model=name,n=int(m.sum()),weeks=joined.loc[m,'reference_date'].nunique(),
                            wis=joined.loc[m,col].mean(),vs_focal=ci['est'],lo=ci['lo'],hi=ci['hi']))
print(pd.DataFrame(results).round(2).to_string(index=False))
pd.DataFrame(results).to_csv(RES / 'exp14_trained.csv',index=False)
