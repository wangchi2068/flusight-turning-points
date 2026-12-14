from paths import P, F
import pandas as pd, numpy as np
f=pd.read_pickle(P('out/forecasts.pkl'))
ev=pd.read_csv(P('out/events.csv'),parse_dates=['event_date'])
f['reference_date']=pd.to_datetime(f['reference_date']); f['target_end_date']=pd.to_datetime(f['target_end_date'])
f=f.dropna(subset=['y']).copy()
def season_of(s): return s.dt.year.where(s.dt.month>=8, s.dt.year-1)
f['season']=season_of(f.target_end_date)
ev['season']=season_of(ev.event_date)
m=f.merge(ev[['location','season','event_date','type']],on=['location','season'],how='inner')
m['dist']=(m.target_end_date-m.event_date).dt.days.abs()/7
# Ties (a target week equidistant from two events) resolve to a peak rather
# than a trough, so the labels do not depend on the order rows arrive from the
# merge. With the 2023-2026 panel this rule reproduces the earlier labels
# exactly; it only makes the choice explicit.
m=m.sort_values(['model','reference_date','target_end_date','location','horizon','dist','type'],kind='stable')
near=m.drop_duplicates(['model','reference_date','target_end_date','location','horizon'],keep='first')
out=near.copy()
# phase rules
lead=(out.event_date-out.reference_date).dt.days
out['phase']=np.select(
    [(out.dist<=1)&(lead>=7), out.dist>=4],
    ["turn","stable"], default="shoulder")
out.to_pickle(P('out/scored.pkl'))
print(out.phase.value_counts().to_string())
print("\nturn horizon mix:"); print(out[out.phase=="turn"].horizon.value_counts(normalize=True).round(3).to_string())
print("\nturn lead days:"); print((out[out.phase=="turn"].event_date-out[out.phase=="turn"].reference_date).dt.days.describe().round(1).to_string())
print("\ntop models in turn:")
print(out[out.phase=="turn"].model.value_counts().head(12).to_string())
