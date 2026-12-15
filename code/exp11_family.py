"""Run after exp11_members.py. All effects are pooled exp2 estimates.
Use team prefixes as dependence proxies. No independence-based inference.
"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / 'results/revision'
exp = pd.read_csv(OUT/'exp2_per_model.csv').query('qualifying_71').set_index('model')
versions = pd.read_csv(OUT/'exp11_versions.csv', keep_default_na=False)
s = pd.read_csv(OUT/'exp11_submissions.csv', keep_default_na=False)
assert len(versions) == 199 and versions.blob.is_unique and s.metadata_blob.isin(versions.blob).all()
assert (versions.data_inputs.str.strip().ne('') | versions.methods.str.strip().ne('')).all()
text = versions.data_inputs + ' ' + versions.methods + ' ' + versions.methods_long
# NIH reports unspecified syndromic data. Cornell explicitly denies ED use.
positive = text.str.contains(r'(?i)\bNSSP\b|emergency[- ]department|\bEDV?\b') & ~text.str.contains('No ED visits',case=False)
s['declared'] = s.metadata_blob.isin(versions.loc[positive,'blob'])
s['included'] = s.listed.eq('yes')
s['qualifying'] = s.model.isin(exp.index)
s['included_declared'] = s.included & s.declared
s['qualified_included'] = s.included & s.qualifying
s['qualified_included_declared'] = s.included_declared & s.qualifying
weekly = s[s.listed.ne('unavailable')].groupby('date')[['included','included_declared','qualified_included','qualified_included_declared']].sum()
assert len(weekly)==28 and weekly.included.sum()==1069
weekly.to_csv(OUT/'exp11_roster.csv')
a = s.groupby('model').agg(submissions=('date','size'),declared=('declared','sum'),included=('included','sum'),included_declared=('included_declared','sum'))
a['first_declaration'] = s[s.declared].groupby('model').date.min()
a['qualifying'] = a.index.isin(exp.index)
a['family'] = a.index.str.split('-').str[0]
a['ever_declared'] = a.declared.gt(0)
a['snapshot_match'] = exp.uses_ed_metadata
a['ED'] = exp.ed_accel_upper__rel_pct
a['hospital'] = exp.hosp_accel_upper__rel_pct
a['paired_pp'] = a.ED - a.hospital
a['symmetric_pp'] = exp.ed_accel_sym__rel_pct - exp.hosp_accel_sym__rel_pct
a.to_csv(OUT/'exp11_model_audit.csv')
print(a[a.ever_declared].to_string())
print(weekly.agg(['min','max','sum']))
metrics = ['ED','hospital','paired_pp','symmetric_pp']
results = []
for panel, g in [('all',a[a.qualifying]),('excluding_hub',a[a.qualifying & a.family.ne('FluSight')]),('ever_listed',a[a.qualifying & a.included.gt(0)])]:
    # Each team contributes one median per outcome. Any declaration labels the family.
    f = g.groupby('family')[metrics].median()
    f['ever_declared'] = g.groupby('family').ever_declared.any()
    f['models'] = g.groupby('family').size()
    if panel=='all':
        f.to_csv(OUT/'exp11_families.csv')
    for unit, data in [('model',g),('family',f)]:
        for metric in metrics:
            def gap(d):
                return d.loc[d.ever_declared,metric].median() - d.loc[~d.ever_declared,metric].median()
            omitted = [gap(f.drop(i)) for i in f.index] if unit=='family' else []
            results.append([panel,unit,metric,len(data),int((data[metric]<0).sum()),data[metric].median(),int(data.ever_declared.sum()),data.loc[data.ever_declared,metric].median(),data.loc[~data.ever_declared,metric].median(),gap(data),min(omitted,default=None),max(omitted,default=None)])
summary = pd.DataFrame(results,columns=['panel','unit','metric','n','improved','median','ever_n','ever_median','other_median','gap_pp','omit_family_min','omit_family_max'])
summary.to_csv(OUT/'exp11_family_summary.csv',index=False)
print(summary.round(3).to_string(index=False))
print('symmetric ED-minus-hospital median (all):', exp.ed_accel_sym__rel_pct.sub(exp.hosp_accel_sym__rel_pct).median())
