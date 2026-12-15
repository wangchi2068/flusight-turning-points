"""Audit declarations at first hub merge and summarize paired exp2 changes by team.
Run with Python -I -X utf8. Needs the hub Git history, or saved exp11 audit CSVs.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from pathlib import Path
import re
import subprocess
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
HUB = ROOT / '.study/hub'
OUT = ROOT / 'code/results/revision'
REV = '2eb3924b079a4e4ea2a8efa920c26cce5933a634'
START, END = '2023-10-14', '2026-05-30'


def save(frame, name):
    frame.to_csv(OUT / f'exp11_{name}.csv', index=False)


def history(models):
    # First appearance on the hub's main branch, including metadata edits in that merge.
    log = subprocess.check_output(['git','-C',str(HUB),'log','--reverse','--first-parent',
        '--no-renames','--raw','--no-abbrev','--format=%H',REV,'--','model-output','model-metadata'], encoding='utf8')
    metadata, rows = {}, {}
    for block in re.split(r'(?m)(?=^[a-f0-9]{40}$)', log):
        if not block.strip():
            continue
        commit = block.splitlines()[0]
        changes = [line.split('\t') for line in block.splitlines() if line.startswith(':')]
        for diff, path in changes:
            if path.startswith('model-metadata/') and path.endswith(('.yml','.yaml')):
                metadata[Path(path).stem] = diff.split()[3].strip() if not diff.endswith('D') else ''
        for _, path in changes:
            match = re.fullmatch(r'model-output/([^/]+)/(\d{4}-\d\d-\d\d)-.*\.(?:csv|parquet)',path)
            if match:
                model, date = match.groups()
                if model in models and START <= date <= END:
                    rows.setdefault((model,date),(commit,metadata.get(model,'')))
    return pd.DataFrame([(m,d,*v) for (m,d),v in sorted(rows.items())],columns=['model','date','first_merge','metadata_blob'])


def read_metadata(item):
    blob, model, commit = item
    data = subprocess.run(['git','-C',str(HUB),'cat-file','blob',blob],capture_output=True)
    raw = data.stdout
    data.check_returncode()
    assert sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == blob, model
    try:
        doc = yaml.safe_load(raw.decode('utf8').expandtabs())
    except yaml.YAMLError:
        doc = dict(re.findall(r'(?ms)^(data_inputs|methods|methods_long):[ \t]*(.*?)(?=^\w+:|\Z)',raw.decode('utf8')))
    assert doc.get('data_inputs') or doc.get('methods'), model
    return [blob,model,*[str(doc.get(k) or '') for k in ('data_inputs','methods','methods_long')]]


def audit(models):
    versions = OUT / 'exp11_versions.csv'
    if not (HUB / '.git').exists():
        return pd.read_csv(OUT/'exp11_submissions.csv',keep_default_na=False), pd.read_csv(versions,keep_default_na=False)
    roster = []
    for file in sorted((HUB/'ensemble-weights/FluSight-ensemble').glob('models-included-*.csv')):
        date = file.stem[-10:]
        if START <= date <= END:
            table = pd.read_csv(file)
            assert set(table.columns) <= {'model_id','Unnamed: 0'}
            roster.extend((m,date) for m in table.model_id)
    members = pd.DataFrame(roster,columns=['model','date']).assign(listed='yes')
    rows = history(set(models) | set(members.model))
    rows = rows.merge(members,how='outer',validate='1:1')
    rows['listed'] = rows.listed.fillna('no').where(rows.date.isin(members.date),'unavailable')
    assert rows.first_merge.notna().all()
    rows['metadata_blob'] = rows.metadata_blob.fillna('')
    rows['metadata_status'] = rows.metadata_blob.map(lambda x: 'archived' if x else 'no archived metadata at output commit')
    cols = ['blob','model','data_inputs','methods','methods_long']
    cache = pd.read_csv(versions,keep_default_na=False) if versions.exists() else pd.DataFrame(columns=cols)
    cache = cache[cache.data_inputs.str.strip().ne('') | cache.methods.str.strip().ne('')].reset_index(drop=True)
    todo = rows.loc[~rows.metadata_blob.isin(['',*cache.blob]),['metadata_blob','model','first_merge']].drop_duplicates('metadata_blob')
    if len(todo):
        subprocess.run(['git','-C',str(HUB),'fetch','--no-write-fetch-head','--no-tags','--stdin','origin'],input=('\n'.join(todo.metadata_blob)+'\n').encode(),check=True,stdout=subprocess.DEVNULL)
    print('metadata versions to fetch',len(todo),flush=True)
    with ThreadPoolExecutor(8) as pool:
        for row in pool.map(read_metadata,todo.itertuples(index=False,name=None)):
            cache.loc[len(cache)] = row
            save(cache,'versions')
    save(rows,'submissions')
    return rows, cache


exp = pd.read_csv(OUT/'exp2_per_model.csv').query('qualifying_71').copy()
meta = pd.read_csv(OUT.parent/'data_prep/model_metadata.csv').set_index('model')
assert exp.model.map(meta.uses_ed).fillna('unknown').eq(exp.uses_ed_metadata).all()
rows, cache = audit(exp.model)
print(rows.groupby('listed').size(),len(cache),set(exp.model)-set(rows.model))
