"""Summarise the hub's model-metadata files (data inputs per model) without personal data.

    python3 code/build_model_metadata.py HUB_DIR OUT_CSV

For every model the table lists the declared data inputs and methods text and flags, by keyword
match on those two free-text fields, whether the model says it uses NSSP / emergency-department
(ED) visit data, ILINet or wastewater data. The flags are a text match on what teams wrote, not a
verified statement of what the code does; models with no metadata or with an empty field are
flagged `unknown`. Contributor names and e-mail addresses are deliberately not copied.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from hub_io import HubDataError, require_dir

PATTERNS = {
    'ed': r'NSSP|emergency[- ]depart|\bED[- ]?(visits?|data|proportion)|\bEDV\b|syndromic',
    'ili': r'\bILI\b|ILINet|influenza-like',
    'wastewater': r'wastewater|NWSS',
}


def main(hub, out_csv):
    md = require_dir(Path(hub) / 'model-metadata', 'Run code/fetch_hub.py first (it checks out model-metadata/).')
    rows = []
    for f in sorted(md.glob('*.yml')):
        try:
            d = yaml.safe_load(f.read_text(encoding='utf-8'))
        except yaml.YAMLError as e:
            raise HubDataError(f'Unparseable metadata file {f}: {e}') from e
        if not isinstance(d, dict):
            raise HubDataError(f'Metadata file {f} is not a mapping')
        text = ' '.join(str(d.get(k) or '') for k in ('data_inputs', 'methods', 'methods_long'))
        known = bool(str(d.get('data_inputs') or '').strip() or str(d.get('methods') or '').strip())
        r = {'model': f.stem, 'designated_model': d.get('designated_model'),
             'ensemble_of_models': d.get('ensemble_of_models'), 'ensemble_of_hub_models': d.get('ensemble_of_hub_models'),
             'data_inputs': str(d.get('data_inputs') or '').replace('\n', ' ').strip()[:400],
             'methods': str(d.get('methods') or '').replace('\n', ' ').strip()[:400]}
        for k, pat in PATTERNS.items():
            r[f'uses_{k}'] = ('yes' if re.search(pat, text, re.I) else 'no') if known else 'unknown'
        rows.append(r)
    df = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f'{len(df)} models; uses_ed: {df.uses_ed.value_counts().to_dict()}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
