"""Numbers-versus-results consistency check of the manuscript project.

    python3 code/verify_manuscript_numbers.py <RUN>

1. every \\nm{key} of sections_src/*.tex is re-resolved from results/** and compared with numbers.json;
2. sections/*.tex are regenerated in memory from sections_src and compared byte for byte with the files on disk;
3. every table in tables/manifest.json is re-hashed;
4. every generated table was produced by one of the two table generators (manifest field 'generator').
Writes RUN/qa/numbers_check.json and exits 1 on any mismatch.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_manuscript_numbers as M  # noqa: E402
import derived_numbers  # noqa: E402,F401

run = Path(sys.argv[1]).resolve()
stored = json.loads((run / 'numbers.json').read_text(encoding='utf-8'))
values, missing = {}, []
mismatch_files = []
for p in sorted((run / 'sections_src').glob('*.tex')):
    out = M.expand(p.read_text(encoding='utf-8'), values, missing, p.name)
    if (run / 'sections' / p.name).read_text(encoding='utf-8') != out:
        mismatch_files.append(p.name)
bad_values = [k for k, v in values.items() if stored.get(k) != v]
man = json.loads((run / 'tables' / 'manifest.json').read_text(encoding='utf-8'))
bad_tables = [e['path'] for e in man['tables'] if hashlib.sha256((run / 'tables' / e['path']).read_bytes()).hexdigest() != e['sha256']]
bad_gen = [e['path'] for e in man['tables'] if e['generator'] not in ('code/make_tables_legacy.py', 'code/make_tables_revision.py')]
res = {'n_keys': len(values), 'unresolved': missing, 'values_differing_from_numbers_json': bad_values, 'section_files_differing': mismatch_files,
       'tables': len(man['tables']), 'tables_with_stale_hash': bad_tables, 'tables_without_known_generator': bad_gen}
(run / 'qa').mkdir(exist_ok=True)
(run / 'qa' / 'numbers_check.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print(json.dumps(res, indent=1))
sys.exit(1 if (missing or bad_values or mismatch_files or bad_tables or bad_gen) else 0)
