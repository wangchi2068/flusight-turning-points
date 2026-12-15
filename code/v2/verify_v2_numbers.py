"""Render `manuscript/v2/sections_src/*.tex` -> `sections/*.tex` from `numbers.json` and audit integrity."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAN = ROOT / 'manuscript' / 'v2'
SRC = MAN / 'sections_src'
DST = MAN / 'sections'
TAB = MAN / 'tables'

PLACEHOLDER = re.compile(r'\{\{([A-Z0-9_]+)\}\}')
BARE_BAD = re.compile(r'[\u0394\u03bb\u00b1\u2264\u2265\u2192\u2212\u00d7]')


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    nums = json.loads((MAN / 'numbers.json').read_text(encoding='utf-8'))

    src_files = sorted(SRC.glob('*.tex'))
    if not src_files:
        print('ERROR: No source files in', SRC)
        return 1

    used_keys = set()
    for p in src_files:
        raw = p.read_text(encoding='utf-8')
        missing = [m.group(1) for m in PLACEHOLDER.finditer(raw) if m.group(1) not in nums]
        if missing:
            print(f'ERROR: Missing keys in {p.name}: {missing}')
            return 1

        def repl(m: re.Match) -> str:
            k = m.group(1)
            used_keys.add(k)
            return str(nums[k])

        rendered = PLACEHOLDER.sub(repl, raw)
        if PLACEHOLDER.search(rendered):
            print(f'ERROR: Unresolved placeholder in {p.name}')
            return 1
        # Check for inverted math parity around negative numbers (e.g. $[$-$)
        if '$[$-$' in rendered:
            print(f'ERROR: Inverted dollar parity near negative CI in {p.name}')
            return 1
        (DST / p.name).write_bytes(rendered.encode('utf-8'))

    mpath = TAB / 'manifest.json'
    if not mpath.exists():
        print('ERROR: Missing tables/manifest.json')
        return 1
    manifest = json.loads(mpath.read_text(encoding='utf-8'))
    for entry in manifest['tables']:
        tp = TAB / entry['path']
        if not tp.exists():
            print('ERROR: Missing table', tp)
            return 1
        h = hashlib.sha256(tp.read_bytes()).hexdigest()
        if h != entry['sha256']:
            print(f'ERROR: Stale hash for {entry["path"]}')
            return 1
        txt = tp.read_text(encoding='utf-8')
        if BARE_BAD.search(txt):
            print(f'ERROR: Bare Unicode math character in {entry["path"]}')
            return 1
        if re.search(r'\\emph\{[^{}]*\\emph\{', txt):
            print(f'ERROR: Nested \\emph in {entry["path"]}')
            return 1
        # Check for unescaped ASCII hyphen negative numeric tokens inside table body lines
        for line in txt.splitlines():
            if ' & ' in line and re.search(r'(?:^|[&\s\[])-[0-9]', line):
                print(f'ERROR: Raw ASCII minus sign in {entry["path"]}: {line}')
                return 1

    print(f'VERIFY PASS: {len(src_files)} sections rendered ({len(used_keys)}/{len(nums)} keys used), {len(manifest["tables"])} table hashes verified.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
