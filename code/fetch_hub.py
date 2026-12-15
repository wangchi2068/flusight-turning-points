"""Fetch the FluSight hub at the pinned commit: all individual-model submissions (the three analysed
seasons 2023-24 to 2025-26 plus the partial 2026-27 season), the target data, and the full
commit history (needed by build_vintages.py).

    python3 code/fetch_hub.py HUB_DIR [--window 2023-10-01 2026-12-31]

The clone is a partial clone (``--filter=blob:none``) with a non-cone sparse
checkout, so only the requested blobs are downloaded (about 1.5 GB of
submissions + 0.1 GB of target data at the pinned commit). The script is
idempotent: re-running it on an existing HUB_DIR verifies and completes it.
It fails loudly if any requested file is missing afterwards.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hub_io import HUB_URL, PINNED_HUB_COMMIT, WINDOW, _FILE_RE, HubDataError


def git(hub, *args, check=True):
    r = subprocess.run(['git', '-C', str(hub), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise HubDataError(f'git {" ".join(args)} failed in {hub}:\n{r.stderr.strip()}')
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('hub_dir')
    ap.add_argument('--window', nargs=2, default=list(WINDOW), metavar=('FROM', 'TO'))
    ap.add_argument('--commit', default=PINNED_HUB_COMMIT)
    a = ap.parse_args()
    hub = Path(a.hub_dir)
    hub.mkdir(parents=True, exist_ok=True)
    if not (hub / '.git').exists():
        subprocess.run(['git', '-C', str(hub), 'init', '-q'], check=True)
        git(hub, 'remote', 'add', 'origin', HUB_URL)
        git(hub, 'config', 'remote.origin.promisor', 'true')
        git(hub, 'config', 'remote.origin.partialclonefilter', 'blob:none')
    have = git(hub, 'rev-parse', '--verify', '-q', f'{a.commit}^{{commit}}', check=False).strip()
    if have != a.commit:
        git(hub, 'fetch', '--depth', '1', '--filter=blob:none', 'origin', a.commit)
    git(hub, 'checkout', '-q', '--detach', a.commit, check=False)
    # full history (commits and trees only, no blobs): required by build_vintages.py
    if git(hub, 'rev-parse', '--is-shallow-repository').strip() == 'true':
        git(hub, 'fetch', '--unshallow', '--filter=blob:none', 'origin', a.commit)

    names = git(hub, 'ls-tree', '-r', '--name-only', a.commit, '--', 'model-output').splitlines()
    want = []
    for n in names:
        parts = n.split('/')
        if len(parts) != 3:
            continue
        m = _FILE_RE.match(parts[2])
        if m and a.window[0] <= m.group(1) <= a.window[1]:
            want.append(n)
    if not want:
        raise HubDataError('No submission files matched the requested window.')
    patterns = ['/*', '!/*/', '/target-data/', '/auxiliary-data/', '/model-metadata/'] + ['/' + n for n in want]
    (hub / '.git' / 'info').mkdir(exist_ok=True)
    (hub / '.git' / 'info' / 'sparse-checkout').write_text('\n'.join(patterns) + '\n', encoding='utf-8')
    git(hub, 'config', 'core.sparseCheckout', 'true')
    git(hub, 'config', 'core.sparseCheckoutCone', 'false')
    git(hub, 'checkout', '-q', '--detach', a.commit)   # materialises (downloads) the blobs
    git(hub, 'sparse-checkout', 'reapply', check=False)

    missing = [n for n in want if not (hub / n).is_file() or (hub / n).stat().st_size == 0]
    for t in ('target-hospital-admissions.csv', 'target-ed-visits-prop.csv'):
        p = hub / 'target-data' / t
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(str(p.relative_to(hub)))
    if missing:
        raise HubDataError(f'{len(missing)} requested files are missing after checkout, e.g. {missing[:5]}')
    head = git(hub, 'rev-parse', 'HEAD').strip()
    if head != a.commit:
        raise HubDataError(f'HEAD is {head}, expected {a.commit}')
    print(f'OK: {len(want)} submission files + target data at {head}')


if __name__ == '__main__':
    main()
