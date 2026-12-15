"""Tiny table layer: one table specification -> LaTeX (booktabs float) + HTML fragment + manifest entry.

Cell / caption / note text is plain Unicode with a few HTML-like markers:
  <i>..</i> italic, <b>..</b> bold (only for true optima), <code>..</code> monospace, <sub>..</sub>, <sup>..</sup>,
  <br> line break (rendered as a single space in LaTeX cells and as `<br>` in HTML).
Special characters (& % # _ $ { } ~ ^ \\) are escaped for LaTeX automatically; bare Unicode minus and math
symbols (−, ×, γ, Δ, θ, λ, ε, ≤, ≥) are mapped to LaTeX math mode automatically outside <code> tags.

Usage
-----
    from tablelib import Table, Panel, C, RULE, Sub, write_tables
    t = Table(id='tab:main', file='tab_main', caption='...', panels=[Panel(...)], note='...',
              display='raw', generator='code/make_x.py', data_sources=['results/x.json'], n_seeds=1)
    write_tables([t], tex_dir, html_dir)   # also updates tex_dir/manifest.json
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

RULE = 'RULE'          # \midrule inside a panel body


@dataclass
class C:
    """A cell with a column span / alignment override."""
    text: str
    span: int = 1
    align: str = 'c'       # used only when span > 1 (multicolumn) ; one of l c r
    rule: bool = False     # draw \cmidrule under this header cell


@dataclass
class Sub:
    """A full-width italic sub-heading row inside a panel body."""
    text: str


@dataclass
class Panel:
    colspec: str                      # e.g. 'lrrr'
    header: list                      # list of rows; row = list of str|C
    body: list                        # list of rows | RULE | Sub
    title: str | None = None          # bold-free italic line above the panel, e.g. 'A. ...'


@dataclass
class Table:
    id: str                           # LaTeX label, e.g. 'tab:main'
    file: str                         # file stem under tables/
    caption: str
    panels: list
    note: str = ''
    size: str = 'footnotesize'        # small | footnotesize | scriptsize
    tabcolsep: float = 4.0
    display: str = 'raw'              # raw | mean_ci | mean_only
    generator: str = ''
    data_sources: list = field(default_factory=list)
    n_seeds: int = 1
    placement: str = '!tbp'
    fit: bool = True                  # shrink a panel that is wider than the text block (never enlarges)


_ESC = {'&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_', '$': r'\$', '{': r'\{', '}': r'\}',
        '~': r'\textasciitilde{}', '^': r'\textasciicircum{}', '\\': r'\textbackslash{}'}
_MATH = {'\u2212': '$-$', '\u00d7': r'$\times$', '\u03b3': r'$\gamma$', '\u0394': r'$\Delta$',
         '\u03b8': r'$\theta$', '\u03bb': r'$\lambda$', '\u03b5': r'$\varepsilon$',
         '\u2264': r'$\le$', '\u2265': r'$\ge$'}
_TAG = re.compile(r'(</?(?:i|b|code|sub|sup)>|<br>)')


def _esc(s: str, in_code: bool = False) -> str:
    if in_code:
        return ''.join(_ESC.get(ch, ch) for ch in s)
    return ''.join(_MATH.get(ch, _ESC.get(ch, ch)) for ch in s)


def tex(s: str, in_emph: bool = False) -> str:
    out, stack = [], []
    for part in _TAG.split(s):
        if not part:
            continue
        m = re.fullmatch(r'<(/?)(i|b|code|sub|sup|br)>', part)
        if not m:
            out.append(_esc(part, in_code=('code' in stack)))
            continue
        close, tag = m.group(1) == '/', m.group(2)
        if tag == 'br':
            out.append(r' ')
        elif tag == 'i' and in_emph:
            continue
        elif not close:
            out.append({'i': r'\emph{', 'b': r'\textbf{', 'code': r'\texttt{', 'sub': r'\textsubscript{',
                        'sup': r'\textsuperscript{'}[tag])
            stack.append(tag)
        else:
            out.append('}')
            stack.pop()
    assert not stack, f'unbalanced tags in {s!r}'
    return ''.join(out)


def html(s: str) -> str:
    out = []
    for part in _TAG.split(s):
        if _TAG.fullmatch(part or 'x'):
            out.append(part)
        else:
            out.append(part.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
    return ''.join(out)


def _cells(row):
    for c in row:
        yield c if isinstance(c, C) else C(str(c))


def _ncols(panel: Panel) -> int:
    row = panel.header[0] if panel.header else next(r for r in panel.body if isinstance(r, list))
    return sum(c.span for c in _cells(row))


def _tex_row(row) -> str:
    parts = []
    for c in _cells(row):
        if c.span > 1:
            parts.append(rf'\multicolumn{{{c.span}}}{{{c.align}}}{{{tex(c.text)}}}')
        else:
            parts.append(tex(c.text))
    return ' & '.join(parts) + r' \\'


def _cmid(row) -> str:
    col, out = 1, []
    for c in _cells(row):
        if c.rule:
            out.append(rf'\cmidrule(lr){{{col}-{col + c.span - 1}}}')
        col += c.span
    return ''.join(out)


def _panel_tex(p: Panel) -> str:
    n = _ncols(p)
    lines = []
    if p.title:
        lines.append(rf'\multicolumn{{{n}}}{{l}}{{\emph{{{tex(p.title, in_emph=True)}}}}} \\')
    lines.insert(0, rf'\begin{{tabular}}{{{p.colspec}}}')
    lines.insert(1, r'\toprule')
    if p.title:
        lines.insert(2, lines.pop())
    for r in p.header:
        lines.append(_tex_row(r))
        cm = _cmid(r)
        if cm:
            lines.append(cm)
    if p.header:
        lines.append(r'\midrule')
    for r in p.body:
        if r == RULE:
            lines.append(r'\midrule')
        elif isinstance(r, Sub):
            lines.append(rf'\multicolumn{{{n}}}{{l}}{{\emph{{{tex(r.text, in_emph=True)}}}}} \\')
        else:
            lines.append(_tex_row(r))
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    return '\n'.join(lines)


def table_tex(t: Table) -> str:
    out = [rf'\begin{{table}}[{t.placement}]', r'\centering',
           rf'\caption{{{tex(t.caption)}}}', rf'\label{{{t.id}}}',
           rf'\{t.size}', rf'\setlength{{\tabcolsep}}{{{t.tabcolsep}pt}}']
    for i, p in enumerate(t.panels):
        if i:
            out.append(r'\par\medskip')
        out.append(rf'\adjustbox{{max width=\linewidth}}{{%' + '\n' + _panel_tex(p) + '}' if t.fit else _panel_tex(p))
    if t.note:
        out += [r'\par\smallskip', r'\begin{minipage}{0.97\linewidth}\footnotesize', tex(t.note), r'\end{minipage}']
    out.append(r'\end{table}')
    return '\n'.join(out) + '\n'


def _panel_html(p: Panel) -> str:
    n = _ncols(p)
    rows = []
    if p.title:
        rows.append(f'<tr class="ptitle"><td colspan="{n}"><i>{html(p.title)}</i></td></tr>')

    def tr(row, th=False):
        tag = 'th' if th else 'td'
        cells = []
        for c in _cells(row):
            al = {'l': 'left', 'r': 'right', 'c': 'center'}[c.align] if c.span > 1 else ''
            st = f' style="text-align:{al}"' if al else ''
            sp = f' colspan="{c.span}"' if c.span > 1 else ''
            cells.append(f'<{tag}{sp}{st}>{html(c.text)}</{tag}>')
        return '<tr>' + ''.join(cells) + '</tr>'

    head = ''.join(tr(r, True) for r in p.header)
    body = []
    for r in p.body:
        if r == RULE:
            body.append(f'<tr class="rule"><td colspan="{n}"></td></tr>')
        elif isinstance(r, Sub):
            body.append(f'<tr class="sub"><td colspan="{n}"><i>{html(r.text)}</i></td></tr>')
        else:
            body.append(tr(r))
    return (f'<table class="t">{"".join(rows)}' + (f'<thead>{head}</thead>' if head else '')
            + f'<tbody>{"".join(body)}</tbody></table>')


def table_html(t: Table) -> str:
    """Fragment without the 'Table N.' label; the reading-view builder adds numbering."""
    parts = [f'<div class="tablewrap" data-label="{t.id}"><div class="tcap">{html(t.caption)}</div>']
    parts += [_panel_html(p) for p in t.panels]
    if t.note:
        parts.append(f'<div class="tnote">{html(t.note)}</div>')
    parts.append('</div>')
    return '\n'.join(parts) + '\n'


def write_tables(tables: list[Table], tex_dir: Path, html_dir: Path, manifest_extra: dict | None = None) -> None:
    tex_dir, html_dir = Path(tex_dir), Path(html_dir)
    tex_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)
    mpath = tex_dir / 'manifest.json'
    manifest = json.loads(mpath.read_text(encoding='utf-8')) if mpath.exists() else {'schema_version': 1, 'tables': []}
    by_id = {e['id']: e for e in manifest['tables']}
    for t in tables:
        s = table_tex(t)
        b = s.encode('utf-8')
        (tex_dir / f'{t.file}.tex').write_bytes(b)
        (html_dir / f'{t.file}.html').write_bytes(table_html(t).encode('utf-8'))
        entry = {'id': t.id, 'path': f'{t.file}.tex', 'sha256': hashlib.sha256(b).hexdigest(),
                 'generator': t.generator, 'data_sources': t.data_sources, 'display': t.display,
                 'n_seeds': t.n_seeds}
        by_id[t.id] = entry
    manifest['tables'] = sorted(by_id.values(), key=lambda e: e['path'])
    if manifest_extra:
        manifest.update(manifest_extra)
    mpath.write_text(json.dumps(manifest, indent=1), encoding='utf-8')
