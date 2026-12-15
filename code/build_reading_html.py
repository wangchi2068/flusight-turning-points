#!/usr/bin/env python3
"""Build the self-contained reading view (paper.html) from the compiled LaTeX project.

    python3 build_reading_html.py <RUN> <OUT.html>

Sources: RUN/main.tex (section order), RUN/sections/*.tex (numbers already expanded), RUN/tables_html/*.html (tables from the same
generators as the LaTeX tables), RUN/main.bbl + main.aux (reference numbers, label numbers), RUN/qa/final-figures.txt.
Math: simple expressions become Unicode / sub / sup; the rest is rendered with LaTeX to PNG and inlined as base64.
"""
from __future__ import annotations

import base64
import html as H
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

RUN = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()

# ----------------------------------------------------------------------------- labels and citations
aux = (RUN / 'main.aux').read_text(encoding='utf-8', errors='ignore')
LABEL = {m.group(1): m.group(2) for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}', aux)}
bbl = (RUN / 'main.bbl').read_text(encoding='utf-8', errors='ignore')
BIB_ORDER = re.findall(r'\\bibitem\[[^\]]*\]\{([^}]+)\}', bbl, flags=re.S)
CITE_NUM = {k: i + 1 for i, k in enumerate(BIB_ORDER)}


def cite_repl(m):
    keys = [k.strip() for k in m.group(1).split(',')]
    nums = sorted({CITE_NUM[k] for k in keys})
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if j == i else (f'{nums[i]}, {nums[j]}' if j == i + 1 else f'{nums[i]}\u2013{nums[j]}'))
        i = j + 1
    return '[' + ', '.join(out) + ']'


def prep(text: str) -> str:
    text = re.sub(r'(?m)(?<!\\)%.*$', '', text)
    text = re.sub(r'~?\\cite[a-z]*\{([^}]+)\}', lambda m: '\u00a0' + cite_repl(m), text)
    text = re.sub(r'\\eqref\{([^}]+)\}', lambda m: f'({LABEL[m.group(1)]})', text)
    text = re.sub(r'\\ref\{([^}]+)\}', lambda m: LABEL[m.group(1)], text)
    return text


# ----------------------------------------------------------------------------- document assembly
main = (RUN / 'main.tex').read_text(encoding='utf-8')
order = re.findall(r'^\\input\{sections/([^}]+)\}', main, flags=re.M)
TABLES = {}
FIGS = []        # (label, path, caption)
EQ_COUNT = [0]
tab_order: list[str] = []


def table_ph(m):
    name = m.group(1)
    tab_order.append(name)
    return f'\n\nTABLEPH{name}ENDPH\n\n'


def fig_ph(m):
    body = m.group(0)
    path = re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', body).group(1)
    cap = re.search(r'\\caption\{(.*)\}\s*\\label\{([^}]+)\}', body, flags=re.S)
    FIGS.append((cap.group(2), path, cap.group(1).strip()))
    return f'\n\nFIGPH{len(FIGS) - 1}ENDPH\n\n'


sections = {}
for name in order:
    t = (RUN / 'sections' / f'{name}.tex').read_text(encoding='utf-8')
    t = prep(t)
    t = re.sub(r'\\input\{tables/([^}]+)\}', table_ph, t)
    t = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', fig_ph, t, flags=re.S)
    sections[name] = t

# EPIFORGE appendix table is written inline in the section file: convert it separately
epi = sections['appendix_epiforge']
m = re.search(r'\\begin\{table\}.*?\\end\{table\}', epi, flags=re.S)
EPI_HTML = ''
if m:
    tb = m.group(0)
    cap = re.search(r'\\caption\{(.*?)\}\s*\\label', tb, flags=re.S).group(1)
    body = re.search(r'\\midrule(.*?)\\bottomrule', tb, flags=re.S).group(1)
    rows = [r.strip() for r in body.split('\\\\') if r.strip()]
    trs = []
    for r in rows:
        cells = [H.escape(c.strip()).replace('--', '\u2013').replace('~', '\u00a0').replace(r'\&amp;', '&amp;') for c in r.split('&')]
        trs.append('<tr>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>')
    hdr = '<tr><th>#</th><th>EPIFORGE 2020 item</th><th>Compliance summary</th><th>Location</th></tr>'
    EPI_HTML = f'<div class="tablewrap" data-label="tab:epiforge"><div class="tcap">{cap}</div><table class="t"><thead>{hdr}</thead><tbody>{"".join(trs)}</tbody></table></div>'
    tab_order.append('__epiforge__')
    epi = epi.replace(m.group(0), '\n\nTABLEPH__epiforge__ENDPH\n\n')
epi = epi.replace(r'\FloatBarrier', '').replace(r'\appendix', '')
epi = re.sub(r'\\section\{EPIFORGE 2020 reporting checklist\}\\label\{app:epiforge\}', r'\\section*{Appendix A. EPIFORGE 2020 reporting checklist}', epi)
sections['appendix_epiforge'] = epi

# abstract / keywords
abs_t = sections['abstract']
abs_t = re.sub(r'\\begin\{abstract\}|\\end\{abstract\}', '', abs_t)
abs_main, _, kw = abs_t.partition(r'\medskip')
kw = re.sub(r'\\noindent\\textbf\{Keywords:\}', '', kw).strip()

combined = {n: t for n, t in sections.items() if n != 'abstract'}


def pandoc(tex: str, wrap_h=False) -> str:
    r = subprocess.run(['pandoc', '-f', 'latex+raw_tex-smart', '-t', 'html5', '--wrap=none', '--mathjax', '--number-sections', '--shift-heading-level-by=0'],
                       input=tex, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return r.stdout


# one pandoc call for the whole body so that section numbers run correctly (Methods = 2, ...)
body_tex = '\n\n'.join(combined[n] for n in order if n != 'abstract')
body_tex = body_tex.replace(r'\nolinkurl', r'\url')
body_html = pandoc(body_tex)
abs_html = pandoc(abs_main.strip())

# ----------------------------------------------------------------------------- math
MATH = {}


def simple_math(s: str):
    s = s.strip()
    s = re.sub(r'\\label\{[^}]*\}', '', s)
    GREEK = {'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ε', 'theta': 'θ', 'lambda': 'λ', 'mu': 'μ', 'sigma': 'σ', 'tau': 'τ',
             'Delta': 'Δ', 'phi': 'φ'}
    SYM = {'ge': '≥', 'geq': '≥', 'le': '≤', 'leq': '≤', 'times': '×', 'approx': '≈', 'in': '∈', 'ldots': '…', 'dots': '…', 'cdot': '·', 'pm': '±',
           'to': '→', 'sim': '∼', 'quad': ' ', ',': ' ', ';': ' ', '!': ''}

    def conv(t: str) -> str | None:
        out, i = [], 0
        while i < len(t):
            c = t[i]
            if c == '\\':
                m = re.match(r'\\([A-Za-z]+|.)', t[i:])
                name = m.group(1)
                i += len(m.group(0))
                if name in GREEK:
                    out.append(f'<i>{GREEK[name]}</i>')
                elif name in SYM:
                    out.append(SYM[name])
                elif name in ('max', 'min', 'exp', 'log', 'median', 'mathrm', 'text', 'mathbb', 'texttt'):
                    if name in ('max', 'min', 'exp', 'log'):
                        out.append(name)
                    else:
                        mm = re.match(r'\{([^{}]*)\}', t[i:])
                        if not mm:
                            return None
                        i += len(mm.group(0))
                        out.append(H.escape(mm.group(1)) if name != 'mathbb' else ('𝕀' if mm.group(1) == 'I' else None) or H.escape(mm.group(1)))
                elif name in ('{', '}'):
                    out.append(name)
                else:
                    return None
            elif c in '_^':
                tag = 'sub' if c == '_' else 'sup'
                i += 1
                if i < len(t) and t[i] == '{':
                    depth, j = 1, i + 1
                    while j < len(t) and depth:
                        depth += {'{': 1, '}': -1}.get(t[j], 0)
                        j += 1
                    inner = t[i + 1:j - 1]
                    i = j
                else:
                    inner, i = t[i], i + 1
                r = conv(inner)
                if r is None:
                    return None
                out.append(f'<{tag}>{r}</{tag}>')
            elif c in '{}':
                i += 1
            elif c == "'":
                out.append('′')
                i += 1
            elif c.isalpha():
                m = re.match(r'[A-Za-z]+', t[i:])
                w = m.group(0)
                out.append(f'<i>{w}</i>' if len(w) == 1 else w)
                i += len(w)
            elif c == '-':
                out.append('−')
                i += 1
            elif c == ' ':
                i += 1
                out.append(' ')
            else:
                out.append(H.escape(c))
                i += 1
        return ''.join(out)

    if re.search(r'\\(frac|sum|begin|left|right|bigl|bigr|tilde|hat|overline|mathbb\{I)', s):
        return None
    return conv(s)


COMPLEX: dict[str, tuple[int, bool]] = {}


def math_repl(m):
    cls, tex = m.group(1), H.unescape(m.group(2))
    tex = re.sub(r'\\label\{[^}]*\}', '', tex).strip()
    display = cls == 'display'
    if not display:
        s = simple_math(tex)
        if s is not None:
            return f'<span class="m">{s}</span>'
    if tex not in COMPLEX:
        COMPLEX[tex] = (len(COMPLEX), display)
    idx, disp = COMPLEX[tex]
    return f'MATHPNG{idx}ENDPH' + ('D' if disp else 'I')


pat = re.compile(r'<span class="math (inline|display)">\\[\(\[](.*?)\\[\)\]]</span>', re.S)
body_html = pat.sub(math_repl, body_html)
abs_html = pat.sub(math_repl, abs_html)
cap_html_cache: dict[int, str] = {}
for i, (_, _, cap) in enumerate(FIGS):
    c = pandoc(cap).strip()
    c = re.sub(r'^<p>|</p>$', '', c)
    cap_html_cache[i] = pat.sub(math_repl, c)

# render complex math to PNG
MATHIMG: dict[int, str] = {}
keys = [k for k, _ in sorted(COMPLEX.items(), key=lambda kv: kv[1][0])]
if keys:
    import shutil
    tmp = Path(tempfile.mkdtemp())
    try:
        doc = [r'\documentclass{article}\usepackage{amsmath,amssymb}\usepackage[paperwidth=22cm,paperheight=3cm,margin=3pt]{geometry}\pagestyle{empty}\begin{document}']
        for k in keys:
            _, disp = COMPLEX[k]
            doc.append(r'\noindent' + (rf'\[{k}\]' if disp else rf'${k}$') + r'\newpage')
        doc.append(r'\end{document}')
        (tmp / 'm.tex').write_text('\n'.join(doc), encoding='utf-8')
        subprocess.run(['pdflatex', '-interaction=nonstopmode', 'm.tex'], cwd=tmp, capture_output=True, check=True)
        subprocess.run(['pdftoppm', '-png', '-r', '240', 'm.pdf', 'p'], cwd=tmp, check=True)
        for i, k in enumerate(keys):
            _, disp = COMPLEX[k]
            f = sorted(tmp.glob('p-*.png'))[i]
            im = Image.open(f).convert('RGB')
            bg = Image.new('RGB', im.size, 'white')
            from PIL import ImageChops
            bbox = ImageChops.difference(im, bg).getbbox()
            im = im.crop((max(bbox[0] - 3, 0), max(bbox[1] - 3, 0), bbox[2] + 3, bbox[3] + 3))
            buf = io.BytesIO()
            im.save(buf, 'PNG')
            b64 = base64.b64encode(buf.getvalue()).decode()
            h_em = im.size[1] / 240 * 72.27 / 11  # height in em at 11pt
            alt = H.escape(re.sub(r'\s+', ' ', k)[:80], quote=True)
            # alt text must not look like raw TeX; give a neutral description
            MATHIMG[i] = (f'<img class="{"mathd" if disp else "mathi"}" alt="formula" '
                          f'style="height:{h_em:.2f}em" src="data:image/png;base64,{b64}">')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def png_repl(m):
    i = int(m.group(1))
    img = MATHIMG[i]
    if m.group(2) == 'D':
        EQ_COUNT[0] += 1
        return f'<div class="eq"><span class="eqbody">{img}</span><span class="eqn">({EQ_COUNT[0]})</span></div>'
    return img


def apply_png(s):
    return re.sub(r'MATHPNG(\d+)ENDPH([DI])', png_repl, s)


body_html = apply_png(body_html)
abs_html = apply_png(abs_html)

# ----------------------------------------------------------------------------- tables and figures
tnum = {}
for i, name in enumerate(tab_order):
    tnum[name] = i + 1


def table_block(name):
    if name == '__epiforge__':
        frag = EPI_HTML
    else:
        frag = (RUN / 'tables_html' / f'{name}.html').read_text(encoding='utf-8')
    n = tnum[name]
    frag = frag.replace('<div class="tcap">', f'<div class="tcap"><span class="lab">Table {n}.</span> ', 1)
    return frag


def figure_block(i):
    label, path, cap = FIGS[i]
    png = RUN / path
    b64 = base64.b64encode(png.read_bytes()).decode()
    num = LABEL[label]
    cap_h = apply_png(cap_html_cache[i])
    return (f'<figure id="{label}"><img data-source="{path}" alt="Figure {num}" src="data:image/png;base64,{b64}">'
            f'<figcaption><span class="lab">Figure {num}.</span> {cap_h}</figcaption></figure>')


body_html = re.sub(r'<p>TABLEPH(.+?)ENDPH</p>', lambda m: table_block(m.group(1)), body_html)
body_html = re.sub(r'<p>FIGPH(\d+)ENDPH</p>', lambda m: figure_block(int(m.group(1))), body_html)

# ----------------------------------------------------------------------------- references
refs = []
for m in re.finditer(r'\\bibitem\[[^\]]*\]\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})', bbl, flags=re.S):
    key, txt = m.group(1), m.group(2)
    txt = re.sub(r'\\newblock', ' ', txt)
    txt = re.sub(r'\\emph\{([^}]*)\}', r'<i>\1</i>', txt)
    txt = re.sub(r'\\textit\{([^}]*)\}', r'<i>\1</i>', txt)
    txt = txt.replace('\\&', '&amp;').replace('~', '\u00a0').replace('---', '\u2014').replace('--', '\u2013')
    txt = re.sub(r'\\natexlab\{[^}]*\}', '', txt)
    txt = re.sub(r"\\[`'^\"~=.]\{?([A-Za-z])\}?", r'\1', txt)
    txt = re.sub(r'[{}]', '', txt)
    txt = re.sub(r'\s+', ' ', txt).strip()
    refs.append(f'<li id="ref-{key}">{txt}</li>')
refs_html = '<h2 class="unnumbered">References</h2><ol class="refs">' + ''.join(refs) + '</ol>'

# ----------------------------------------------------------------------------- final assembly
title = re.search(r'\\title\{\\textbf\{(.*?)\}\}', main, flags=re.S).group(1).replace('\\\\', ' ')
author = re.search(r'\\author\{(.*?)\}', main).group(1)
date = re.search(r'\\date\{(.*?)\}', main).group(1)
kw_html = H.escape(kw.strip())

css = '''
body{font-family:"Liberation Serif","Times New Roman",serif;max-width:52rem;margin:2rem auto;padding:0 1.2rem;line-height:1.5;color:#111;font-size:17px}
h1{font-size:1.45rem;line-height:1.25;margin:.2em 0}h2{font-size:1.25rem;margin:1.8em 0 .5em}h3{font-size:1.08rem;margin:1.4em 0 .4em}h4{font-size:1rem;margin:1.2em 0 .3em;font-style:italic}
.meta{color:#444;margin-bottom:1.2rem}.abs{background:#f6f6f4;border-left:3px solid #999;padding:.6rem 1rem;margin:1rem 0}
p{margin:.55em 0;text-align:justify}.m i{font-style:italic}img.mathi{vertical-align:middle}img.mathd{max-width:100%}
.eq{display:flex;justify-content:space-between;align-items:center;margin:.8em 0}.eq .eqbody{flex:1;text-align:center}.eqn{padding-left:1rem}
figure{margin:1.4em 0;text-align:center}figure img{max-width:100%;height:auto}figcaption{font-size:.9rem;text-align:left;margin-top:.4rem}
.lab{font-weight:600}.tablewrap{margin:1.4em 0;overflow-x:auto}.tcap{font-size:.92rem;margin-bottom:.4rem}
table.t{border-collapse:collapse;font-size:.82rem;margin:.4rem auto;border-top:1.5px solid #000;border-bottom:1.5px solid #000}
table.t th,table.t td{padding:.15rem .45rem;text-align:right;white-space:nowrap}table.t th{border-bottom:1px solid #000}
table.t th:first-child,table.t td:first-child{text-align:left}table.t tr.rule td{border-top:1px solid #000;padding:0}
table.t tr.sub td,table.t tr.ptitle td{text-align:left;white-space:normal}
.tnote{font-size:.82rem;color:#333;margin-top:.4rem}.refs{font-size:.88rem;padding-left:1.6rem}.refs li{margin:.25em 0}
code{font-family:"Liberation Mono",monospace;font-size:.9em}.header-section-number{margin-right:.5em}
'''
doc = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{H.escape(title)}</title><style>{css}</style></head><body>
<h1>{H.escape(title)}</h1>
<div class="meta">{H.escape(author)} · {H.escape(date)}</div>
<div class="abs"><h2 class="unnumbered" style="margin-top:0">Abstract</h2>{abs_html}<p><b>Keywords:</b> {kw_html}</p></div>
{body_html}
{refs_html}
</body></html>
'''
doc = doc.replace('<section', '<div').replace('</section>', '</div>')
OUT.write_text(doc, encoding='utf-8')
print('html written', OUT, len(doc) // 1024, 'KiB;', len(FIGS), 'figures;', len(tab_order), 'tables;', len(COMPLEX), 'png formulas')
