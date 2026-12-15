#!/usr/bin/env bash
# Regenerate every number, table and figure-independent artefact of the manuscript from the saved results and rebuild the PDF.
#   usage: bash code/build_manuscript.sh <RUN>     (RUN = paper project: main.tex, sections_src/, bibliography.bib, figures/)
# Figures are drawn by code/figs_manuscript.py and code/make_figures.py (FLUSIGHT_STUDY required) and copied into RUN/figures.
set -euo pipefail
RUN=${1:?paper project directory}
HERE=$(cd "$(dirname "$0")/.." && pwd)
python3 "$HERE/code/make_manuscript_numbers.py" "$RUN"     # sections_src/*.tex -> sections/*.tex with every \nm{key} resolved from results/**
python3 "$HERE/code/make_tables_legacy.py" "$RUN"          # descriptive tables, from results/*.json|csv
python3 "$HERE/code/make_tables_revision.py" "$RUN"        # revision tables, from results/revision/*.csv
cd "$RUN"
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf paper.pdf
python3 - <<'EOF'
import re, subprocess
log = open('main.log', encoding='utf-8', errors='ignore').read()
pages = subprocess.check_output(['pdftotext', 'paper.pdf', '-'], text=True, encoding='utf-8', errors='ignore').count('\x0c') if __import__('shutil').which('pdftotext') else 'unknown'
print(f"pages: {pages}  overfull boxes: {len(re.findall(r'Overfull', log))}")
EOF
