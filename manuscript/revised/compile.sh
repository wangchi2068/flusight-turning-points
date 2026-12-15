#!/usr/bin/env bash
set -euo pipefail

# Standalone compile script inside manuscript/revised/ (requires XeLaTeX and BibTeX).
cd "$(dirname "$0")"

xelatex -interaction=nonstopmode -halt-on-error main.tex
if [ -f bibliography.bib ]; then
    bibtex main
fi
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf paper.pdf
echo "Compilation complete: $(pwd)/paper.pdf"
