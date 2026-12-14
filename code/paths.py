"""Filesystem layout for the analysis chain.

The scripts expect a study workspace that contains a clone of the FluSight
forecast hub in `hub/` and the intermediate files in `out/`. By default the
workspace is /workspace/study and figures are written to /workspace/out;
override with the environment variables FLUSIGHT_STUDY and FLUSIGHT_FIGS.

    export FLUSIGHT_STUDY=/data/flusight
    export FLUSIGHT_FIGS=/data/flusight/figures
    python3 code/table4.py

P(rel) resolves a path inside the study workspace, F(rel) a figure path.
"""
import os
import pathlib

STUDY = pathlib.Path(os.environ.get('FLUSIGHT_STUDY', '/workspace/study'))
FIGS = pathlib.Path(os.environ.get('FLUSIGHT_FIGS', '/workspace/out'))


def P(rel):
    """Path inside the study workspace (hub/, out/, ...); creates parent dirs for concrete paths."""
    p = STUDY / rel
    if not any(ch in str(rel) for ch in '*?[]'):
        p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def F(rel):
    """Path inside the figure directory; creates parent dirs for concrete paths."""
    p = FIGS / rel
    if not any(ch in str(rel) for ch in '*?[]'):
        p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)
