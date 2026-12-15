"""Filesystem layout for the analysis chain.

There is no built-in default location: the study workspace must be named
explicitly, and every script fails with a clear message if it is not.

    export FLUSIGHT_STUDY=/data/flusight        # contains hub/ (hub clone) and out/ (intermediates)
    export FLUSIGHT_FIGS=/data/flusight/figs    # optional; defaults to $FLUSIGHT_STUDY/figs

    # optional historical snapshots (built by code/build_vintages.py):
    export FLUSIGHT_VINTAGES=$FLUSIGHT_STUDY/vintages          # default
    export FLUSIGHT_VINTAGES_ED=$FLUSIGHT_STUDY/vintages_ed    # default

P(rel) resolves a path inside the study workspace, F(rel) a figure path,
VINT_DIR() / VINT_ED_DIR() the snapshot directories.
"""
import os
import pathlib


class WorkspaceNotConfigured(EnvironmentError):
    pass


def _study():
    v = os.environ.get('FLUSIGHT_STUDY')
    if not v:
        raise WorkspaceNotConfigured(
            'FLUSIGHT_STUDY is not set. Point it at a directory that contains hub/ (see '
            'code/fetch_hub.py) and out/, e.g.  export FLUSIGHT_STUDY=$PWD/study')
    return pathlib.Path(v)


def _figs():
    v = os.environ.get('FLUSIGHT_FIGS')
    return pathlib.Path(v) if v else _study() / 'figs'


def P(rel):
    """Path inside the study workspace (hub/, out/, ...); creates parent dirs for concrete paths."""
    p = _study() / rel
    if not any(ch in str(rel) for ch in '*?[]'):
        p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def F(rel):
    """Path inside the figure directory; creates parent dirs for concrete paths."""
    p = _figs() / rel
    if not any(ch in str(rel) for ch in '*?[]'):
        p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def VINT_DIR():
    """Directory with historical hospital-admission snapshots and manifest.json."""
    v = os.environ.get('FLUSIGHT_VINTAGES')
    return pathlib.Path(v) if v else _study() / 'vintages'


def VINT_ED_DIR():
    """Directory with historical ED-visit snapshots and manifest.json."""
    v = os.environ.get('FLUSIGHT_VINTAGES_ED')
    return pathlib.Path(v) if v else _study() / 'vintages_ed'
