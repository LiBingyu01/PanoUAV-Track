"""Factories for isolated copied OSTrack Search experiments."""
from dataclasses import replace
from pathlib import Path
from .pytracking_native import build as build_upstream
ROOT = Path(__file__).resolve().parents[2]
def _build(context, repo_name, task=None):
    repo = ROOT / 'models' / '01_visual' / repo_name
    return build_upstream(replace(context, repo=repo), task)
def build_laps(context, task=None): return _build(context, 'OSTrack_LAPS', task)
def build_ssfm(context, task=None): return _build(context, 'OSTrack_SSFM', task)
