"""Locate the study IDs for analysis scripts independently of the run store."""

import os
from pathlib import Path

import yaml


def ledger_path():
    override = os.getenv("CDP_EVIDENCE")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "docs" / "evidence.yaml"


def read_studies(path=None):
    selected = path or ledger_path()
    values = yaml.safe_load(selected.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"Expected a mapping of study names to IDs in {selected}")
    return values
