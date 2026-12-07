"""Resolve known artifact path fields without rewriting historical records."""
from __future__ import annotations
import os
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

LEGACY_PROJECT = PureWindowsPath(r"D:\BioAlgo\cna_wgd_agent")
LEGACY_WSL_PROJECT = Path('/mnt/d/BioAlgo/cna_wgd_agent')
LEGACY_EXTERNAL_RUNS = PureWindowsPath(r'C:\bioalgo_runs\cna_wgd_agent')
LEGACY_WSL_EXTERNAL_RUNS = Path('/mnt/c/bioalgo_runs/cna_wgd_agent')
LEGACY_SPATIAL = PureWindowsPath(r'C:\cSCC_five_patients_20261003\spatial_RNA')
LEGACY_WSL_SPATIAL = Path('/mnt/c/cSCC_five_patients_20261003/spatial_RNA')


def _configured_root(variable: str) -> Path | None:
    value = os.environ.get(variable)
    if value is None:
        return None
    path = Path(value)
    if not value.strip() or not path.is_absolute():
        raise ValueError(variable + ' must be an absolute directory path')
    return path.resolve()


def _remap_legacy(value, mappings) -> Path | None:
    for prefix, destination in mappings:
        try:
            relative = value.relative_to(prefix)
        except ValueError:
            continue
        result = destination.joinpath(*relative.parts).resolve()
        if not result.is_relative_to(destination):
            raise ValueError('Legacy artifact escapes its mapped root')
        return result
    return None


def resolve_artifact(value: str | Path, *, root: Path | None = None, base: Path | None = None) -> Path:
    """Call only for path-valued fields, never URLs or arbitrary source text."""
    root = (root or Path(__file__).resolve().parents[2]).resolve()
    external = _configured_root('BIOALGO_LEGACY_EXTERNAL_RUNS_ROOT')
    spatial = _configured_root('BIOALGO_LEGACY_SPATIAL_ROOT')
    text = str(value)
    win = PureWindowsPath(text)
    if win.drive or text.startswith("\\\\"):
        mappings = [(LEGACY_PROJECT, root)]
        if external is not None:
            mappings.append((LEGACY_EXTERNAL_RUNS, external))
        if spatial is not None:
            mappings.append((LEGACY_SPATIAL, spatial))
        result = _remap_legacy(win, mappings)
        if result is None:
            raise ValueError("Unresolvable legacy path outside the verified prefixes")
        return result
    if urlsplit(text).scheme:
        raise ValueError("URL is not an artifact path")
    normalized = Path(text.replace("\\", "/"))
    if normalized.is_absolute():
        mappings = [(LEGACY_WSL_PROJECT, root)]
        if external is not None:
            mappings.append((LEGACY_WSL_EXTERNAL_RUNS, external))
        if spatial is not None:
            mappings.append((LEGACY_WSL_SPATIAL, spatial))
        result = _remap_legacy(normalized, mappings)
        return result if result is not None else normalized
    anchor = (base or root).resolve()
    result = (anchor / normalized).resolve()
    if not result.is_relative_to(anchor):
        raise ValueError("Relative artifact escapes its declared base")
    return result


def artifact_ref(path: str | Path, root: Path | None = None) -> str:
    root = (root or Path(__file__).resolve().parents[2]).resolve()
    resolved = Path(path).resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(resolved)
