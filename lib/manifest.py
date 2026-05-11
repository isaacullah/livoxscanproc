from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import os
import tempfile


@dataclass
class RunBlock:
    timestamp_utc: str
    project_dir: str
    output_dir: str
    status: str = "failed"  # success|failed
    failed_stage: str = ""
    error_message: str = ""


@dataclass
class InputsBlock:
    stations_csv: str
    stations_rows_total: int = 0
    stations_rows_used: int = 0


@dataclass
class StageRow:
    name: str
    enabled: bool
    output: bool
    output_subdir: str = ""


@dataclass
class ScanRow:
    scan_id: str
    source_file: str
    status: str
    error_message: str = ""


@dataclass
class Manifest:
    manifest_version: str = "0.1"
    run: RunBlock = field(default_factory=lambda: RunBlock(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        project_dir="",
        output_dir="",
    ))
    inputs: InputsBlock = field(default_factory=lambda: InputsBlock(stations_csv=""))
    stages: List[StageRow] = field(default_factory=list)
    scans: List[ScanRow] = field(default_factory=list)


def new_manifest(project_dir: Path, output_dir: Path, stations_csv: Path) -> Manifest:
    m = Manifest()
    m.run.project_dir = str(project_dir)
    m.run.output_dir = str(output_dir)
    m.inputs.stations_csv = str(stations_csv)
    return m


def set_stage_list(m: Manifest, stage_rows: List[Dict[str, Any]]) -> None:
    m.stages = []
    for r in stage_rows:
        name = str(r["name"])
        enabled = bool(r.get("enabled", False))
        output = bool(r.get("output", False))
        output_subdir = name if output else ""
        m.stages.append(StageRow(name=name, enabled=enabled, output=output, output_subdir=output_subdir))


def set_scans_used(m: Manifest, scans_used: List[Dict[str, str]], *, status: str, error_message: str = "") -> None:
    m.scans = []
    for r in scans_used:
        m.scans.append(ScanRow(
            scan_id=str(r["scan_id"]),
            source_file=str(r["source_file"]),
            status=status,
            error_message=error_message if status == "failed" else "",
        ))


def _toml_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _write_toml(m: Manifest) -> str:
    lines: List[str] = []
    lines.append("# livoxscanproc manifest")
    lines.append("# Automatically generated. Overwritten on each run.")
    lines.append("")
    lines.append(f'manifest_version = "{_toml_escape(m.manifest_version)}"')
    lines.append("")

    # [run]
    lines.append("[run]")
    lines.append(f'timestamp_utc = "{_toml_escape(m.run.timestamp_utc)}"')
    lines.append(f'project_dir = "{_toml_escape(m.run.project_dir)}"')
    lines.append(f'output_dir = "{_toml_escape(m.run.output_dir)}"')
    lines.append(f'status = "{_toml_escape(m.run.status)}"')
    lines.append(f'failed_stage = "{_toml_escape(m.run.failed_stage)}"')
    lines.append(f'error_message = "{_toml_escape(m.run.error_message)}"')
    lines.append("")

    # [inputs]
    lines.append("[inputs]")
    lines.append(f'stations_csv = "{_toml_escape(m.inputs.stations_csv)}"')
    lines.append(f'stations_rows_total = {int(m.inputs.stations_rows_total)}')
    lines.append(f'stations_rows_used = {int(m.inputs.stations_rows_used)}')
    lines.append("")

    # [[stages]]
    for st in m.stages:
        lines.append("[[stages]]")
        lines.append(f'name = "{_toml_escape(st.name)}"')
        lines.append(f'enabled = {str(bool(st.enabled)).lower()}')
        lines.append(f'output = {str(bool(st.output)).lower()}')
        lines.append(f'output_subdir = "{_toml_escape(st.output_subdir)}"')
        lines.append("")

    # [[scans]]
    for sc in m.scans:
        lines.append("[[scans]]")
        lines.append(f'scan_id = "{_toml_escape(sc.scan_id)}"')
        lines.append(f'source_file = "{_toml_escape(sc.source_file)}"')
        lines.append(f'status = "{_toml_escape(sc.status)}"')
        lines.append(f'error_message = "{_toml_escape(sc.error_message)}"')
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_manifest_toml(m: Manifest, path: Path) -> None:
    """Atomic overwrite."""
    path = Path(path)
    txt = _write_toml(m)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(txt)
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
