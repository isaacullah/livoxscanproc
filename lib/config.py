from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import re
import tomli


@dataclass(frozen=True)
class StageConfig:
    name: str
    enabled: bool
    output: bool
    params: Dict[str, Any]


@dataclass
class Paths:
    project_dir: Path
    manifest_name: str = "manifest.toml"

    @property
    def stations_csv(self) -> Path:
        return self.project_dir / "stations.csv"

    @property
    def output_root(self) -> Path:
        return self.project_dir / "output"

    @property
    def manifest_path(self) -> Path:
        return self.output_root / self.manifest_name

    def ensure_output_root(self) -> Path:
        self.output_root.mkdir(parents=True, exist_ok=True)
        return self.output_root

    def ensure_stage_dir(self, stage_name: str) -> Path:
        p = self.output_root / stage_name
        p.mkdir(parents=True, exist_ok=True)
        return p


@dataclass
class Config:
    project_dir: Path
    manifest_name: str
    stages_in_order: List[StageConfig]
    raw: Dict[str, Any]
    paths: Paths

    def stage(self, name: str) -> Optional[StageConfig]:
        for s in self.stages_in_order:
            if s.name == name:
                return s
        return None


_STAGE_HEADER_RE = re.compile(r"^\s*\[\s*([A-Za-z0-9_\-]+)\s*\]\s*$")


def _stage_order_from_text(toml_text: str) -> List[str]:
    """Extract stage table headers in appearance order.

    We treat any [name] table as a stage, except reserved names.
    Nested tables are not expected in this minimal TOML.
    """
    order: List[str] = []
    seen = set()
    for line in toml_text.splitlines():
        m = _STAGE_HEADER_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        if name in {"project", "inputs", "outputs"}:
            continue
        if name not in seen:
            order.append(name)
            seen.add(name)
    return order


def load(toml_path: str | Path) -> Config:
    toml_path = Path(toml_path)
    data_bytes = toml_path.read_bytes()
    text = data_bytes.decode("utf-8", errors="replace")
    raw = tomli.loads(text)

    project_dir = Path(raw.get("project_dir", ""))
    if not str(project_dir):
        raise ValueError("TOML must define project_dir")

    manifest_name = raw.get("manifest_name", "manifest.toml")

    stage_order = _stage_order_from_text(text)
    if not stage_order:
        # Fallback: use dict insertion order for tables
        stage_order = [k for k, v in raw.items() if isinstance(v, dict)]

    stages: List[StageConfig] = []
    for stage_name in stage_order:
        tbl = raw.get(stage_name)
        if not isinstance(tbl, dict):
            continue
        enabled = bool(tbl.get("enabled", False))
        output = bool(tbl.get("output", False))
        params = {k: v for k, v in tbl.items() if k not in {"enabled", "output"}}
        stages.append(StageConfig(stage_name, enabled, output, params))

    paths = Paths(project_dir=project_dir, manifest_name=manifest_name)

    return Config(
        project_dir=project_dir,
        manifest_name=manifest_name,
        stages_in_order=stages,
        raw=raw,
        paths=paths,
    )
