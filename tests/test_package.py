from pathlib import Path

import yaml

import transmobil

ROOT = Path(__file__).resolve().parents[1]


def test_version() -> None:
    assert transmobil.__version__


def test_split_is_temporal_and_disjoint() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "simulator.yaml").read_text(encoding="utf-8"))
    parts = [set(cfg["split"][k]) for k in ("train", "calibration", "validation", "test")]
    assert sum(len(p) for p in parts) == len(set().union(*parts)) == 12
    assert max(cfg["split"]["train"]) < min(cfg["split"]["calibration"]) < min(cfg["split"]["validation"])
    assert "arrival_ts" in cfg["forbidden_features"]
