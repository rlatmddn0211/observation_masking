"""Frozen comparison 92, with distinct implementation identity for repair 93."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
VERSION = "96_event_aligned_mask_confirmation_v1"
IMPLEMENTATION = VERSION
VERSION_DIR = next(path for path in (HERE, *HERE.parents) if path.name == IMPLEMENTATION)
ROOT = VERSION_DIR.parent
PRIOR = ROOT / VERSION / "results/20261120T080946Z_mask_8351425e"
BASELINE = ROOT / "81_basic_sac_observation_campaign_v1/results/20261102T085036Z_observation_8e858967"
PREFLIGHT = ROOT / "90_do_masking_preflight_v1/results/20261120T061553Z_preflight_1619148d"
PYTHON = ROOT / "13_e0_e3_autonomous_queue_v1/.venv/Scripts/python.exe"
PREDECESSOR = ROOT.parent / "Research_Team/runs/dose_reuse_replication_20261118"
PARENTS = ("R03", "R05")
ARMS = ("BASE", "FULL", "PRE", "POST")
DONORS = ("R01", "R02", "R04")
TASKS = ("DO", "DC", "PU", "BP")
FUTURES = ("F01", "F02")
START = 1_000_000
POST = (16000, 32000, 64000, 128000, 256000, 512000, 768000, 1024000)
HORIZON = 500
TRAIN = 1_024_000
EVAL = 1_600_000
TECH = 10_000
AUX_WEIGHT = 0.10
AUX_BATCH = 8


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace and path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + "." + uuid4().hex[:8] + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def parent_path(parent):
    require(parent in PARENTS, "Unplanned parent")
    return BASELINE / "runs" / parent / "checkpoints/full/1000000"


def seed(*parts):
    key = json.dumps([VERSION, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def streams(parent, future):
    roles = ("task_order", "reset_goal", "learning", "replay", "sample", "head")
    return {role: seed(parent, future, role) for role in roles}


def pin_sources(directory):
    return {
        p.relative_to(directory).as_posix(): sha(p)
        for p in sorted(Path(directory).rglob("*"))
        if p.is_file() and p.suffix in (".py", ".json", ".md", ".txt", ".ps1")
        and "__pycache__" not in p.parts
    }


def check_prepared(campaign):
    config = read(campaign / "preparation.json")
    require(config["version"] == VERSION and config["implementation"] == IMPLEMENTATION,
            "Comparison or repair version mismatch")
    require(pin_sources(campaign / "src") == config["source_hashes"], "Frozen source changed")
    for name, digest in config["frozen_files"].items():
        require(sha(campaign / name) == digest, "Frozen input changed: " + name)
    prior = config["prior_technical_cost"]
    require(sha(prior["journal"]) == prior["sha256"] and 0 < prior["issued"] < TECH,
            "Failed-attempt technical debit changed or exceeds cap")
    return config
