"""Freeze a 96 execution snapshot from the verified 95 design and 94 learner."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DESIGN = ROOT / "95_event_aligned_mask_confirmation_design_v1"
PREP = DESIGN / "preparation/20261204T053221Z_f72be8bf"
VERIFIED = DESIGN / "verification/20261204T053411Z_93227585/verification.json"
ORIGIN = ROOT / "94_do_masking_long_continuation_v1/results/20261127T070345Z_extended_48a49e05"
sys.path.insert(0, str(ORIGIN / "src"))
from common import pin_sources, read, require, sha, utc, write


def replace_once(path, before, after):
    text = path.read_text(encoding="utf-8")
    require(text.count(before) == 1, f"Snapshot anchor differs: {path.name} {before}")
    path.write_text(text.replace(before, after), encoding="utf-8", newline="\n")


def main():
    status, verification = read(PREP / "OFFLINE_STATUS.json"), read(VERIFIED)
    protocol_path = PREP / "source_snapshot/protocol.json"
    protocol = read(protocol_path)
    require(sha(protocol_path) == sha(DESIGN / "protocol.json"), "95 specification changed")
    require(verification["status"] == "passed"
            and verification["preparation"] == PREP.relative_to(DESIGN).as_posix()
            and status["status"] == "offline_preparation_passed", "95 preparation is not verified")
    origin = read(ORIGIN / "preparation.json")
    require(pin_sources(ORIGIN / "src") == origin["source_hashes"], "94 source changed")
    require(Path(sys.executable).resolve() == (ROOT / protocol["source"]["python"]).resolve(), "Wrong environment")
    expected = {**status["prepared_hashes"], "archive.npz": status["archive"]["prepared_archive_sha256"]}
    for name, digest in expected.items():
        require(sha(PREP / name) == digest, f"Changed input: {name}")

    baseline = ROOT / protocol["source"]["baseline_campaign"]
    technical_checkpoint = baseline / "runs/R03/checkpoints/full/1000000"
    marker = read(technical_checkpoint / "COMPLETE.json")
    require(sha(technical_checkpoint / "checkpoint_manifest.json") == marker["checkpoint_manifest_sha256"],
            "Technical source checkpoint differs")
    stamp = utc()[:19].replace("-", "").replace(":", "") + "Z"
    campaign = HERE / "results" / f"{stamp}_alignment_{uuid4().hex[:8]}"
    campaign.mkdir(parents=True, exist_ok=False)
    src = campaign / "src"
    src.mkdir()
    try:
        shutil.copytree(ORIGIN / "src/baseline81", src / "baseline81",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("common.py", "worker.py", "report.py"):
            shutil.copy2(ORIGIN / "src" / name, src / name)
        for name in ("README.md", "prepare.py", "run.py", "mask.py", "report96.py"):
            shutil.copy2(HERE / name, src / name)
        replace_once(src / "common.py", 'VERSION = "94_do_masking_long_continuation_v1"',
                     f'VERSION = "{HERE.name}"')
        replace_once(src / "worker.py", "nn.Linear(width + 6, 16)", "nn.Linear(width + 7, 16)")
        replace_once(src / "worker.py", 'mask_fields(self.data["observations"][indices], self.arm)',
                     'mask_fields(self.data["observations"][indices], self.arm,\n'
                     '                                 self.data["event_offset"][indices], self.data["shuffle_offset"][indices],\n'
                     '                                 self.data["event_marker"][indices])')
        replace_once(src / "worker.py", '("observations", "actions", "target_m")',
                     '("observations", "actions", "target_m", "event_offset", "shuffle_offset", "event_marker")')
        replace_once(src / "worker.py", "92_000_000_000 + cell", "96_000_000_000 + cell")
        sources = pin_sources(src)
        require(all(sources[name] == digest for name, digest in origin["source_hashes"].items()
                    if name.startswith("baseline81/")), "Copied baseline stack differs")
        inputs = {name: PREP / name for name in expected}
        inputs.update({"protocol.json": protocol_path, "design_offline_status.json": PREP / "OFFLINE_STATUS.json",
                       "design_verification.json": VERIFIED, "do_features.json": ORIGIN / "do_features.json"})
        hashes = {}
        for name, path in inputs.items():
            hashes[name] = sha(path)
            shutil.copy2(path, campaign / name)
        write(campaign / "preparation.json", {
            "implementation": HERE.name, "source_hashes": sources, "input_hashes": hashes,
            "archive": status["archive"], "design_preparation": str(PREP),
            "technical_checkpoint": str(technical_checkpoint),
            "technical_checkpoint_manifest_sha256": marker["checkpoint_manifest_sha256"],
            "minimum_launch_free_gib": status["resources"]["disk_request_with_20pct_and_12GiB_reserve"],
            "prepared_at": utc(), "python": sys.executable,
        })
        write(campaign / "status.json", {"stage": "prepared", "at": utc(), "campaign": str(campaign)})
    except BaseException as exc:
        write(campaign / "PREPARATION_FAILED.json", {"error": repr(exc), "at": utc()})
        raise
    print(json.dumps({"campaign": str(campaign), "inputs": hashes, "branches": 16}))


if __name__ == "__main__":
    main()
