"""Prepare the immutable experiment inputs without simulator or model calls."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np

from common import (ARMS, BASELINE, DONORS, EVAL, FUTURES, HERE, PARENTS,
                    POST, PREFLIGHT, PREDECESSOR, PYTHON, ROOT, TECH, TRAIN,
                    VERSION, VERSION_DIR, parent_path, pin_sources, read,
                    require, seed, sha, streams, utc, write)
from mask import validate_masks


def pin_originals():
    receipt = read(PREFLIGHT / "FINAL_STATUS.json")
    require(receipt["execution_status"] == "complete", "Experiment 90 preflight incomplete")
    selected = {}
    for parent in PARENTS:
        manifest_path = parent_path(parent) / "checkpoint_manifest.json"
        old = next(row for row in receipt["parents"] if row["parent"] == parent)
        require(sha(manifest_path) == old["manifest_sha256"], "Parent manifest changed: " + parent)
        manifest = read(manifest_path)
        for name, digest in manifest["files"].items():
            require(sha(parent_path(parent) / name) == digest, f"Parent payload changed: {parent}/{name}")
        selected[parent] = old["manifest_sha256"]
    return selected


def archive(campaign, preflight_refs):
    path = PREFLIGHT / "episode_window_support.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    origins = sorted(
        (r for r in rows if r["run_id"] in DONORS and r["example_window_status"] == "eligible"),
        key=lambda r: (r["run_id"], int(r["episode_id"])),
    )
    counts = Counter(row["run_id"] for row in origins)
    require(counts == {"R01": 327, "R02": 430, "R04": 275}, "Fixed donor support changed")
    obs, actions, targets, ids = [], [], [], []
    refs = []
    for row in origins:
        path = (ROOT / row["origin"]).resolve()
        expected = BASELINE / "runs" / row["run_id"] / "training_transitions"
        require(path.parent == expected and path.name.endswith("_DO.npz"), "Donor source is outside DO training")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        require(digest == preflight_refs[row["origin"]], "Frozen trajectory changed: " + row["origin"])
        t = int(row["first_approach_step"])
        start, end = t - 16, t + 15
        require(1 <= start <= end and end + 80 <= 500, "Window would cross an episode boundary")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            obs.append(z["next_obs_actual"][start - 1:end])
            actions.append(z["action_executed"][start - 1:end])
            q = z["joint_position"]
            targets.append(float(q[end - 1] - q[end + 79]))
            ids.append(z["transition_id"][start - 1:end])
        refs.append({
            "source": row["origin"], "sha256": digest, "bytes": len(data),
            "run_id": row["run_id"], "episode_id": int(row["episode_id"]),
            "first_approach": t, "obs_start": start, "obs_end": end, "target_step": end + 80,
        })
    x, a, y, ids = map(np.stack, (obs, actions, targets, ids))
    require(x.shape == (1032, 32, 43) and a.shape == (1032, 32, 4)
            and len(np.unique(ids)) == ids.size, "Archive shape or transition IDs changed")
    require(x.dtype == a.dtype == np.float32 and np.isfinite(x).all()
            and np.isfinite(a).all() and np.isfinite(y).all() and np.all(x[:, :, -4:] == [1, 0, 0, 0]),
            "Invalid original aux values")
    validate_masks(x)
    np.savez_compressed(campaign / "archive.npz", observations=x, actions=a, target_m=y, transition_ids=ids)
    write(campaign / "archive_sources.json", refs)
    return {
        "donors": dict(counts), "episodes": len(y), "target_center_m": float(y.mean()),
        "target_scale_m": max(0.001, float(y.std())), "target_std_m": float(y.std()),
        "target_min_m": float(y.min()), "target_max_m": float(y.max()),
        "all_mask_checks_pass": True,
    }


def prepare(campaign):
    parents = pin_originals()
    baseline_copy = campaign / "src" / "baseline81"
    parent_files = read(parent_path(PARENTS[0]) / "checkpoint_manifest.json")["source_hashes"]
    for name, digest in parent_files.items():
        require(sha(baseline_copy / name) == digest, "Exact 81 baseline source mismatch: " + name)
    require(PYTHON.is_file(), "Original pinned Python launcher missing")

    with (PREFLIGHT / "input_receipt.jsonl").open(encoding="utf-8") as stream:
        refs = {row["path"]: row["sha256"] for row in map(json.loads, stream)}
    case_manifest = BASELINE / "evaluation_cases/manifest.json"
    require(sha(case_manifest) == refs[case_manifest.relative_to(ROOT).as_posix()], "Case bank changed")
    panel = read(case_manifest)
    require(len(panel["cases"]) == 64 and len({c["physical_case_id"] for c in panel["cases"]}) == 64,
            "Unexpected evaluation case bank")
    shutil.copy2(case_manifest, campaign / "cases.json")
    for case in panel["cases"]:
        require(sha(BASELINE / "evaluation_cases" / (case["initial_case_id"] + ".pkl"))
                == case["snapshot"]["sha256"], "Evaluation snapshot hash mismatch")
    feature = BASELINE / "evaluation_cases/feature_schema_DO.json"
    require(sha(feature) == refs[feature.relative_to(ROOT).as_posix()], "DO geometry source changed")
    shutil.copy2(feature, campaign / "do_features.json")
    archive_receipt = archive(campaign, refs)

    cells = [{"parent": p, "future": f, "arm": a, "cell": f"{p}_{f}_{a}"}
             for p in PARENTS for f in FUTURES for a in ARMS]
    random.Random(seed("cell_order")).shuffle(cells)
    for i, cell in enumerate(cells, start=1):
        cell["order"] = i
        cell["streams"] = streams(cell["parent"], cell["future"])
    write(campaign / "plan.json", cells)
    launch = PREDECESSOR / "out/launches/04.json"
    record = read(launch)
    require(record["completion_driven"] is True and len(record["manifest_sha256"]) == 64,
            "Predecessor manifest pin unavailable")
    receipts = ("cases.json", "do_features.json", "archive_sources.json", "archive.npz", "plan.json")
    write(campaign / "preparation.json", {
        "version": VERSION, "prepared_at": utc(), "parents": parents, "archive": archive_receipt,
        "launch_requested_after": str(PREDECESSOR), "predecessor_launch_file": str(launch),
        "predecessor_launch_sha256": sha(launch), "predecessor_manifest_sha256": record["manifest_sha256"],
        "predecessor_expected_jobs": 88, "predecessor_coordinator_pid": record["pid"],
        "train_cap": TRAIN, "eval_cap": EVAL, "technical_cap": TECH,
        "python": str(PYTHON), "source_hashes": pin_sources(campaign / "src"),
        "frozen_files": {name: sha(campaign / name) for name in receipts},
        "new_environment_steps": 0, "new_policy_forwards": 0, "new_learner_updates": 0,
        "checkpoints": list(POST),
    })


def main():
    stamp = utc()[:19].replace("-", "").replace(":", "") + "Z"
    campaign = VERSION_DIR / "results" / f"{stamp}_mask_{uuid4().hex[:8]}"
    campaign.mkdir(parents=True, exist_ok=False)
    src = campaign / "src"
    src.mkdir()
    for path in HERE.iterdir():
        if path.is_file() and path.suffix in (".py", ".md"):
            shutil.copy2(path, src / path.name)
    shutil.copytree(ROOT / "85_onset_reuse_pilot_v1/baseline81", src / "baseline81",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    try:
        prepare(campaign)
    except BaseException as exc:
        write(campaign / "PREPARATION_FAILED.json", {"error": repr(exc), "at": utc()})
        raise
    print(json.dumps({"campaign": str(campaign), "status": "prepared", "new_environment_steps": 0}))


if __name__ == "__main__":
    main()
