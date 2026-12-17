"""Check the frozen design outputs independently of archive construction."""
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(preparation):
    status = read(preparation / "OFFLINE_STATUS.json")
    spec = read(preparation / "source_snapshot/protocol.json")
    seeds = read(preparation / "seed_manifest.json")
    checksums = {**status["prepared_hashes"], "archive.npz": status["archive"]["prepared_archive_sha256"]}
    for name, expected in checksums.items():
        require(hashlib.sha256((preparation / name).read_bytes()).hexdigest() == expected,
                f"Changed preparation output: {name}")

    archive_plan = rows(preparation / "archive_plan.csv")
    for donor in spec["source"]["donors"]:
        group = [row for row in archive_plan if row["donor"] == donor]
        require(Counter(r["post_start_index"] for r in group)
                == Counter(r["shuffle_start_index"] for r in group), f"Unmatched positions: {donor}")
    require(len(archive_plan) == len({(r["donor"], r["episode_id"]) for r in archive_plan}) == 784,
            "Duplicate or missing source window")
    require(Counter(int(row["overlap_steps"]) for row in archive_plan) == {0: 348, 2: 172, 8: 264},
            "Unexpected shuffled overlap for the frozen seed")
    with np.load(preparation / "archive.npz", allow_pickle=False) as archive:
        event = np.array([int(r["post_start_index"]) for r in archive_plan])
        control = np.array([int(r["shuffle_start_index"]) for r in archive_plan])
        require(np.array_equal(archive["event_offset"], event)
                and np.array_equal(archive["shuffle_offset"], control)
                and np.array_equal(archive["event_marker"], np.arange(32)[None, :] == event[:, None])
                and len(np.unique(archive["transition_ids"])) == 784 * 32,
                "Event markers, control starts or transition identifiers differ")
    bank = seeds["evaluation_candidates"]
    require(Counter(r["task_id"] for r in bank) == dict.fromkeys(spec["tasks"], 48)
            and len({r[k] for r in bank for k in ("reset_seed", "action_seed")}) == 384
            and len(seeds["pilot_physical_case_ids"]) == 64, "Evaluation seed or exclusion bank differs")
    execution = rows(preparation / "execution_plan.csv")
    branches = [r for r in execution if r["stage"] == "continuation"]
    require(len(execution) == 20 and len(branches) == 16
            and {(r["parent"], r["arm"]) for r in branches}
            == {(p, a) for p in spec["parents"] for a in spec["arms"]}
            and all(row["parent"] == row["shared_start"] for row in branches),
            "Shared-parent branching differs")
    require(sum(int(row["train_transitions"]) for row in execution) == 20_384_000
            and (4 + 16 * 6) * 128 * 500 == status["budgets"]["evaluation"]
            and status["budgets"]["total_cap"] == 26_824_000
            and all(value == 0 for value in status["actual"].values()), "Budget or current cost differs")
    return {"status": "passed", "checks": [
        "prepared output hashes", "within-donor mask positions and overlap",
        "common event marker and transition identities", "candidate case seeds and old case exclusion",
        "branch pairing and planned budget"], "actual_environment_transitions": 0}


def main(preparation):
    require(preparation.parent == HERE / "preparation", "Verification expects an existing preparation directory")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = HERE / "verification" / f"{stamp}_{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "verify_prepared.py"
    shutil.copy2(Path(__file__), snapshot)
    receipt = {"source_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
               "preparation": preparation.relative_to(HERE).as_posix()}
    try:
        receipt.update(verify(preparation))
    except BaseException as error:
        receipt.update(status="failed", error=repr(error))
        raise
    finally:
        with (out / "verification.json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
    print(out.as_posix())


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
