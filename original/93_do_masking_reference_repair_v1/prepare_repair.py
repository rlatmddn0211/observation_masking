"""Pin the original comparison and carry its failed technical debit forward."""
import json
import shutil
from uuid import uuid4

from common import (HERE, IMPLEMENTATION, PRIOR, TECH, VERSION, VERSION_DIR,
                    pin_sources, read, require, sha, utc, write)


def main():
    original = read(PRIOR / "preparation.json")
    require(original["version"] == VERSION and pin_sources(PRIOR / "src") == original["source_hashes"],
            "Original source pin mismatch")
    require(read(PRIOR / "queue_status.json")["stage"] == "stopped_on_error",
            "The original queue still needs inspection")
    require({p.name for p in (PRIOR / "jobs").iterdir()} == {"TECH"},
            "A scientific job may have been issued by the original queue")
    require((PRIOR / "jobs/TECH/FAILED.json").is_file()
            and "string indices must be integers" in read(PRIOR / "jobs/TECH/FAILED.json")["error"],
            "Repair applies only to the preserved trajectory-reference failure")
    journal = PRIOR / "jobs/TECH/costs/technical_control_journal.bin"
    data = journal.read_bytes()
    issued, completed = data.count(b"I"), data.count(b"C")
    actual = read(journal.with_name("technical_costs.json"))
    require(issued == actual["issued_charged"] and completed == actual["completed_transitions"]
            and data == b"IC" * issued and 0 < issued < TECH, "Previous technical journal disagrees")

    stamp = utc()[:19].replace("-", "").replace(":", "") + "Z"
    campaign = VERSION_DIR / "results" / f"{stamp}_repair_{uuid4().hex[:8]}"
    campaign.mkdir(parents=True, exist_ok=False)
    src = campaign / "src"
    src.mkdir()
    try:
        for path in HERE.iterdir():
            if path.is_file() and path.suffix in (".py", ".md"):
                shutil.copy2(path, src / path.name)
        shutil.copytree(HERE / "baseline81", src / "baseline81",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        source_hashes = pin_sources(src)
        baseline_pins = {p: h for p, h in original["source_hashes"].items() if p.startswith("baseline81/")}
        require({p: h for p, h in source_hashes.items() if p.startswith("baseline81/")} == baseline_pins,
                "Pinned baseline implementation changed")
        require(source_hashes["mask.py"] == original["source_hashes"]["mask.py"], "Mask implementation changed")
        for name, digest in original["frozen_files"].items():
            require(sha(PRIOR / name) == digest, "Original input changed: " + name)
            shutil.copy2(PRIOR / name, campaign / name)
            require(sha(campaign / name) == digest, "Copied input changed: " + name)
        write(campaign / "preparation.json", {
            **original, "implementation": IMPLEMENTATION, "prepared_at": utc(), "source_hashes": source_hashes,
            "repair_of": str(PRIOR), "repair_failure_sha256": sha(PRIOR / "jobs/TECH/FAILED.json"),
            "prior_technical_cost": {
                "issued": issued, "completed": completed, "journal": str(journal), "sha256": sha(journal),
            },
            "remaining_technical_steps": TECH - issued,
        })
    except BaseException as exc:
        write(campaign / "PREPARATION_FAILED.json", {"error": repr(exc), "at": utc()})
        raise
    print(json.dumps({"campaign": str(campaign), "prior_technical": issued,
                      "remaining_technical": TECH - issued, "planned_branches": 16}))


if __name__ == "__main__":
    main()
