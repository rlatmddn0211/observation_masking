"""Prepare an immutable implementation and input receipt from the completed pilot."""
from __future__ import annotations

import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path
from uuid import uuid4

import spec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORIGIN = ROOT / spec.ORIGIN_RELATIVE
sys.path.insert(0, str(ORIGIN / "src"))
from common import pin_sources, read, require, sha, utc, write

EVALUATION_OUTPUTS = {"eval", "evaluation_transitions"}


def tree_bytes(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def replace_once(path, old, new):
    content = path.read_text(encoding="utf-8")
    require(content.count(old) == 1, f"Source adaptation anchor differs: {path.name}")
    path.write_text(content.replace(old, new), encoding="utf-8", newline="\n")


def collect_inputs(plan, pilot):
    inputs = {}
    storage = {"training_per_round": 0, "checkpoints_per_round": 0, "evaluations_pilot": 0}

    def pin(path, expected=None):
        digest = sha(path)
        require(expected is None or expected == digest, f"Pilot input changed: {path}")
        inputs[path.relative_to(ORIGIN).as_posix()] = digest
        return digest

    for name, digest in pilot["frozen_files"].items():
        pin(ORIGIN / name, digest)
    for parent in sorted({cell["parent"] for cell in plan}):
        pin(ORIGIN / "jobs" / f"START_{parent}" / "eval/000000.json")
    for cell in plan:
        job = ORIGIN / "jobs" / cell["cell"]
        receipt = read(job / "COMPLETE.json")
        require(receipt["train"] == spec.PILOT_END and receipt["evaluations"] == 192,
                f"Pilot job incomplete: {cell['cell']}")
        pin(job / "COMPLETE.json")
        for step in spec.PILOT_EVALUATIONS:
            pin(job / "eval" / f"{step:06d}.json")
        ckpt = job / "checkpoints/064000"
        marker = read(ckpt / "COMPLETE.json")
        require(marker["cell"] == cell and marker["streams"] == cell["streams"]
                and marker["step"] == spec.START + spec.PILOT_END,
                f"Checkpoint lineage differs: {cell['cell']}")
        pin(ckpt / "COMPLETE.json")
        manifest_path = ckpt / "learner/checkpoint_manifest.json"
        pin(manifest_path, marker["learner_manifest_sha256"])
        pin(ckpt / "learner/COMPLETE.json")
        manifest = read(manifest_path)
        require(manifest["step"] == marker["step"] and manifest["updates"] == marker["step"] - 1000,
                "Pilot learner counters differ")
        for name, digest in manifest["files"].items():
            require(Path(name).name == name, f"Invalid manifest path: {name}")
            pin(ckpt / "learner" / name, digest)
        if cell["arm"] != "BASE":
            pin(ckpt / "aux.pt", marker["aux_file_sha256"])
        storage["checkpoints_per_round"] += tree_bytes(ckpt)
        storage["evaluations_pilot"] += sum(tree_bytes(job / name) for name in EVALUATION_OUTPUTS)
        storage["training_per_round"] += sum(
            tree_bytes(p) if p.is_dir() else p.stat().st_size
            for p in job.iterdir() if p.name not in EVALUATION_OUTPUTS | {"checkpoints"}
        )
    return inputs, storage


def main():
    pilot = read(ORIGIN / "preparation.json")
    status = read(ORIGIN / "FINAL_STATUS.json")
    require(status["status"] == "complete" and status["completed_branches"] == spec.BRANCH_COUNT,
            "Pilot has missing branches")
    require(pin_sources(ORIGIN / "src") == pilot["source_hashes"], "Pilot source changed")
    plan = read(ORIGIN / "plan.json")
    expected = {(p, f, a) for p in ("R03", "R05") for f in ("F01", "F02")
                for a in ("BASE", "FULL", "PRE", "POST")}
    require(len(plan) == spec.BRANCH_COUNT
            and {(c["parent"], c["future"], c["arm"]) for c in plan} == expected
            and [c["order"] for c in plan] == list(range(1, spec.BRANCH_COUNT + 1)), "Pilot plan differs")
    inputs, storage = collect_inputs(plan, pilot)
    inputs["preparation.json"] = sha(ORIGIN / "preparation.json")
    inputs["FINAL_STATUS.json"] = sha(ORIGIN / "FINAL_STATUS.json")
    cases = read(ORIGIN / "cases.json")["cases"]
    require(len({c["physical_case_id"] for c in cases}) == spec.EPISODES_PER_PANEL
            and Counter(c["task_id"] for c in cases) == Counter(DO=16, DC=16, PU=16, BP=16),
            "Panel denominators differ")
    estimate = math.ceil(
        len(spec.ROUND_ENDS) * (storage["training_per_round"] + storage["checkpoints_per_round"])
        + len(spec.EVALUATIONS) * storage["evaluations_pilot"] / len(spec.PILOT_EVALUATIONS)
    )
    launch_needed = spec.DISK_RESERVE + math.ceil(estimate * 1.25)
    free = shutil.disk_usage(HERE).free
    python = ROOT / spec.PYTHON_RELATIVE
    require(python.is_file(), "Pinned Python is missing")

    stamp = utc()[:19].replace("-", "").replace(":", "") + "Z"
    campaign = HERE / "results" / f"{stamp}_extended_{uuid4().hex[:8]}"
    campaign.mkdir(parents=True, exist_ok=False)
    src = campaign / "src"
    src.mkdir()
    try:
        for name in ("common.py", "worker.py", "mask.py", "report.py"):
            shutil.copy2(ORIGIN / "src" / name, src / name)
        shutil.copytree(ORIGIN / "src/baseline81", src / "baseline81",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        replace_once(src / "common.py", 'VERSION = "92_do_masking_pilot_v1"',
                     f'VERSION = "{spec.VERSION}"')
        replace_once(src / "common.py", 'IMPLEMENTATION = "93_do_masking_reference_repair_v1"',
                     "IMPLEMENTATION = VERSION")
        replace_once(src / "common.py", "POST = (16_000, 32_000, 64_000)",
                     f"POST = {spec.PILOT_EVALUATIONS + spec.EVALUATIONS!r}")
        replace_once(src / "worker.py", "190 + 4 * cell[\"order\"] + stage_id",
                     "300 + len((0, *POST)) * cell[\"order\"] + stage_id")
        for name in ("spec.py", "prepare.py", "longrun.py", "long_report.py", "README.md"):
            shutil.copy2(HERE / name, src / name)
        source_hashes = pin_sources(src)
        require(source_hashes["mask.py"] == pilot["source_hashes"]["mask.py"]
                and all(source_hashes[name] == digest for name, digest in pilot["source_hashes"].items()
                        if name.startswith("baseline81/")), "Frozen training stack changed")
        for name in pilot["frozen_files"]:
            shutil.copy2(ORIGIN / name, campaign / name)
            require(sha(campaign / name) == inputs[name], f"Copy differs: {name}")
        write(campaign / "preparation.json", {
            "version": spec.VERSION, "prepared_at": utc(),
            "origin": str(ORIGIN), "python": str(python),
            "archive": pilot["archive"], "source_hashes": source_hashes,
            "origin_input_hashes": inputs, "frozen_files": pilot["frozen_files"],
            "start_at": spec.PILOT_END, "end_at": spec.LAST, "round_ends": spec.ROUND_ENDS,
            "evaluate_at": spec.EVALUATIONS, "planned_branches": spec.BRANCH_COUNT,
            "budgets": {"train": spec.TRAIN_STEPS, "post_eval": spec.EVAL_STEPS,
                        "technical": spec.TECHNICAL_STEPS},
            "storage": {**storage, "estimate_bytes": estimate, "min_launch_free_bytes": launch_needed,
                        "observed_free_bytes": free, "system_reserve_bytes": spec.DISK_RESERVE},
            "interpretation": "same branches extended after seeing pilot, fixed physical panel",
        })
        write(campaign / "queue_status.json", {
            "stage": "prepared", "campaign": str(campaign), "at": utc(),
            "completed_segments": 0, "planned_segments": spec.BRANCH_COUNT * len(spec.ROUND_ENDS),
            "required_disk_bytes": launch_needed, "free_disk_bytes": free,
        })
    except BaseException as exc:
        write(campaign / "PREPARATION_FAILED.json", {"error": repr(exc), "at": utc()})
        raise
    print(json.dumps({"campaign": str(campaign), "estimated_GiB": round(estimate / 2**30, 1),
                      "free_GiB": round(free / 2**30, 1),
                      "can_fit": free >= launch_needed, "train": spec.TRAIN_STEPS,
                      "eval": spec.EVAL_STEPS, "technical": spec.TECHNICAL_STEPS}))


if __name__ == "__main__":
    main()
