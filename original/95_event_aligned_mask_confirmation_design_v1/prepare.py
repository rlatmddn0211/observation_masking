"""Materialize the agreed design from saved files, without running an environment."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GIB = 2**30


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def read_json(path):
    return json.loads(read(path))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_ref(path, expected=None):
    data = path.read_bytes()
    sha = digest(data)
    require(expected is None or expected == sha, f"Changed input: {path}")
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha, "bytes": len(data)}


def seed_manifest(spec, baseline, pilot):
    original = read_json(baseline / "seed_manifest.json")
    prior_plan = read_json(pilot / "plan.json")
    old_cases = read_json(pilot / "cases.json")["cases"]
    occupied = {
        *(seed for roles in original["streams"].values() for seed in roles.values()),
        *(seed for cell in prior_plan for seed in cell["streams"].values()),
        *(case[field] for case in old_cases for field in ("reset_seed", "action_seed")),
    }
    initial_occupied = len(occupied)

    def seed(*labels):
        ordinal = 0
        while True:
            data = json.dumps([spec["randomness"]["root"], *labels, ordinal],
                              separators=(",", ":")).encode("utf-8")
            value = int.from_bytes(hashlib.sha256(data).digest()[:4], "big")
            if value not in occupied:
                occupied.add(value)
                return value
            ordinal += 1

    parent_roles = ("model_initialization", "training_action_and_update", "replay",
                    "schedule", "environment", "warmup_action", "record_selection")
    future_roles = ("task_order", "reset_goal", "learning", "replay", "sample", "head")
    parents = {p: {role: seed("parent", p, role) for role in parent_roles} for p in spec["parents"]}
    technical = {
        "parent": {role: seed("technology", "parent", role) for role in parent_roles},
        "future": {role: seed("technology", "future", role) for role in future_roles},
        "cases": [{"task_id": task, "reset_seed": seed("technology", "eval_reset", task),
                   "action_seed": seed("technology", "eval_action", task)} for task in spec["tasks"]],
    }
    return {
        "algorithm": spec["randomness"], "parent_streams": parents,
        "future_streams": {
            p: {role: seed("future", p, spec["future"], role) for role in future_roles}
            for p in spec["parents"]
        },
        "technical_streams": technical,
        "archive_assignment": {
            donor: {role: seed("archive", donor, role) for role in ("event_position", "shuffle_position")}
            for donor in spec["source"]["donors"]
        },
        "continuation_order": seed("execution_order"),
        "old_reserved_seed_count": initial_occupied,
        "pilot_physical_case_ids": sorted({c["physical_case_id"] for c in old_cases}),
        "evaluation_candidates": [{
            "task_id": task, "task_index": ti, "candidate_index": i,
            "initial_case_id": f"{task}_95E{i:02d}",
            "reset_seed": seed("evaluation_reset", task, i),
            "action_seed": seed("evaluation_action", task, i),
            "video": False,
        } for ti, task in enumerate(spec["tasks"]) for i in range(spec["evaluation"]["seed_candidates_per_task"])],
        "evaluation_status": "seeds prepared; physical validation pending",
    }


def generator(seed):
    return np.random.Generator(np.random.PCG64(seed))


def window(event, position, length, lag):
    first = event - position
    last = first + length - 1
    return first, last, last + lag


def offsets(eligible, spec, seeds):
    options = np.asarray(spec["archive"]["event_offsets_zero_based"], dtype=np.int16)
    anchor = np.empty(len(eligible), dtype=np.int16)
    shuffled = np.empty_like(anchor)
    distributions = {}
    for donor, streams in seeds["archive_assignment"].items():
        indices = [i for i, (_, row) in enumerate(eligible) if row["run_id"] == donor]
        assigned = np.resize(options, len(indices))
        generator(streams["event_position"]).shuffle(assigned)
        control = generator(streams["shuffle_position"]).permutation(assigned)
        require(Counter(assigned) == Counter(control), f"Mask placement imbalance for {donor}")
        anchor[indices] = assigned
        shuffled[indices] = control
        distributions[donor] = {str(int(k)): v for k, v in sorted(Counter(assigned).items())}
    return anchor, shuffled, distributions


def archive(spec, seeds, baseline, pilot, out):
    cfg = spec["archive"]
    width, lag, duration, horizon = (cfg["window_steps"], cfg["post_window_target_lag_steps"],
                                     cfg["mask_steps"], spec["evaluation"]["episode_horizon"])
    origins = read_json(pilot / "archive_sources.json")
    require(set(row["run_id"] for row in origins) == set(spec["source"]["donors"]), "Donor set differs")
    eligible = []
    for i, row in enumerate(origins):
        event = row["first_approach"]
        choices = [window(event, position, width, lag) for position in cfg["event_offsets_zero_based"]]
        if all(lo >= 1 and target <= horizon for lo, _, target in choices):
            eligible.append((i, row))
    require(bool(eligible), "Empty common support")
    anchor, shuffled, position_counts = offsets(eligible, spec, seeds)

    observations, commands, targets, transition_ids, rows = [], [], [], [], []
    with np.load(pilot / "archive.npz", allow_pickle=False) as frozen:
        original = {name: frozen[name] for name in ("observations", "actions", "target_m", "transition_ids")}
    require(len(original["target_m"]) == len(origins), "Pilot archive and index disagree")
    for j, (source_index, row) in enumerate(eligible):
        source = (ROOT / row["source"]).resolve()
        expected_directory = baseline / "runs" / row["run_id"] / "training_transitions"
        require(source.parent == expected_directory and source.name.endswith("_DO.npz"),
                f"Unexpected source trajectory: {source}")
        contents = source.read_bytes()
        require(len(contents) == row["bytes"] and digest(contents) == row["sha256"],
                f"Original trajectory changed: {source}")
        with np.load(io.BytesIO(contents), allow_pickle=False) as ep:
            raw, objects = ep["next_obs_raw_actual"], ep["object_pos"]
            signal = np.linalg.norm(raw[:, :3] - objects, axis=1)
            crossings = np.flatnonzero(signal <= 0.03)
            require(np.array_equal(ep["episode_step"], np.arange(1, horizon + 1))
                    and len(crossings) > 0 and crossings[0] + 1 == row["first_approach"],
                    f"Event timestamp differs: {source}")
            obs, act, drawer, ident = (ep["next_obs_actual"], ep["action_executed"],
                                        ep["joint_position"], ep["transition_id"])
            old = slice(row["obs_start"] - 1, row["obs_end"])
            require(np.array_equal(obs[old], original["observations"][source_index])
                    and np.array_equal(act[old], original["actions"][source_index])
                    and np.array_equal(ident[old], original["transition_ids"][source_index])
                    and drawer[row["obs_end"] - 1] - drawer[row["target_step"] - 1]
                    == original["target_m"][source_index], f"Pilot window provenance differs: {source}")
            event = row["first_approach"]
            p, q = int(anchor[j]), int(shuffled[j])
            first, last, target_step = window(event, p, width, lag)
            selection = slice(first - 1, last)
            observations.append(obs[selection])
            commands.append(act[selection])
            targets.append(float(drawer[last - 1] - drawer[target_step - 1]))
            transition_ids.append(ident[selection])
            rows.append({
                "archive_id": j, "pilot_archive_id": source_index, "donor": row["run_id"],
                "episode_id": row["episode_id"], "first_near_step": event, "window_start": first,
                "window_end": last, "target_step": target_step, "post_start_index": p,
                "shuffle_start_index": q, "overlap_steps": max(0, duration - abs(p - q)),
                "shuffle_masks_event": int(q <= p < q + duration),
                "source": row["source"], "source_sha256": row["sha256"],
            })

    x, a, ids = np.stack(observations), np.stack(commands), np.stack(transition_ids)
    y = np.asarray(targets, dtype=np.float64)
    count = len(rows)
    require(x.shape == (count, width, 43) and a.shape == (count, width, 4)
            and len(np.unique(ids)) == count * width and x.dtype == a.dtype == np.float32
            and np.isfinite(x).all() and np.isfinite(a).all() and np.isfinite(y).all()
            and np.array_equal(x[:, 1:, 18:36], x[:, :-1, :18])
            and np.all(x[:, :, -4:] == [1, 0, 0, 0]), "Common window schema differs")
    markers = np.arange(width)[None, :] == anchor[:, None]
    require(np.all(markers.sum(axis=1) == 1), "Invalid common event marker")
    for starts in (anchor, shuffled):
        positions = np.arange(width)[None, :] - starts[:, None]
        current = (positions >= 0) & (positions < duration)
        previous = np.zeros_like(current)
        previous[:, 1:] = current[:, :-1]
        require(np.all(current.sum(axis=1) == duration) and np.all(previous.sum(axis=1) == duration),
                "Current and previous-frame mask widths disagree")

    np.savez_compressed(out / "archive.npz", observations=x, actions=a, target_m=y,
                        transition_ids=ids, event_offset=anchor, shuffle_offset=shuffled,
                        event_marker=markers)
    write_csv(out / "archive_plan.csv", rows)
    overlap = Counter(row["overlap_steps"] for row in rows)
    return {
        "pilot_episodes": len(origins), "eligible_episodes": count,
        "boundary_exclusions": len(origins) - count, "donors": dict(Counter(r["donor"] for r in rows)),
        "post_and_shuffle_start_counts_by_donor": position_counts,
        "identical_mask_starts": sum(r["post_start_index"] == r["shuffle_start_index"] for r in rows),
        "shuffle_masks_true_event": sum(r["shuffle_masks_event"] for r in rows),
        "overlap_steps_histogram": {str(k): v for k, v in sorted(overlap.items())},
        "target_center_m": float(y.mean()), "target_scale_m": max(0.001, float(y.std())),
        "unique_original_transition_ids": int(np.unique(ids).size),
        "prepared_archive_sha256": file_ref(out / "archive.npz")["sha256"],
    }


def execution_plan(spec, seeds):
    parents, arms, future = spec["parents"], spec["arms"], spec["future"]
    pretrain = [{"stage": "parent", "parent": p, "future": "", "arm": "BASE",
                 "train_transitions": spec["parent_steps"], "shared_start": ""} for p in parents]
    cells = [{"stage": "continuation", "parent": p, "future": future, "arm": arm,
              "train_transitions": spec["continuation_steps"], "shared_start": p}
             for p in parents for arm in arms]
    order = generator(seeds["continuation_order"]).permutation(len(cells))
    sequence = pretrain + [cells[int(i)] for i in order]
    return [{"order": i, **row} for i, row in enumerate(sequence, 1)]


def validate_budget(spec, plan):
    e = spec["evaluation"]
    n = sum(r["stage"] == "continuation" for r in plan)
    start = len(spec["parents"])
    panels = start + n * (len(spec["evaluation_steps_relative_to_parent"]) - 1)
    episodes = panels * len(spec["tasks"]) * e["cases_per_task"]
    budget = spec["budgets"]
    require(sum(row["train_transitions"] for row in plan if row["stage"] == "parent")
            == budget["parent_training"]
            and sum(row["train_transitions"] for row in plan if row["stage"] == "continuation")
            == budget["continuation_training"]
            and episodes * e["episode_horizon"] == budget["evaluation"]
            and sum(v for k, v in budget.items() if k != "total_cap") == budget["total_cap"]
            and spec["evaluation_steps_relative_to_parent"][-1] == spec["continuation_steps"]
            and all(s % spec["continuation_checkpoint_stride"] == 0
                    for s in spec["evaluation_steps_relative_to_parent"]), "Design cost or schedule differs")
    return {"parents": start, "continuation_branches": n, "panels": panels,
            "evaluation_episodes": episodes}


def resource_forecast(budget):
    # Observed 94 ledger. Means include checkpoint and logging; the second mean includes a 32k evaluation.
    pilot_train = 15_360_000
    train = budget["parent_training"] + budget["continuation_training"]
    evaluation = budget["evaluation"]
    # 94 wrote 15 continuation checkpoints per branch. 95 writes 16 per branch and 16 parent saves.
    estimate = 10.574 * train / pilot_train + 11.237 * (256 + 16) / 240 + 1.249 * evaluation / 2_560_000
    return {
        "pilot_train_segment_mean_seconds": 1263.2, "pilot_eval_increment_mean_seconds_per_32k": 73.6,
        "estimated_wall_hours": round((train / 64_000 * 1263.2 + evaluation / 32_000 * 73.6) / 3600, 1),
        "estimated_output_GiB": round(estimate, 1),
        "disk_request_with_20pct_and_12GiB_reserve": round(1.2 * estimate + 12, 1),
        "free_at_preparation_GiB": round(shutil.disk_usage(HERE).free / GIB, 2),
    }


def main():
    spec = read_json(HERE / "protocol.json")
    baseline = ROOT / spec["source"]["baseline_campaign"]
    pilot = ROOT / spec["source"]["pilot_campaign"]
    receipt = read_json(pilot / "preparation.json")
    require(read_json(pilot / "FINAL_STATUS.json")["status"] == "complete", "Pilot is unfinished")
    require(Path(sys.executable).resolve() == (ROOT / spec["source"]["python"]).resolve(),
            "Use the original learner Python environment")
    now = datetime.now(timezone.utc)
    out = HERE / "preparation" / f"{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    try:
        snapshot = out / "source_snapshot"
        snapshot.mkdir()
        for name in ("prepare.py", "protocol.json", "README.md"):
            shutil.copy2(HERE / name, snapshot / name)
        inputs = [file_ref(snapshot / n) for n in ("prepare.py", "protocol.json", "README.md")]
        inputs.extend(file_ref(pilot / n, receipt["frozen_files"][n])
                      for n in ("archive_sources.json", "archive.npz", "cases.json", "plan.json"))
        inputs.extend(file_ref(pilot / "src" / n, receipt["source_hashes"][n])
                      for n in ("worker.py", "mask.py", "baseline81/configs/learner.json"))
        inputs.extend(file_ref(baseline / n)
                      for n in ("baseline_manifest.json", "config_resolved.json", "seed_manifest.json"))
        inputs.append(file_ref(pilot / "analysis/through_1024000/case_results.csv"))
        seeds = seed_manifest(spec, baseline, pilot)
        plan = execution_plan(spec, seeds)
        arithmetic = validate_budget(spec, plan)
        result = archive(spec, seeds, baseline, pilot, out)
        require(result["eligible_episodes"] == 784
                and result["donors"] == {"R01": 243, "R02": 362, "R04": 179},
                "Common trajectory support differs from the earlier boundary audit")
        write_json(out / "input_receipt.json", {"inputs": inputs, "numpy": np.__version__,
                                                "training_stack": read_json(baseline / "baseline_manifest.json")["packages"]})
        write_json(out / "seed_manifest.json", seeds)
        write_csv(out / "execution_plan.csv", plan)
        status = {
            "status": "offline_preparation_passed", "prepared_at_utc": now.isoformat(),
            "design_version": spec["version"], "archive": result, "planned": arithmetic,
            "budgets": spec["budgets"], "resources": resource_forecast(spec["budgets"]),
            "actual": {"head_or_policy_forwards": 0, "environment_transitions": 0,
                       "environment_resets": 0, "model_loads": 0, "optimizer_updates": 0},
            "runtime_implementation": "pending", "new_eval_physical_validation": "pending",
            "prepared_hashes": {
                name: file_ref(out / name)["sha256"]
                for name in ("archive_plan.csv", "seed_manifest.json", "execution_plan.csv", "input_receipt.json")
            },
            "scientific_status": "unmeasured",
        }
        write_json(out / "OFFLINE_STATUS.json", status)
    except BaseException as err:
        write_json(out / "OFFLINE_FAILED.json", {"error": repr(err), "prepared_at_utc": now.isoformat()})
        raise
    relative = out.relative_to(HERE).as_posix()
    latest = HERE / f"LATEST_{uuid4().hex[:8]}.tmp"
    write_json(latest, {"preparation": relative, "status": f"{relative}/OFFLINE_STATUS.json"})
    os.replace(latest, HERE / "LATEST.json")
    print(json.dumps({"preparation": relative, **status}, ensure_ascii=False))


if __name__ == "__main__":
    main()
