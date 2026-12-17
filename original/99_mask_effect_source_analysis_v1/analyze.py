"""Describe the completed 96 and 98 records on a fixed observation grid."""

import ast
import csv
import hashlib
import io
import json
import math
import shutil
import sys
import time
import traceback
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path.cwd().resolve()
OLD = ROOT / "96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628"
NEW = ROOT / "98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165"
OUT = ROOT / "99_mask_effect_source_analysis_v1/results"
PARENTS = ("R06", "R07", "R08", "R09")
TASKS = ("DO", "DC", "PU", "BP")
ARMS = ("BASE", "FULL", "SHUFFLE", "POST")
FUTURES = {"F01": (OLD, ARMS), "F02": (NEW, ARMS), "F03": (NEW, ARMS[2:])}
GRID = (0, 64000, 128000, 256000, 512000, 768000, 1024000)
STRIDE = 64000
PARENT_STEPS = 1000000
TRAIN_STOP = {"F01": 512000, "F02": 640000, "F03": 640000}
CONTRASTS = (("FULL", "BASE"), ("SHUFFLE", "FULL"), ("POST", "FULL"),
             ("SHUFFLE", "BASE"), ("POST", "BASE"), ("POST", "SHUFFLE"))
GROUPS = ("identical_mask", "different_mask_event_hidden", "event_visible_in_shuffle")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


class Inputs:
    def __init__(self):
        self.rows = {}
        self.bytes_read = 0

    def record(self, path, digest, size):
        name = path.relative_to(ROOT).as_posix()
        row = {"path": name, "sha256": digest, "bytes": size}
        assert self.rows.setdefault(name, row) == row, name

    def read(self, path, expected=None):
        content = path.read_bytes()
        digest = sha(content)
        if expected is not None:
            assert digest == expected, path
        self.bytes_read += len(content)
        self.record(path, digest, len(content))
        return content

    def json(self, path):
        return json.loads(self.read(path))

    def parquet(self, directory, columns):
        parts = sorted(directory.glob("part_*.parquet"))
        assert parts, directory
        return pa.concat_tables([
            pq.ParquetFile(pa.BufferReader(self.read(part))).read(columns=columns, use_threads=False)
            for part in parts
        ])


def col(table, name):
    return table[name].combine_chunks().to_numpy(zero_copy_only=False)


def vectors(table, name, width):
    array = table[name].combine_chunks()
    assert not array.null_count and np.all(np.diff(array.offsets.to_numpy()) == width), name
    return array.values.to_numpy(zero_copy_only=False).reshape(-1, width)


def segment(campaign, parent, future, arm, step):
    return campaign / "segments" / f"{step:07}" / f"{parent}_{future}_{arm}"


def read_marker(inputs, folder, cell, step):
    marker = inputs.json(folder / "COMPLETE.json")
    assert (marker["status"], marker["cell"], marker["relative_step"], marker["train"]) == (
        "complete", cell, step, STRIDE
    ), folder
    return marker


def audit_setup(inputs):
    old_spec, new_spec = (inputs.json(path / "protocol.json") for path in (OLD, NEW))
    for spec in (old_spec, new_spec):
        assert tuple(spec["evaluation_steps_relative_to_parent"]) == GRID
        assert tuple(spec["tasks"]) == TASKS
        assert spec["parent_steps"] == PARENT_STEPS
        assert spec["continuation_checkpoint_stride"] == STRIDE
    assert old_spec["archive"] == new_spec["archive"]
    active = inputs.json(NEW.parent.parent / "ACTIVE_CAMPAIGN.json")
    assert Path(active["campaign"]).resolve() == NEW
    old_status, new_status = inputs.json(OLD / "FINAL_STATUS.json"), inputs.json(NEW / "status.json")
    assert old_status["status"] == "complete" and old_status["through_relative_step"] == GRID[-1]
    same_files = ("archive.npz", "archive_plan.csv", "evaluation_cases/manifest.json", "do_features.json",
                  "src/mask.py", "src/baseline81/learner.py", "src/baseline81/configs/learner.json")
    same_hashes = {}
    for file in same_files:
        old_data, new_data = (inputs.read(campaign / file) for campaign in (OLD, NEW))
        assert old_data == new_data, file
        same_hashes[file] = sha(old_data)
    worker_classes = ("PredictionHead", "Auxiliary", "MaskEngine")
    core = []
    for campaign in (OLD, NEW):
        parsed = ast.parse(inputs.read(campaign / "src/worker.py"))
        core.append({node.name: ast.dump(node) for node in parsed.body
                     if isinstance(node, ast.ClassDef) and node.name in worker_classes})
        inputs.read(campaign / "seed_manifest.json")
        inputs.read(campaign / "execution_plan.csv")
    assert core[0] == core[1] and set(core[0]) == set(worker_classes)
    prepared = inputs.json(NEW / "preparation.json")
    for file in ("primitives.py", "diagnose.py"):
        inputs.read(NEW / "src" / file, prepared["source_hashes"][file])
    sys.path.insert(0, str(NEW / "src"))
    return new_spec, new_status, same_hashes


def evaluation(inputs, spec):
    from diagnose import trace_metrics
    from primitives import strict_panel

    manifest = inputs.json(NEW / "evaluation_cases/manifest.json")
    cases = {(r["task_id"], r["initial_case_id"]): r for r in manifest["cases"]}
    ids = {key: r["physical_case_id"] for key, r in cases.items()}
    assert Counter(k[0] for k in cases) == {k: 32 for k in TASKS}
    rules = spec["analysis"]["R06_diagnostic"]
    q_index = inputs.json(NEW / "do_features.json")["qpos_address"]
    starts, results, curves, phases = {}, {}, [], []
    for parent in PARENTS:
        initial = inputs.read(NEW / "shared_start" / parent / "evaluation.json")
        assert initial == inputs.read(OLD / "parents" / parent / "evaluation.json")
        starts[parent] = strict_panel(json.loads(initial), ids, parent=parent, future="00", arm="SHARED_START", step=0)

    for future, (campaign, arms) in FUTURES.items():
        steps = GRID if future == "F01" else GRID[:5]
        for parent in PARENTS:
            for arm in arms:
                start = starts[parent]
                history = {key: [r["success_any"]] for key, r in start.items()}
                for step in steps[1:]:
                    folder = segment(campaign, parent, future, arm, step)
                    marker = read_marker(inputs, folder, f"{parent}_{future}_{arm}", step)
                    assert (marker["case_rows"], marker["eval"]) == (128, 64000)
                    panel = strict_panel(json.loads(inputs.read(folder / "evaluation.json", marker["evaluation_sha256"])),
                                         ids, parent=parent, future=future, arm=arm, step=step)
                    for key, row in panel.items():
                        history[key].append(row["success_any"])
                        if key[0] == "DO" and step in (256000, 512000):
                            measures = trace_metrics(row, cases[key], q_index, rules)
                            trajectory = Path(measures.pop("trajectory"))
                            assert trajectory.is_relative_to(folder / "evaluation_transitions")
                            inputs.record(trajectory, measures["trajectory_sha256"], trajectory.stat().st_size)
                            inputs.read(trajectory.with_suffix(".json"))
                            phases.append({"future": future, "parent": parent, "arm": arm, "step": step,
                                           **measures, "trajectory": trajectory.relative_to(ROOT).as_posix()})
                    results[parent, future, arm, step] = panel
                    for task in TASKS:
                        labels = [h for key, h in history.items() if key[0] == task]
                        initial = sum(h[0] for h in labels)
                        success = sum(h[-1] for h in labels)
                        lost = sum(h[0] == 1 and h[-1] == 0 for h in labels)
                        gained = sum(h[0] == 0 and h[-1] == 1 for h in labels)
                        kept = sum(all(h) for h in labels)
                        recovered = sum(h[0] == h[-1] == 1 and 0 in h[1:-1] for h in labels)
                        assert success - initial == gained - lost and initial == lost + kept + recovered
                        curves.append({"future": future, "parent": parent, "arm": arm, "task": task, "step": step,
                                       "n": len(labels), "initial": initial, "success": success, "loss": lost,
                                       "gain": gained, "always_observed_success": kept, "recovered": recovered})
    assert len(phases) == 2560
    return curves, phases, len(results) * 128 + len(starts) * 128


def normalized_auc(grid, counts):
    areas = [(y - x) * (a + b) / 2 for x, y, a, b in zip(grid, grid[1:], counts, counts[1:])]
    return math.fsum(areas) * 100 / (32 * grid[-1])


def contrasts(curves):
    counts = {(r["future"], r["parent"], r["arm"], r["task"], r["step"]): r for r in curves}
    rows = []
    for f, (_, arms) in FUTURES.items():
        endpoints = (512000, 1024000) if f == "F01" else (512000,)
        for parent in PARENTS:
            for task in TASKS:
                for end in endpoints:
                    grid = [t for t in GRID if t <= end]
                    by_arm = {a: [counts[f, parent, a, task, t] for t in grid[1:]] for a in arms}
                    for left, right in CONTRASTS:
                        if left not in arms or right not in arms:
                            continue
                        x, y = by_arm[left], by_arm[right]
                        assert x[0]["initial"] == y[0]["initial"]
                        sx = normalized_auc(grid, [x[0]["initial"], *(r["success"] for r in x)])
                        sy = normalized_auc(grid, [y[0]["initial"], *(r["success"] for r in y)])
                        rows.append({"future": f, "parent": parent, "task": task, "end": end,
                                     "a": left, "b": right, "auc_a": sx, "auc_b": sy, "auc_delta_pp": sx-sy,
                                     "initial_n": x[0]["initial"], "success_a": x[-1]["success"],
                                     "success_b": y[-1]["success"], "loss_a": x[-1]["loss"], "loss_b": y[-1]["loss"],
                                     "gain_a": x[-1]["gain"], "gain_b": y[-1]["gain"]})
    return rows


def archive_content(inputs):
    plans = list(csv.DictReader(io.StringIO(inputs.read(NEW / "archive_plan.csv").decode("utf-8-sig"))))
    with np.load(io.BytesIO(inputs.read(NEW / "archive.npz")), allow_pickle=False) as data:
        windows = {key: data[key] for key in ("observations", "actions", "target_m", "transition_ids",
                                             "event_offset", "shuffle_offset", "event_marker")}
    assert len(plans) == len(windows["target_m"]) == 784
    rows = []
    for i, plan in enumerate(plans):
        assert int(plan["archive_id"]) == i
        start, end, target = (int(plan[key]) - 1 for key in ("window_start", "window_end", "target_step"))
        post, shuffled = (int(windows[key][i]) for key in ("event_offset", "shuffle_offset"))
        assert (post, shuffled) == tuple(int(plan[k]) for k in ("post_start_index", "shuffle_start_index"))
        assert end - start == 31 and target - end == 80 and windows["event_marker"][i, post]
        assert int(plan["first_near_step"]) - 1 == start + post
        source = ROOT / plan["source"]
        blob = inputs.read(source, plan["source_sha256"])
        selection = slice(start, end + 1)
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            for archive, origin in (("observations", "next_obs_actual"), ("actions", "action_executed"),
                                    ("transition_ids", "transition_id")):
                np.testing.assert_array_equal(windows[archive][i], z[origin][selection])
            contact = z["robot_object_contact_pairs"] > 0
            q = z["joint_position"]
            distance_mm = np.linalg.norm(z["next_obs_raw_actual"][:, :3] - z["object_pos"], axis=1) * 1000
            assert np.flatnonzero(distance_mm <= 30)[0] == start + post
            assert q[end] - q[target] == windows["target_m"][i]
        masks_event = shuffled <= post < shuffled + 8
        group = 0 if post == shuffled else 1 if masks_event else 2
        item = {"archive_id": i, "donor": plan["donor"], "episode_id": plan["episode_id"],
                "post": post, "shuffle": shuffled, "overlap_frames": max(0, 8 - abs(post - shuffled)),
                "shuffle_hides_event_frame": int(masks_event), "mask_group": GROUPS[group],
                "mask_group_index": group, "target_mm": float(windows["target_m"][i] * 1000),
                "source": plan["source"]}
        for arm, offset in (("post", post), ("shuffle", shuffled)):
            hidden = start + offset + np.arange(8)
            delta = (q[hidden - 1] - q[hidden]) * 1000
            item.update({f"{arm}_distance_mm": float(distance_mm[hidden].mean()),
                         f"{arm}_contact_frames": int(contact[hidden].sum()),
                         f"{arm}_opening_travel_mm": float(np.maximum(delta, 0).sum()),
                         f"{arm}_closing_travel_mm": float(np.maximum(-delta, 0).sum()),
                         f"{arm}_net_open_mm": float(delta.sum())})
        rows.append(item)
    return rows, windows["target_m"]


def training(inputs, archive, target):
    episodes, learning, prediction = [], [], []
    paired = Counter()
    group_ids = np.asarray([r["mask_group_index"] for r in archive])
    metrics = ("actor_loss", "critic_loss", "alpha_used")
    for future, (campaign, arms) in FUTURES.items():
        for parent in PARENTS:
            for step in range(STRIDE, TRAIN_STOP[future] + 1, STRIDE):
                reference_episodes = reference_aux = None
                times = np.arange(PARENT_STEPS + step - STRIDE + 1, PARENT_STEPS + step + 1)
                for arm in arms:
                    folder = segment(campaign, parent, future, arm, step)
                    read_marker(inputs, folder, f"{parent}_{future}_{arm}", step)
                    identity = {"future": future, "parent": parent, "arm": arm, "step": step}
                    sampled = inputs.parquet(folder / "episodes", ("task_id", "split_role", "episode_length",
                                             "start_env_step", "episode_complete", "success_any", "episode_return",
                                             "initial_state_hash"))
                    task, labels, rewards = (col(sampled, key) for key in ("task_id", "success_any", "episode_return"))
                    assert Counter(task) == {k: 32 for k in TASKS}
                    assert np.all(col(sampled, "split_role") == "train") and np.all(col(sampled, "episode_complete"))
                    assert np.all(col(sampled, "episode_length") == 500) and np.isin(labels, [0, 1]).all()
                    assert np.array_equal(col(sampled, "start_env_step"), times[::500]-1)
                    ep_identity = (task, col(sampled, "initial_state_hash"))
                    if reference_episodes is None:
                        reference_episodes = ep_identity
                    else:
                        paired["episode_comparisons"] += len(task)
                        paired["episode_disagreements"] += sum(int(np.count_nonzero(x != y))
                                                               for x, y in zip(reference_episodes, ep_identity))
                    for k in TASKS:
                        mask = task == k
                        episodes.append({**identity, "task": k, "n": int(mask.sum()),
                                         "success": int(labels[mask].sum()), "return_sum": float(rewards[mask].sum())})
                    scalars = inputs.parquet(folder / "update_scalars", ("env_step_total", *metrics))
                    assert np.array_equal(col(scalars, "env_step_total"), times)
                    assert all(np.isfinite(col(scalars, key)).all() for key in metrics)
                    learning.append({**identity, "updates": len(scalars),
                                     **{key: float(col(scalars, key).mean()) for key in metrics}})
                    if arm == "BASE":
                        continue
                    aux = inputs.parquet(folder / "aux_updates", ("train_step", "archive_indices", "target_m",
                                         "prediction_m", "mse_standardized", "masked_times_per_window"))
                    assert len(aux) == 16000 and np.array_equal(col(aux, "train_step"), times[np.repeat(task == "DO", 500)])
                    assert np.all(col(aux, "masked_times_per_window") == (0 if arm == "FULL" else 8))
                    ids = vectors(aux, "archive_indices", 8)
                    actual = vectors(aux, "target_m", 8)
                    assert np.array_equal(actual, target[ids])
                    if reference_aux is None:
                        reference_aux = ids
                    else:
                        paired["auxiliary_draw_comparisons"] += ids.size
                        paired["auxiliary_draw_disagreements"] += int(np.count_nonzero(ids != reference_aux))
                    squared = ((vectors(aux, "prediction_m", 8) - actual) * 1000)**2
                    assert np.isfinite(squared).all()
                    learning[-1]["aux_mse"] = float(col(aux, "mse_standardized").mean())
                    learning[-1]["aux_updates"] = len(aux)
                    groups = group_ids[ids]
                    for i, name in enumerate(GROUPS):
                        hit = groups == i
                        prediction.append({**identity, "group": name, "draws": int(hit.sum()),
                                           "squared_error_mm2_sum": float(squared[hit].sum())})
    assert paired["episode_disagreements"] == paired["auxiliary_draw_disagreements"] == 0
    return episodes, learning, prediction, dict(paired)


def save_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    with path.open("x", encoding="utf8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def main():
    started = time.perf_counter()
    instant = datetime.now(timezone.utc)
    stamp = instant.strftime("%Y%m%dT%H%M%SZ")
    out = OUT / f"{stamp}_mask_effect_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out / "executed_analysis.py")
    inputs = Inputs()
    try:
        spec, status, setup_hashes = audit_setup(inputs)
        curves, phases, evaluation_rows = evaluation(inputs, spec)
        archive, y = archive_content(inputs)
        episodes, learning, prediction, matching = training(inputs, archive, y)
        tables = {"evaluation_metrics": curves, "paired_contrasts": contrasts(curves), "do_case_phases": phases,
                  "archive_mask_content": archive, "training_episodes": episodes, "learning_logs": learning,
                  "aux_error_by_overlap": prediction}
        for name, rows in tables.items():
            save_csv(out / f"{name}.csv", rows)
        save_csv(out / "input_receipt.csv", list(inputs.rows.values()))
        evidence = {"status": "complete_for_fixed_saved_record_scope", "scientific_status": "exploratory_interim",
                    "created_utc": instant.isoformat(), "training_through": TRAIN_STOP,
                    "common_evaluation_through": 512000, "full_F01_evaluation_through": 1024000,
                    "cohort_A_status_at_read": status, "matching": matching, "shared_sha256": setup_hashes,
                    "evaluation_rows_including_shared_start": evaluation_rows, "case_phase_rows": len(phases),
                    "inputs": len(inputs.rows), "logged_input_bytes_read": inputs.bytes_read,
                    "wall_seconds": time.perf_counter() - started, "python": sys.version, "numpy": np.__version__,
                    "pyarrow": pa.__version__, "source_sha256": sha((out / "executed_analysis.py").read_bytes()),
                    "new_env_steps": 0, "new_evaluation_episodes": 0, "model_loads": 0,
                    "new_model_forwards": 0, "new_training_updates": 0,
                    "limits": ["four existing parents and a common physical panel", "F03 measures POST versus SHUFFLE",
                               "auxiliary errors use samples consumed during training", "archive window content is descriptive"]}
        save_json(out / "FINAL_STATUS.json", evidence)
        print(json.dumps({"output": str(out), **evidence}, ensure_ascii=True))
    except Exception:
        if not (out / "input_receipt.csv").exists():
            save_csv(out / "input_receipt.csv", list(inputs.rows.values()))
        save_json(out / "FAILED.json", {"traceback": traceback.format_exc(), "new_env_steps": 0,
                                       "wall_seconds": time.perf_counter() - started})
        raise


if __name__ == "__main__":
    main()
