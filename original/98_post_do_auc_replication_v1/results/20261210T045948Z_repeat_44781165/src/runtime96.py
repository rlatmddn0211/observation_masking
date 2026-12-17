"""Run the approved 95 experiment using immutable jobs and transition journals."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from common import HERE, VERSION, pin_sources, read, require, sha, utc, write


def load_campaign(path):
    require(path / "src" == HERE, "Run from the campaign source snapshot")
    frozen = read(path / "preparation.json")
    require(frozen["implementation"] == VERSION and pin_sources(HERE) == frozen["source_hashes"],
            "Frozen source differs")
    for name, digest in frozen["input_hashes"].items():
        require(sha(path / name) == digest, f"Frozen input differs: {name}")
    spec = read(path / "protocol.json")
    with (path / "execution_plan.csv").open(encoding="utf-8", newline="") as stream:
        plan = list(csv.DictReader(stream))
    return SimpleNamespace(path=path, frozen=frozen, spec=spec, plan=plan,
                           seeds=read(path / "seed_manifest.json"))


def parent_full(ctx, parent):
    return ctx.path / "parents" / parent / "checkpoints/1000000"


def segment(ctx, relative, name):
    return ctx.path / "segments" / f"{relative:07d}" / name


def bank(ctx):
    path = ctx.path / "evaluation_cases/manifest.json"
    certification = read(ctx.path / "technical/COMPLETE.json")
    require(sha(path) == certification["evaluation_bank_sha256"], "Evaluation bank changed")
    return read(path)["cases"]


def physical_case(ctx, row, index, counters, output, seen):
    from learner import ObservedEpisode
    from records import dump_snapshot
    from worker import fingerprint

    with ObservedEpisode(row["task_index"], row["reset_seed"], counters) as first:
        identity = fingerprint(first.initial_state)
        if identity in seen:
            return None
        with ObservedEpisode(row["task_index"], row["reset_seed"], counters) as second:
            require(fingerprint(second.initial_state) == identity, "Physical reset does not reproduce")
        return {**row, "case_index": index, "initial_state": copy.deepcopy(first.initial_state),
                "physical_case_id": identity, "video": False,
                "snapshot": dump_snapshot(output / "snapshots" / f"{row['initial_case_id']}.pkl", first)}


def prepare_bank(ctx):
    import worker as w
    from records import save

    output = ctx.path / "evaluation_cases"
    output.mkdir(exist_ok=False)
    counts = w.CostCounter()
    seen = set(ctx.seeds["pilot_physical_case_ids"])
    cases, rejected = [], []
    expected = ctx.spec["evaluation"]["cases_per_task"]
    with w.isolated_rng():
        for task in ctx.spec["tasks"]:
            task_cases = []
            for row in ctx.seeds["evaluation_candidates"]:
                if row["task_id"] != task:
                    continue
                case = physical_case(ctx, row, len(task_cases), counts, output, seen)
                if case is None:
                    rejected.append({"id": row["initial_case_id"], "reason": "physical_case_already_used"})
                    continue
                seen.add(case["physical_case_id"])
                task_cases.append(case)
                if len(task_cases) == expected:
                    break
            require(len(task_cases) == expected, f"Insufficient physical cases: {task}")
            cases.extend(task_cases)
    ids = {r["task_index"] * expected + r["case_index"] for r in cases}
    require(ids == set(range(len(cases))), "Evaluation transition slots overlap")
    save(output / "manifest.json", {"cases": cases, "rejected": rejected, "per_task": expected,
                                    "old_physical_cases_excluded": len(ctx.seeds["pilot_physical_case_ids"]),
                                    "creation_cost": counts.snapshot(), "frozen_before_policy_runs": True})
    return output / "manifest.json"


def evaluate(ctx, engine, cases, out, fields, code, cost, *, trace=False):
    import worker as w
    from records import save

    checkpoint = int(engine.model.num_timesteps)
    before = engine.fingerprints(), w.aux_hash(engine)
    counters = w.CostCounter()
    q_index = read(ctx.path / "do_features.json")["qpos_address"]
    rows = []
    with w.isolated_rng():
        policy = copy.deepcopy(engine.model.policy)
        policy.set_training_mode(False)
        for item in cases:
            # The immutable 81 recorder adds 16 * task_index to case_index for its ID.
            # This adapter changes only that logging index for a 32-case panel.
            case = {**item, "case_index": item["case_index"] + 16 * item["task_index"]}
            result = w.rollout(policy, case, out, f"R{code}", checkpoint, cost, counters,
                               logging=True, video=False, snapshot=False, trace=trace)
            require(result["episode_length"] == 500 and result["episode_complete"]
                    and result["truncated"] and result["validity_status"] == "valid",
                    "Native evaluation completion differs")
            result.update(fields)
            if result["task_id"] == "DO":
                result.update(w.do_diagnostics(result, item, q_index))
            rows.append(result)
    require(before == (engine.fingerprints(), w.aux_hash(engine)),
            "Evaluation changed the learner, replay, collector, auxiliary state or RNG")
    save(out / "evaluation.json", rows)
    return rows


def new_parent(rid, streams, out, cost):
    import worker as w
    from learner import configure_streams

    config = replace(w.Config.load(HERE / "baseline81/configs/learner.json", device="cuda"),
                     seed=streams["model_initialization"])
    engine = w.ObservedEngine(config, w.CostCounter(), out, rid, cost)
    configure_streams(engine, streams)
    return engine


def start_branch(ctx, checkpoint, expected_sha, data, cell, out, cost, *, weight=None):
    import worker as w

    require(sha(checkpoint / "checkpoint_manifest.json") == expected_sha, "Parent checkpoint changed")
    state = w.checkpoints.restore(checkpoint, w.CostCounter(), out, cell["parent"], cost)
    require(state.model.num_timesteps == ctx.spec["parent_steps"] and state.schedule.position == 8
            and state.at_boundary, "Parent is not at its exact exhausted schedule boundary")
    before = state.fingerprints()
    streams = cell["streams"]
    state.schedule.rng = w.np.random.default_rng(streams["task_order"])
    state.reset_root = streams["reset_goal"]
    w.seed_learning(streams["learning"])
    w.np.random.seed(streams["replay"])
    expected_rng = w.fingerprint(w.capture_rng())
    actual_weight = ctx.spec["archive"]["aux_weight"] if weight is None else weight
    w.attach(state, data, cell, streams, out, weight=actual_weight)
    state.model.update_sink.first = state.model._n_updates + 1
    after = state.fingerprints()
    require(all(before[key] == after[key] for key in ("learning", "replay"))
            and after["rng"] == expected_rng, "Branch setup changed the pinned learner or RNG")
    write(out / "branch_start.json", {"cell": cell, "parent": before, "branch": after,
                                    "aux_weight": actual_weight if state.aux else 0.0})
    return state


def advance(engine, target, cost, out, stage):
    while engine.model.num_timesteps < target:
        engine.step()
        if cost.completed % 1000 == 0:
            require(shutil.disk_usage(out).free >= 12 * 2**30, "Disk reserve reached")
            write(out / "status.json", {"stage": stage, "at": utc(), "step": engine.model.num_timesteps,
                                       "issued": cost.issued, "completed": cost.completed,
                                       "target": target}, replace=True)
    require(engine.model.num_timesteps == target and engine.at_boundary, "Training boundary differs")


def check_boundary(ctx, engine, step, arm, relative):
    require(engine.model.num_timesteps == step and engine.model._n_updates == step - 1000
            and engine.at_boundary and engine.schedule.position == 8
            and engine.collected_steps.tolist() == [step // 4] * 4
            and engine.model.replay_buffer.sampled_total == (step - 1000) * 256,
            "Step, schedule, or replay counters differ")
    if arm == "BASE":
        require(getattr(engine, "aux", None) is None, "BASE gained an auxiliary updater")
    else:
        require(engine.aux.updates == relative // 4
                and int(engine.aux.counts.sum()) == relative // 4 * ctx.spec["archive"]["aux_batch_size"],
                "Auxiliary cadence or draw totals differ")


def technical(ctx, out):
    import worker as w

    bank_path = prepare_bank(ctx)
    data = w.load_data(ctx.path, ctx.frozen)
    tech = ctx.seeds["technical_streams"]
    states = []
    for split in (False, True):
        trial = out / f"fresh_{int(split)}"
        with closing(w.Cost(trial / "costs", "technical", 4000)) as cost:
            engine = new_parent("R98", tech["parent"], trial / "collection", cost)
            advance(engine, 2000, cost, trial, "fresh_technical")
            if split:
                w.checkpoints.full(engine, trial / "saved")
                engine.close()
                engine = w.checkpoints.restore(trial / "saved", w.CostCounter(), trial / "resumed", "R98", cost)
                engine.model.update_sink.first = 2000 - 1000 + 1
            advance(engine, 4000, cost, trial, "fresh_technical")
            check_boundary(ctx, engine, 4000, "BASE", 0)
            states.append(engine.fingerprints())
            engine.flush()
            engine.close()
    require(states[0] == states[1], "Fresh parent differs after restore")

    checkpoint = Path(ctx.frozen["technical_checkpoint"])
    checksum = ctx.frozen["technical_checkpoint_manifest_sha256"]
    initial_step = ctx.spec["parent_steps"]
    hashed, exposures = {}, {}
    for name, arm, weight, split in (
        ("native", "BASE", None, False), ("zero", "POST", 0.0, False),
        ("post_continuous", "POST", None, False), ("post_split", "POST", None, True),
        ("shuffle_continuous", "SHUFFLE", None, False), ("shuffle_split", "SHUFFLE", None, True),
    ):
        trial = out / name
        cell = {**w.context("R97", arm, "TECH", 99), "streams": tech["future"]}
        with closing(w.Cost(trial / "costs", "technical", 4000)) as cost:
            engine = start_branch(ctx, checkpoint, checksum, data, cell, trial / "collection", cost,
                                  weight=weight)
            advance(engine, initial_step + 2000, cost, trial, name)
            if split:
                w.boundary_save(engine, trial / "saved", cell, cell["streams"])
                engine.close()
                engine = w.boundary_restore(data, trial / "saved", trial / "resumed", cost, logging=True)
                engine.model.update_sink.first = engine.model._n_updates + 1
            advance(engine, initial_step + 4000, cost, trial, name)
            hashed[name] = (engine.fingerprints(), w.aux_hash(engine))
            if weight == 0:
                require(engine.aux.updates == 0, "Zero auxiliary weight triggered learning")
            elif arm != "BASE":
                check_boundary(ctx, engine, initial_step + 4000, arm, 4000)
                exposures[name] = engine.aux.counts.tolist()
                require(engine.aux.optimizer.state and engine.aux.last_update > initial_step - 1000,
                        "Positive auxiliary path did not update")
            engine.flush()
            engine.close()
    require(hashed["native"][0] == hashed["zero"][0]
            and hashed["post_continuous"] == hashed["post_split"]
            and hashed["shuffle_continuous"] == hashed["shuffle_split"]
            and exposures["post_continuous"] == exposures["shuffle_continuous"],
            "Zero-weight, resume, or matched sampled-window check failed")

    cases = []
    seen = {r["physical_case_id"] for r in read(bank_path)["cases"]}
    counters = w.CostCounter()
    with w.isolated_rng():
        for idx, row in enumerate(tech["cases"]):
            enriched = {**row, "task_index": idx, "initial_case_id": f"{row['task_id']}_95T00"}
            case = physical_case(ctx, enriched, 31, counters, out / "eval_cases", seen)
            require(case is not None, "Technical evaluation case overlaps research")
            seen.add(case["physical_case_id"])
            cases.append(case)
    traces = []
    for trial in range(2):
        with closing(w.Cost(out / f"eval{trial}/costs", "technical", 2000)) as cost:
            engine = w.checkpoints.restore(checkpoint, w.CostCounter(), out / f"eval{trial}", "R97", cost,
                                           logging=False)
            rows = evaluate(ctx, engine, cases, out / f"eval{trial}",
                            {"role": "technical"}, 12500 + trial, cost, trace=True)
            traces.append([(r["physical_case_id"], r["episode_return"], r["success_any"],
                            r["technical_trace_sha256"]) for r in rows])
            engine.close()
    require(traces[0] == traces[1], "Technical evaluation does not reproduce")
    consumed = sum(p.read_bytes().count(b"I") for p in out.rglob("*_control_journal.bin"))
    require(consumed == 36000 <= ctx.spec["budgets"]["technical_and_failed_attempts"], "Technical budget differs")
    return {"passed": True, "technical_environment_transitions": consumed,
            "evaluation_bank_sha256": sha(bank_path), "physical_cases": len(read(bank_path)["cases"]),
            "fresh_parent_resume": True, "zero_auxiliary_equivalence": True,
            "post_and_shuffle_resume": True, "matched_auxiliary_draws": True,
            "deterministic_eval_and_state_isolation": True}


def train_parent(ctx, rid, out):
    import worker as w

    trials = bank(ctx)
    panel_steps = len(trials) * ctx.spec["evaluation"]["episode_horizon"]
    with closing(w.Cost(out / "costs", "parent_train", ctx.spec["parent_steps"])) as train, \
            closing(w.Cost(out / "costs", "evaluation", panel_steps)) as eval_cost:
        engine = new_parent(rid, ctx.seeds["parent_streams"][rid], out, train)
        try:
            for target in (0, 200_000, 600_000, ctx.spec["parent_steps"]):
                advance(engine, target, train, out, "parent_training")
                w.checkpoints.full(engine, out / "checkpoints" / f"{target:07d}")
            check_boundary(ctx, engine, ctx.spec["parent_steps"], "BASE", 0)
            rows = evaluate(ctx, engine, trials, out, {"parent": rid, "future": "00", "arm": "SHARED_START",
                                                       "relative_step": 0},
                            12000 + ctx.spec["parents"].index(rid), eval_cost)
            require(len(rows) == len(trials) and eval_cost.completed == panel_steps
                    and train.issued == train.completed == ctx.spec["parent_steps"], "Parent budgets differ")
            return {"parent": rid, "train": train.completed, "eval": eval_cost.completed,
                    "case_rows": len(rows), "evaluation_sha256": sha(out / "evaluation.json"),
                    "checkpoint_sha256": sha(parent_full(ctx, rid) / "checkpoint_manifest.json")}
        finally:
            engine.flush()
            engine.close()


def train_segment(ctx, cell, relative, out):
    import worker as w

    start = relative - ctx.spec["continuation_checkpoint_stride"]
    panel = bank(ctx) if relative in ctx.spec["evaluation_steps_relative_to_parent"] else []
    eval_steps = len(panel) * ctx.spec["evaluation"]["episode_horizon"]
    width = ctx.spec["continuation_checkpoint_stride"]
    data = w.load_data(ctx.path, ctx.frozen)
    with closing(w.Cost(out / "costs", "continuation_train", width)) as train, \
            closing(w.Cost(out / "costs", "evaluation", eval_steps)) as eval_cost:
        if start == 0:
            origin = parent_full(ctx, cell["parent"])
            checksum = read(origin.parent.parent / "COMPLETE.json")["checkpoint_sha256"]
            engine = start_branch(ctx, origin, checksum, data, cell, out, train)
        else:
            previous = segment(ctx, start, cell["cell"])
            anchor = previous / "checkpoint"
            require(sha(anchor / "COMPLETE.json") == read(previous / "COMPLETE.json")["checkpoint_sha256"]
                    and read(anchor / "COMPLETE.json")["cell"] == cell, "Continuation lineage differs")
            engine = w.boundary_restore(data, anchor, out, train, logging=True)
            engine.model.update_sink.first = engine.model._n_updates + 1
        try:
            check_boundary(ctx, engine, ctx.spec["parent_steps"] + start, cell["arm"], start)
            target = ctx.spec["parent_steps"] + relative
            advance(engine, target, train, out, "continuation_training")
            check_boundary(ctx, engine, target, cell["arm"], relative)
            w.boundary_save(engine, out / "checkpoint", cell, cell["streams"])
            if engine.aux is not None:
                write(out / "aux_counts.json", engine.aux.counts.tolist())
            if panel:
                write(out / "status.json", {"stage": "evaluating", "step": target, "at": utc()}, replace=True)
                index = ctx.spec["evaluation_steps_relative_to_parent"].index(relative)
                rows = evaluate(ctx, engine, panel, out, {**cell, "relative_step": relative},
                                12100 + cell["order"] * 16 + index, eval_cost)
                require(len(rows) == len(panel), "Evaluation panel incomplete")
            require(train.issued == train.completed == width
                    and eval_cost.issued == eval_cost.completed == eval_steps, "Segment budget differs")
            return {"cell": cell["cell"], "relative_step": relative, "train": train.completed,
                    "eval": eval_cost.completed, "case_rows": len(panel),
                    "checkpoint_sha256": sha(out / "checkpoint/COMPLETE.json"),
                    "evaluation_sha256": sha(out / "evaluation.json") if panel else None}
        finally:
            engine.flush()
            engine.close()


def job(ctx, name, relative):
    import worker as w

    w.configure_runtime(w.Config.load(HERE / "baseline81/configs/learner.json", device="cuda"))
    if name == "TECH":
        out = ctx.path / "technical"
    elif relative is None:
        require(name in ctx.spec["parents"], "Unplanned parent")
        out = ctx.path / "parents" / name
    else:
        out = segment(ctx, relative, name)
    out.mkdir(parents=True, exist_ok=False)
    try:
        write(out / "runtime.json", {"pid": os.getpid(), "at": utc(), "packages": w.package_versions(),
                                     "gpu": w.torch.cuda.get_device_name(0)})
        if name == "TECH":
            result = technical(ctx, out)
        elif relative is None:
            result = train_parent(ctx, name, out)
        else:
            row = next(r for r in ctx.plan if r["stage"] == "continuation"
                       and f"{r['parent']}_{r['future']}_{r['arm']}" == name)
            cell = {**w.context(row["parent"], row["arm"], row["future"], int(row["order"])),
                    "streams": ctx.seeds["future_streams"][row["parent"]]}
            result = train_segment(ctx, cell, relative, out)
        write(out / "COMPLETE.json", {"status": "complete", "at": utc(), **result})
    except BaseException as exc:
        write(out / "FAILED.json", {"error": repr(exc), "at": utc()})
        raise


def child(ctx, key, script, *args):
    folder = ctx.path / "launches" / key
    folder.mkdir(parents=True, exist_ok=False)
    argv = [sys.executable, "-B", "-X", "utf8", str(HERE / script), *map(str, args)]
    with (folder / "stdout.log").open("xb") as output, (folder / "stderr.log").open("xb") as errors:
        process = subprocess.Popen(argv, cwd=ctx.path, stdout=output, stderr=errors,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        write(folder / "process.json", {"pid": process.pid, "at": utc(), "argv": argv})
        code = process.wait()
    write(folder / "exit.json", {"return_code": code, "at": utc()})
    require(code == 0, f"{key} exited {code}. See {folder / 'stderr.log'}")


def check_files(ctx):
    import numpy as np
    from mask import certify

    with np.load(ctx.path / "archive.npz", allow_pickle=False) as data:
        checked = certify(data)
    cfg = ctx.spec
    parents = len(cfg["parents"])
    branches = sum(row["stage"] == "continuation" for row in ctx.plan)
    eval_panels = parents + branches * (len(cfg["evaluation_steps_relative_to_parent"]) - 1)
    require(checked["archive_rows"] == 784 and parents == 4 and branches == 16
            and cfg["archive"]["aux_batch_size"] == 8 and cfg["archive"]["aux_weight"] == 0.1
            and cfg["budgets"]["evaluation"] == eval_panels * 128 * 500
            and sum(v for k, v in cfg["budgets"].items() if k != "total_cap") == 26824000,
            "Frozen mask or budget contract differs")
    snapshot = {"passed": True, "sources": ctx.frozen["source_hashes"], **checked,
                "evaluation_panels": eval_panels, "environment_transitions": 0, "at": utc()}
    write(ctx.path / "FILE_CHECKS.json", snapshot)
    print(json.dumps(snapshot))


def queue(ctx):
    checked = read(ctx.path / "FILE_CHECKS.json")
    require(checked["passed"] and checked["sources"] == ctx.frozen["source_hashes"], "File checks not passed")
    with (ctx.path / "queue_claim.json").open("x", encoding="utf-8") as claim:
        json.dump({"pid": os.getpid(), "at": utc()}, claim)
    completed_parents, completed_segments = 0, 0
    latest_report = None
    state = {}

    def update(stage, **fields):
        state.update(stage=stage, **fields)
        write(ctx.path / "status.json", {
            **state, "at": utc(), "pid": os.getpid(), "campaign": str(ctx.path),
            "parents_complete": completed_parents, "segments_complete": completed_segments,
            "planned_parents": 4, "planned_segments": 256, "latest_report": latest_report,
        }, replace=True)

    try:
        require(shutil.disk_usage(ctx.path).free / 2**30 >= ctx.frozen["minimum_launch_free_gib"],
                "Current storage is below the prepared estimate and reserve")
        update("technical_validation", active="TECH", round_end=None)
        child(ctx, "TECH", "run.py", "job", ctx.path, "--name", "TECH")
        require(read(ctx.path / "technical/COMPLETE.json")["passed"], "Technical gate not passed")
        for row in ctx.plan:
            if row["stage"] == "parent":
                parent = row["parent"]
                update("parent_training", active=parent)
                child(ctx, parent, "run.py", "job", ctx.path, "--name", parent)
                completed_parents += 1
        exclusive = ctx.spec["continuation_checkpoint_stride"]
        for relative in range(exclusive, ctx.spec["continuation_steps"] + 1, exclusive):
            for row in ctx.plan:
                if row["stage"] != "continuation":
                    continue
                name = f"{row['parent']}_{row['future']}_{row['arm']}"
                update("continuation_training", active=name, round_end=relative)
                child(ctx, f"{relative:07d}_{name}", "run.py", "job", ctx.path,
                      "--name", name, "--relative", relative)
                completed_segments += 1
            if relative in ctx.spec["evaluation_steps_relative_to_parent"]:
                update("reporting", active=None, round_end=relative)
                child(ctx, f"REPORT_{relative:07d}", "report96.py", ctx.path, relative)
                latest_report = str(ctx.path / "analysis" / f"through_{relative:07d}" / "report_ko.md")
        update("complete", active=None)
    except BaseException as exc:
        write(ctx.path / "QUEUE_FAILED.json", {**state, "error": repr(exc), "at": utc()})
        update("stopped_on_error", error=repr(exc))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "queue", "job"))
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--relative", type=int)
    args = parser.parse_args()
    ctx = load_campaign(args.campaign.resolve())
    if args.mode == "job":
        job(ctx, args.name, args.relative)
    elif args.mode == "queue":
        queue(ctx)
    else:
        check_files(ctx)


if __name__ == "__main__":
    main()
