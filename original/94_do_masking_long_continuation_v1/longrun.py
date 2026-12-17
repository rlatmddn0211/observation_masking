"""Run capped, immutable 64k continuation segments in matched rounds."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import spec
from common import HERE, ROOT, pin_sources, read, require, sha, utc, write


def preparation(campaign):
    require(campaign / "src" == HERE, "Run from the frozen campaign source")
    record = read(campaign / "preparation.json")
    require(record["version"] == spec.VERSION and record["planned_branches"] == spec.BRANCH_COUNT
            and record["start_at"] == spec.PILOT_END and record["end_at"] == spec.LAST
            and tuple(record["round_ends"]) == spec.ROUND_ENDS
            and tuple(record["evaluate_at"]) == spec.EVALUATIONS
            and record["budgets"] == {"train": spec.TRAIN_STEPS, "post_eval": spec.EVAL_STEPS,
                                      "technical": spec.TECHNICAL_STEPS}, "Continuation plan differs")
    require(pin_sources(HERE) == record["source_hashes"], "Frozen source differs")
    for name, digest in record["frozen_files"].items():
        require(sha(campaign / name) == digest, f"Frozen input changed: {name}")
    require(Path(record["origin"]).resolve() == ROOT / spec.ORIGIN_RELATIVE, "Pilot campaign differs")
    require(Path(sys.executable).resolve() == Path(record["python"]).resolve(), "Pinned Python differs")
    return record


def origin_artifact(prepared, relative_path):
    path = Path(prepared["origin"]) / relative_path
    require(sha(path) == prepared["origin_input_hashes"][relative_path], f"Pilot file changed: {path}")
    return path


def check_boundary(engine, cell, relative):
    step = spec.START + relative
    require(engine.at_boundary and engine.schedule.position == 8
            and len(engine.schedule.block) == 8 and engine.model.num_timesteps == step
            and engine.model._n_updates == step - 1000
            and engine.collected_steps.tolist() == [step // 4] * 4,
            "Learner, collector or four-task counts differ at the round boundary")
    require((engine.aux is None) == (cell["arm"] == "BASE"), "Auxiliary mode changed")
    if engine.aux is not None:
        require(engine.aux.updates == relative // 4
                and int(engine.aux.counts.sum()) == engine.aux.updates * 8,
                "Auxiliary cadence or sample count changed")


def load_boundary(worker, data, path, cell, out, cost, *, logging):
    marker = read(path / "COMPLETE.json")
    require(marker["cell"] == cell and marker["streams"] == cell["streams"]
            and marker["aux_weight"] == (0.0 if cell["arm"] == "BASE" else worker.AUX_WEIGHT),
            "Saved arm, stream or weight differs")
    engine = worker.boundary_restore(data, path, out, cost, logging=logging)
    if logging:
        engine.model.update_sink.first = engine.model._n_updates + 1
    return engine


def begin_segment(worker, campaign, prepared, data, cell, relative, out, cost, *, logging):
    if relative == spec.PILOT_END:
        marker = origin_artifact(prepared, f"jobs/{cell['cell']}/checkpoints/064000/COMPLETE.json")
    else:
        previous = spec.job_path(campaign, relative, cell["cell"])
        receipt = read(previous / "COMPLETE.json")
        marker = spec.checkpoint_path(campaign, relative, cell["cell"]) / "COMPLETE.json"
        require(receipt["status"] == "complete" and sha(marker) == receipt["checkpoint_sha256"],
                "Previous segment is incomplete or its checkpoint changed")
    engine = load_boundary(worker, data, marker.parent, cell, out, cost, logging=logging)
    check_boundary(engine, cell, relative)
    return engine


def run_steps(engine, steps):
    for _ in range(steps):
        engine.step()


def run_technical(worker, campaign, prepared, data, plan, out, cases, q_index):
    # Each full restore verifies learner, optimized parameters, replay, RNG and collector.
    for cell in plan:
        engine = begin_segment(worker, campaign, prepared, data, cell, spec.PILOT_END,
                               out / "restore" / cell["cell"], None, logging=False)
        engine.close()

    cell = next(cell for cell in plan if cell["arm"] == "POST")
    evaluation = worker.Cost(out / "costs/evaluation", "technical", 500)
    engine = None
    try:
        engine = begin_segment(worker, campaign, prepared, data, cell, spec.PILOT_END,
                               out / "one_case", None, logging=False)
        case = next(c for c in cases if c["task_id"] == "DO")
        result, = worker.evaluate(engine, [case], out / "one_case", spec.PILOT_END,
                                  cell, evaluation, q_index)
        previous = read(origin_artifact(prepared, f"jobs/{cell['cell']}/eval/064000.json"))
        same_case = next(row for row in previous if row["initial_case_id"] == case["initial_case_id"])
        fields = ("physical_case_id", "episode_length", "episode_return", "success_any",
                  "success_final", "first_success_step", "approach_step", "max_open_mm_from_reset")
        require(all(result[field] == same_case[field] for field in fields),
                "Evaluation from the restored branch differs from the original")
    finally:
        if engine is not None:
            engine.close()
        evaluation.close()

    answers = []
    for split in (False, True):
        name = "split" if split else "continuous"
        trial = out / name
        budget = worker.Cost(trial / "costs", "technical", 4_000)
        engine = None
        try:
            engine = begin_segment(worker, campaign, prepared, data, cell, spec.PILOT_END,
                                   trial / "first", budget, logging=True)
            run_steps(engine, 2_000)
            if split:
                saved = trial / "saved"
                worker.boundary_save(engine, saved, cell, cell["streams"])
                engine.close()
                engine = load_boundary(worker, data, saved, cell, trial / "second", budget, logging=True)
            run_steps(engine, 2_000)
            check_boundary(engine, cell, spec.PILOT_END + 4_000)
            answers.append({"state": engine.fingerprints(), "auxiliary": worker.aux_hash(engine)})
        finally:
            if engine is not None:
                engine.flush()
                engine.close()
            budget.close()
    require(answers[0] == answers[1], "Split continuation differs from uninterrupted continuation")
    return {"passed": True, "restored_branches": len(plan), "tested_branch": cell["cell"],
            "evaluation_case": case["initial_case_id"], "technical": spec.TECHNICAL_STEPS,
            "matching_fingerprints": answers[0]}


def run_segment(worker, campaign, prepared, data, cell, relative, out, cases, q_index):
    train = worker.Cost(out / "costs", "train", spec.BLOCK)
    evaluation = worker.Cost(out / "costs", "post_eval", spec.PANEL_STEPS) if relative in spec.EVALUATIONS else None
    engine = None
    start = relative - spec.BLOCK
    checkpoint = spec.checkpoint_path(campaign, relative, cell["cell"])
    labels = None

    def progress(stage):
        write(out / "status.json", {
            "stage": stage, "at": utc(), "cell": cell["cell"],
            "relative_step": start + train.completed, "segment_end": relative,
            "train": train.completed, "eval": evaluation.completed if evaluation else 0,
        }, replace=True)

    try:
        engine = begin_segment(worker, campaign, prepared, data, cell, start, out, train, logging=True)
        progress("training")
        for _ in range(spec.BLOCK):
            engine.step()
            if train.completed % 1_000 == 0:
                progress("training")
        check_boundary(engine, cell, relative)
        worker.boundary_save(engine, checkpoint, cell, cell["streams"])
        require(train.issued == train.completed == spec.BLOCK, "Incorrect training transition count")
        if evaluation is not None:
            progress("evaluation")
            rows = worker.evaluate(engine, cases, out, relative, cell, evaluation, q_index)
            require(len(rows) == spec.EPISODES_PER_PANEL
                    and evaluation.issued == evaluation.completed == spec.PANEL_STEPS, "Evaluation is incomplete")
            labels = sha(out / "eval" / f"{relative:06d}.json")
        if engine.aux is not None:
            write(out / "aux_counts.json", engine.aux.counts.tolist())
        progress("segment_saved")
        return {"cell": cell["cell"], "from_relative": start, "to_relative": relative,
                "train": train.completed, "eval": evaluation.completed if evaluation else 0,
                "valid_case_rows": spec.EPISODES_PER_PANEL if labels else 0,
                "labels_sha256": labels, "checkpoint_sha256": sha(checkpoint / "COMPLETE.json")}
    finally:
        if engine is not None:
            engine.flush()
            engine.close()
        train.close()
        if evaluation is not None:
            evaluation.close()


def run_job(campaign, prepared, name, relative):
    import worker

    plan = read(campaign / "plan.json")
    if name == "TECH":
        out = campaign / "jobs/TECH"
    else:
        require(relative in spec.ROUND_ENDS, "Unplanned round")
        out = spec.job_path(campaign, relative, name)
    out.mkdir(parents=True, exist_ok=False)
    try:
        worker.configure_runtime(worker.Config.load(HERE / "baseline81/configs/learner.json", device="cuda"))
        write(out / "runtime.json", {"packages": worker.package_versions(), "pid": os.getpid(),
                                     "gpu": worker.torch.cuda.get_device_name(0), "at": utc()})
        data = worker.load_data(campaign, prepared)
        cases = read(campaign / "cases.json")["cases"]
        q_index = read(campaign / "do_features.json")["qpos_address"]
        if name == "TECH":
            result = run_technical(worker, campaign, prepared, data, plan, out, cases, q_index)
        else:
            cell = next(cell for cell in plan if cell["cell"] == name)
            result = run_segment(worker, campaign, prepared, data, cell, relative, out, cases, q_index)
        write(out / "COMPLETE.json", {"status": "complete", "at": utc(), **result})
    except BaseException as exc:
        write(out / "FAILED.json", {"at": utc(), "error": repr(exc)})
        raise


def child(campaign, name, script, *args):
    logs = campaign / "launches" / name
    logs.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-B", "-X", "utf8", str(HERE / script), *map(str, args)]
    with (logs / "stdout.log").open("xb") as output, (logs / "stderr.log").open("xb") as errors:
        process = subprocess.Popen(command, cwd=campaign, stdout=output, stderr=errors)
        write(logs / "process.json", {"pid": process.pid, "command": command, "at": utc()})
        returncode = process.wait()
    write(logs / "exit.json", {"return_code": returncode, "at": utc()})
    require(returncode == 0, f"{name} exited {returncode}. See {logs / 'stderr.log'}")


def run_queue(campaign, prepared):
    plan = read(campaign / "plan.json")
    completed = 0
    last_report = None
    state = {"stage": "prepared", "active_cell": None, "round_end": None}

    def status(stage, **fields):
        state.update(stage=stage, **fields)
        write(campaign / "queue_status.json", {
            **state, "at": utc(), "pid": os.getpid(), "campaign": str(campaign),
            "completed_segments": completed, "planned_segments": spec.BRANCH_COUNT * len(spec.ROUND_ENDS),
            "train_completed_in_saved_segments": completed * spec.BLOCK,
            "train_cap": spec.TRAIN_STEPS, "eval_cap": spec.EVAL_STEPS, "latest_report": last_report,
        }, replace=True)

    with (campaign / "queue_claim.json").open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "at": utc()}, stream)
    try:
        require(not (campaign / "jobs").exists(), "This exact campaign already has attempts")
        require(shutil.disk_usage(campaign).free >= prepared["storage"]["min_launch_free_bytes"],
                "Storage is below the estimate and reserve")
        status("technical_validation", active_cell="TECH")
        child(campaign, "TECH", "longrun.py", "job", campaign, "--name", "TECH")
        technical = read(campaign / "jobs/TECH/COMPLETE.json")
        require(technical["passed"] and technical["technical"] <= spec.TECHNICAL_STEPS,
                "Technical continuation did not pass")
        for relative in spec.ROUND_ENDS:
            for cell in plan:
                require(shutil.disk_usage(campaign).free >= spec.DISK_RESERVE + 2**30,
                        "Storage is below the reserve for another segment")
                name = cell["cell"]
                status("training", active_cell=name, round_end=relative)
                child(campaign, f"{relative:07d}_{name}", "longrun.py", "job", campaign,
                      "--name", name, "--relative", relative)
                receipt = read(spec.job_path(campaign, relative, name) / "COMPLETE.json")
                require(receipt["train"] == spec.BLOCK and receipt["to_relative"] == relative,
                        "Segment did not complete its frozen length")
                completed += 1
            if relative in spec.EVALUATIONS:
                status("summarizing", active_cell=None)
                child(campaign, f"REPORT_{relative:07d}", "long_report.py", campaign, relative)
                last_report = str(campaign / "analysis" / f"through_{relative:07d}" / "report_ko.md")
        status("complete", active_cell=None)
    except BaseException as exc:
        write(campaign / "QUEUE_FAILED.json", {"error": repr(exc), "at": utc(), **state})
        status("stopped_on_error", error=repr(exc))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "queue", "job"))
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--relative", type=int)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    prepared = preparation(campaign)
    if args.mode == "job":
        run_job(campaign, prepared, args.name, args.relative)
    elif args.mode == "queue":
        run_queue(campaign, prepared)
    else:
        print(json.dumps({"source_and_inputs": "passed", "campaign": str(campaign),
                          "free_bytes": shutil.disk_usage(campaign).free, **prepared["budgets"]}))


if __name__ == "__main__":
    main()
