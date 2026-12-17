"""Wait for the pinned Research_Team run, then dispatch the frozen jobs."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

from common import HERE, PARENTS, PREDECESSOR, PYTHON, TECH, check_prepared, read, require, sha, utc, write


def process_matches(proc):
    """Identify the coordinator and current workers of the exact prior run."""
    try:
        argv = proc.cmdline()
        if not any(Path(arg).name.lower() == "continue_run.py" for arg in argv[1:]):
            return False
        cwd = Path(proc.cwd()).resolve()
        return cwd == PREDECESSOR or cwd.is_relative_to(PREDECESSOR)
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return False


def preceding_workers(prepared):
    pids = []
    owner = prepared["predecessor_coordinator_pid"]
    for proc in psutil.process_iter(["name"]):
        if proc.pid != owner and "python" not in (proc.info["name"] or "").lower():
            continue
        if process_matches(proc):
            pids.append(proc.pid)
    return pids


def accepted(status, receipt, expected_jobs, expected_manifest, final_summary, live):
    return (
        status.get("stage") == "complete" and status.get("completed_jobs") == expected_jobs
        and receipt.get("status") == "complete" and receipt.get("passed") is True
        and receipt.get("manifest_sha256") == expected_manifest
        and receipt.get("completed_jobs") == expected_jobs
        and len(receipt.get("accepted_receipts", ())) == expected_jobs
        and final_summary and not live
    )


def gate(prepared):
    launch = Path(prepared["predecessor_launch_file"])
    require(launch.parent.parent == PREDECESSOR / "out", "Predecessor path changed")
    require(sha(launch) == prepared["predecessor_launch_sha256"], "Predecessor launch file changed")
    out = PREDECESSOR / "out"
    status = read(out / "status.json")
    receipt_path = out / "queue_receipt.json"
    receipt = read(receipt_path) if receipt_path.exists() else {}
    workers = preceding_workers(prepared)
    ready = accepted(status, receipt, prepared["predecessor_expected_jobs"],
                     prepared["predecessor_manifest_sha256"], (out / "summary_128000.json").is_file(), workers)
    return ready, {
        "predecessor": str(PREDECESSOR), "predecessor_stage": status.get("stage"),
        "predecessor_finished": status.get("completed_jobs"),
        "predecessor_planned": prepared["predecessor_expected_jobs"],
        "predecessor_failure": status.get("failure"), "predecessor_pids": workers,
        "predecessor_receipt_sha256": sha(receipt_path) if ready else None,
    }


def check_gate_contract():
    status = {"stage": "complete", "completed_jobs": 2}
    receipt = {"status": "complete", "passed": True, "manifest_sha256": "pin",
               "completed_jobs": 2, "accepted_receipts": {"a": {}, "b": {}}}
    require(accepted(status, receipt, 2, "pin", True, []), "Valid predecessor fixture rejected")
    require(not accepted(status, receipt, 2, "pin", True, [234]), "Live predecessor fixture passed")
    require(not accepted(status, receipt, 2, "another", True, []), "Wrong manifest fixture passed")
    require(not accepted(status, receipt, 2, "pin", False, []), "Missing final readout fixture passed")
    require(not accepted({"stage": "train"}, receipt, 2, "pin", True, []), "Incomplete stage fixture passed")


def record(campaign, stage, **fields):
    value = {"stage": stage, "at": utc(), "queue_pid": os.getpid(), "campaign": str(campaign), **fields}
    write(campaign / "queue_status.json", value, replace=True)
    return value


def run_child(campaign, name, command):
    logs = campaign / "launches" / name
    logs.mkdir(parents=True, exist_ok=False)
    with (logs / "stdout.log").open("xb") as out, (logs / "stderr.log").open("xb") as err:
        proc = subprocess.Popen(command, cwd=campaign, stdout=out, stderr=err)
        write(logs / "process.json", {"pid": proc.pid, "at": utc(), "argv": command})
        code = proc.wait()
    write(logs / "exit.json", {"return_code": code, "at": utc()})
    require(code == 0, f"{name} exited {code}. See {logs / 'stderr.log'}")


def dispatch(campaign, prepared):
    check_gate_contract()
    while True:
        ready, evidence = gate(prepared)
        if ready:
            # Provisioning estimate from 81's checkpoint size and 85's observed trajectory+log storage.
            disk_free = shutil.disk_usage(campaign).free
            if disk_free >= 12 * 1024**3:
                write(campaign / "PREDECESSOR_COMPLETE.json", {"observed_at": utc(), **evidence,
                                                                "free_bytes_at_dispatch": disk_free})
                break
            record(campaign, "waiting_storage", free_bytes=disk_free, needed_bytes=12 * 1024**3, **evidence)
        else:
            record(campaign, "waiting_predecessor", **evidence)
        time.sleep(20)
    check_prepared(campaign)
    launch = [str(PYTHON), "-B", "-X", "utf8", str(HERE / "worker.py"), str(campaign)]
    record(campaign, "technical_validation", completed_branches=0, planned_branches=16)
    run_child(campaign, "TECH", launch + ["TECH"])
    technical = read(campaign / "jobs/TECH/COMPLETE.json")
    cumulative_technical = technical["technical"] + prepared["prior_technical_cost"]["issued"]
    require(technical["passed"] and cumulative_technical <= TECH, "Technical verification did not pass")
    for parent in PARENTS:
        job = "START_" + parent
        record(campaign, "shared_start_evaluation", active_job=job, completed_branches=0, planned_branches=16)
        run_child(campaign, job, launch + [job])
    for i, cell in enumerate(read(campaign / "plan.json")):
        job = cell["cell"]
        record(campaign, "research", active_job=job, completed_branches=i, planned_branches=16)
        run_child(campaign, job, launch + [job])
    record(campaign, "writing_observations", completed_branches=16, planned_branches=16)
    run_child(campaign, "REPORT", [str(PYTHON), "-B", "-X", "utf8", str(HERE / "report.py"), str(campaign)])
    record(campaign, "complete", completed_branches=16, planned_branches=16,
           report=str(campaign / "analysis/report_ko.md"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    require(HERE == campaign / "src", "Queue must run from the immutable campaign source")
    prepared = check_prepared(campaign)
    verification = read(campaign / "FILE_AND_CPU_CHECKS.json")
    require(verification["status"] == "passed" and verification["source_hashes"] == prepared["source_hashes"],
            "Zero-environment checks missing for this exact source")
    if args.check:
        check_gate_contract()
        ready, evidence = gate(prepared)
        print(json.dumps({"gate_ready": ready, **evidence, "checks_passed": True}))
        return
    with (campaign / "queue_claim.json").open("x", encoding="utf-8") as claim:
        json.dump({"pid": os.getpid(), "at": utc(), "source": str(HERE)}, claim)
    if (campaign / "jobs").exists():
        raise RuntimeError("This campaign already has attempts")
    try:
        dispatch(campaign, prepared)
    except BaseException as exc:
        write(campaign / "QUEUE_FAILED.json", {"error": repr(exc), "at": utc()})
        record(campaign, "stopped_on_error", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
