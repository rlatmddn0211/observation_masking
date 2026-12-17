"""Pin the approved follow-up, exact 96 sources and saved R06 observations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from primitives import auc, csv_out, json_out, read, require, sha, strict_panel, uid, utc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC_SUFFIX = {".py",".json",".md",".txt",".ps1"}
PARENT_ROLES = ("model_initialization","training_action_and_update","replay","schedule",
                "environment","warmup_action","record_selection")
FUTURE_ROLES = ("task_order","reset_goal","learning","replay","sample","head")


def pin_sources(d):
    return {p.relative_to(d).as_posix():sha(p) for p in sorted(Path(d).rglob("*"))
            if p.is_file() and p.suffix in SRC_SUFFIX and "__pycache__" not in p.parts}


def collect_ints(obj):
    if type(obj) is int and 0 <= obj < 2**32:
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from collect_ints(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from collect_ints(item)


def make_seeds(design, old):
    sources = [old/"seed_manifest.json",
               ROOT/"81_basic_sac_observation_campaign_v1/results/20261102T085036Z_observation_8e858967/seed_manifest.json",
               ROOT/"94_do_masking_long_continuation_v1/results/20261127T070345Z_extended_48a49e05/plan.json"]
    reserved = set()
    for p in sources:
        reserved.update(collect_ints(read(p)))
    used = set(reserved)
    allocations = []

    def seed(*parts):
        j = 0
        while True:
            raw = json.dumps([design["seed_root"],*parts,j],separators=(",",":")).encode("utf-8")
            n = int.from_bytes(hashlib.sha256(raw).digest()[:4],"big")
            if n not in used:
                used.add(n)
                allocations.append({"parts":list(parts),"ordinal":j,"seed":n})
                return n
            j += 1

    parent = {p:{role:seed("fresh_parent",p,role) for role in PARENT_ROLES}
              for p in design["new_parents"]}
    future = {}
    for ps, fs in ((design["old_parents"],design["futures_A"]),
                   (design["new_parents"],design["futures_B"])):
        for p in ps:
            future[p] = {f:{role:seed("continuation",p,f,role) for role in FUTURE_ROLES}
                         for f in fs}
    technical = {r:seed("technical_parent",r) for r in PARENT_ROLES}
    order = {"A":seed("execution_order","A"),"B":seed("execution_order","B")}
    require(len(allocations) == len(used)-len(reserved)
            and all(x["seed"] not in reserved for x in allocations), "New seed allocation collision")
    return {"algorithm":design["seed_rule"],"root":design["seed_root"],"parent_streams":parent,
            "future_streams":future,"technical_parent":technical,"order_seeds":order,
            "seed_allocations":allocations, "excluded_prior_integers":len(reserved),
            "old_seed_sources":{str(p):sha(p) for p in sources},
            "tech_branch_stream":"R06/F02; no resulting technical model reused"}


def make_plan(d,s):
    def branches(cohort, parents, futures):
        rows = [{"cohort":cohort,"stage":"continuation","parent":p,"future":f,"arm":a,
                 "train_transitions":d["continuation_steps"]}
                for p in parents for f, arms in futures.items() for a in arms]
        order_seed = s["order_seeds"][cohort]
        rows.sort(key=lambda r:hashlib.sha256(
            repr((order_seed,r["parent"],r["future"],r["arm"])).encode()).digest())
        return rows
    A = branches("A",d["old_parents"],d["futures_A"])
    B = branches("B",d["new_parents"],d["futures_B"])
    fresh = [{"cohort":"B","stage":"parent","parent":p,"future":"00","arm":"BASE",
              "train_transitions":d["parent_steps"]} for p in d["new_parents"]]
    return [{"order":i,**r} for i,r in enumerate(A+fresh+B,1)]


def verify_design_ledger(d,plan):
    steps = d["evaluation_steps_relative_to_parent"]
    require(steps == [0,64000,128000,256000,512000,768000,1024000], "Evaluation schedule differs")
    require(set(d["old_parents"]).isdisjoint(d["new_parents"]), "Parent overlap")
    require(len(plan) == 36 and len({(r["parent"],r["future"],r["arm"]) for r in plan}) == 36,
            "Planned cells duplicate or missing")
    require((sum(r["stage"] == "parent" for r in plan),sum(r["cohort"] == "A" for r in plan)) == (4,24),
            "Plan counts differ")
    for cohort in ("A","B"):
        rows = [r for r in plan if r["cohort"] == cohort]
        parent = sum(r["train_transitions"] for r in rows if r["stage"] == "parent")
        continuation = sum(r["train_transitions"] for r in rows if r["stage"] == "continuation")
        blocks = sum(1 if r["stage"] == "parent" else len(steps)-1 for r in rows)
        episodes = blocks * d["evaluation"]["cases_per_task"] * len(d["tasks"])
        expect = {"parent_train":parent,"continuation_train":continuation,
                  "evaluation":episodes*d["evaluation"]["episode_horizon"],
                  "new_evaluation_episodes":episodes}
        require(expect == d["normal_budgets"][cohort], f"{cohort} budget differs")
    n = sum(v[k] for v in d["normal_budgets"].values() for k in ("parent_train","continuation_train","evaluation"))
    contra = d["analysis"]
    require(n+d["technical_and_failed_attempts_cap"] == d["total_cap"]
            and contra["auc_to"] == steps[-1] and contra["early_auc_to"] in steps,
            "Total cost or AUC cutoff differs")
    require(auc(steps,[.5]*len(steps),steps[-1]) == 50
            and auc(steps,[0,0,0,0,0,0,1],steps[-1]) == 12.5
            and auc(steps,[0,0,0,0,1,0,0],512000) == 25,
            "Normalized unequal-grid AUC synthetic checks failed")


def anchored(root, relative):
    path = (root/relative).resolve(strict=True)
    require(path.is_relative_to(root.resolve()), f"Path outside pinned source: {relative}")
    return path


def prepare(diagnostic, prior=None):
    design = read(HERE/"design.json")
    old = (ROOT/design["source96"]).resolve(strict=True)
    require(Path(sys.executable).resolve() == (ROOT/design["python"]).resolve(),
            "Use the exact 96 Python environment")
    complete = read(old/"FINAL_STATUS.json")
    status = read(old/"status.json")
    packed = read(old/"preparation.json")
    pinned_tech = read(old/"technical/COMPLETE.json")
    require(complete["status"] == status["stage"] == "complete"
            and complete["through_relative_step"] == 1024000 and status["segments_complete"] == 256
            and pinned_tech["passed"] and pinned_tech["physical_cases"] == 128, "Invalid source campaign")
    require(pin_sources(old/"src") == packed["source_hashes"], "96 source snapshot changed")
    for f,h in packed["input_hashes"].items():
        require(sha(anchored(old,f)) == h, f"96 input changed: {f}")
    old_spec = read(old/"protocol.json")
    require(old_spec["tasks"] == design["tasks"] and old_spec["parents"] == design["old_parents"]
            and all(old_spec[k] == design[k] for k in ("parent_steps","continuation_steps",
                    "continuation_checkpoint_stride","evaluation_steps_relative_to_parent"))
            and old_spec["evaluation"]["episode_horizon"] == design["evaluation"]["episode_horizon"],
            "Train/evaluation contracts mismatch")
    physical_path = old/"evaluation_cases/manifest.json"
    physical_hash = sha(physical_path)
    require(physical_hash == pinned_tech["evaluation_bank_sha256"], "Original physical cases changed")
    cases = read(physical_path)["cases"]
    bank = {(r["task_id"],r["initial_case_id"]):r["physical_case_id"] for r in cases}
    require(len(cases) == len(bank) == len(set(bank.values())) == 128
            and Counter(r["task_id"] for r in cases) == {k:32 for k in design["tasks"]},
            "Original panel physical identity differs")

    diagnostic = diagnostic.resolve(strict=True)
    require(diagnostic.parent == (HERE/"diagnostics").resolve(), "R06 pre-analysis location differs")
    diag = read(diagnostic/"DIAGNOSTIC_COMPLETE.json")
    require(diag["status"] == "complete" and Path(diag["source"]) == old
            and diag["rules"] == design["analysis"]["R06_diagnostic"]
            and diag["source_manifest_sha256"] == physical_hash and diag["trajectory_count"] == 256
            and diag["new_environment_transitions"] == diag["new_policy_forwards"] == 0,
            "R06 analysis receipt mismatch")
    for name,h in diag["source_hashes"].items():
        require(sha(anchored(HERE,name)) == h, "R06 diagnostic source changed")
    for name,h in diag["outputs"].items():
        require(sha(anchored(diagnostic,name)) == h, "R06 diagnostic outputs changed")

    seeds = make_seeds(design,old)
    plan = make_plan(design,seeds)
    verify_design_ledger(design,plan)
    recovery = None
    if prior is not None:
        prior = prior.resolve(strict=True)
        failed = read(prior/"QUEUE_FAILED.json")
        state = read(prior/"status.json")
        require(prior.parent == (HERE/"results").resolve() and state["stage"]=="stopped_on_error"
                and state["active"]=="TECH" and
                all(v==0 for v in failed["all_attempt_costs"].values()) and
                not any(p.read_bytes() for p in prior.rglob("*_control_journal.bin")),
                "Only the preserved zero-transition technical startup recovery is authorized here")
        error = read(prior/"technical/FAILED.json")
        require("cannot import name 'CostCounter' from 'records'" in error["error"],
                "Recovery does not match the diagnosed zero-transition import failure")
        require(read(prior/"seed_manifest.json")==seeds,
                "Repair must not change prescribed seeds")
        with (prior/"execution_plan.csv").open(encoding="utf-8",newline="") as f:
            require(list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in plan],
                    "Repair must not change execution plan")
        recovery={"prior":str(prior),"error_sha256":sha(prior/"technical/FAILED.json"),
                  "queue_failure_sha256":sha(prior/"QUEUE_FAILED.json"),"prior_issued_transitions":0,
                  "change":"Technical helper resolves CostCounter from the unchanged worker import"}
    out = HERE/"results"/uid("repeat")
    out.mkdir(parents=True,exist_ok=False)
    src = out/"src"
    src.mkdir()
    input_hashes = {}
    external = {}

    def put(path,dest):
        dest_path = out/dest
        require(not dest_path.exists(), f"Repeated frozen asset {dest}")
        dest_path.parent.mkdir(parents=True,exist_ok=True)
        h = sha(path)
        shutil.copy2(path,dest_path)
        require(sha(dest_path)==h,f"Copied bytes differ: {dest}")
        input_hashes[str(dest)] = h
        external[str(path)] = h
        return h

    try:
        for name in ("README.md","design.json","prepare.py","primitives.py","diagnose.py",
                     "run.py","report98.py","verify98.py"):
            shutil.copy2(HERE/name,src/name)
        shutil.copytree(old/"src/baseline81",src/"baseline81",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        for name in ("common.py","worker.py","mask.py","report.py"):
            shutil.copy2(old/"src"/name,src/name)
        shutil.copy2(old/"src/run.py",src/"runtime96.py")
        for name,left,right in (
                ("common.py",'VERSION = "96_event_aligned_mask_confirmation_v1"',f'VERSION = "{HERE.name}"'),
                ("worker.py",'96_000_000_000 + cell','98_000_000_000 + cell')):
            p = src/name
            text = p.read_text(encoding="utf-8")
            require(text.count(left) == 1, f"Runtime namespace anchor changed: {name}")
            p.write_text(text.replace(left,right),encoding="utf-8",newline="\n")
        hashes = pin_sources(src)
        require(all(hashes[n]==h for n,h in packed["source_hashes"].items() if n.startswith("baseline81/"))
                and hashes["mask.py"]==packed["source_hashes"]["mask.py"]
                and hashes["runtime96.py"]==packed["source_hashes"]["run.py"],
                "Frozen base learner or treatments changed")

        for name in ("archive.npz","archive_plan.csv","do_features.json"):
            put(old/name,name)
        put(physical_path,"evaluation_cases/manifest.json")
        snapshots = {}
        for case in cases:
            p = Path(case["snapshot"]).resolve(strict=True)
            require(p.parent == old/"evaluation_cases/snapshots"
                    and p.stem==case["initial_case_id"], "Old evaluation snapshot provenance differs")
            snapshots[case["initial_case_id"]] = {"location":str(p),"sha256":sha(p)}
        json_out(out/"evaluation_cases/snapshot_hashes.json",snapshots)
        input_hashes["evaluation_cases/snapshot_hashes.json"] = sha(out/"evaluation_cases/snapshot_hashes.json")
        put(old/"FINAL_STATUS.json","source_96_final_status.json")
        put(diagnostic/"DIAGNOSTIC_COMPLETE.json","r06_diagnostic_receipt.json")
        put(diagnostic/"report_ko.md","r06_diagnostic_ko.md")

        parents = {}
        for p in design["old_parents"]:
            folder = old/"parents"/p
            cert = read(folder/"COMPLETE.json")
            cp = folder/"checkpoints/1000000"
            h = sha(cp/"checkpoint_manifest.json")
            require(cert["status"]=="complete" and cert["parent"]==p and cert["case_rows"]==128
                    and h==cert["checkpoint_sha256"]==read(cp/"COMPLETE.json")["checkpoint_manifest_sha256"],
                    "Pinned A checkpoint certificate differs")
            meta = read(cp/"checkpoint_manifest.json")
            require(meta["step"]==1_000_000 and meta["updates"]==999_000
                    and meta["replay_size"]==100_000
                    and {"collector_and_rng.pkl","model.zip","replay.pkl"} <= set(meta["files"]), 
                    "A full-state checkpoint invalid")
            external[str(cp/"checkpoint_manifest.json")] = h
            for name,digest in meta["files"].items():
                require(sha(anchored(cp,name))==digest, f"Original checkpoint component changed {p}/{name}")
                external[str(cp/name)] = digest
            labels = folder/"evaluation.json"
            require(put(labels,f"shared_start/{p}/evaluation.json")==cert["evaluation_sha256"],
                    "Reused A initial label pin changed")
            strict_panel(read(labels),bank,parent=p,arm="SHARED_START",future="00",step=0)
            parents[p] = {"checkpoint":str(cp),"manifest_sha256":h,
                          "original_evaluation_sha256":cert["evaluation_sha256"],
                          "completion_sha256":sha(folder/"COMPLETE.json")}

        frozen_spec = {**design,"archive":old_spec["archive"],
                       "parents":design["old_parents"]+design["new_parents"]}
        json_out(out/"protocol.json",frozen_spec)
        json_out(out/"seed_manifest.json",seeds)
        csv_out(out/"execution_plan.csv",plan)
        json_out(out/"input_receipt.json",{"original_campaign":str(old),"external_file_hashes":external,
                 "source_snapshot_sha256s":packed["source_hashes"],"pinned_a":parents,
                 "frozen_before_new_training":utc(),"new_environment_transitions":0,
                 "previous_zero_transition_startup":recovery})
        for name in ("protocol.json","seed_manifest.json","execution_plan.csv","input_receipt.json"):
            input_hashes[name] = sha(out/name)
        reserve = design["disk_minimum_reserve_GiB"]
        predicted = sum(design["disk_estimate_GiB"].values())
        json_out(out/"preparation.json",
                 {"implementation":HERE.name,"source_hashes":hashes,"input_hashes":input_hashes,
                  "archive":packed["archive"],"old_parents":parents,
                  "diagnostic_source":str(diagnostic),"python":sys.executable,
                  "original_evaluation_bank_sha256":physical_hash,"prepared_at":utc(),
                  "minimum_launch_free_gib":predicted+reserve,
                  "free_GiB_at_preparation":shutil.disk_usage(out).free/2**30,
                  "prepared_packages":read(Path(parents["R06"]["checkpoint"])/"checkpoint_manifest.json")["packages"]})
        json_out(out/"status.json",{"stage":"prepared","at":utc(),"campaign":str(out),
                 "completed_A_segments":0,"completed_B_segments":0,"completed_B_parents":0})
    except Exception as e:
        json_out(out/"PREPARATION_FAILED.json",{"at":utc(),"error":repr(e)})
        raise
    return out


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("diagnostic",type=Path)
    ap.add_argument("--recover-zero-transition",type=Path)
    args = ap.parse_args()
    print(prepare(args.diagnostic,args.recover_zero_transition).as_posix())
