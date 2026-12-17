"""Immutable 98 queue for paired new continuations and independent parents."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from common import HERE, VERSION, pin_sources, read, require, sha, utc, write
from primitives import strict_panel
from runtime96 import advance, bank, check_boundary, child, evaluate, new_parent, segment, start_branch
from prepare import FUTURE_ROLES, PARENT_ROLES, verify_design_ledger


def load_campaign(path):
    require(path/"src" == HERE, "Run only from the frozen 98 source snapshot")
    frozen = read(path/"preparation.json")
    require(frozen["implementation"] == VERSION and pin_sources(HERE) == frozen["source_hashes"],
            "Frozen 98 source changed")
    require(Path(frozen["python"]).resolve() == Path(sys.executable).resolve(), "Incorrect Python")
    for n,h in frozen["input_hashes"].items():
        require(sha(path/n)==h,f"Frozen 98 input changed: {n}")
    with (path/"execution_plan.csv").open(encoding="utf-8",newline="") as f:
        plan = [{**r,"order":int(r["order"]),"train_transitions":int(r["train_transitions"])}
                for r in csv.DictReader(f)]
    return SimpleNamespace(path=path,frozen=frozen,spec=read(path/"protocol.json"),plan=plan,
                           seeds=read(path/"seed_manifest.json"))


def branch_key(row):
    return f"{row['parent']}_{row['future']}_{row['arm']}"


def checkpoint(ctx,parent):
    if parent in ctx.frozen["old_parents"]:
        row = ctx.frozen["old_parents"][parent]
        return Path(row["checkpoint"]),row["manifest_sha256"]
    origin = ctx.path/"parents"/parent
    return origin/"checkpoints/1000000",read(origin/"COMPLETE.json")["checkpoint_sha256"]


def capacity(path, outputs, reserve):
    actual = shutil.disk_usage(path).free/2**30
    require(actual >= outputs+reserve,
            f"Insufficient disk for frozen scope: {actual:.2f} GiB free, {outputs+reserve:.2f} GiB needed")
    return actual


def ledger(path):
    out = Counter()
    for f in path.rglob("*_control_journal.bin"):
        raw = f.read_bytes()
        n = raw.count(b"I")
        require(raw==b"IC"*n,f"Mismatch issued/completed transitions at {f}")
        out[f.name.removesuffix("_control_journal.bin")] += n
    return out


def check_files(ctx):
    import numpy as np
    from mask import certify

    verify_design_ledger(ctx.spec,ctx.plan)
    require([r["order"] for r in ctx.plan]==list(range(1,37)),"Execution order differs")
    arms = {(r["cohort"],r["parent"],r["future"],r["arm"]) for r in ctx.plan
            if r["stage"]=="continuation"}
    expected = {(co,p,f,a) for co,ps,fs in (("A",ctx.spec["old_parents"],ctx.spec["futures_A"]),
                ("B",ctx.spec["new_parents"],ctx.spec["futures_B"]))
                for p in ps for f,conditions in fs.items() for a in conditions}
    require(arms==expected,"Learning cells differ from the approved scope")
    for r in ctx.plan:
        if r["stage"]=="continuation":
            seeds=ctx.seeds["future_streams"][r["parent"]][r["future"]]
            require(set(seeds)==set(FUTURE_ROLES),"Wrong continuation seed grain")
        else:
            require(set(ctx.seeds["parent_streams"][r["parent"]])==set(PARENT_ROLES),"Invalid parent seeds")
    alloc=ctx.seeds["seed_allocations"]
    require(len(alloc)==len({r["seed"] for r in alloc})
            and len({(p,f) for co,p,f,a in arms})==12,"Continuation RNG labels collide")
    with np.load(ctx.path/"archive.npz",allow_pickle=False) as data:
        certified=certify(data)
        lag=data["event_offset"];other=data["shuffle_offset"]
        with (ctx.path/"archive_plan.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        require(len(rows)==len(lag)==784 and ctx.spec["archive"]["aux_weight"]==.10
                and ctx.spec["archive"]["aux_batch_size"]==8,"Archive rules differ")
        for i,row in enumerate(rows):
            require(int(row["archive_id"])==i and int(row["post_start_index"])==int(lag[i])
                    and int(row["shuffle_start_index"])==int(other[i]),"Archive plan/NPZ identities differ")
        for donor in ("R01","R02","R04"):
            ids=[i for i,row in enumerate(rows) if row["donor"]==donor]
            require(Counter(lag[ids])==Counter(other[ids]),"Donor mask positions not matched")
        require(Counter(np.maximum(0,8-np.abs(lag-other))) == {0:348,2:172,8:264},
                "Original position overlap differs")
    cert = {"passed":True,"at":utc(),"source_hashes":ctx.frozen["source_hashes"],
            "new_environment_transitions":0,"old_start_panels":4,"termed_branches":len(arms),
            "continuation_stream_groups":12,"synthetic_auc_checks":3,**certified}
    write(ctx.path/"FILE_CHECKS.json",cert)


def technical(ctx,out):
    import worker as w
    from records import CostCounter

    check=read(ctx.path/"FILE_CHECKS.json")
    require(check["passed"] and check["source_hashes"]==ctx.frozen["source_hashes"],
            "Technical work lacks file certification")
    require(w.package_versions()==ctx.frozen["prepared_packages"],"Runtime packages differ from 96")
    ck,chk_sha=checkpoint(ctx,"R06")
    data=w.load_data(ctx.path,ctx.frozen)
    first_step=ctx.spec["parent_steps"]
    streams=ctx.seeds["future_streams"]["R06"]["F02"]
    fresh_states=[]
    for split in (False,True):
        trial=out/f"fresh_{int(split)}"
        with closing(w.Cost(trial/"costs","technical",4000)) as c:
            eng=new_parent("R98",ctx.seeds["technical_parent"],trial/"collection",c)
            try:
                advance(eng,2000,c,trial,"technical_fresh")
                if split:
                    w.checkpoints.full(eng,trial/"saved")
                    eng.close()
                    eng=w.checkpoints.restore(trial/"saved",CostCounter(),trial/"resumed","R98",c)
                    eng.model.update_sink.first=eng.model._n_updates+1
                advance(eng,4000,c,trial,"technical_fresh")
                check_boundary(ctx,eng,4000,"BASE",0)
                fresh_states.append(eng.fingerprints())
            finally:
                eng.flush()
                eng.close()
    require(fresh_states[0]==fresh_states[1],"Fresh parent restoration differs")

    states={}
    exposure={}
    for name,arm,weight,split in (
            ("native","BASE",None,False),("zero","POST",0.,False),
            ("post_cont","POST",None,False),("post_split","POST",None,True),
            ("shuffle_cont","SHUFFLE",None,False),("shuffle_split","SHUFFLE",None,True)):
        trial=out/name
        cell={**w.context("R06",arm,"F02",99),"streams":streams}
        with closing(w.Cost(trial/"costs","technical",4000)) as c:
            eng=start_branch(ctx,ck,chk_sha,data,cell,trial/"collection",c,weight=weight)
            try:
                advance(eng,first_step+2000,c,trial,"technical_branch")
                if split:
                    w.boundary_save(eng,trial/"saved",cell,streams)
                    eng.close()
                    eng=w.boundary_restore(data,trial/"saved",trial/"resumed",c,logging=True)
                    eng.model.update_sink.first=eng.model._n_updates+1
                advance(eng,first_step+4000,c,trial,"technical_branch")
                states[name]=(eng.fingerprints(),w.aux_hash(eng))
                if weight==0:
                    require(eng.aux.updates==0,"Zero auxiliary weight changed head")
                elif arm!="BASE":
                    check_boundary(ctx,eng,first_step+4000,arm,4000)
                    exposure[name]=eng.aux.counts.tolist()
                    require(eng.aux.optimizer.state,"Positive auxiliary optimizer did not step")
            finally:
                eng.flush()
                eng.close()
    require(states["native"][0]==states["zero"][0]
            and states["post_cont"]==states["post_split"]
            and states["shuffle_cont"]==states["shuffle_split"]
            and exposure["post_cont"]==exposure["shuffle_cont"],
            "Native/zero equivalence, split continuation or paired archive draws differ")

    # A second future is checked at the actual restore/namespace boundary, with zero transitions.
    stream_pair={}
    for id in ("F02","F03"):
        trial=out/f"rng_{id}"
        cell={**w.context("R06","POST",id,98),"streams":ctx.seeds["future_streams"]["R06"][id]}
        with closing(w.Cost(trial/"costs","technical",0)) as c:
            eng=start_branch(ctx,ck,chk_sha,data,cell,trial/"collection",c)
            try:
                stream_pair[id]=(eng.fingerprints(),w.aux_hash(eng))
            finally:
                eng.close()
    require(stream_pair["F02"][0]["learning"]==stream_pair["F03"][0]["learning"]
            and stream_pair["F02"][0]["replay"]==stream_pair["F03"][0]["replay"]
            and stream_pair["F02"][0]["rng"]!=stream_pair["F03"][0]["rng"],
            "Future assignment does not preserve the common old state and change randomness")

    # Re-use the exact panel and verify saved start labels against live restored policy on one case/task.
    path=ctx.path/"evaluation_cases/manifest.json"
    require(sha(path)==ctx.frozen["original_evaluation_bank_sha256"],"Original case manifest changed")
    all_cases=read(path)["cases"]
    subset=[next(r for r in all_cases if r["task_id"]==task) for task in ctx.spec["tasks"]]
    checks=[]
    checked=[]
    for idx,parent in enumerate([*ctx.spec["old_parents"],"R06"]):
        trial=out/f"eval_{idx}"
        start=read(ctx.path/"shared_start"/parent/"evaluation.json")
        lookup={(r["task_id"],r["initial_case_id"]):r for r in start}
        origin,m_digest=checkpoint(ctx,parent)
        require(sha(origin/"checkpoint_manifest.json")==m_digest,"Old parent manifest changed")
        with closing(w.Cost(trial/"costs","technical",2000)) as c:
            eng=w.checkpoints.restore(origin,CostCounter(),trial,parent,c,logging=False)
            try:
                observed=evaluate(ctx,eng,subset,trial,{"role":"technical_A_start","parent":parent},
                                  13900+idx,c,trace=True)
            finally:
                eng.close()
            for row in observed:
                prev=lookup[(row["task_id"],row["initial_case_id"])]
                keys=("success_any","success_final","success_step_count","first_success_step","physical_case_id")
                require(all(prev[k]==row[k] for k in keys)
                        and math.isclose(row["episode_return"],prev["episode_return"],rel_tol=1e-12,abs_tol=1e-7),
                        f"Reused old start label does not reproduce: {parent}/{row['initial_case_id']}")
            trace=[(o["physical_case_id"],o["technical_trace_sha256"]) for o in observed]
        if idx==0 or idx==4:
            checks.append(trace)
        checked.append({"parent":parent,"cases":[r["initial_case_id"] for r in observed]})
    require(len(checks)==2 and checks[0]==checks[1],"Original state repeat evaluation differs")
    consumed=ledger(out)["technical"]
    require(consumed==ctx.spec["technical_planned"]<=ctx.spec["technical_and_failed_attempts_cap"],
            "Technical environment budget differs")
    return {"passed":True,"technical_environment_transitions":consumed,
            "evaluation_bank_sha256":sha(path),"physical_cases":128,
            "fresh_parent_resume":True,"zero_auxiliary_equivalence":True,
            "post_and_shuffle_exact_resume":True,"original_A_start_comparisons":checked,
            "future_F02_F03_state_and_RNG_isolated":True,
            "matched_auxiliary_draws":True,"deterministic_eval_state_isolation":True}


def train_parent(ctx,row,out):
    import worker as w
    parent=row["parent"]
    steps=ctx.spec["parent_steps"]
    cases=bank(ctx)
    with closing(w.Cost(out/"costs","parent_train",steps)) as train, \
            closing(w.Cost(out/"costs","evaluation",len(cases)*500)) as ev:
        eng=new_parent(parent,ctx.seeds["parent_streams"][parent],out,train)
        try:
            for t in (0,200_000,600_000,steps):
                advance(eng,t,train,out,"parent_training")
                w.checkpoints.full(eng,out/"checkpoints"/f"{t:07d}")
            check_boundary(ctx,eng,steps,"BASE",0)
            panel=evaluate(ctx,eng,cases,out,{"cohort":"B","parent":parent,"future":"00",
                    "arm":"SHARED_START","relative_step":0},12900+row["order"],ev)
            require(len(panel)==len(cases) and train.completed==train.issued==steps
                    and ev.completed==ev.issued==len(cases)*500,"B parent budget differs")
            return {"parent":parent,"train":steps,"eval":ev.completed,"case_rows":len(panel),
                    "evaluation_sha256":sha(out/"evaluation.json"),
                    "checkpoint_sha256":sha(out/"checkpoints/1000000/checkpoint_manifest.json")}
        finally:
            eng.flush()
            eng.close()


def train_segment(ctx,row,relative,out):
    import worker as w
    parent,future,arm=row["parent"],row["future"],row["arm"]
    cell={**w.context(parent,arm,future,row["order"]),"cohort":row["cohort"],
          "streams":ctx.seeds["future_streams"][parent][future]}
    data=w.load_data(ctx.path,ctx.frozen)
    every=ctx.spec["continuation_checkpoint_stride"]
    require(relative in range(every,ctx.spec["continuation_steps"]+1,every),"Invalid segment boundary")
    start=relative-every
    schedule=ctx.spec["evaluation_steps_relative_to_parent"]
    panel=bank(ctx) if relative in schedule else []
    with closing(w.Cost(out/"costs","continuation_train",every)) as train, \
            closing(w.Cost(out/"costs","evaluation",len(panel)*500)) as ev:
        if start==0:
            initial,digest=checkpoint(ctx,parent)
            eng=start_branch(ctx,initial,digest,data,cell,out,train)
        else:
            last=segment(ctx,start,cell["cell"])
            marker=last/"checkpoint/COMPLETE.json"
            previous=read(last/"COMPLETE.json")
            require(previous["status"]=="complete" and sha(marker)==previous["checkpoint_sha256"]
                    and read(marker)["cell"]==cell,"Segment resume does not match the same parent/future/arm")
            eng=w.boundary_restore(data,marker.parent,out,train,logging=True)
            eng.model.update_sink.first=eng.model._n_updates+1
        try:
            root=ctx.spec["parent_steps"]
            check_boundary(ctx,eng,root+start,arm,start)
            advance(eng,root+relative,train,out,"continuation_training")
            check_boundary(ctx,eng,root+relative,arm,relative)
            w.boundary_save(eng,out/"checkpoint",cell,cell["streams"])
            if eng.aux is not None:
                write(out/"aux_counts.json",eng.aux.counts.tolist())
            if panel:
                write(out/"status.json",{"stage":"evaluating","step":root+relative,"at":utc()},replace=True)
                observed=evaluate(ctx,eng,panel,out,{**cell,"relative_step":relative},
                                  13000+row["order"]*16+schedule.index(relative),ev)
                require(len(observed)==len(panel),"Incomplete evaluation panel")
            require(train.completed==train.issued==every
                    and ev.completed==ev.issued==len(panel)*500,"Segment cost mismatch")
            return {"cohort":row["cohort"],"parent":parent,"future":future,"arm":arm,"cell":cell["cell"],
                    "relative_step":relative,"train":train.completed,"eval":ev.completed,
                    "case_rows":len(panel),"checkpoint_sha256":sha(out/"checkpoint/COMPLETE.json"),
                    "evaluation_sha256":sha(out/"evaluation.json") if panel else None}
        finally:
            eng.flush()
            eng.close()


def job(ctx,name,relative):
    import worker as w
    w.configure_runtime(w.Config.load(HERE/"baseline81/configs/learner.json",device="cuda"))
    row=None
    if name=="TECH":
        require(relative is None,"Technical command must not take a training checkpoint")
        out=ctx.path/"technical"
    elif relative is None:
        rows=[r for r in ctx.plan if r["stage"]=="parent" and r["parent"]==name]
        require(len(rows)==1,"Unplanned independent parent")
        row=rows[0]
        out=ctx.path/"parents"/name
    else:
        rows=[r for r in ctx.plan if r["stage"]=="continuation" and branch_key(r)==name]
        require(len(rows)==1,"Unplanned continuation")
        row=rows[0]
        out=segment(ctx,relative,name)
    out.mkdir(exist_ok=False,parents=True)
    try:
        write(out/"runtime.json",{"pid":os.getpid(),"at":utc(),"gpu":w.torch.cuda.get_device_name(0),
                                 "packages":w.package_versions(),"cell":row})
        require(w.package_versions()==ctx.frozen["prepared_packages"],"Hardware runtime dependency changed")
        res=(technical(ctx,out) if name=="TECH" else
             train_parent(ctx,row,out) if relative is None else train_segment(ctx,row,relative,out))
        write(out/"COMPLETE.json",{"status":"complete","at":utc(),**res})
    except BaseException as e:
        write(out/"FAILED.json",{"at":utc(),"error":repr(e)})
        raise


def queue(ctx):
    path=ctx.path
    with (path/"queue_claim.json").open("x",encoding="utf-8") as f:
        json.dump({"pid":os.getpid(),"at":utc(),"mode":"sequential_A_then_B"},f)
    state={"completed_A_segments":0,"completed_B_segments":0,"completed_B_parents":0,
           "planned_A_segments":384,"planned_B_segments":128,"planned_B_parents":4,
           "latest_A_report":None,"latest_B_report":None}
    src={"source_snapshot":str(HERE),"campaign":str(path)}

    def update(stage,**tail):
        state.update(stage=stage,**tail)
        write(path/"status.json",{**state,**src,"pid":os.getpid(),"at":utc()},replace=True)

    try:
        capacity(path,sum(ctx.spec["disk_estimate_GiB"].values()),ctx.spec["disk_minimum_reserve_GiB"])
        update("file_checks",active=None,relative_step=None,cohort=None)
        check_files(ctx)
        update("technical_validation",active="TECH")
        child(ctx,"TECH","run.py","job",path,"--name","TECH")
        require(read(path/"technical/COMPLETE.json")["passed"],"Technical gate not passed")

        for cohort in ("A","B"):
            if cohort=="B":
                capacity(path,ctx.spec["disk_estimate_GiB"]["B"],ctx.spec["disk_minimum_reserve_GiB"])
                for row in [r for r in ctx.plan if r["stage"]=="parent"]:
                    p=row["parent"]
                    update("parent_training",active=p,cohort=cohort,relative_step=None)
                    child(ctx,p,"run.py","job",path,"--name",p)
                    state["completed_B_parents"]+=1
            jobs=[r for r in ctx.plan if r["stage"]=="continuation" and r["cohort"]==cohort]
            stride=ctx.spec["continuation_checkpoint_stride"]
            for step in range(stride,ctx.spec["continuation_steps"]+1,stride):
                for row in jobs:
                    cell=branch_key(row)
                    update("continuation_training",cohort=cohort,active=cell,relative_step=step)
                    child(ctx,f"{step:07d}_{cell}","run.py","job",path,"--name",cell,"--relative",step)
                    state[f"completed_{cohort}_segments"]+=1
            update("reporting",cohort=cohort,active=None)
            child(ctx,f"REPORT_{cohort}","report98.py",path,cohort)
            child(ctx,f"VERIFY_{cohort}","verify98.py",path,cohort)
            state[f"latest_{cohort}_report"]=str(path/"analysis"/cohort/"report_ko.md")

        total=ledger(path)
        normal=ctx.spec["normal_budgets"]
        expect={k:sum(b[k] for b in normal.values()) for k in ("parent_train","continuation_train","evaluation")}
        expect["technical"]=ctx.spec["technical_planned"]
        require(total==expect and sum(total.values())<=ctx.spec["total_cap"]
                and (state["completed_A_segments"],state["completed_B_segments"],state["completed_B_parents"])
                == (384,128,4),"Final scope or all-attempt costs differ")
        write(path/"FINAL_STATUS.json",{"status":"complete","at":utc(),"costs":dict(total),
              "environment_transitions":sum(total.values()),"independent_parents_B":4,
              "A":read(path/"analysis/A/evidence.json"),"B":read(path/"analysis/B/evidence.json"),
              "R06_existing":str(path/"r06_diagnostic_ko.md"),
              "verification_A":str(path/"analysis/A/VERIFIED.json"),
              "verification_B":str(path/"analysis/B/VERIFIED.json")})
        update("complete",cohort=None,active=None)
    except BaseException as e:
        issued=Counter()
        for f in path.rglob("*_control_journal.bin"):
            raw=f.read_bytes()
            k=f.name.removesuffix("_control_journal.bin")
            issued[k+"_issued"]+=raw.count(b"I")
            issued[k+"_completed"]+=raw.count(b"C")
        write(path/"QUEUE_FAILED.json",{"at":utc(),"state":state,"error":repr(e),
                                       "all_attempt_costs":dict(issued)})
        update("stopped_on_error",error=repr(e))
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("queue","job","check-files"))
    p.add_argument("campaign",type=Path)
    p.add_argument("--name")
    p.add_argument("--relative",type=int)
    a=p.parse_args()
    ctx=load_campaign(a.campaign.resolve(strict=True))
    if a.mode=="queue":
        queue(ctx)
    elif a.mode=="check-files":
        check_files(ctx)
    else:
        job(ctx,a.name,a.relative)


if __name__=="__main__":
    main()
