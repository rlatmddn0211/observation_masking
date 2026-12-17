"""Independent row-level and exact rational recomputation of the complete 98 cohort."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import math
from pathlib import Path

from primitives import json_out, read, require, sha, utc
from run import load_campaign


def csv_rows(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare_number(row,k,x):
    v=row[k]
    require((v=="" if x is None else math.isclose(float(v),float(x),rel_tol=1e-12,abs_tol=1e-10)),
            f"Independent value disagrees: {k}/{v}/{x}")


def check_journals(path):
    counts=Counter()
    for p in path.rglob("*_control_journal.bin"):
        raw=p.read_bytes()
        n=raw.count(b"I")
        require(len(raw)==2*n and raw==b"IC"*n,"Bad actual episode-control ledger")
        counts[p.name.split("_control_journal.bin")[0]]+=n
    return counts


def main(ctx,cohort):
    out=ctx.path/"analysis"/cohort
    evidence=read(out/"evidence.json")
    for name,d in evidence["output_sha256"].items():
        require(sha(out/name)==d,"Analysis output hash mismatch")
    times=ctx.spec["evaluation_steps_relative_to_parent"]
    ids={r["initial_case_id"]: (r["task_id"],r["physical_case_id"])
         for r in read(ctx.path/"evaluation_cases/manifest.json")["cases"]}
    require(len(ids)==128,"Verification case support differs")
    starts={}
    actual={}
    plans=[r for r in ctx.plan if r["cohort"]==cohort]
    old_or_new="old_parents" if cohort=="A" else "new_parents"
    counts=Counter()

    def labels(p,field):
        rows=read(p)
        by_id={r["initial_case_id"]:r for r in rows}
        require(len(rows)==len(by_id)==128 and {key:(r["task_id"],r["physical_case_id"])
                     for key,r in by_id.items()}==ids,"Independent physical case join differs")
        for r in rows:
            require((r["parent"],r["future"],r["arm"],r["relative_step"])==field
                   and r["episode_length"]==500 and bool(r["episode_complete"])
                   and r["success_any"] in (0,1) and r["success_final"] in (0,1),
                   "Independent stored evaluation metadata differs")
        return by_id

    for p in ctx.spec[old_or_new]:
        path=(ctx.path/"shared_start"/p if cohort=="A" else ctx.path/"parents"/p)
        starts[p]=labels(path/"evaluation.json",(p,"00","SHARED_START",0))
        for id,r in starts[p].items():
            actual[p,"00","SHARED_START",0,id]=r
        if cohort=="B":
            counts.update(check_journals(path))
    exposures={}
    checked=Counter()
    identities={(r["parent"],r["future"],r["arm"]):r for r in plans if r["stage"]=="continuation"}
    for (p,f,a),r in identities.items():
        cell=f"{p}_{f}_{a}"
        for t in range(64000,1_024_001,64000):
            location=ctx.path/"segments"/f"{t:07d}"/cell
            c=read(location/"COMPLETE.json")
            require(c["status"]=="complete" and c["cell"]==cell and c["train"]==64000
                    and sha(location/"checkpoint/COMPLETE.json")==c["checkpoint_sha256"],
                    "Independent segment completion differs")
            m=read(location/"checkpoint/COMPLETE.json")
            require(m["cell"]["parent"]==p and m["cell"]["future"]==f and m["cell"]["arm"]==a
                    and m["streams"]==ctx.seeds["future_streams"][p][f] and m["step"]==1_000_000+t,
                    "Independent resume identity differs")
            counts.update(check_journals(location))
            checked["accepted_segments"]+=1
            if a!="BASE":
                x=read(location/"aux_counts.json")
                require(len(x)==784 and sum(x)==2*t,"Cumulative auxiliary count differs")
                exposures[p,f,a,t]=x
            if t in times:
                for id,label in labels(location/"evaluation.json",(p,f,a,t)).items():
                    actual[p,f,a,t,id]=label
            else:
                require(c["case_rows"]==c["eval"]==0,"Unplanned evaluation")
    for (p,f,a,t),x in exposures.items():
        if a=="POST":
            require(x==exposures[p,f,"SHUFFLE",t],"Paired window counts differ")
            checked["POST_SHUFFLE_exposure_checks"]+=1
            if (p,f,"FULL",t) in exposures:
                require(x==exposures[p,f,"FULL",t],"FULL window draws differ")

    expected={k:v for k,v in ctx.spec["normal_budgets"][cohort].items() if k!="new_evaluation_episodes" and v}
    require({k:v for k,v in counts.items() if v}==expected,"Independent cohort cost count differs")
    case_records=csv_rows(out/"case_results.csv")
    seen=set()
    for r in case_records:
        k=(r["parent"],r["future"],r["arm"],int(r["relative_step"]),r["case"])
        require(k not in seen and k in actual and r["cohort"]==cohort,"Case CSV duplicate/missing")
        seen.add(k)
        source=actual[k]
        require(r["physical_case_id"]==source["physical_case_id"] and int(r["success_any"])==source["success_any"]
                and int(r["success_final"])==source["success_final"],"Case CSV outcome differs")
        p,f,a,t,id=k
        s=starts[p][id]["success_any"]
        tail=[actual[p,f,a,point,id]["success_any"] for point in times if 0<point<=t]
        h=[s,*tail]
        for name,e in (("initial_success",s),("all_observed_success",int(all(h))),
                ("prior_loss_and_endpoint_success",int(bool(s and h[-1] and 0 in h[:-1]))),
                ("endpoint_loss",s and not h[-1]),
                ("initial_failure_endpoint_gain",not s and h[-1])):
            require(int(r[name])==e,"Independent case history annotation differs")
    require(seen==set(actual),"Stored-case key sets differ")

    def compact(p,f,a,task,end):
        cases=[k for k,v in ids.items() if v[0]==task]
        start=starts[p]
        nums=[sum(start[id]["success_any"] for id in cases)]
        tt=[t for t in times if 0<t<=end]
        nums.extend(sum(actual[p,f,a,t,id]["success_any"] for id in cases) for t in tt)
        # Weighted integer counts, then exact division. One result is in percentage units.
        integer_area=sum((v-u)*(x+y) for u,v,x,y in zip([0,*tt],tt,nums,nums[1:]))
        return Fraction(100*integer_area,2*end*len(cases)),nums[-1]

    pair_rows=csv_rows(out/"paired_effects.csv")
    found=set()
    do_results=defaultdict(list)
    for r in pair_rows:
        p,f,a,task=r["parent"],r["future"],r["reference"],r["task"]
        require((p,f,a)!=(p,f,"POST") and (p,f,a) in identities and (p,f,"POST") in identities
                and (p,f,a,task) not in found,"Wrong matched controls")
        found.add((p,f,a,task))
        x,nx=compact(p,f,"POST",task,1024000)
        y,ny=compact(p,f,a,task,1024000)
        for k,v in (("POST_auc_0_1024",x),("reference_auc_0_1024",y),("auc_difference_pp",x-y),
                    ("POST_final_success",nx),("reference_final_success",ny),
                    ("early_auc_difference_pp",compact(p,f,"POST",task,512000)[0]-
                                              compact(p,f,a,task,512000)[0])):
            compare_number(r,k,v)
        risk=[id for id,q in starts[p].items() if q["task_id"]==task and q["success_any"]]
        avoided=sum(actual[p,f,"POST",1024000,id]["success_any"]>actual[p,f,a,1024000,id]["success_any"] for id in risk)
        extra=sum(actual[p,f,"POST",1024000,id]["success_any"]<actual[p,f,a,1024000,id]["success_any"] for id in risk)
        nl=sum(not actual[p,f,"POST",1024000,id]["success_any"] for id in risk)
        nr=sum(not actual[p,f,a,1024000,id]["success_any"] for id in risk)
        for k,v in (("initial_success",len(risk)),("avoided_loss",avoided),("extra_loss",extra),
                    ("POST_endpoint_loss",nl),("reference_endpoint_loss",nr),
                    ("loss_reduction_pp",Fraction(100*(avoided-extra),len(risk)) if risk else None)):
            compare_number(r,k,v)
        if task=="DO":
            do_results[a,p].append(x-y)
    target={(p,f,a,t) for p,f,a in identities if a!="POST" for t in ctx.spec["tasks"]}
    require(found==target,"Some predeclared comparisons were missing")
    for a,e in evidence["effects"].items():
        means={p:sum(v)/len(v) for (arm,p),v in do_results.items() if arm==a}
        require(len(means)==4,"Independent effect support differs")
        e1=e["DO_AUC_POST_minus_reference"]
        reported=e1["equal_parent_mean"]
        require(math.isclose(reported,float(sum(means.values())/4),abs_tol=1e-10),"Independent AUC mean differs")
        for p,val in means.items():
            require(math.isclose(e1["parent_means"][p],float(val),abs_tol=1e-10)
                    and math.isclose(e1["leave_one_parent_out"][p],
                                   float((sum(means.values())-val)/3),abs_tol=1e-10),
                    "Independent parent or leave-one-parent-out means differ")
    json_out(out/"VERIFIED.json",{"passed":True,"at":utc(),"cohort":cohort,
            "costs":dict(counts),"case_labels":len(seen),"pair_rows":len(pair_rows),
            "rational_AUC_check":True,"source_sha256":sha(Path(__file__)),
            "evidence_sha256":sha(out/"evidence.json"),"new_environment_transitions":0,**checked})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("campaign",type=Path)
    ap.add_argument("cohort",choices=("A","B"))
    a=ap.parse_args()
    main(load_campaign(a.campaign.resolve(strict=True)),a.cohort)
