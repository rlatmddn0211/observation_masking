"""Complete-cohort analysis of saved actual outcomes, with no environment/model work."""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from diagnose import aggregate, trace_metrics
from primitives import auc, csv_out, json_out, mean, read, require, sha, strict_panel, utc
from run import branch_key, load_campaign, segment


def collect(ctx,cohort):
    starts={}
    panels={}
    b=read(ctx.path/"evaluation_cases/manifest.json")["cases"]
    ids={(r["task_id"],r["initial_case_id"]):r["physical_case_id"] for r in b}
    require(len(ids)==128,"Incomplete physical evaluation bank")
    parents=ctx.spec["old_parents"] if cohort=="A" else ctx.spec["new_parents"]
    for p in parents:
        if cohort=="A":
            f=ctx.path/"shared_start"/p/"evaluation.json"
            digest=ctx.frozen["old_parents"][p]["original_evaluation_sha256"]
        else:
            folder=ctx.path/"parents"/p
            f=folder/"evaluation.json"
            marker=read(folder/"COMPLETE.json")
            require(marker["status"]=="complete","B parent is not complete")
            digest=marker["evaluation_sha256"]
        require(sha(f)==digest,"Shared start labels changed")
        starts[p]=strict_panel(read(f),ids,parent=p,arm="SHARED_START",future="00",step=0)
    cells=[r for r in ctx.plan if r["cohort"]==cohort and r["stage"]=="continuation"]
    steps=ctx.spec["evaluation_steps_relative_to_parent"]
    for row in cells:
        p,f,a=row["parent"],row["future"],row["arm"]
        for t in steps[1:]:
            block=segment(ctx,t,branch_key(row))
            marker=read(block/"COMPLETE.json")
            data=block/"evaluation.json"
            require((marker["cohort"],marker["parent"],marker["future"],marker["arm"],marker["relative_step"],
                     marker["eval"],marker["case_rows"],marker["status"]) ==
                    (cohort,p,f,a,t,64000,128,"complete") and sha(data)==marker["evaluation_sha256"],
                    "Evaluation receipt or lineage mismatch")
            k=p,f,a,t
            require(k not in panels,"Multifuture key collision")
            panels[k]=strict_panel(read(data),ids,parent=p,arm=a,future=f,step=t)
    require(len(panels)==len(cells)*(len(steps)-1),"Missing multifuture panels")
    return parents,cells,starts,panels,{(r["task_id"],r["initial_case_id"]):r for r in b}


def case_row(co,p,f,a,t,k,before,history,r):
    start,now=history[0],history[-1]
    require(before["success_any"]==start and r["success_any"]==now,"Case history does not align")
    return {"cohort":co,"parent":p,"future":f,"arm":a,"relative_step":t,"task":k[0],"case":k[1],
            "physical_case_id":r["physical_case_id"],"initial_success":start,
            "evaluation_reused":int(co=="A" and t==0),"success_any":now,"success_final":r["success_final"],
            "all_observed_success":int(bool(start and all(history))),
            "prior_loss_and_endpoint_success":int(bool(start and now and 0 in history[:-1])),
            "endpoint_loss":int(bool(start and not now)),
            "initial_failure_endpoint_gain":int(bool(not start and now)),
            "trajectory":r["trajectory_ref"],"episode_return":r["episode_return"],
            "first_success_step":r["first_success_step"],"approach_step":r.get("approach_step"),
            "max_open_mm_from_reset":r.get("max_open_mm_from_reset")}


def group(rows):
    keys=("initial_success","success_any","success_final","all_observed_success",
          "prior_loss_and_endpoint_success","endpoint_loss","initial_failure_endpoint_gain")
    stats={k:sum(r[k] for r in rows) for k in keys}
    start=stats["initial_success"];lost=stats["endpoint_loss"]
    require(len(rows)==32 and start==lost+stats["all_observed_success"]+stats["prior_loss_and_endpoint_success"]
            and stats["success_any"]==start-lost+stats["initial_failure_endpoint_gain"],"Case accounting differs")
    ident={k:rows[0][k] for k in ("cohort","parent","future","arm","relative_step","task")}
    return {**ident,"panel_n":len(rows),**stats,"initial_success_loss_rate":lost/start if start else None,
            "mean_peak_opening_mm":mean(r["max_open_mm_from_reset"] for r in rows
                                       if r["max_open_mm_from_reset"] is not None)}


def fold_paired(rows,key,cases_expected):
    grouped=defaultdict(list)
    for row in rows:
        v=row[key]
        grouped[row["parent"]].append(v)
    require(len(grouped)==4 and all(len(v)==cases_expected for v in grouped.values()),
            "Paired parent/future denominator differs")
    pm={k:mean(v) if all(w is not None for w in v) else None for k,v in sorted(grouped.items())}
    if any(v is None for v in pm.values()):
        return {"status":"incomplete_risk_set","equal_parent_mean":None,"parent_means":pm,
                "positive_parents":None,"leave_one_parent_out":None}
    return {"status":"measured","equal_parent_mean":mean(pm.values()),"parent_means":pm,
            "positive_parents":sum(v>0 for v in pm.values()),
            "leave_one_parent_out":{p:mean(w for k,w in pm.items() if k!=p) for p in pm}}


def fmt(x):
    return "NA" if x is None else f"{x:+.4f}"


def plot(path,records,tasks,cohort):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors={"SHUFFLE":"#4f6595","POST":"#d38734"}
    fig,axs=plt.subplots(2,2,figsize=(10,6),sharex=True,sharey=True)
    for ax,task in zip(axs.flat,tasks):
        for arm,color in colors.items():
            curves=defaultdict(list)
            for (p,f,a,t,k),v in records.items():
                if k==task and arm==a and t>0:
                    curves[p,f].append((t,v["success_any"]/32*100))
            grouped=defaultdict(list)
            for p,f in sorted(curves):
                curves[p,f].append((0,records[p,"00","SHARED_START",0,task]["success_any"]/32*100))
                for t,n in curves[p,f]:
                    grouped[t].append(n)
            points=sorted(grouped)
            ax.plot([s/1000 for s in points],[mean(grouped[s]) for s in points],label=arm,color=color,marker="o",ms=3)
        ax.set_title(task)
        ax.set_ylim(-2,102)
        ax.grid(alpha=.18)
    axs[0,0].legend(frameon=False)
    fig.supxlabel("Additional environment transitions (k)")
    fig.supylabel("Success any (%)")
    fig.suptitle(f"Cohort {cohort} | same physical panel")
    fig.tight_layout()
    fig.savefig(path,dpi=155)
    plt.close(fig)


def main(ctx,cohort):
    parents,cells,starts,panels,case_lookup=collect(ctx,cohort)
    steps=ctx.spec["evaluation_steps_relative_to_parent"]
    tasks=ctx.spec["tasks"]
    rules=ctx.spec["analysis"]["R06_diagnostic"]
    q_index=read(ctx.path/"do_features.json")["qpos_address"]
    records={}
    raw=[]
    phase_cases=[]
    phase_counts=[]
    for p in parents:
        start=starts[p]
        for task in tasks:
            subset=[case_row(cohort,p,"00","SHARED_START",0,k,v,[v["success_any"]],v)
                    for k,v in sorted(start.items()) if k[0]==task]
            records[p,"00","SHARED_START",0,task]=group(subset)
            raw.extend(subset)
    auc_table=[]
    rollups={}
    for row in cells:
        p,f,a=row["parent"],row["future"],row["arm"]
        initial=starts[p]
        hist={k:[v["success_any"]] for k,v in initial.items()}
        for t in steps[1:]:
            evaluated=panels[p,f,a,t]
            for k,v in evaluated.items():
                hist[k].append(v["success_any"])
            for task in tasks:
                subset=[case_row(cohort,p,f,a,t,k,initial[k],hist[k],v)
                        for k,v in sorted(evaluated.items()) if k[0]==task]
                records[p,f,a,t,task]=group(subset)
                raw.extend(subset)
            if t in rules["steps"]:
                selected=[]
                for k,v in sorted(evaluated.items()):
                    if k[0]=="DO":
                        selected.append({"cohort":cohort,"parent":p,"future":f,"arm":a,"relative_step":t,
                                         **trace_metrics(v,case_lookup[k],q_index,rules)})
                phase_cases.extend(selected)
                phase_counts.append({"cohort":cohort,"parent":p,"future":f,"arm":a,"relative_step":t,
                                     **aggregate(selected)})
        for task in tasks:
            values=[records[p,"00","SHARED_START",0,task],*[records[p,f,a,t,task] for t in steps[1:]]]
            values_rate=[v["success_any"]/v["panel_n"] for v in values]
            m={"cohort":cohort,"parent":p,"future":f,"arm":a,"task":task,
               "auc_0_1024":auc(steps,values_rate,1024000),"auc_0_512":auc(steps,values_rate,512000),
               "final_success":values[-1]["success_any"],"initial_success":values[0]["success_any"],
               "endpoint_loss":values[-1]["endpoint_loss"],"n":values[-1]["panel_n"],
               "loss_rate":values[-1]["initial_success_loss_rate"]}
            rollups[p,f,a,task]=m
            auc_table.append(m)
    pair=[]
    endpoint=steps[-1]
    references=("SHUFFLE","FULL","BASE") if cohort=="A" else ("SHUFFLE",)
    for p in parents:
        for f in (ctx.spec["futures_A"] if cohort=="A" else ctx.spec["futures_B"]):
            for a in references:
                if (p,f,a,"DO") not in rollups:
                    continue
                for task in tasks:
                    x,y=rollups[p,f,"POST",task],rollups[p,f,a,task]
                    n0=x["initial_success"]
                    require(n0==y["initial_success"],"Different starting case sets")
                    P=panels[p,f,"POST",endpoint]
                    U=panels[p,f,a,endpoint]
                    valid=[k for k,r in starts[p].items() if k[0]==task and r["success_any"]]
                    avoid=sum(P[k]["success_any"]>U[k]["success_any"] for k in valid)
                    extra=sum(P[k]["success_any"]<U[k]["success_any"] for k in valid)
                    require(avoid-extra==y["endpoint_loss"]-x["endpoint_loss"] and len(valid)==n0,
                            "Paired retention labels differ")
                    pair.append({"cohort":cohort,"parent":p,"future":f,"task":task,"reference":a,
                                 "POST_auc_0_1024":x["auc_0_1024"],"reference_auc_0_1024":y["auc_0_1024"],
                                 "auc_difference_pp":x["auc_0_1024"]-y["auc_0_1024"],
                                 "early_auc_difference_pp":x["auc_0_512"]-y["auc_0_512"],
                                 "POST_final_success":x["final_success"],"reference_final_success":y["final_success"],
                                 "initial_success":n0,"POST_endpoint_loss":x["endpoint_loss"],
                                 "reference_endpoint_loss":y["endpoint_loss"],
                                 "avoided_loss":avoid,"extra_loss":extra,
                                 "loss_reduction_pp":100*(avoid-extra)/n0 if n0 else None})

    summary={}
    for a in references:
        n=2 if cohort=="A" and a=="SHUFFLE" else 1
        do=[r for r in pair if r["reference"]==a and r["task"]=="DO"]
        bp=[r for r in pair if r["reference"]==a and r["task"]=="BP"]
        summary[a]={"DO_AUC_POST_minus_reference":fold_paired(do,"auc_difference_pp",n),
                    "early_DO_AUC_POST_minus_reference":fold_paired(do,"early_auc_difference_pp",n),
                    "BP_loss_reference_minus_POST":fold_paired(bp,"loss_reduction_pp",n),
                    "future_means_DO":{f:mean(r["auc_difference_pp"] for r in do if r["future"]==f)
                                       for f in sorted({r["future"] for r in do})}}
    n_reused=512 if cohort=="A" else 0
    n_new=ctx.spec["normal_budgets"][cohort]["new_evaluation_episodes"]
    require(len(raw)==n_reused+n_new and sum(r["evaluation_reused"] for r in raw)==n_reused,
            "Reused and new evaluation row accounting differs")
    out=ctx.path/"analysis"/cohort
    out.mkdir(parents=True,exist_ok=False)
    csv_out(out/"case_results.csv",raw)
    csv_out(out/"learning_curves.csv",records.values())
    csv_out(out/"aucs.csv",auc_table)
    csv_out(out/"paired_effects.csv",pair)
    csv_out(out/"phase_case_metrics.csv",phase_cases)
    csv_out(out/"phase_counts.csv",phase_counts)
    plot(out/"learning_curves.png",records,tasks,cohort)
    lines=[f"# 98번 {cohort} 단계 결과","",
           f"계획 분기 {len(cells)}개와 신규 평가 {n_new:,}회를 완료했다. 재사용 +0 평가는 {n_reused}행이다.",
           "A와 B를 합치지 않는다. AUC는 계단 평가의 불균등한 간격을 적분한 기술량이다.",
           "", "## 주 비교 · DO POST−SHUFFLE AUC(%p)", "",
           "| 모델 | 후속 시드 | POST AUC(%) | SHUFFLE AUC(%) | 차이(%p) | 최종 DO POST / SHUFFLE |",
           "|---|---|---:|---:|---:|---:|"]
    for r in pair:
        if r["reference"]=="SHUFFLE" and r["task"]=="DO":
            lines.append(f"| {r['parent']} | {r['future']} | {r['POST_auc_0_1024']:.4f} | "
                         f"{r['reference_auc_0_1024']:.4f} | {fmt(r['auc_difference_pp'])} | "
                         f"{r['POST_final_success']}/32 · {r['reference_final_success']}/32 |")
    lines.extend(["",f"모델 동일 가중 평균은 {fmt(summary['SHUFFLE']['DO_AUC_POST_minus_reference']['equal_parent_mean'])}%p다.",
                  "후속 두 시드가 있어도 같은 출발 모델은 독립 모델 한 개다. 최초 96 결과는 합치지 않았다.",
                  "", "## 보조 대비", "",
                  "| 대조 | DO 전체 AUC POST−대조 | DO 0–512k AUC POST−대조 | BP 최종 상실 대조−POST |",
                  "|---|---:|---:|---:|"])
    for a,s in summary.items():
        lines.append(f"| {a} | {fmt(s['DO_AUC_POST_minus_reference']['equal_parent_mean'])} | "
                     f"{fmt(s['early_DO_AUC_POST_minus_reference']['equal_parent_mean'])} | "
                     f"{fmt(s['BP_loss_reference_minus_POST']['equal_parent_mean'])} |")
    if cohort=="A":
        lines.append("\nBASE·FULL 대조에는 같은 F02 자료만 썼다.")
    lines.extend(["","BP 상실은 +0 성공 중 최종 실패이며, 유지와 중간 상실 후 회복의 원표도 보존했다.",
                  "A/B 모두 같은 물리 평가 사례를 사용했다. 새 출발 모델에서의 결과와 새 물리 사례 일반화를 구분한다.",
                  "", "![성과 곡선](learning_curves.png)", "",
                  "- [개별 사례 성공 이력](case_results.csv)",
                  "- [학습곡선과 분모](learning_curves.csv)",
                  "- [모델·후속 시드별 대응 대비](paired_effects.csv)",
                  "- [접근·접촉·개방의 시점별 집계](phase_counts.csv)",
                  "- [기존 R06 궤적 분석](../../r06_diagnostic_ko.md)"])
    (out/"report_ko.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    json_out(out/"evidence.json",{"execution_status":"complete","cohort":cohort,"at":utc(),
             "primary":"DO normalized success AUC 0–1,024k, POST−SHUFFLE",
             "scientific_status":"descriptive_complete","parents":parents,"branches":len(cells),
             "actual_new_evaluation_rows":n_new,"reused_96_start_rows":n_reused,
             "evaluated_phase_cases":len(phase_cases),"effects":summary,
             "scope":"fixed case panel, fixed archive and masks, no outcome gate or seed replacement",
             "analysis_environment_creations":0,"analysis_environment_transitions":0,"analysis_policy_forwards":0,
             "start_seed_and_protocol":str(ctx.path/"seed_manifest.json"),
             "output_sha256":{p.name:sha(p) for p in sorted(out.iterdir())}})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("campaign",type=Path)
    ap.add_argument("cohort",choices=("A","B"))
    a=ap.parse_args()
    main(load_campaign(a.campaign.resolve(strict=True)),a.cohort)
