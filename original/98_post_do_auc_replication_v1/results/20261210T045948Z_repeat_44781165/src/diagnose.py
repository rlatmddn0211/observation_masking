"""Existing-trajectory phase diagnostic. No environment, model or policy imports."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from primitives import csv_out, json_out, mean, read, require, sha, strict_panel, uid, utc

HERE = Path(__file__).resolve().parent


def first(mask):
    t = np.flatnonzero(mask)
    return int(t[0]) if len(t) else None


def longest(mask):
    best = run = 0
    for x in mask:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


def trace_metrics(row, case, q_index, rules, verify_hash=True):
    path = Path(row["trajectory_ref"]).resolve(strict=True)
    meta = read(path.with_suffix(".json"))
    require((meta["physical_case_id"], meta["initial_case_id"], meta["checkpoint_id"], meta["rows"])
            == (case["physical_case_id"], case["initial_case_id"], row["checkpoint_id"], 500),
            f"Trajectory sidecar identity differs: {path}")
    digest = sha(path) if verify_hash else meta["trajectory"]["sha256"]
    require(meta["trajectory"]["sha256"] == digest, f"Trajectory changed: {path}")
    with np.load(path, allow_pickle=False) as z:
        raw, handles = z["next_obs_raw_actual"], z["object_pos"]
        steps = z["episode_step"]
        require(np.array_equal(steps, np.arange(1,501)) and raw.shape[0] == handles.shape[0] == 500,
                "Control-step ordering differs")
        distance_mm = np.linalg.norm(raw[:,:3] - handles, axis=1) * 1000
        contact = z["robot_object_contact_pairs"] > 0
        flags = z["success_step"]
        require(np.isin(flags,[0,1]).all() and flags.shape == contact.shape == (500,),
                "Outcome/contact field shape differs")
        success = flags.astype(bool)
        q = z["joint_position"]
        require(q.shape == (500,) and np.isfinite(q).all() and np.isfinite(distance_mm).all(),
                "Invalid physics trajectory")
        open_mm = (float(case["initial_state"]["qpos"][q_index]) - q) * 1000
        a, c, s = first(distance_mm <= rules["approach_mm"]), first(contact), first(success)
        require(int(success.any()) == row["success_any"] and int(success[-1]) == row["success_final"]
                and (None if s is None else s+1) == row["first_success_step"],
                "Trace vs official outcomes mismatch")

    def step(index):
        return index + 1 if index is not None else None

    look = rules["after_steps"]

    def advance_after(index):
        if index is None or index + look >= len(open_mm):
            return None
        return float(open_mm[index:index+look+1].max()-open_mm[index])

    after_a, after_c = advance_after(a), advance_after(c)
    p = rules["progress_mm"]
    return {"trajectory":str(path), "trajectory_sha256":digest,
            "case":case["initial_case_id"], "physical_case_id":case["physical_case_id"],
            "min_hand_handle_mm":float(distance_mm.min()), "first_approach_step":step(a),
            "first_contact_step":step(c), "contact_control_steps":int(contact.sum()),
            "longest_contact_run":longest(contact), "max_open_mm":float(open_mm.max()),
            "final_open_mm":float(open_mm[-1]), "peak_to_final_drop_mm":float(open_mm.max()-open_mm[-1]),
            "open_after_approach_1s_mm":after_a, "open_after_contact_1s_mm":after_c,
            "approach_1s_ge_5mm":None if after_a is None else int(after_a >= p),
            "contact_1s_ge_5mm":None if after_c is None else int(after_c >= p),
            "first_success_step":step(s), "success_any":int(success.any()), "success_final":int(success[-1]),
            "success_control_steps":int(success.sum()), "longest_success_run":longest(success),
            "success_drops":int((success[:-1] & ~success[1:]).sum())}


def aggregate(rows):
    near = sum(r["first_approach_step"] is not None for r in rows)
    contact = sum(r["first_contact_step"] is not None for r in rows)
    return {"n":len(rows), "approach":near, "contact":contact,
            "after_approach_ge5":sum(r["approach_1s_ge_5mm"] == 1 for r in rows),
            "after_approach_measured":sum(r["approach_1s_ge_5mm"] is not None for r in rows),
            "after_contact_ge5":sum(r["contact_1s_ge_5mm"] == 1 for r in rows),
            "after_contact_measured":sum(r["contact_1s_ge_5mm"] is not None for r in rows),
            "mean_peak_mm":mean(r["max_open_mm"] for r in rows),
            "mean_success_steps":mean(r["success_control_steps"] for r in rows),
            "success_any":sum(r["success_any"] for r in rows),
            "success_final":sum(r["success_final"] for r in rows)}


def run(old, design):
    out = HERE / "diagnostics" / uid("R06")
    out.mkdir(parents=True, exist_ok=False)
    rules = design["analysis"]["R06_diagnostic"]
    parent = "R06"
    try:
        old_final = read(old/"FINAL_STATUS.json")
        require(old_final["status"] == "complete" and old_final["through_relative_step"] == 1024000,
                "96 is not the completed source campaign")
        cases = read(old/"evaluation_cases/manifest.json")["cases"]
        bank = {(c["task_id"],c["initial_case_id"]):c["physical_case_id"] for c in cases}
        lookup = {(c["task_id"],c["initial_case_id"]):c for c in cases}
        require(len(bank) == 128, "Old evaluation case count differs")
        q_index = read(old/"do_features.json")["qpos_address"]
        per, group, inputs = [], {}, {}
        for step in rules["steps"]:
            for arm in rules["arms"]:
                job = old/"segments"/f"{step:07d}"/f"{parent}_F01_{arm}"
                f = job/"evaluation.json"
                h = sha(f)
                cert = read(job/"COMPLETE.json")
                require(cert["status"] == "complete" and cert["evaluation_sha256"] == h,
                        "Uncertified source labels")
                inputs[str(f)] = h
                rows = strict_panel(read(f),bank,parent=parent,arm=arm,future="F01",step=step)
                block = []
                for k in sorted(rows):
                    if k[0] != "DO":
                        continue
                    row = rows[k]
                    require(Path(row["trajectory_ref"]).resolve().is_relative_to(job/"evaluation_transitions"),
                            "Trajectory outside the pinned cell")
                    block.append({"step":step,"parent":parent,"future":"F01","arm":arm,
                                  **trace_metrics(row,lookup[k],q_index,rules)})
                require(len(block) == 32, "Missing R06 cases")
                per.extend(block)
                group[arm,step] = block
        n_expected = 2*4*32
        require(len(per) == n_expected, "Wrong source trajectory count")
        summary = [{"arm":a,"relative_step":s,**aggregate(rows)}
                   for (a,s),rows in group.items()]
        before,after = rules["steps"]
        case_lookup = {(r["arm"], r["step"], r["physical_case_id"]):r for r in per}
        case_ids = sorted(r["physical_case_id"] for r in group["POST", before])
        pair = []
        for c in case_ids:
            bits = {}
            for a in rules["arms"]:
                for t in rules["steps"]:
                    row = case_lookup[a,t,c]
                    for name in ("success_any","success_final","first_approach_step","first_contact_step",
                                 "contact_control_steps","max_open_mm","open_after_approach_1s_mm",
                                 "open_after_contact_1s_mm","success_control_steps"):
                        bits[f"{a}_{t}_{name}"] = row[name]
            pair.append({"physical_case_id":c,"case":case_lookup["POST",before,c]["case"],**bits})
        trajectories = Counter(
           f"{r[f'POST_{before}_success_any']}{r[f'POST_{after}_success_any']}/"
           f"{r[f'SHUFFLE_{before}_success_any']}{r[f'SHUFFLE_{after}_success_any']}" for r in pair)
        csv_out(out/"r06_trajectories.csv",per)
        csv_out(out/"r06_paired_cases.csv",pair)
        csv_out(out/"r06_phase_counts.csv",summary)
        lines = ["# R06 저장 궤적에서 접근·접촉·개방·성공 이력",
                 "", "96번 R06/F01의 +128k·+256k × 4조건 × 32사례. 새 환경 전이·모델 실행은 0이다.",
                 "", "| 학습 시점 | 조건 | 접근 | 접촉 | 접근 후 1초 5mm 개방 | 접촉 후 1초 5mm 개방 | 평균 최대 개방(mm) | 성공 | 끝 성공 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in summary:
            lines.append(f"| {r['relative_step']//1000}k | {r['arm']} | {r['approach']}/32 | {r['contact']}/32 | "
                         f"{r['after_approach_ge5']}/{r['after_approach_measured']} | "
                         f"{r['after_contact_ge5']}/{r['after_contact_measured']} | {r['mean_peak_mm']:.2f} | "
                         f"{r['success_any']}/32 | {r['success_final']}/32 |")
        lines.extend(["","1초 열의 분모는 최초 관측 사건과 뒤 80제어 스텝이 모두 남은 경우다.",
                      "0/0은 해당 조건의 경로가 미측정된 것이며 0%를 뜻하지 않는다. 접촉은 제어 경계 표본이다.",
                      "같은 물리 사례의 유지·획득·상실·지속 실패는 r06_paired_cases.csv에 모두 보존했다.",
                      "후속 확인에도 동일한 물리 규약을 적용한다. 선택한 두 시점의 결과만으로 학습 원인이나 인과 매개를 식별하지 않는다."])
        (out/"report_ko.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        json_out(out/"DIAGNOSTIC_COMPLETE.json", {"status":"complete","at":utc(),"source":str(old),
               "source_manifest_sha256":sha(old/"evaluation_cases/manifest.json"),"rules":rules,
               "source_evaluations":inputs,"cells":summary,"paired_histories_POST_SHUFFLE":dict(trajectories),
               "trajectory_count":len(per),"new_environment_transitions":0,"new_policy_forwards":0,
               "outputs":{p.name:sha(p) for p in sorted(out.iterdir())},
               "source_hashes":{"diagnose.py":sha(Path(__file__)),"primitives.py":sha(HERE/"primitives.py")}})
    except Exception as exc:
        json_out(out/"FAILED.json",{"at":utc(),"error":repr(exc)})
        raise
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",type=Path)
    args = ap.parse_args()
    design=read(HERE/"design.json")
    old=(args.source or HERE.parent/design["source96"]).resolve(strict=True)
    print(run(old,design).as_posix())
