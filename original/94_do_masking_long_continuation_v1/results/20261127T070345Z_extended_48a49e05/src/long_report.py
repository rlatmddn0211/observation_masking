"""Verify and summarize complete matched evaluation rounds."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import spec
from common import ARMS, PARENTS, TASKS, read, require, sha, utc, write
from report import label_panel, write_csv

COMPARISONS = (("FULL", "BASE"), ("PRE", "FULL"), ("POST", "FULL"), ("PRE", "POST"))


def collect(campaign, prepared, plan, end):
    old = Path(prepared["origin"])
    bank = {(c["task_id"], c["initial_case_id"]): c["physical_case_id"]
            for c in read(campaign / "cases.json")["cases"]}
    panels = {}

    def old_panel(relative):
        source = old / relative
        require(sha(source) == prepared["origin_input_hashes"][relative], f"Pilot labels changed: {relative}")
        return source, label_panel(source, bank)

    for parent in PARENTS:
        panels[parent, "00", "SHARED_START", 0] = old_panel(f"jobs/START_{parent}/eval/000000.json")
    for cell in plan:
        name = cell["cell"]
        group = (cell["parent"], cell["future"], cell["arm"])
        for step in spec.PILOT_EVALUATIONS:
            panels[*group, step] = old_panel(f"jobs/{name}/eval/{step:06d}.json")
        for step in (s for s in spec.EVALUATIONS if s <= end):
            job = spec.job_path(campaign, step, name)
            source = job / "eval" / f"{step:06d}.json"
            receipt = read(job / "COMPLETE.json")
            require(receipt["valid_case_rows"] == spec.EPISODES_PER_PANEL
                    and receipt["eval"] == spec.PANEL_STEPS
                    and sha(source) == receipt["labels_sha256"], "New label block lacks a valid receipt")
            panels[*group, step] = source, label_panel(source, bank)
    return panels


def summarize(panels):
    raw = []
    curves = []
    for (parent, future, arm, step), (source, panel) in panels.items():
        start = panels[parent, "00", "SHARED_START", 0][1]
        for task in TASKS:
            block = []
            for key, row in panel.items():
                if key[0] != task:
                    continue
                require(row["relative_step"] == step and row["checkpoint_id"] == spec.START + step,
                        "Label timestep differs")
                record = {
                    "parent": parent, "future": future, "arm": arm, "relative_step": step,
                    "task": task, "case": key[1], "physical_case_id": row["physical_case_id"],
                    "success_any": row["success_any"], "initial_success": start[key]["success_any"],
                    "source": str(source), "trajectory": row["trajectory_ref"],
                }
                for field in ("success_final", "episode_return", "first_success_step", "approach_step",
                              "min_hand_handle_mm", "max_open_mm_from_reset", "max_open_mm_after_approach_1s"):
                    record[field] = row.get(field)
                block.append(record)
            require(len(block) == 16, "Task denominators differ")
            raw.extend(block)
            gains = sum(r["initial_success"] == 0 and r["success_any"] == 1 for r in block)
            losses = sum(r["initial_success"] == 1 and r["success_any"] == 0 for r in block)
            successes = sum(r["success_any"] for r in block)
            initial = sum(r["initial_success"] for r in block)
            require(successes - initial == gains - losses, "Gain/loss accounting differs")
            opening = [r["max_open_mm_from_reset"] for r in block if r["max_open_mm_from_reset"] is not None]
            after = [r["max_open_mm_after_approach_1s"] for r in block
                     if r["max_open_mm_after_approach_1s"] is not None]
            curves.append({
                "parent": parent, "future": future, "arm": arm, "relative_step": step,
                "task": task, "cases": len(block), "successes": successes, "success_rate": successes / len(block),
                "initial_successes": initial, "gains": gains, "losses": losses,
                "approach_cases": sum(r["approach_step"] is not None for r in block) if task == "DO" else None,
                "mean_opening_mm": sum(opening) / len(opening) if opening else None,
                "post_approach_measured": len(after) if task == "DO" else None,
                "post_approach_mean_mm": sum(after) / len(after) if after else None,
            })
    return raw, curves


def paired(panels):
    out = []
    for (parent, future, arm, step), (_, base_panel) in panels.items():
        for a, b in COMPARISONS:
            if arm != b:
                continue
            treated = panels[parent, future, a, step][1]
            for task in TASKS:
                counts = Counter((treated[key]["success_any"], row["success_any"])
                                 for key, row in base_panel.items() if key[0] == task)
                require(sum(counts.values()) == 16, "Pair denominator differs")
                out.append({
                    "parent": parent, "future": future, "relative_step": step, "task": task,
                    "a": a, "b": b, "cases": 16, "a_only_success": counts[1, 0],
                    "b_only_success": counts[0, 1], "both_success": counts[1, 1], "both_failure": counts[0, 0],
                    "delta_success_pp": 100 * (counts[1, 0] - counts[0, 1]) / 16,
                })
    return out


def costs(campaign, end, new_points):
    count = Counter()
    for path in (campaign / "jobs").rglob("*_control_journal.bin"):
        value = path.read_bytes()
        issued = value.count(b"I")
        require(value == b"IC" * issued, f"Incomplete or invalid transitions: {path}")
        count[path.name.removesuffix("_control_journal.bin")] += issued
    expected = {
        "train": spec.BRANCH_COUNT * (end - spec.PILOT_END),
        "post_eval": spec.BRANCH_COUNT * len(new_points) * spec.PANEL_STEPS,
        "technical": spec.TECHNICAL_STEPS,
    }
    require(count == expected, "Actual step journals disagree with the schedule")
    return dict(count)


def plot(out, curves, steps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    for name, axis in zip(TASKS, axes.flat):
        for arm in ARMS:
            values = [100 * sum(r["successes"] for r in curves if r["task"] == name
                                and r["relative_step"] == step and r["arm"] == arm) / 64
                      for step in steps]
            axis.plot([s / 1000 for s in steps], values, marker="o", label=arm)
        axis.axvline(spec.PILOT_END / 1000, color="0.7", linestyle="--")
        axis.set_title(name)
        axis.set_ylim(-3, 103)
        axis.grid(alpha=0.25)
    axes.flat[0].legend()
    fig.supxlabel("Training transitions after 1M checkpoint (thousands)")
    fig.supylabel("Episode success (%)")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)


def main(campaign, end):
    require(end in spec.EVALUATIONS, "Unplanned report boundary")
    prepared = read(campaign / "preparation.json")
    plan = read(campaign / "plan.json")
    new_points = tuple(s for s in spec.EVALUATIONS if s <= end)
    panels = collect(campaign, prepared, plan, end)
    raw, curves = summarize(panels)
    contrasts = paired(panels)
    spent = costs(campaign, end, new_points)
    require(len(raw) == 3_200 + spec.BRANCH_COUNT * len(new_points) * spec.EPISODES_PER_PANEL,
            "Combined row count differs")

    out = campaign / "analysis" / f"through_{end:07d}"
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "case_results.csv", raw)
    write_csv(out / "learning_curves.csv", curves)
    write_csv(out / "paired_contrasts.csv", contrasts)
    write(out / "costs.json", {"new_environment_transitions": spent,
                               "pilot_cost_separate": str(Path(prepared["origin"]) / "FINAL_STATUS.json")})
    plot(out, curves, spec.PILOT_EVALUATIONS + new_points)
    lines = [
        f"# DO 마스킹 장기 학습 · +{end // 1000:,}k까지", "",
        f"신규 학습 {spent['train']:,}전이, 평가 {spent['post_eval']:,}전이, 기술 {spent['technical']:,}전이를 사용했다.",
        "각 칸은 출발 모델 두 개와 그 안의 미래 두 개에서 공유한 고정 초기조건 16개를 평가한 성공 수다.",
        "", "| 과제 | BASE | FULL | PRE | POST |", "|---|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        counts = [sum(r["successes"] for r in curves if r["relative_step"] == end and r["task"] == task
                      and r["arm"] == arm) for arm in ARMS]
        lines.append(f"| {task} | " + " | ".join(f"{n}/64" for n in counts) + " |")
    lines += ["", "![과제별 학습 곡선](learning_curves.png)", "",
              "같은 파일럿 분기의 연장 관측이다. 출발 모델과 물리 사례에 대한 독립 검증은 별도다.",
              "", "- [시점과 분기별 점수·유지·물리 지표](learning_curves.csv)",
              "- [대응 사례별 차이](paired_contrasts.csv)", "- [사례별 라벨과 원 궤적](case_results.csv)",
              "- [신규 전이 비용](costs.json)"]
    (out / "report_ko.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    state = "complete" if end == spec.LAST else "partial"
    write(out / "candidate_factor_evidence_record.json", {
        "status": state, "factor": "DO auxiliary observation masking",
        "measured_through_relative_step": end, "prespecified_final_step": spec.LAST,
        "contrasts_at_latest_checkpoint": [r for r in contrasts if r["relative_step"] == end],
        "uncertainty_scope": "descriptive; two trained parents, two futures within each parent, fixed 16 cases per task",
        "scientific_judgment": "descriptive pilot continuation; no threshold-based efficacy declaration",
        "source_and_seed_receipt": str(campaign / "preparation.json"),
        "paired_seed_and_cell_plan": str(campaign / "plan.json"),
        "pilot_source": prepared["origin"], "actual_costs": spent,
        "limitation": "same trajectory of learning states extended after pilot readout",
    })
    summary = {"status": state, "completed_branches_at_this_boundary": spec.BRANCH_COUNT,
               "through_relative_step": end, "case_rows_including_pilot": len(raw), "costs": spent,
               "report": str(out / "report_ko.md"), "at": utc()}
    write(campaign / "LATEST_EVALUATION.json", summary, replace=True)
    if state == "complete":
        write(campaign / "FINAL_STATUS.json", summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
