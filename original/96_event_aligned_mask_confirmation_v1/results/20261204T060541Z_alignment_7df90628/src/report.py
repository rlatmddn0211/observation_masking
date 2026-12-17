"""Report the saved observations and denominator checks for all planned runs."""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

from common import ARMS, EVAL, FUTURES, PARENTS, POST, TASKS, TECH, TRAIN, read, require, utc, write


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def label_panel(path, bank, expected_size=64):
    rows = read(path)
    require(len(rows) == expected_size, "Invalid evaluation row count: " + str(path))
    by_case = {(r["task_id"], r["initial_case_id"]): r for r in rows}
    require(len(by_case) == expected_size and set(by_case) == set(bank), "Evaluation join differs")
    for key, row in by_case.items():
        require(row["physical_case_id"] == bank[key] and row["success_any"] in (0, 1)
                and row["episode_length"] == 500 and row["episode_complete"]
                and row["validity_status"] == "valid", "Invalid raw label: " + str(key))
    return by_case


def main(campaign):
    plan = read(campaign / "plan.json")
    bank = {(c["task_id"], c["initial_case_id"]): c["physical_case_id"]
            for c in read(campaign / "cases.json")["cases"]}
    jobs = campaign / "jobs"
    panels = {}
    for p in PARENTS:
        panels[p, "00", "SHARED_START", 0] = label_panel(jobs / f"START_{p}" / "eval/000000.json", bank)
    for cell in plan:
        for step in POST:
            key = (cell["parent"], cell["future"], cell["arm"], step)
            panels[key] = label_panel(jobs / cell["cell"] / "eval" / f"{step:06d}.json", bank)

    curves, cases, changes = [], [], []
    count = {}
    for (parent, future, arm, step), panel in panels.items():
        for task in TASKS:
            selected = [row for (task_id, _), row in panel.items() if task_id == task]
            successes = sum(row["success_any"] for row in selected)
            count[parent, future, arm, step, task] = successes
            approaches = [row for row in selected if row.get("approach_step") is not None]
            measured = [row["max_open_mm_after_approach_1s"] for row in approaches
                        if row["max_open_mm_after_approach_1s"] is not None]
            curves.append({
                "parent": parent, "future": future, "arm": arm, "relative_step": step, "task": task,
                "successes": successes, "expected_cases": 16, "valid_cases": len(selected),
                "success_rate": successes / len(selected),
                "approach_cases": len(approaches) if task == "DO" else None,
                "post_approach_measured_cases": len(measured) if task == "DO" else None,
                "post_approach_mean_mm": sum(measured) / len(measured) if measured else None,
            })
            for row in selected:
                case = row["initial_case_id"]
                cases.append({
                    "parent": parent, "future": future, "arm": arm, "relative_step": step, "task": task,
                    "case": case, "physical_case_id": row["physical_case_id"],
                    "success_any": row["success_any"], "success_final": row["success_final"],
                    "first_success_step": row["first_success_step"], "episode_return": row["episode_return"],
                    "approach_step": row.get("approach_step"),
                    "min_hand_handle_mm": row.get("min_hand_handle_mm"),
                    "max_open_mm_from_reset": row.get("max_open_mm_from_reset"),
                    "max_open_mm_after_approach_1s": row.get("max_open_mm_after_approach_1s"),
                    "trajectory": row["trajectory_ref"],
                })
                if step:
                    before = panels[parent, "00", "SHARED_START", 0][task, case]["success_any"]
                    changes.append({
                        "parent": parent, "future": future, "arm": arm, "relative_step": step,
                        "task": task, "case": case, "start_success": before, "observed_success": row["success_any"],
                        "change": row["success_any"] - before,
                    })
    require(len(cases) == 3_200, "Expected 3,200 case observations")
    contrasts = []
    for parent in PARENTS:
        for future in FUTURES:
            for step in POST:
                for delta, base in (("FULL", "BASE"), ("PRE", "FULL"), ("POST", "FULL"), ("PRE", "POST")):
                    high = panels[parent, future, delta, step]
                    low = panels[parent, future, base, step]
                    for task in TASKS:
                        pairs = [(high[key]["success_any"], low[key]["success_any"]) for key in bank if key[0] == task]
                        contrasts.append({
                            "parent": parent, "future": future, "relative_step": step, "task": task,
                            "a": delta, "b": base, "cases": len(pairs),
                            "a_only_success": pairs.count((1, 0)), "b_only_success": pairs.count((0, 1)),
                            "both_success": pairs.count((1, 1)), "both_failure": pairs.count((0, 0)),
                            "difference_in_cases": sum(a - b for a, b in pairs),
                        })
    costs = defaultdict(lambda: {"issued": 0, "completed": 0})
    for journal in jobs.rglob("*_control_journal.bin"):
        category = journal.name.removesuffix("_control_journal.bin")
        raw = journal.read_bytes()
        costs[category]["issued"] += raw.count(b"I")
        costs[category]["completed"] += raw.count(b"C")
    actual_train = costs["train"]["issued"]
    actual_eval = costs["start_eval"]["issued"] + costs["post_eval"]["issued"]
    prior = read(campaign / "preparation.json")["prior_technical_cost"]
    costs["technical_previous_attempt"] = {"issued": prior["issued"], "completed": prior["completed"]}
    technical_total = costs["technical"]["issued"] + prior["issued"]
    require(actual_train == TRAIN and actual_eval == EVAL and technical_total <= TECH
            and all(r["issued"] == r["completed"] for r in costs.values()), "Transition counts disagree")
    out = campaign / "analysis"
    out.mkdir(exist_ok=False)
    write_csv(out / "case_results.csv", cases)
    write_csv(out / "learning_curves.csv", curves)
    write_csv(out / "changes_since_start.csv", changes)
    write_csv(out / "paired_contrasts.csv", contrasts)
    write(out / "costs.json", dict(costs))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 6.7), sharex=True, sharey=True)
    for i, parent in enumerate(PARENTS):
        for j, future in enumerate(FUTURES):
            ax = axs[i, j]
            for arm in ARMS:
                points = [count[parent, "00", "SHARED_START", 0, "DO"],
                          *(count[parent, future, arm, s, "DO"] for s in POST)]
                ax.plot([0, 16, 32, 64], points, marker="o", label=arm)
            ax.set_title(f"{parent} / {future}")
            ax.set_ylim(-0.4, 16.4)
            ax.grid(alpha=0.25)
    fig.supxlabel("Additional training transitions (thousands)")
    fig.supylabel("Successful DO cases / 16")
    axs[0, 1].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "do_curves.png", dpi=180)
    plt.close(fig)

    lines = [
        "# 92. DO 접근 전후 마스킹의 관측 결과 · 실행 수정 93", "",
        f"본학습 16분기와 평가 유효 3,200사례 관측을 완료했다. "
        f"학습 {actual_train:,}전이, 평가 {actual_eval:,}전이, 기술 {technical_total:,}전이다. "
        f"기술 전이에는 92번 초기 검증 시도에서 사용한 {prior['issued']:,}전이가 포함된다.", "",
        "각 칸은 고정 16사례에서 공식 성공을 한 번 이상 관측한 에피소드 수다. "
        "초기 관측은 출발 모델당 한 번 수행해 공유했다.", "",
        "| 출발 모델 | 미래 | 조건 | +0 | +16k | +32k | +64k |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for parent in PARENTS:
        for future in FUTURES:
            for arm in ARMS:
                points = [count[parent, "00", "SHARED_START", 0, "DO"],
                          *(count[parent, future, arm, s, "DO"] for s in POST)]
                lines.append(f"| {parent} | {future} | {arm} | " + " | ".join(map(str, points)) + " |")
    lines.extend([
        "", "![DO learning curves](do_curves.png)", "",
        "- [원 사례 라벨과 물리 지표](case_results.csv)",
        "- [네 과제의 체크포인트별 성공 수와 분모](learning_curves.csv)",
        "- [출발 시점과 사례별 결과 차이](changes_since_start.csv)",
        "- [조건 간 양방향 사례 차이](paired_contrasts.csv)",
        "- [실제 전이 비용](costs.json)", "",
        "관측 표와 곡선의 해석은 사용자가 이 결과를 확인한 다음에 진행한다.",
    ])
    (out / "report_ko.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(campaign / "FINAL_STATUS.json", {"status": "complete", "completed_branches": 16,
                                          "raw_case_rows": len(cases), "costs": dict(costs), "at": utc()})


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
