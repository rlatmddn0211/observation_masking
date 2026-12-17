"""Case-paired evaluation and the predeclared 95 decision rule."""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from common import read, require, sha, utc, write
from report import label_panel, write_csv


def average(values):
    return sum(values) / len(values) if values else None


def collect(campaign, spec, steps):
    cases = read(campaign / "evaluation_cases/manifest.json")["cases"]
    require(sha(campaign / "evaluation_cases/manifest.json")
            == read(campaign / "technical/COMPLETE.json")["evaluation_bank_sha256"],
            "Evaluation bank integrity differs")
    keys = {(c["task_id"], c["initial_case_id"]): c["physical_case_id"] for c in cases}
    require(len(keys) == 128, "Unexpected panel size")
    with (campaign / "execution_plan.csv").open(encoding="utf-8", newline="") as stream:
        plan = list(csv.DictReader(stream))
    panels = {}
    for row in plan:
        parent = row["parent"]
        if row["stage"] == "parent":
            jobs = [(0, "SHARED_START", campaign / "parents" / parent)]
        else:
            arm = row["arm"]
            name = f"{parent}_{row['future']}_{arm}"
            jobs = [(t, arm, campaign / "segments" / f"{t:07d}" / name) for t in steps if t]
        for t, arm, path in jobs:
            labels = path / "evaluation.json"
            receipt = read(path / "COMPLETE.json")
            require(receipt["status"] == "complete" and receipt["case_rows"] == 128
                    and sha(labels) == receipt["evaluation_sha256"], "Missing or changed evaluation labels")
            panel = label_panel(labels, keys, expected_size=128)
            require(all(r["relative_step"] == t and r["parent"] == parent and r["arm"] == arm
                        and r["checkpoint_id"] == spec["parent_steps"] + t for r in panel.values()),
                    "Evaluation lineage differs")
            panels[parent, arm, t] = panel
    return panels


def measure(panels, spec, steps):
    raw, summary, groups = [], [], {}
    for (parent, arm, step), panel in panels.items():
        initial = panels[parent, "SHARED_START", 0]
        for task in spec["tasks"]:
            block = []
            for (case_task, name), row in panel.items():
                if case_task != task:
                    continue
                key = task, name
                history = [initial[key]["success_any"]]
                history.extend(panels[parent, arm, t][key]["success_any"] for t in steps if 0 < t <= step)
                start, now = history[0], history[-1]
                require(now == row["success_any"], "History does not join its endpoint")
                case = {
                    "parent": parent, "arm": arm, "relative_step": step, "task": task, "case": name,
                    "physical_case_id": row["physical_case_id"], "initial_success": start,
                    "success_any": now, "success_final": row["success_final"],
                    "all_observed_success": int(bool(start and all(history))),
                    "prior_loss_and_endpoint_success": int(bool(start and now and 0 in history[:-1])),
                    "endpoint_loss": int(bool(start and not now)),
                    "initial_failure_endpoint_gain": int(bool(not start and now)),
                    "trajectory": row["trajectory_ref"], "episode_return": row["episode_return"],
                    "first_success_step": row["first_success_step"], "approach_step": row.get("approach_step"),
                    "min_hand_handle_mm": row.get("min_hand_handle_mm"),
                    "max_open_mm_from_reset": row.get("max_open_mm_from_reset"),
                    "max_open_mm_after_approach_1s": row.get("max_open_mm_after_approach_1s"),
                }
                block.append(case)
            require(len(block) == 32, "Physical case denominator differs")
            raw.extend(block)
            counts = {name: sum(r[name] for r in block) for name in (
                "initial_success", "success_any", "success_final", "all_observed_success",
                "prior_loss_and_endpoint_success", "endpoint_loss", "initial_failure_endpoint_gain")}
            n0, losses = counts["initial_success"], counts["endpoint_loss"]
            require(n0 == losses + counts["all_observed_success"] + counts["prior_loss_and_endpoint_success"]
                    and counts["success_any"] == n0 - losses + counts["initial_failure_endpoint_gain"],
                    "Success decomposition failed")
            group = {"parent": parent, "arm": arm, "relative_step": step, "task": task,
                     "panel_n": len(block), **counts, "initial_success_loss_rate": losses / n0 if n0 else None,
                     "mean_peak_opening_mm": average([r["max_open_mm_from_reset"] for r in block
                                                      if r["max_open_mm_from_reset"] is not None])}
            groups[parent, arm, step, task] = group
            summary.append(group)
    return raw, summary, groups


def compare(panels, groups, spec, steps):
    out = []
    for parent in spec["parents"]:
        initial = panels[parent, "SHARED_START", 0]
        for t in steps[1:]:
            a = panels[parent, "POST", t]
            for reference in ("SHUFFLE", "FULL", "BASE"):
                b = panels[parent, reference, t]
                for task in spec["tasks"]:
                    group = groups[parent, "POST", t, task]
                    risk = [key for key in initial if key[0] == task and initial[key]["success_any"]]
                    avoided = sum(a[k]["success_any"] and not b[k]["success_any"] for k in risk)
                    extra = sum(b[k]["success_any"] and not a[k]["success_any"] for k in risk)
                    reference_group = groups[parent, reference, t, task]
                    require(len(risk) == group["initial_success"] == reference_group["initial_success"]
                            and avoided - extra == reference_group["endpoint_loss"] - group["endpoint_loss"],
                            "Paired loss does not match episode measures")
                    out.append({"parent": parent, "relative_step": t, "task": task, "reference": reference,
                                "initial_success_n": len(risk), "post_loss": group["endpoint_loss"],
                                "reference_loss": reference_group["endpoint_loss"],
                                "avoided_loss": avoided, "extra_loss": extra,
                                "loss_reduction_pp": 100 * (avoided - extra) / len(risk) if risk else None})
    return out


def decision(pairs, spec, relative):
    active = [r for r in pairs if r["relative_step"] == relative and r["task"] == "BP"]
    references = {}
    for arm in ("SHUFFLE", "FULL", "BASE"):
        effect = [r["loss_reduction_pp"] for r in active if r["reference"] == arm]
        valid = len(effect) == len(spec["parents"]) and all(v is not None for v in effect)
        references[arm] = {
            "all_valid": valid, "mean_pp": average(effect) if valid else None,
            "positive_parents": sum(v > 0 for v in effect) if valid else None,
            "leave_one_parent_out_pp": [average(effect[:i] + effect[i + 1:]) for i in range(len(effect))]
            if valid else None,
        }
    signal = None
    status = "interim"
    if relative == spec["analysis"]["primary_endpoint"]:
        primary = references["SHUFFLE"]
        criteria = spec["analysis"]["operational_signal"]
        status = "assessable" if primary["all_valid"] else "not_assessable"
        if primary["all_valid"]:
            signal = (primary["mean_pp"] >= criteria["primary_minimum_pp"]
                      and primary["positive_parents"] >= criteria["minimum_positive_parent_count"]
                      and min(primary["leave_one_parent_out_pp"]) > 0)
    net = (all(references[arm]["mean_pp"] > 0 for arm in ("FULL", "BASE"))
           if signal is not None and all(references[arm]["all_valid"] for arm in ("FULL", "BASE")) else None)
    return {"status": status, "primary_operational_signal": signal,
            "secondary_means_both_positive": net, "loss_reduction_by_reference": references}


def costs(campaign, spec, relative, steps):
    totals = Counter()
    for path in campaign.rglob("*_control_journal.bin"):
        data = path.read_bytes()
        issued = data.count(b"I")
        require(data == b"IC" * issued, f"Unfinished or failed transitions: {path}")
        if issued:
            totals[path.name.removesuffix("_control_journal.bin")] += issued
    expected = {"parent_train": 4_000_000, "continuation_train": 16 * relative,
                "evaluation": (4 + 16 * (len(steps) - 1)) * 128 * 500, "technical": 36_000}
    require(totals == expected and sum(totals.values()) <= spec["budgets"]["total_cap"], "Cost ledger differs")
    return dict(totals)


def plot(curves, spec, steps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    for task, axis in zip(spec["tasks"], axes.flat):
        for arm in spec["arms"]:
            values = [sum(r["success_any"] for r in curves if r["task"] == task
                          and r["relative_step"] == step and r["arm"] == (arm if step else "SHARED_START"))
                      / 128 * 100 for step in steps]
            axis.plot([s / 1000 for s in steps], values, marker="o", label=arm)
        axis.set_title(task)
        axis.set_ylim(-3, 103)
        axis.grid(alpha=0.25)
    axes.flat[0].legend()
    fig.supxlabel("Training transitions after the 1M parent (thousands)")
    fig.supylabel("Episode success (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(campaign, relative):
    spec = read(campaign / "protocol.json")
    schedule = spec["evaluation_steps_relative_to_parent"]
    require(relative in schedule[1:], "Unplanned report checkpoint")
    steps = [t for t in schedule if t <= relative]
    panels = collect(campaign, spec, steps)
    raw, curves, groups = measure(panels, spec, steps)
    pairs = compare(panels, groups, spec, steps)
    count = (4 + 16 * (len(steps) - 1)) * 128
    require(len(raw) == count and len(pairs) == 4 * 4 * 3 * (len(steps) - 1), "Summary size differs")
    actual = costs(campaign, spec, relative, steps)
    result = decision(pairs, spec, relative)
    out = campaign / "analysis" / f"through_{relative:07d}"
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "case_results.csv", raw)
    write_csv(out / "learning_curves.csv", curves)
    write_csv(out / "paired_contrasts.csv", pairs)
    plot(curves, spec, steps, out / "learning_curves.png")

    lines = [f"# 사건 정렬 가림 · +{relative // 1000:,}k", "",
             f"평가 에피소드 {count:,}개와 원장 {sum(actual.values()):,}전이를 확인했다.",
             "각 조건의 성공 수 분모는 출발 모델 4개에서 평가한 과제별 32사례다.", "",
             "| 과제 | BASE | FULL | SHUFFLE | POST |", "|---|---:|---:|---:|---:|"]
    for task in spec["tasks"]:
        counts = [sum(r["success_any"] for r in curves if r["relative_step"] == relative
                      and r["task"] == task and r["arm"] == arm) for arm in spec["arms"]]
        lines.append(f"| {task} | " + " | ".join(f"{n}/128" for n in counts) + " |")
    lines += ["", "## 처음 성공한 BP 사례의 상실", "",
              "| 출발 모델 | 초기 성공 | BASE 상실 | FULL 상실 | SHUFFLE 상실 | POST 상실 |",
              "|---|---:|---:|---:|---:|---:|"]
    for parent in spec["parents"]:
        data = [groups[parent, arm, relative, "BP"] for arm in spec["arms"]]
        lines.append(f"| {parent} | {data[0]['initial_success']} | "
                     + " | ".join(str(r["endpoint_loss"]) for r in data) + " |")
    lines.append("")
    for arm, item in result["loss_reduction_by_reference"].items():
        mean = item["mean_pp"]
        lines.append(f"- {arm}−POST는 {mean:+.2f}%p, 양의 부모 {item['positive_parents']}/4."
                     if mean is not None else f"- {arm}−POST는 공통 시작 성공 집합 부족으로 미측정.")
    rule = result["primary_operational_signal"]
    lines += ["", ("주 대비 운영 신호 충족." if rule is True else "주 대비 운영 신호 미충족."
                   if rule is False else "주 대비 운영 판정 미측정."), "",
              "![시점별 성공률](learning_curves.png)", "", "- [사례별 결과 및 관측 이력](case_results.csv)",
              "- [부모별 대응 상실 차이](paired_contrasts.csv)", "- [동결한 판정 적용 결과](evidence.json)"]
    (out / "report_ko.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    status = "complete" if relative == schedule[-1] else "partial"
    receipt = {"status": status, "through_relative_step": relative, "case_rows": count, "actual_costs": actual,
               "scientific": result, "report": str(out / "report_ko.md"), "at": utc()}
    write(out / "evidence.json", {**receipt, "protocol": str(campaign / "protocol.json"),
                                  "seeds": str(campaign / "seed_manifest.json"),
                                  "input_receipt": str(campaign / "input_receipt.json"),
                                  "uncertainty_scope": spec["analysis"]["uncertainty"]})
    write(campaign / "LATEST_EVALUATION.json", receipt, replace=True)
    if status == "complete":
        write(campaign / "FINAL_STATUS.json", receipt)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
