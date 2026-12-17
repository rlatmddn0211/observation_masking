"""Rebuild and verify the DO and BP tables with the Python standard library."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MODELS = ("R06", "R07", "R08", "R09")
STEPS = (0, 64000, 128000, 256000, 512000, 768000, 1024000)
TASKS = ("DO", "BP")
ARMS = ("BASE", "FULL", "POST", "SHUFFLE")
PLAN = {"F01": ARMS, "F02": ARMS, "F03": ("POST", "SHUFFLE")}
METRICS = ("do_auc_difference_pp", "do_early_difference_pp", "bp_loss_reduction_pp")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def encode(rows):
    buf = StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def source_labels(source):
    ids = {r["case_id"]: r["physical_case_id"] for r in read(source/"cases.csv")}
    panel = {task: [f"{task}_95E{i:02d}" for i in range(32)] for task in TASKS}
    require(set(ids) == set(panel["BP"] + panel["DO"]) and len(set(ids.values())) == 64, "panel")
    rows = read(source/"episodes.csv")
    labels = {}
    starts = []
    for i, r in enumerate(rows, 2):
        m, f, a, t, task, case = (r["parent"], r["future"], r["arm"], int(r["relative_step"]),
                                  r["task_id"], r["initial_case_id"])
        key = m, f, a, t, task, case
        require(key not in labels and m in MODELS and t in STEPS and case in panel[task]
                and ids[case] == r["physical_case_id"], key)
        require(int(r["checkpoint_id"]) == 1000000+t and r["episode_id"] == f"{1000000+t}_{case}"
                and r["study"] == ("96" if f in ("00", "F01") else "98A"), key)
        if t == 0:
            require((f, a) == ("00", "SHARED_START"), key)
            starts.append(dict(model=m, task=task, case_id=case, step=0, source_line=i,
                               shared_across_branches=1, total_rows_in_evaluations=10))
            group = f"parents/{m}"
        else:
            require(a in PLAN[f], key)
            group = f"segments/{t:07d}/{m}_{f}_{a}"
        require(r["trajectory"] == f"{group}/evaluation_transitions/{r['episode_id']}.npz", key)
        # Most significant bit first. Ignore the four right padding bits only after checking them.
        packed = r["success_step_hex"]
        require(len(packed) == 126 and int(r["episode_length"]) == 500, key)
        bits = f"{int(packed,16):0504b}"
        require(bits[500:] == "0000", key)
        bits = bits[:500]
        labels[key] = int("1" in bits)
        require(labels[key] == int(r["success_any"]) and bits[-1] == r["success_final"]
                and bits.count("1") == int(r["success_step_count"])
                and (bits.find("1")+1) == int(r["first_success_step"] or 0), key)
    require(len(labels) == 15616 and len(starts) == 256, "incomplete")
    return panel, labels, starts


def auc(curve, end):
    integral = sum((y-x) * (curve[x]+curve[y]) / 2
                   for x, y in zip(STEPS, STEPS[1:]) if y <= end)
    return 100 * integral / (32 * end)


def build(source):
    panel, labels, starts = source_labels(source)
    table, branches, metrics = [], [], {}
    for model, seed in product(MODELS, PLAN):
        for arm in PLAN[seed]:
            observed = {}
            for step, task in product(STEPS, TASKS):
                success = set()
                for case in panel[task]:
                    tag = (seed, arm) if step else ("00", "SHARED_START")
                    z = labels[model, tag[0], tag[1], step, task, case]
                    table.append(dict(model=model, seed=seed, condition=arm, step=step,
                                      task=task, case_id=case, success_any=z))
                    if z:
                        success.add(case)
                observed[task, step] = success
            for task in TASKS:
                curve = {step:len(observed[task, step]) for step in STEPS}
                initial = observed[task, 0]
                final = observed[task, STEPS[-1]]
                retained = initial & final
                always = set.intersection(*(observed[task, t] for t in STEPS))
                loss = len(initial-final)
                row = dict(model=model, seed=seed, condition=arm, task=task, n=32,
                           **{f"success_{t}":n for t,n in curve.items()},
                           auc_pct=auc(curve, STEPS[-1]), early_auc_pct=auc(curve, 512000),
                           initial_to_final_loss=loss, all_observed_success=len(always),
                           recovered_at_end=len(retained-always), initial_to_final_gain=len(final-initial),
                           loss_pct=100*loss/len(initial) if initial else "")
                branches.append(row)
                metrics[model, seed, arm, task] = row
    require(len(table) == 17920 and len(branches) == 80, "expansion")
    paired, summaries, by_seed = [], [], []
    for ref in ("BASE", "FULL", "SHUFFLE"):
        pairs = {}
        for model, seed in product(MODELS, PLAN):
            if ref not in PLAN[seed]:
                continue

            def delta(task, metric):
                return metrics[model,seed,"POST",task][metric] - metrics[model,seed,ref,task][metric]

            diffs = dict(zip(METRICS, (delta("DO","auc_pct"), delta("DO","early_auc_pct"),
                                       -delta("BP","loss_pct"))))
            paired.append(dict(model=model, seed=seed, reference=ref, **diffs))
            pairs[model, seed] = diffs
        for seed in PLAN:
            if ref in PLAN[seed]:
                by_seed.append(dict(seed=seed, reference=ref, **{
                    k:mean(pairs[m,seed][k] for m in MODELS) for k in METRICS}))
        for study, seeds in (("96", ["F01"]), ("98A", ["F02","F03"])):
            used = [s for s in seeds if ref in PLAN[s]]
            overall = {k:mean(mean(pairs[m,s][k] for s in used) for m in MODELS) for k in METRICS}
            summaries.append(dict(study=study, seeds="+".join(used), reference=ref, **overall))
    reported = read(source/"reported_contrasts.csv")
    keys = {(r["study"], r["reference"]):r for r in reported}
    require(len(keys) == len(reported) == len(summaries) == 6, "reported contrasts")
    for new in summaries:
        old = keys[new["study"], new["reference"]]
        for metric in METRICS:
            if old[metric] == "" and old["study"] == "96" and metric.startswith("do_"):
                continue  # F01 DO AUC is post-hoc.
            require(abs(float(old[metric])-new[metric]) < 1e-10, (metric, old, new))
    return {"evaluations.csv": table, "shared_starts.csv": starts, "branches.csv": branches,
            "paired.csv": paired, "by_seed.csv": by_seed, "contrasts.csv": summaries}


def compare_101(rows, path):
    names = {"n":"n", "initial":"success_0", "at64":"success_64000", "at256":"success_256000",
             "at512":"success_512000", "at768":"success_768000", "final":"success_1024000",
             "early_auc_pct":"early_auc_pct", "auc_pct":"auc_pct",
             "always_success":"all_observed_success", "recovered_final":"recovered_at_end",
             "lost":"initial_to_final_loss", "gained":"initial_to_final_gain"}
    with path.open(encoding="utf-8-sig", newline="") as f:
        old = [r for r in csv.DictReader(f) if r["cohort"] in ("96","98A") and r["task"] in TASKS]
    keyed = {(r["parent"],r["future"],r["arm"],r["task"]):r for r in old}
    require(len(old) == len(keyed) == len(rows), "duplicate/missing branches in 101")
    for r in rows:
        key = r["model"],r["seed"],r["condition"],r["task"]
        for src, dst in names.items():
            require(abs(float(keyed[key][src]) - r[dst]) < 1e-10, (key, dst))
    print("101 branch_task.csv:", len(rows), "rows x", len(names), "columns match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write into a new directory, never overwrite")
    parser.add_argument("--source", type=Path, default=HERE/"source")
    parser.add_argument("--compare-101", type=Path, help="path to run 101 branch_task.csv")
    args = parser.parse_args()
    tables = build(args.source)
    if args.compare_101:
        compare_101(tables["branches.csv"], args.compare_101)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        data = encode(rows)
        if args.output:
            (args.output/name).write_bytes(data)
        else:
            require((HERE/name).read_bytes().replace(b"\r\n", b"\n") == data, name)
        print(name, len(rows), sha256(data).hexdigest())
    print(encode(tables["contrasts.csv"]).decode("utf-8"))
    print("OK: stored flags, shared starts and reported contrasts agree.")
