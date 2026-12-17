"""Optional archive-only extraction. Does not load policies or invoke a simulator."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path, PureWindowsPath
import sys
import numpy as np

C96 = Path("96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628")
C98 = Path("98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165")
ROOTS = {"96": C96, "98A": C98}
ANALYSIS = {"96": C96/"analysis/through_1024000", "98A": C98/"analysis/A"}
TASKS = ("DO", "BP")
SCALARS = ("parent future arm relative_step task_id initial_case_id physical_case_id "
           "run_id attempt_id checkpoint_id episode_id episode_length success_any "
           "success_final first_success_step success_step_count").split()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tail(original, rel):
    return PureWindowsPath(original).as_posix().endswith("/" + rel.as_posix())


def main(root, out):
    out.mkdir(exist_ok=False, parents=True)
    sources = []

    def read(rel, treatment):
        raw = (root/rel).read_bytes()
        sources.append(dict(execution_id=rel.parts[2], original_path=rel.as_posix(),
                            sha256=sha256(raw).hexdigest(), bytes=len(raw), processing=treatment))
        return raw.decode("utf-8-sig")

    panels = []
    cases = {}
    targets = []
    shared = {}
    for code, d in ROOTS.items():
        panel = json.loads(read(d/"evaluation_cases/manifest.json", "task,case,physical-ID projection"))
        panels.append([dict(task=r["task_id"], case_id=r["initial_case_id"],
                            physical_case_id=r["physical_case_id"])
                       for r in panel["cases"] if r["task_id"] in TASKS])
        evidence = json.loads(read(ANALYSIS[code]/"evidence.json", "published contrast projection"))
        for ref in ["BASE", "FULL", "SHUFFLE"]:
            if code == "96":
                loss = evidence["scientific"]["loss_reduction_by_reference"][ref]["mean_pp"]
                auc = early = ""
            else:
                details = evidence["effects"][ref]
                loss = details["BP_loss_reference_minus_POST"]["equal_parent_mean"]
                auc = details["DO_AUC_POST_minus_reference"]["equal_parent_mean"]
                early = details["early_DO_AUC_POST_minus_reference"]["equal_parent_mean"]
            targets.append(dict(study=code, reference=ref, do_auc_difference_pp=auc,
                                do_early_difference_pp=early, bp_loss_reduction_pp=loss))

        case_text = read(ANALYSIS[code]/"case_results.csv", "cross-check against NPZ and evaluation.json")
        for row in csv.DictReader(io.StringIO(case_text)):
            if row["task"] not in TASKS:
                continue
            step, model, arm = int(row["relative_step"]), row["parent"], row["arm"]
            seed = row.get("future", "F01" if step else "00")
            key = model, seed, arm, step, row["task"], row["case"]
            if code == "98A":
                require(row["cohort"] == "A" and int(row["evaluation_reused"]) == int(step == 0), key)
            if step == 0:
                require((seed, arm) == ("00", "SHARED_START"), key)
                if code == "98A":
                    old = cases[key][0]
                    require(key not in shared and all(row[k] == old[k] for k in
                            ("physical_case_id", "trajectory", "success_any", "success_final",
                             "first_success_step", "initial_success")), key)
                    shared[key] = True
                    continue
                group = d/"parents"/model
            else:
                group = d/"segments"/f"{step:07d}"/f"{model}_{seed}_{arm}"
            require(key not in cases, key)
            cases[key] = row, group, code
    require(len(cases) == 15616 and len(shared) == 256, (len(cases), len(shared)))
    require(panels[0] == panels[1] and sources[0]["sha256"] == sources[3]["sha256"], "panel mismatch")
    write(out/"cases.csv", panels[0])
    write(out/"reported_contrasts.csv", targets)
    evaluations = {}
    rows = []
    ids = {x["case_id"]: x["physical_case_id"] for x in panels[0]}
    for key, (row, group, code) in sorted(cases.items()):
        if group not in evaluations:
            doc = json.loads(read(group/"evaluation.json", "subset DO/BP metadata + labels"))
            relevant = [e for e in doc if e["task_id"] in TASKS]
            evaluations[group] = {e["initial_case_id"]: e for e in relevant}
            require(len(relevant) == len(evaluations[group]) == 64, group)
        model, seed, arm, step, task, case = key
        e = evaluations[group][case]
        require(tuple(e[k] for k in SCALARS[:6]) == key, key)
        require(e["validity_status"] == "valid" and e["episode_complete"] and e["episode_length"] == 500
                and e["split_role"] == "observation_eval" and e["end_reason"] == "time_limit"
                and e["checkpoint_id"] == 1000000 + step and e["episode_id"] == f"{step+1000000}_{case}"
                and e["physical_case_id"] == row["physical_case_id"] == ids[case], key)
        rel = group/"evaluation_transitions"/(e["episode_id"] + ".npz")
        body = (root/rel).read_bytes()
        side = (root/rel.with_suffix(".json")).read_bytes()
        meta = json.loads(side)
        digest = sha256(body).hexdigest()
        require(all(tail(p, rel) for p in [row["trajectory"], e["trajectory_ref"], meta["trajectory"]["path"]])
                and digest == meta["trajectory"]["sha256"] and meta["rows"] == 500
                and all(meta[k] == e[k] for k in ("physical_case_id", "episode_id", "task_id",
                        "initial_case_id", "run_id", "attempt_id", "checkpoint_id")), rel)
        with np.load(io.BytesIO(body), allow_pickle=False) as a:
            bits = a["success_step"]
            require(bits.shape == (500,) and np.all((bits == 0) | (bits == 1))
                    and np.array_equal(bits, a["info_success"])
                    and np.array_equal(a["episode_step"], np.arange(1, 501))
                    and np.all(a["validity_status"] == 1)
                    and not a["terminated"].any()
                    and np.array_equal(np.flatnonzero(a["truncated"]), [499]), rel)
        first = int(bits.argmax()) + 1 if bits.any() else None
        require(int(bits.any()) == e["success_any"] == int(row["success_any"])
                and int(bits[-1]) == e["success_final"] == int(row["success_final"])
                and int(bits.sum()) == e["success_step_count"]
                and first == e["first_success_step"] == (int(row["first_success_step"])
                         if row["first_success_step"] else None), rel)
        rows.append(dict(study=code, **{k:e[k] for k in SCALARS},
                         success_step_hex=np.packbits(bits, bitorder="big").tobytes().hex(),
                         trajectory=rel.relative_to(ROOTS[code]).as_posix(), sha256=digest,
                         sidecar_sha256=sha256(side).hexdigest()))
        if len(rows) % 2000 == 0:
            print("Checked", len(rows), flush=True)
    write(out/"episodes.csv", rows)
    write(out/"inputs.csv", sources)
    print(f"{len(rows)} unique episodes, {len(evaluations)} evaluation batches, {len(shared)} shared starts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("fresh_output", type=Path)
    args = parser.parse_args()
    print(sys.version, np.__version__, flush=True)
    main(args.archive_root, args.fresh_output)
