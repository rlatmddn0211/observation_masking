"""Recheck paired outcomes and branch lineage against saved records."""

import csv
import hashlib
import json
import shutil
import sys
import traceback
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from statistics import mean


ROOT = Path.cwd().resolve()
OLD = ROOT / "96_event_aligned_mask_confirmation_v1/results/20261204T060541Z_alignment_7df90628"
NEW = ROOT / "98_post_do_auc_replication_v1/results/20261210T045948Z_repeat_44781165"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def panel(path):
    rows = json.loads(path.read_bytes())
    labels = {(r["task_id"], r["physical_case_id"]): r["success_any"] for r in rows}
    assert len(labels) == len(rows) == 128, path
    return labels


def verify(result):
    rows = read_csv(result / "paired_contrasts.csv")
    parents = sorted({r["parent"] for r in rows})
    initial = {p: panel(NEW / "shared_start" / p / "evaluation.json") for p in parents}
    branches = {(r["parent"], r["future"], r[arm]) for r in rows for arm in ("a", "b")}
    clock = (64000, 128000, 256000, 512000, 768000, 1024000)
    weights = {512000: (1, 2, 3, 6, 4), 1024000: (1, 2, 3, 6, 8, 8, 4)}
    raw_panels, parents_hashes, trial_seeds, branch_receipts = {}, {}, {}, []
    for p, f, a in sorted(branches):
        campaign = OLD if f == "F01" else NEW
        receipt = campaign / f"segments/0064000/{p}_{f}_{a}/branch_start.json"
        blob = receipt.read_bytes()
        branch = json.loads(blob)
        assert (branch["cell"]["parent"], branch["cell"]["future"], branch["cell"]["arm"]) == (p, f, a)
        assert branch["parent"] == parents_hashes.setdefault(p, branch["parent"])
        streams = branch["cell"]["streams"]
        assert streams == trial_seeds.setdefault((p, f), streams)
        assert all(branch["parent"][k] == branch["branch"][k] for k in ("learning", "replay"))
        assert branch["aux_weight"] == (0 if a == "BASE" else 0.1)
        branch_receipts.append({"source": receipt.relative_to(ROOT).as_posix(),
                                "sha256": hashlib.sha256(blob).hexdigest()})
        for t in clock[:6 if f == "F01" else 4]:
            path = campaign / f"segments/{t:07}/{p}_{f}_{a}/evaluation.json"
            labels = panel(path)
            assert labels.keys() == initial[p].keys()
            raw_panels[p, f, a, t] = labels
    assert len(branches) == 40 and len(parents_hashes) == 4 and len(trial_seeds) == 12
    for p in parents:
        for stream in trial_seeds[p, "F01"]:
            assert len({trial_seeds[p, f][stream] for f in ("F01", "F02", "F03")}) == 3

    for r in rows:
        p, f, a, b, task = (r[k] for k in ("parent", "future", "a", "b", "task"))
        end = int(r["end"])
        case_keys = [k for k in initial[p] if k[0] == task]
        assert len(case_keys) == 32
        start = sum(initial[p][k] for k in case_keys)
        assert start == int(r["initial_n"])
        auc = []
        for name, arm in (("a", a), ("b", b)):
            panels = [raw_panels[p, f, arm, t] for t in clock if t <= end]
            counts = [start, *(sum(labels[k] for k in case_keys) for labels in panels)]
            assert counts[-1] == int(r[f"success_{name}"])
            assert sum(initial[p][k] > panels[-1][k] for k in case_keys) == int(r[f"loss_{name}"])
            assert sum(initial[p][k] < panels[-1][k] for k in case_keys) == int(r[f"gain_{name}"])
            value = Fraction(100 * sum(w * n for w, n in zip(weights[end], counts)), 32 * sum(weights[end]))
            assert abs(float(value) - float(r[f"auc_{name}"])) < 1e-12
            auc.append(value)
        assert abs(float(auc[0] - auc[1]) - float(r["auc_delta_pp"])) < 1e-12

    phase_rows = read_csv(result / "do_case_phases.csv")
    phases = defaultdict(dict)
    for r in phase_rows:
        cell = r["parent"], r["future"], r["arm"], int(r["step"])
        k = "DO", r["physical_case_id"]
        assert int(r["success_any"]) == raw_panels[cell][k] and k not in phases[cell]
        phases[cell][k] = r
    matched_contact = []
    for f in ("F01", "F02", "F03"):
        arm_pairs = {(r["a"], r["b"]) for r in rows if r["future"] == f}
        for a, b in sorted(arm_pairs):
            for t in (256000, 512000):
                pairs = []
                for p in parents:
                    x, y = (phases[p, f, arm, t] for arm in (a, b))
                    assert x.keys() == y.keys() and len(x) == 32
                    pairs.extend((x[k], y[k]) for k in x)
                contact = [pair for pair in pairs if all(r["first_contact_step"] for r in pair)]
                measurable = [pair for pair in contact if all(r["contact_1s_ge_5mm"] != "" for r in pair)]
                matched_contact.append({"future": f, "step": t, "a": a, "b": b, "n": len(pairs),
                                       "both_contact": len(contact), "both_measured": len(measurable),
                                       "progress_5mm": [sum(pair[i]["contact_1s_ge_5mm"] == "1" for pair in measurable)
                                                        for i in (0, 1)],
                                       "mean_peak_mm": [mean(float(pair[i]["max_open_mm"]) for pair in contact)
                                                        for i in (0, 1)],
                                       "success": [sum(int(pair[i]["success_any"]) for pair in contact) for i in (0, 1)]})
    return {"status": "pass", "checked_contrast_rows": len(rows), "checked_phase_rows": len(phase_rows),
            "checked_branch_starts": len(branches), "source_receipts": branch_receipts,
            "matched_contact": matched_contact, "new_env_steps": 0}


def main():
    result = Path(sys.argv[1]).resolve(strict=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = result / "verification" / f"{stamp}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "executed_verify.py"
    shutil.copy2(__file__, snapshot)
    try:
        evidence = verify(result)
        evidence["source_sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        (out / "verification.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
        print(json.dumps({k: v for k, v in evidence.items() if k.startswith("checked_") or k == "status"}))
        print(out / "verification.json")
    except Exception:
        (out / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


if __name__ == "__main__":
    main()
