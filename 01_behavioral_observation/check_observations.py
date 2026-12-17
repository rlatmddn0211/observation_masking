"""Recheck the early DO observations from stored numerical records only.

Default: use the compact copy. --raw-root points to a flat source tree with
the original 81 run. --export requires a new directory and --raw-root.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = Path("81_basic_sac_observation_campaign_v1/results/20261102T085036Z_observation_8e858967")


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0] + 1) if len(indices) else None


def record(distance, q, contacts, flags):
    """Steps 1..500 denote action endpoints. The reference action is excluded from elapsed time."""
    out = {"min_hand_handle_mm": float(distance.min()) * 1000,
           "first_30mm": first(distance <= .03), "first_40mm": first(distance <= .04),
           "first_contact": first(contacts > 0), "success_any": int(flags.any()),
           "first_success": first(flags)}
    for key in ("first_30mm", "first_contact"):
        t = out[key]
        delta = None
        if t is not None and t+80 <= 500:
            delta = float(q[t-1]-q[t-1:t+80].min()) * 1000
        out[key+"_max_1s_mm"] = delta
        out[key+"_5mm"] = int(delta >= 5) if delta is not None else None
    return out


def extract(raw, target):
    target.mkdir(parents=True, exist_ok=False)
    results, windows = [], []
    arrays = {k: [] for k in ("distance_m", "joint_m", "contact_pairs", "success_step")}
    for train in (False, True):
        pattern = "training_transitions/*_DO.npz" if train else "evaluation_transitions/*_DO_*.npz"
        for p in sorted((raw / SOURCE / "runs").glob("R0[1-5]/"+pattern)):
            side = p.with_suffix(".json").read_bytes()
            data = p.read_bytes()
            info = json.loads(side)
            sha = hashlib.sha256(data).hexdigest()
            assert sha == info["trajectory"]["sha256"] and info["task_id"] == "DO"
            assert info["split_role"] == ("train" if train else "observation_eval")
            assert info["run_id"] == p.parents[1].name
            row = dict(run=info["run_id"], episode_id=info["episode_id"],
                       path=p.relative_to(raw).as_posix(), sha256=sha,
                       sidecar_sha256=hashlib.sha256(side).hexdigest())
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                assert np.array_equal(z["episode_step"], np.arange(1,501))
                assert np.all(z["validity_status"] == 1)
                d = np.linalg.norm(z["next_obs_raw_actual"][:, :3]-z["object_pos"], axis=1)
                assert np.isfinite(d).all()
                if train:
                    t = first(d <= .03)
                    ok = t is not None and t >= 17 and t+15+80 <= 500
                    windows.append(dict(**row, first_30mm=t, fits_32_plus_80=int(ok)))
                    continue
                assert np.all(z["env_step_total"] == info["checkpoint_id"])
                row.update(step=info["checkpoint_id"], case=info["initial_case_id"],
                           physical_case_id=info["physical_case_id"], array_row=len(results))
                q, contacts, flags = z["joint_position"], z["robot_object_contact_pairs"], z["success_step"]
                assert np.isfinite(q).all() and np.isin(flags,[0,1]).all() and np.all(contacts >= 0)
                for k, a in zip(arrays, (d,q,contacts,flags)):
                    arrays[k].append(a)
                results.append(dict(**row, **record(d,q,contacts,flags)))
    assert (len(results),len(windows)) == (800,2500)
    for name, rows in [("do_observation.csv",results), ("training_windows.csv",windows)]:
        with (target/name).open("x", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    np.savez_compressed(target/"do_signals.npz", **arrays)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(base):
    obs = rows(base/"do_observation.csv")
    train = rows(base/"training_windows.csv")
    assert len(obs) == len({(r["run"],r["step"],r["case"]) for r in obs}) == 800
    assert len({(r["case"],r["physical_case_id"]) for r in obs}) == 16
    assert len({r["physical_case_id"] for r in obs}) == 16
    with np.load(base/"do_signals.npz", allow_pickle=False) as z:
        signals = [z[key] for key in ("distance_m", "joint_m", "contact_pairs", "success_step")]
    assert all(a.shape == (800,500) for a in signals)
    for i,r in enumerate(obs):
        assert int(r["array_row"]) == i
        for key,val in record(*(a[i] for a in signals)).items():
            assert r[key] == ("" if val is None else str(val)), (i,key)
    assert len(train) == len({(r["run"],r["episode_id"]) for r in train}) == 2500
    for r in train:
        assert (17 <= int(r["first_30mm"] or 0) <= 405) == (r["fits_32_plus_80"]=="1")
    print("run  n  near30  near40  contact  after30_5mm/n  afterContact_5mm/n  success  train_windows")
    for run in sorted({r["run"] for r in obs}):
        sub = [r for r in obs if r["run"] == run and r["step"]=="1000000"]
        assert len(sub)==16
        def progress(k):
            return f'{sum(r[k]=="1" for r in sub)}/{sum(r[k]!="" for r in sub)}'
        print(run, len(sub), *(sum(r[k]!="" for r in sub)
                                for k in ("first_30mm","first_40mm","first_contact")),
              progress("first_30mm_5mm"),progress("first_contact_5mm"),
              sum(int(r["success_any"]) for r in sub),
              sum(int(t["fits_32_plus_80"]) for t in train if t["run"]==run))
    print("Official successes by step, with first 30mm entry if present")
    for r in obs:
        if int(r["success_any"]):
            print(r["run"],r["episode_id"],r["first_success"],r["first_30mm"] or "none")
    print("Training windows",sum(int(r["fits_32_plus_80"]) for r in train))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root",type=Path)
    ap.add_argument("--export",type=Path)
    args = ap.parse_args()
    if bool(args.raw_root) != bool(args.export):
        ap.error("Use both --raw-root and --export, or neither")
    if args.raw_root:
        extract(args.raw_root,args.export)
    check(args.export or ROOT)

