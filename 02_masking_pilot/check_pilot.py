"""Validate the short and extended pilot tables from the published case files."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("BASE","FULL","PRE","POST")
TASKS = ("DO","BP","DC","PU")


def load(name):
    with (HERE/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return (r["parent"],r["future"],r["arm"],int(r["relative_step"]),r["task"])


def read(stage,n):
    rows = load(f"{stage}/case_results.csv")
    by_case = {(*key(r),r["case"]):r for r in rows}
    assert len(by_case) == len(rows) == n
    assert len({(r["task"],r["case"],r["physical_case_id"]) for r in rows}) == 64
    groups = defaultdict(dict)
    for r in rows:
        assert r["success_any"] in ("0","1")
        groups[key(r)][r["physical_case_id"]] = int(r["success_any"])
    curves = load(f"{stage}/learning_curves.csv")
    assert len(groups)==len({key(r) for r in curves})==len(curves)
    for r in curves:
        p,f,a,t,k = key(r)
        labels = groups[p,f,a,t,k]
        start = groups[p,"00","SHARED_START",0,k]
        assert len(labels)==16 and set(start)==set(labels)
        assert sum(labels.values()) == int(r["successes"])
        if stage == 94:
            assert sum(start.values()) == int(r["initial_successes"])
            assert sum(labels[c] > start[c] for c in start)==int(r["gains"])
            assert sum(labels[c] < start[c] for c in start)==int(r["losses"])
    return by_case, groups


def main():
    for parent in (HERE, HERE.parent/"01_behavioral_observation"):
        for r in load(parent/"provenance.csv"):
            assert hashlib.sha256((parent/r["file"]).read_bytes()).hexdigest()==r["published_sha256"],r["file"]
    old,_ = read(93,3200)
    all_rows, groups = read(94,8320)
    assert all(all_rows[key][k] == v for key,r in old.items() for k,v in r.items())
    baseline = load(HERE.parent/"01_behavioral_observation/do_observation.csv")
    for p in ("R03","R05"):
        data = [r for r in baseline if r["run"]==p and r["step"]=="1000000"]
        assert len(data)==16
        for r in data:
            pilot = old[p,"00","SHARED_START",0,"DO",r["case"]]
            for x,y in [("physical_case_id","physical_case_id"), ("success_any","success_any"),
                        ("first_30mm","approach_step"), ("min_hand_handle_mm","min_hand_handle_mm")]:
                assert r[x] == pilot[y]
    print("Matched 3200 pilot episodes. Long table adds 5120 episodes.")
    print("Step,task,"+",".join(ARMS)+"  (each /64)")
    for t in (16000,32000,64000,128000,256000,512000,768000,1024000):
        for task in TASKS:
            print(t,task,*(sum(sum(groups[p,f,a,t,task].values()) for p in ("R03","R05")
                                for f in ("F01","F02")) for a in ARMS),sep=",")
    print("At +1024k, BP initial retention, initial loss, new success, final /64")
    for a in ARMS:
        end = [r for r in all_rows.values() if r["task"]=="BP" and r["arm"]==a
               and r["relative_step"]=="1024000"]
        n = [sum(r["initial_success"]+r["success_any"]==pattern for r in end)
             for pattern in ("11","10","01","00")]
        assert sum(n)==64 and sum(n[:2])==62
        print(a,*n[:3],n[0]+n[2])


if __name__=="__main__":
    main()

