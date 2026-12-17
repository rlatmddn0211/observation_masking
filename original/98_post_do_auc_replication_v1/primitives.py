"""File-only, execution-independent replication primitives."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def require(condition, details):
    if not condition:
        raise RuntimeError(details)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def uid(kind):
    return utc()[:19].replace("-", "").replace(":", "") + "Z_" + kind + "_" + uuid4().hex[:8]


def json_out(path, data, replace=False):
    path = Path(path)
    require(replace or not path.exists(), f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex[:8] + ".tmp")
    with temp.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def csv_out(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def auc(times, values, stop):
    """AUC in success-rate percentage units, with irregular step intervals."""
    require(len(times) == len(values) and len(times) >= 2 and times[0] == 0
            and stop in times and stop > 0 and all(a < b for a, b in zip(times, times[1:]))
            and all(0 <= v <= 1 for v in values), "Invalid AUC support")
    return math.fsum((b-a)*(x+y)/2 for a,b,x,y in zip(times,times[1:],values,values[1:]) if b <= stop) * 100 / stop


def strict_panel(rows, bank, *, parent, arm, future, step):
    n = len(bank)
    require(len(rows) == n, "Incorrect evaluation count")
    out = {}
    for row in rows:
        k = row["task_id"], row["initial_case_id"]
        require(k in bank and k not in out and row["physical_case_id"] == bank[k]
                and row["success_any"] in (0,1) and row["success_final"] in (0,1)
                and row["episode_length"] == 500 and row["episode_complete"] and row["truncated"]
                and row["validity_status"] == "valid" and row["checkpoint_id"] == 1_000_000 + step
                and (row["parent"],row["arm"],row["future"],row["relative_step"]) == (parent,arm,future,step),
                f"Evaluation row join/support mismatch: {parent}/{future}/{arm}/{step}/{k}")
        out[k] = row
    return out
