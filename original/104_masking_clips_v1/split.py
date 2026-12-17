"""Split the published 103 MP4 at its closed GOP chapter boundaries."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import subprocess
import time

import imageio_ffmpeg

here = Path(__file__).resolve().parent
src = here.parent / "103_masking_trajectory_viewer_v1/results/20261217T063413Z_09455a"
video = src / "masking_comparison.mp4"
names = [
    "01_DO_POST_only", "02_DO_SHUFFLE_only", "03_DO_F01_POST_reclosed",
    "04_DO_F02_BASE_FULL", "05_DO_F02_F03_reversal",
    "06_BP_SHUFFLE_loss", "07_BP_POST_loss",
]
ff = imageio_ffmpeg.get_ffmpeg_exe()


def run(*args):
    return subprocess.check_output([ff, "-nostdin", "-hide_banner", "-v", "error",
                                    "-xerror", "-n", *args]).decode("utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames(path):
    raw = run("-threads", "3", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
              "-threads", "1", "-f", "framecrc", "-")
    assert "1/40" in raw and "1920x1080" in raw
    rows = [s.split(",") for s in raw.splitlines() if not s.startswith("#")]
    assert all(int(r[2]) == i and int(r[3]) == 1 for i, r in enumerate(rows))
    return [r[5].strip() for r in rows]


def main():
    start = time.monotonic()
    out = here / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    meta = src / "chapters.ffmeta"
    data = dict(input=str(video), sha256=sha(video), chapters_sha256=sha(meta),
                script_sha256=sha(Path(__file__)), ffmpeg=run("-version").splitlines()[0],
                new_environment_steps=0, reencoded=False, clips=[], verified=False)
    try:
        assert data["sha256"] == json.loads((src/"rendered.json").read_text("utf8"))["sha256"]
        chapters = re.findall(r"TIMEBASE=1/1000\nSTART=(\d+)\nEND=(\d+)\ntitle=(.+)", meta.read_text("utf8"))
        assert len(chapters) == len(names)
        reference = frames(video)
        assert len(reference) == 3920
        for i, (begin, end, title) in enumerate(chapters):
            assert (int(begin), int(end)) == (14000*i, 14000*(i+1))
            target = clips / (names[i] + ".mp4")
            run("-ss", str(14*i), "-i", video, "-map", "0:v:0", "-map_chapters", "-1",
                "-map_metadata", "-1", "-metadata", "title="+title, "-c:v", "copy",
                "-frames:v", "560", "-movflags", "+faststart", target)
            decoded = frames(target)
            assert decoded == reference[i*560:(i+1)*560], target
            data["clips"].append(dict(file=target.name, title=title, source_start_ms=int(begin),
                                      duration_ms=14000, decoded_matching_frames=len(decoded),
                                      sha256=sha(target), bytes=target.stat().st_size))
            print(target.name, len(decoded), flush=True)
        data["verified"] = True
    except BaseException as exc:
        data["error"] = repr(exc)
        raise
    finally:
        data["seconds"] = time.monotonic() - start
        (out/"receipt.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    main()
