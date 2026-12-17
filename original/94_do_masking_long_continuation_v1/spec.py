"""Fixed continuation horizon and costs."""
from pathlib import Path

VERSION = "94_do_masking_long_continuation_v1"
ORIGIN_RELATIVE = (
    "93_do_masking_reference_repair_v1/results/20261124T021602Z_repair_41e4f569"
)
PYTHON_RELATIVE = "13_e0_e3_autonomous_queue_v1/.venv/Scripts/python.exe"
START = 1_000_000
BLOCK = 64_000
PILOT_END = BLOCK
LAST = 1_024_000
PILOT_EVALUATIONS = (16_000, 32_000, 64_000)
EVALUATIONS = (128_000, 256_000, 512_000, 768_000, LAST)
ROUND_ENDS = tuple(range(PILOT_END + BLOCK, LAST + 1, BLOCK))
BRANCH_COUNT = 16
EPISODES_PER_PANEL = 64
PANEL_STEPS = EPISODES_PER_PANEL * 500
TECHNICAL_STEPS = 8_500
TRAIN_STEPS = BRANCH_COUNT * (LAST - PILOT_END)
EVAL_STEPS = BRANCH_COUNT * len(EVALUATIONS) * PANEL_STEPS
DISK_RESERVE = 12 * 2**30


def job_path(campaign: Path, relative: int, cell: str) -> Path:
    return campaign / "jobs" / f"{relative:07d}" / cell


def checkpoint_path(campaign: Path, relative: int, cell: str) -> Path:
    return job_path(campaign, relative, cell) / "checkpoints" / f"{relative:07d}"
