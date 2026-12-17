"""Exact 81 continuations with an optional DO-only auxiliary gradient."""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

from common import (AUX_BATCH, AUX_WEIGHT, BASELINE, HERE, HORIZON, PARENTS,
                    POST, START, TASKS, TECH, VERSION, check_prepared,
                    parent_path, read, require, sha, streams, utc, write)

os.environ["PRACTICE_SUITE"] = "B"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(HERE / "baseline81"))

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

import checkpoints
from evaluation import rollout
from learner import ObservedEngine
from mask import mask_fields
from practice_allocation.core import (AllocationSchedule, Config, capture_rng,
                                      configure_runtime, fingerprint, isolated_rng,
                                      package_versions, seed_learning)
from practice_allocation.environment import CostCounter
from practice_allocation.learning import learning_state
from records import Cost, Table


class PredictionHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(width + 7, 16), nn.ReLU())
        self.window = nn.Sequential(nn.Linear(32 * 16, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, latent, actions, flags):
        frame = self.frame(torch.cat((latent, actions, flags), dim=-1))
        return self.window(frame.flatten(start_dim=1)).squeeze(-1)


class Auxiliary:
    def __init__(self, model, data, arm, seeds, directory, weight):
        self.model = model
        self.data = data
        self.arm = arm
        self.weight = weight
        self.sample_seed = seeds["sample"]
        # CPU-only seed changes during head construction, restored before learning.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seeds["head"])
            self.head = PredictionHead(model.actor.mu.in_features)
        self.head.to(model.device)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=0.0003)
        self.updates = 0
        self.last_update = -1
        self.counts = np.zeros(len(data["target_m"]), dtype=np.int64)
        self.log = Table(directory / "aux_updates", flush_rows=1000)

    @torch.enable_grad()
    def before_actor_step(self, _optimizer, _args, _kwargs):
        update = int(self.model._n_updates) + 1
        require(update > self.last_update, "Auxiliary ran twice for one actor step")
        rng = np.random.default_rng(np.random.SeedSequence([self.sample_seed, update]))
        indices = rng.integers(len(self.counts), size=AUX_BATCH)
        obs, flags = mask_fields(self.data["observations"][indices], self.arm,
                                 self.data["event_offset"][indices], self.data["shuffle_offset"][indices],
                                 self.data["event_marker"][indices])
        device = self.model.device
        actor = self.model.actor
        x = torch.as_tensor(obs.reshape(-1, 43), device=device)
        latent = actor.latent_pi(actor.extract_features(x, actor.features_extractor))
        latent = latent.reshape(AUX_BATCH, 32, -1)
        pred = self.head(latent, torch.as_tensor(self.data["actions"][indices], device=device),
                         torch.as_tensor(flags, device=device))
        actual = self.data["target_m"][indices]
        center, scale = self.data["center"], self.data["scale"]
        target = torch.as_tensor((actual - center) / scale, dtype=torch.float32, device=device)
        loss = nn.functional.mse_loss(pred, target)
        require(bool(torch.isfinite(loss).item()), "Nonfinite DO auxiliary loss")
        self.optimizer.zero_grad(set_to_none=True)
        (self.weight * loss).backward()
        self.optimizer.step()
        self.updates += 1
        self.last_update = update
        np.add.at(self.counts, indices, 1)
        self.log.add({
            "actor_update": update, "train_step": int(self.model.num_timesteps), "task": "DO",
            "archive_indices": indices.tolist(), "target_m": actual.tolist(),
            "prediction_m": (pred.detach().cpu().numpy() * scale + center).tolist(),
            "mse_standardized": float(loss.detach().item()),
            "masked_times_per_window": int(flags[0, :, 0].sum()),
        })

    def state(self):
        return {"head": self.head.state_dict(), "optimizer": self.optimizer.state_dict(),
                "updates": self.updates, "last_update": self.last_update, "counts": self.counts.tolist()}

    def restore(self, state):
        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        self.last_update = state["last_update"]
        self.counts[:] = state["counts"]


class MaskEngine(ObservedEngine):
    def start_episode(self):
        super().start_episode()
        if self.logging:
            self.traj.meta.update(experiment_id=VERSION, **self.mask_context)

    def step(self):
        if self.aux is None or self.aux.weight == 0:
            return super().step()
        if self.at_boundary:
            self.start_episode()
        if self.episode.task_index != 0:
            return super().step()
        hook = self.model.actor.optimizer.register_step_pre_hook(self.aux.before_actor_step)
        try:
            return super().step()
        finally:
            hook.remove()

    def flush(self):
        super().flush()
        if self.aux is not None:
            self.aux.log.flush()


def load_data(campaign, prepared):
    with np.load(campaign / "archive.npz", allow_pickle=False) as z:
        data = {key: z[key] for key in ("observations", "actions", "target_m", "event_offset", "shuffle_offset", "event_marker")}
    return {**data, "center": prepared["archive"]["target_center_m"],
            "scale": prepared["archive"]["target_scale_m"]}


def context(parent, arm, future, order):
    return {"parent": parent, "future": future, "arm": arm, "order": order,
            "cell": f"{parent}_{future}_{arm}"}


def original(campaign, prepared, out, parent, cost, *, logging):
    path = parent_path(parent)
    require(sha(path / "checkpoint_manifest.json") == prepared["parents"][parent],
            "Pinned 81 parent changed")
    engine = checkpoints.restore(path, CostCounter(), out, parent, cost, logging=logging)
    require(engine.model.num_timesteps == START and engine.schedule.position == 8
            and len(engine.schedule.block) == 8 and engine.at_boundary,
            "Parent collector is not the original exhausted four-task block")
    return engine


def attach(engine, data, cell, seeds, path, *, weight=AUX_WEIGHT):
    engine.__class__ = MaskEngine
    engine.mask_context = cell
    engine.id_prefix = 98_000_000_000 + cell["order"] * 10_000_000
    engine.aux = None if cell["arm"] == "BASE" else Auxiliary(
        engine.model, data, cell["arm"], seeds, path, weight)
    return engine


def branch(campaign, prepared, data, cell, seeds, out, cost, *, logging=True, weight=AUX_WEIGHT):
    engine = original(campaign, prepared, out, cell["parent"], cost, logging=logging)
    before = engine.fingerprints()
    engine.schedule.rng = np.random.default_rng(seeds["task_order"])
    engine.reset_root = seeds["reset_goal"]
    seed_learning(seeds["learning"])
    np.random.seed(seeds["replay"])
    after_rng = fingerprint(capture_rng())
    attach(engine, data, cell, seeds, out, weight=weight)
    after = engine.fingerprints()
    require(after["learning"] == before["learning"] and after["replay"] == before["replay"],
            "Branch setup altered the original learner or replay")
    require(after["rng"] == after_rng, "Auxiliary head consumed a main RNG stream")
    write(out / "state_and_streams.json", {"cell": cell, "streams": seeds, "parent": before,
                                           "start": after, "aux_weight": weight if engine.aux else 0.0})
    return engine


def aux_hash(engine):
    return fingerprint(engine.aux.state()) if isinstance(engine, MaskEngine) and engine.aux else None


def boundary_save(engine, path, cell, seeds):
    tmp = path.with_name(path.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=False)
    checkpoints.full(engine, tmp / "learner")
    aux = engine.aux
    if aux is not None:
        torch.save(aux.state(), tmp / "aux.pt")
    write(tmp / "COMPLETE.json", {
        "cell": cell, "streams": seeds, "step": engine.model.num_timesteps,
        "learner_manifest_sha256": sha(tmp / "learner/checkpoint_manifest.json"),
        "aux_file_sha256": sha(tmp / "aux.pt") if aux is not None else None,
        "aux_state_hash": aux_hash(engine), "aux_weight": aux.weight if aux is not None else 0.0,
    })
    require(not path.exists(), "Refusing to replace a completed boundary")
    os.replace(tmp, path)


def boundary_restore(data, path, out, cost, *, logging):
    marker = read(path / "COMPLETE.json")
    require(sha(path / "learner/checkpoint_manifest.json") == marker["learner_manifest_sha256"],
            "Saved learner hash differs")
    engine = checkpoints.restore(path / "learner", CostCounter(), out, marker["cell"]["parent"],
                                 cost, logging=logging)
    rng = fingerprint(capture_rng())
    attach(engine, data, marker["cell"], marker["streams"], out, weight=marker["aux_weight"])
    if engine.aux is not None:
        require(sha(path / "aux.pt") == marker["aux_file_sha256"], "Auxiliary payload hash differs")
        engine.aux.restore(torch.load(path / "aux.pt", map_location="cpu", weights_only=True))
    require(aux_hash(engine) == marker["aux_state_hash"] and fingerprint(capture_rng()) == rng,
            "Auxiliary state or RNG differed on restore")
    return engine


def do_diagnostics(row, case, q_index):
    with np.load(Path(row["trajectory_ref"]), allow_pickle=False) as z:
        distance = np.linalg.norm(z["next_obs_raw_actual"][:, :3] - z["object_pos"], axis=1)
        q = z["joint_position"]
        opening = float(case["initial_state"]["qpos"][q_index]) - q
        near = np.flatnonzero(distance <= 0.03)
        first = int(near[0]) if near.size else None
        after = None
        if first is not None and first + 80 < len(opening):
            after = float((opening[first:first + 81] - opening[first]).max() * 1000)
    return {
        "approach_step": None if first is None else first + 1,
        "min_hand_handle_mm": float(distance.min() * 1000),
        "max_open_mm_from_reset": float(opening.max() * 1000),
        "max_open_mm_after_approach_1s": after,
    }


def evaluate(engine, cases, out, relative, cell, cost, q_index):
    checkpoint = int(engine.model.num_timesteps)
    require(checkpoint == START + relative, "Evaluation label disagrees with learner counter")
    before = engine.fingerprints(), aux_hash(engine)
    rows = []
    with isolated_rng():
        policy = copy.deepcopy(engine.model.policy)
        policy.set_training_mode(False)
        counters = CostCounter()
        # The original recorder namespaces by this numeric run ID.
        stage_id = (0, *POST).index(relative) if relative in (0, *POST) else 0
        sequential_id = 300 + len((0, *POST)) * cell["order"] + stage_id
        for case in cases:
            row = rollout(policy, case, out, f"R{sequential_id}", checkpoint,
                          cost, counters, logging=True, video=False, snapshot=False)
            require(row["episode_length"] == HORIZON and row["episode_complete"] and row["truncated"],
                    "Evaluation horizon or completion disagrees with the frozen bank")
            row.update(cell, relative_step=relative)
            if row["task_id"] == "DO":
                row.update(do_diagnostics(row, case, q_index))
            rows.append(row)
        del policy
    require((engine.fingerprints(), aux_hash(engine)) == before,
            "Evaluation altered learner, auxiliary, collector, replay or RNG")
    write(out / "eval" / f"{relative:06d}.json", rows)
    return rows


def run_start(campaign, prepared, out, parent, cases, q_index):
    cost = Cost(out / "costs", "start_eval", 32_000)
    engine = None
    try:
        engine = original(campaign, prepared, out, parent, cost, logging=False)
        cell = context(parent, "SHARED_START", "00", 20 + PARENTS.index(parent))
        results = evaluate(engine, cases, out, 0, cell, cost, q_index)
        source = BASELINE / "runs" / parent / "evaluation_episodes"
        metrics = ("success_any", "success_final", "episode_length", "episode_return")
        old = {}
        for path in sorted(source.glob("part_*.parquet")):
            for row in pq.read_table(path, columns=["checkpoint_id", "initial_case_id", *metrics]).to_pylist():
                if row["checkpoint_id"] == START:
                    require(row["initial_case_id"] not in old, "Original 1M evaluation identity repeated")
                    old[row["initial_case_id"]] = row
        require(len(old) == 64 and all(all(row[m] == old[row["initial_case_id"]][m] for m in metrics)
                                           for row in results), "Shared +0 differs from original 81")
        return {"evaluations": len(results), "train": 0, "eval": cost.completed, "labels_match_original": True}
    finally:
        if engine is not None:
            engine.close()
        cost.close()


def run_cell(campaign, prepared, data, out, cell, cases, q_index):
    train_cost = Cost(out / "costs", "train", 64_000)
    eval_cost = Cost(out / "costs", "post_eval", 96_000)
    engine = None
    try:
        engine = branch(campaign, prepared, data, cell, cell["streams"], out, train_cost)
        evaluations = 0
        for relative in POST:
            while engine.model.num_timesteps < START + relative:
                engine.step()
                if train_cost.completed % 500 == 0:
                    write(out / "status.json", {
                        "stage": "training", "train": train_cost.completed, "eval": eval_cost.completed,
                        "cell": cell["cell"], "at": utc(),
                    }, replace=True)
            boundary_save(engine, out / "checkpoints" / f"{relative:06d}", cell, cell["streams"])
            write(out / "status.json", {"stage": "evaluation", "train": train_cost.completed,
                                       "eval": eval_cost.completed, "cell": cell["cell"], "at": utc()}, replace=True)
            evaluations += len(evaluate(engine, cases, out, relative, cell, eval_cost, q_index))
            train_cost.checkpoint(relative_step=relative)
            eval_cost.checkpoint(relative_step=relative)
        do_aux = engine.aux.updates if engine.aux else 0
        require(engine.collected_steps.tolist() == [266_000] * 4
                and engine.model._n_updates == 1_063_000, "Four-task learner counters changed")
        require(do_aux == (0 if cell["arm"] == "BASE" else 16_000), "DO-only aux cadence changed")
        require(train_cost.completed == 64_000 and eval_cost.completed == 96_000
                and evaluations == 192, "Research accounting mismatch")
        if engine.aux:
            require(int(engine.aux.counts.sum()) == do_aux * AUX_BATCH, "Auxiliary sample count mismatch")
            write(out / "aux_counts.json", engine.aux.counts.tolist())
        return {"evaluations": evaluations, "train": train_cost.completed, "eval": eval_cost.completed,
                "aux_updates": do_aux, "aux_draws": do_aux * AUX_BATCH}
    finally:
        if engine is not None:
            engine.flush()
            engine.close()
        train_cost.close()
        eval_cost.close()


def technical_streams(parent, first_task):
    value = streams(parent, "TECH")
    for task_seed in range(1, 100):
        if AllocationSchedule("U", task_seed).next_task() == first_task:
            return {**value, "task_order": task_seed}
    raise RuntimeError("Unable to generate a technical first-task seed")


def advance(engine, count):
    return fingerprint([engine.step() for _ in range(count)])


def learning_signature(engine):
    return fingerprint((learning_state(engine.model), engine.model.replay_buffer.state_for_hash(),
                        capture_rng(), aux_hash(engine)))


def technical(campaign, prepared, data, out, cases, q_index):
    remaining_technical = TECH - prepared["prior_technical_cost"]["issued"]
    cost = Cost(out / "costs", "technical", remaining_technical)
    checks = []
    try:
        for parent in PARENTS:
            seeds = technical_streams(parent, first_task=0)
            matched = []
            for arm in ("BASE", "PRE"):
                cell = context(parent, arm, "TECH", 30)
                engine = branch(campaign, prepared, data, cell, seeds, out / f"{parent}_{arm}_zero", cost,
                                logging=False, weight=0.0)
                try:
                    # Aux initialization can differ, but native trace, learner, replay and RNG must match.
                    trace = advance(engine, 16)
                    require(engine.episode.task_index == 0, "Technical zero test did not run DO")
                    matched.append((trace, fingerprint(learning_state(engine.model)),
                                    fingerprint(engine.model.replay_buffer.state_for_hash()),
                                    fingerprint(capture_rng())))
                    require(engine.aux is None or engine.aux.updates == 0, "Zero weight ran auxiliary update")
                finally:
                    engine.close()
            require(matched[0] == matched[1], "Stock vs zero auxiliary differs: " + parent)
            checks.append(parent + ": exact initial restore and zero-auxiliary trace")

        path = out / "resume_test"
        cell = context("R03", "PRE", "TECH", 31)
        seeds = technical_streams("R03", first_task=0)
        engine = branch(campaign, prepared, data, cell, seeds, path, cost, logging=False)
        try:
            initial_head = fingerprint(engine.aux.head.state_dict())
            advance(engine, 500)
            require(engine.at_boundary and engine.aux.updates == 500
                    and fingerprint(engine.aux.head.state_dict()) != initial_head,
                    "Positive auxiliary step or DO-only cadence did not take effect")
            boundary_save(engine, out / "saved_boundary", cell, seeds)
            evaluate(engine, [cases[0], next(c for c in cases if c["task_id"] == "BP")],
                     path / "isolation", 500, cell, cost, q_index)
            expected = advance(engine, 16), learning_signature(engine)
        finally:
            engine.flush()
            engine.close()
        restored = boundary_restore(data, out / "saved_boundary", out / "restored", cost, logging=False)
        try:
            require((advance(restored, 16), learning_signature(restored)) == expected,
                    "Exact masked full-state continuation differs")
        finally:
            restored.flush()
            restored.close()
        checks.extend(["positive DO aux cadence and head change", "two isolated evaluations",
                       "masked head/optimizer/sample-count resume"])

        for arm, first_task in (("FULL", 0), ("POST", 0), ("POST", 1)):
            cell = context("R03", arm, "TECH", 32 + first_task)
            seeds = technical_streams("R03", first_task)
            engine = branch(campaign, prepared, data, cell, seeds, out / f"{arm}_task{first_task}", cost, logging=False)
            try:
                advance(engine, 8)
                require(engine.episode.task_index == first_task
                        and engine.aux.updates == (8 if first_task == 0 else 0),
                        "Unexpected DO gate in auxiliary arms")
            finally:
                engine.flush()
                engine.close()
        checks.append("FULL/POST positive updates and non-DO exclusion")
        require(cost.issued == cost.completed <= remaining_technical, "Technical transition ledger mismatch")
        return {"passed": True, "checks": checks, "train": 0, "eval": 0, "technical": cost.completed}
    finally:
        cost.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("job")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    require(HERE == campaign / "src", "Worker must run from the immutable campaign source")
    prepared = check_prepared(campaign)
    out = campaign / "jobs" / args.job
    out.mkdir(parents=True, exist_ok=False)
    try:
        configure_runtime(Config.load(HERE / "baseline81/configs/learner.json", device="cuda"))
        write(out / "runtime.json", {"packages": package_versions(), "gpu": torch.cuda.get_device_name(0),
                                     "pid": os.getpid(), "at": utc()})
        cases = read(campaign / "cases.json")["cases"]
        q_index = read(campaign / "do_features.json")["qpos_address"]
        if args.job.startswith("START_"):
            parent = args.job.split("_", 1)[1]
            result = run_start(campaign, prepared, out, parent, cases, q_index)
        else:
            data = load_data(campaign, prepared)
            if args.job == "TECH":
                result = technical(campaign, prepared, data, out, cases, q_index)
            else:
                cell = next(row for row in read(campaign / "plan.json") if row["cell"] == args.job)
                result = run_cell(campaign, prepared, data, out, cell, cases, q_index)
        write(out / "COMPLETE.json", {"job": args.job, "status": "complete", "at": utc(), **result})
    except BaseException as exc:
        write(out / "FAILED.json", {"job": args.job, "error": repr(exc), "at": utc()})
        raise


if __name__ == "__main__":
    main()
