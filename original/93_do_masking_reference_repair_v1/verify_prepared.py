"""Exercise the hook with a CPU-only synthetic SB3 actor before arming."""
import ast
import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from common import (ARMS, EVAL, FUTURES, HERE, PARENTS, PRIOR, TRAIN, check_prepared,
                    read, require, sha, utc, write)
from deferred import check_gate_contract

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.sac.policies import Actor

from worker import Auxiliary, do_diagnostics, load_data


def verify_hook(data):
    torch.set_num_threads(1)
    torch.manual_seed(9201)
    observation_space = spaces.Box(-np.inf, np.inf, shape=(43,), dtype=np.float32)
    action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
    plain = Actor(
        observation_space=observation_space, action_space=action_space, net_arch=[256, 256],
        features_extractor=FlattenExtractor(observation_space), features_dim=43,
    )
    rng = torch.random.get_rng_state().clone()
    seeds = {"sample": 9202, "head": 9203}
    test_obs = torch.as_tensor(data["observations"][:8, -1].copy())
    weights, draws, aux_states = {}, {}, {}
    for arm in ARMS:
        actor = copy.deepcopy(plain)
        actor.optimize = torch.optim.Adam(actor.parameters(), lr=0.0003)
        model = SimpleNamespace(actor=actor, device=torch.device("cpu"), _n_updates=999_000,
                                num_timesteps=1_000_001)
        if arm != "BASE":
            aux = Auxiliary(model, data, arm, seeds, Path(sys.argv[1]) / "verification" / arm, weight=0.10)
            head_start = aux.head.frame[0].weight.detach().clone()
            hook = actor.optimize.register_step_pre_hook(aux.before_actor_step)
        else:
            aux = hook = None
        mean, log_std, _ = actor.get_action_dist_params(test_obs)
        (mean.square().mean() + log_std.square().mean()).backward()
        actor.optimize.step()
        if hook is not None:
            hook.remove()
            require(aux.updates == 1 and int(aux.counts.sum()) == 8, "Synthetic aux draw count mismatch")
            require(not torch.equal(head_start, aux.head.frame[0].weight), "Head did not update")
            draws[arm] = aux.counts.copy()
            aux_states[arm] = aux.log.rows[0]
        weights[arm] = actor.state_dict()
        require(torch.equal(torch.random.get_rng_state(), rng), "Auxiliary consumed Torch RNG")
    require(all(np.array_equal(draws["FULL"], draws[a]) for a in ("PRE", "POST")), "Paired draws differ")
    require(all(aux_states["FULL"]["target_m"] == aux_states[a]["target_m"] for a in ("PRE", "POST")),
            "Paired targets differ")
    for arm in ("FULL", "PRE", "POST"):
        require(not torch.equal(weights[arm]["latent_pi.0.weight"], weights["BASE"]["latent_pi.0.weight"]),
                "Auxiliary did not change the shared actor layer")
        require(torch.equal(weights[arm]["mu.weight"], weights["BASE"]["mu.weight"]),
                "Auxiliary updated an action output layer directly")
    require(aux_states["PRE"]["prediction_m"] != aux_states["POST"]["prediction_m"],
            "PRE and POST produce identical synthetic predictions")


def verify_failed_reference(campaign):
    stored = PRIOR / "jobs/TECH/resume_test/isolation/evaluation_transitions/1000500_DO_E00.npz"
    sidecar = read(stored.with_suffix(".json"))
    require(sha(stored) == sidecar["trajectory"]["sha256"] and sidecar["rows"] == 500,
            "Failed attempt did not preserve a complete trajectory")
    case = next(row for row in read(campaign / "cases.json")["cases"] if row["initial_case_id"] == "DO_E00")
    require(case["physical_case_id"] == sidecar["physical_case_id"], "Failed trajectory case mismatch")
    q_address = read(campaign / "do_features.json")["qpos_address"]
    diag = do_diagnostics({"trajectory_ref": str(stored)}, case, q_address)
    require(np.isfinite(diag["max_open_mm_from_reset"]) and np.isfinite(diag["min_hand_handle_mm"]),
            "Real saved trajectory diagnostics failed")
    return {"path": str(stored), "sha256": sha(stored), "steps": 500, "diagnostics": diag}


def main(campaign):
    require(HERE == campaign / "src", "Verification must use the frozen source")
    prepared = check_prepared(campaign)
    for path in HERE.rglob("*.py"):
        ast.parse(path.read_bytes(), filename=str(path))
    check_gate_contract()
    plan = read(campaign / "plan.json")
    require({(c["parent"], c["future"], c["arm"]) for c in plan}
            == {(p, f, a) for p in PARENTS for f in FUTURES for a in ARMS}
            and len(plan) == 16, "Frozen factorial cells disagree")
    require(TRAIN == len(plan) * 64_000 and EVAL == (len(PARENTS) + len(plan) * 3) * 64 * 500,
            "Predetermined budget arithmetic disagrees")
    for p in PARENTS:
        for f in FUTURES:
            group = [c["streams"] for c in plan if (c["parent"], c["future"]) == (p, f)]
            require(all(s == group[0] for s in group), "Four arms do not share seed roles")
    verify_hook(load_data(campaign, prepared))
    reference_regression = verify_failed_reference(campaign)
    write(campaign / "FILE_AND_CPU_CHECKS.json", {
        "status": "passed", "at": utc(), "source_hashes": prepared["source_hashes"],
        "cells": len(plan), "archive_episodes": prepared["archive"]["episodes"],
        "checks": ["source and input hashes", "predecessor gate fixtures", "paired factorial and budget",
                   "CPU-only synthetic SB3 actor gradient and paired draw checks",
                   "string trajectory reference from the preserved failed attempt"],
        "reference_regression": reference_regression,
        "new_environment_steps": 0, "trained_parent_model_loads": 0, "cuda_calls_for_learning": 0,
    })
    print("File and CPU-only synthetic checks passed.", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
