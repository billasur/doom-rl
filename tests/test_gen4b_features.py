import numpy as np
import pytest
import torch
from concurrent.futures import ThreadPoolExecutor
from doom_env import action_space, make_env, observation_space

from maps.gen_wads import textmap, write_wad
from maps.micro_drills import lock_drill
from maps.pool import V2_FREEDOOM_EVAL, V2_FREEDOOM_TRAIN
from models.v1_spatial_net import (
    ACTION_TABLE, DEPTH_SIZE, TELEMETRY_SIZE, ActionHistory, SpatialActorCritic,
    load_spatial_weights, mask_use, pack_policy,
)
from submission.agent import TEMPERATURE_KEY, DoomAgent
from train.batched_rollout import BatchedRolloutPolicy
from train.checkpoint_eval import specialist_score
from train.universal_reward import UniversalReward


def test_depth_warm_start_keeps_policy_logits():
    torch.set_num_threads(1)
    spec = observation_space(), action_space()
    base = SpatialActorCritic(*spec, action_history=True).eval()
    expanded = SpatialActorCritic(*spec, action_history=True, depth=True, visits=True).eval()
    load_spatial_weights(expanded, base.state_dict(), allow_new=True)
    obs = spec[0].sample()
    obs["depth"][:] = 255
    telemetry = torch.from_numpy(pack_policy(obs, ActionHistory()))
    enhanced = pack_policy(obs, ActionHistory(visits=True), depth=True)
    assert np.all(enhanced[-DEPTH_SIZE:] == 1)
    with torch.inference_mode():
        original, *_ = base(telemetry[None])
        restored, *_ = expanded(torch.from_numpy(enhanced)[None])
    assert torch.equal(original, restored)
    obs["depth"] = None
    assert not np.any(pack_policy(obs, depth=True)[-DEPTH_SIZE:])


def test_stage_a_key_and_timed_use_open_real_lock(tmp_path):
    wad = tmp_path / "drill.wad"
    write_wad(wad, lock_drill(39003))
    with UniversalReward(make_env(wad, episode_ticks=80, render_buffers=False),
                         reverse_stage="micro_lock") as env:
        obs, info = env.reset(seed=7)
        assert info["keys_picked"] == 1
        assert obs["rays"]["hit_type"][0] == 3
        for step in range(15):
            action = np.zeros(9, np.int8)
            action[0] = 1
            action[7] = step == 2
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        assert info["locked_opened"] == 1 and info["exit_reached"]


def test_specialist_keycard_score_credits_return_unlock_and_exit():
    base = dict(keys_picked=1, locked_opened=0, exit=False, milestones={"branch_return": 0})
    returned = {**base, "milestones": {"branch_return": 1}}
    unlocked = {**returned, "locked_opened": 1}
    exited = {**unlocked, "exit": True}
    assert [specialist_score("keycard", row) for row in (base, returned, unlocked, exited)] == [2, 5, 11, 21]


def test_categorical_export_masks_use_and_resets(tmp_path):
    spec = observation_space(), action_space()
    model = SpatialActorCritic(*spec, categorical=True, depth=True)
    with torch.no_grad():
        model.actor.weight.zero_()
        model.actor.bias.zero_()
        model.actor.bias[11:13] = torch.tensor([5.0, 4.0])
    path = tmp_path / "v2_weights.pt"
    torch.save({**model.state_dict(), TEMPERATURE_KEY: torch.tensor(0.0)}, path)
    agent = DoomAgent(*spec, "cpu")
    agent.load_checkpoint(path)
    assert agent.temperature == 0
    obs = spec[0].sample()
    assert ACTION_TABLE.shape == (22, 9) and len(np.unique(ACTION_TABLE, axis=0)) == 22
    assert all(spec[1].contains(buttons) for buttons in ACTION_TABLE)
    assert agent.act(obs)[7] == 1
    assert agent.state.grid[0, -1, 8, 8] == 1
    features = pack_policy(obs, agent.history, depth=True)[TELEMETRY_SIZE:]
    np.testing.assert_array_equal(features[:22], np.eye(22)[11])
    assert agent.act(obs)[7] == 0
    agent.reset()
    assert agent.prev_action is None and not agent.prev_used
    assert agent.act(obs)[7] == 1


def test_categorical_mask_supports_recurrent_ppo_and_fp16():
    logits = torch.randn(3, 2, 22, dtype=torch.float16, requires_grad=True)
    previous = torch.tensor([[False, True], [True, False], [False, False]])
    rollout = torch.distributions.Categorical(logits=mask_use(logits.detach(), previous))
    actions = rollout.sample()
    update = torch.distributions.Categorical(logits=mask_use(logits, previous))
    assert actions.dtype == torch.int64 and actions.shape == (3, 2)
    assert not ((actions[previous] == 11) | (actions[previous] == 12)).any()
    assert torch.equal(rollout.log_prob(actions), update.log_prob(actions))
    (-update.log_prob(actions).mean() - 0.01 * update.entropy().mean()).backward()
    assert torch.isfinite(logits.grad).all()


def test_v2_freedoom_training_split():
    assert set(V2_FREEDOOM_EVAL) == {"MAP01", "MAP02", "MAP03", "MAP04", "MAP05", "MAP06", "MAP07", "MAP10", "MAP15"}
    assert set(V2_FREEDOOM_TRAIN) == {f"MAP{i:02}" for i in range(1, 33)} - set(V2_FREEDOOM_EVAL)


def test_v2_key_pickup_resets_novelty_once_and_keeps_lifetime_cells(tmp_path):
    wad = tmp_path / "branch.wad"
    write_wad(wad, textmap(2, 22000, reverse_stage="branch"))
    with UniversalReward(make_env(wad, episode_ticks=80, render_buffers=False),
                         reward_mode="v2_generalist", reverse_stage="branch") as env:
        env.reset(seed=9)
        spawn_cell = env._cell(env.previous)
        for _ in range(6):
            _, reward, _, _, info = env.step(ACTION_TABLE[1])
        assert info["keys_picked"] == 1 and reward == pytest.approx(4.999)
        assert spawn_cell in env.cells and spawn_cell not in env.novelty_cells
        assert len(env.novelty_sectors) == len(env.novelty_keys) == 1
        _, reward, _, _, _ = env.step(ACTION_TABLE[0])
        assert reward == pytest.approx(-0.001)


def test_batched_rollout_keeps_requests_and_recurrent_state_aligned():
    spec = observation_space(), action_space()
    model = SpatialActorCritic(*spec, categorical=True).eval()
    from models.v1_spatial_net import policy_width

    requests = []
    for count in (1, 2):
        telemetry = torch.zeros(count, policy_width(categorical=True))
        state = model.initial_state(telemetry)
        privileged = torch.randn(count, model.privileged_size)
        requests.append((telemetry, state, privileged))
    with torch.no_grad():
        expected = [model(*args) for args in requests]
    batcher = BatchedRolloutPolicy(model, {"rollout_batch_wait_ms": 100}, torch.device("cpu"), 2)
    with batcher, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(batcher, *args) for args in requests]
        actual = [future.result(timeout=5) for future in futures]
    assert batcher.calls == 2 and batcher.batches == 1
    for result, reference in zip(actual, expected):
        assert result[2] is reference[2] is None
        for got, wanted in zip((*result[:2], *result[3]), (*reference[:2], *reference[3])):
            torch.testing.assert_close(got, wanted)


def test_key_phase_reset_only_on_increase():
    from models.v1_spatial_net import checkpoint_features
    model = SpatialActorCritic(observation_space(), action_space(), categorical=True, reset_visit_on_key=True)
    assert checkpoint_features(model.state_dict())["reset_visit_on_key"]
    state = model.initial_state(torch.zeros(3, 1))
    state.grid[:, -1] = 1
    state.scan[:, -1] = torch.tensor([0, 1, 2])
    current = state.scan.clone()
    current[:, -1] = 1
    grid = model.advance_grid(state, torch.zeros(3), torch.zeros_like(state.grid), torch.zeros(3, 2), current)
    assert grid[0, -1].count_nonzero() == 1
    assert torch.allclose(grid[1:, -1, 2, 2], torch.tensor([0.995, 0.995]))


def test_freedoom_training_warp():
    from maps.pool import freedoom_wad
    env = UniversalReward(make_env(freedoom_wad(), "MAP08"), freedoom_random_start=True,
                          reward_mode="v2_generalist", reward_settings={"damage_dealt": .03, "kill": 2.5})
    try:
        points = []
        for seed in range(8):
            env.reset(seed=seed)
            state = env.previous
            points.append((state["x"], state["y"]))
            assert env._objects()[2] is not None
            assert env.reward_settings["damage"] == .02 and env.reward_settings["death"] == 5
        assert len(set(points)) > 1
    finally:
        env.close()
