import time

import numpy as np
import pytest
import torch
from doom_env import action_space, observation_space

from models.v1_spatial_net import SpatialActorCritic, pack_telemetry
from submission import agent as submission


@pytest.fixture(autouse=True)
def single_cpu_thread():
    torch.set_num_threads(1)
    torch.manual_seed(5)


@pytest.fixture
def spec():
    obs_space = observation_space()
    obs_space.seed(12)
    obs = obs_space.sample()
    return obs_space, action_space(), obs


@pytest.fixture
def agent(spec, tmp_path, monkeypatch):
    obs_space, act_space, _ = spec
    weights = tmp_path / "v1_weights.pt"
    torch.save(SpatialActorCritic(obs_space, act_space).state_dict(), weights)
    monkeypatch.setattr(submission, "V1_WEIGHTS_PATH", weights)
    return submission.DoomAgent(obs_space, act_space, "cpu")


def test_shapes_empty_masks_and_asymmetry(spec):
    obs_space, act_space, obs = spec
    obs["visible_entities"]["mask"].fill(0)
    telemetry = torch.from_numpy(pack_telemetry(obs))[None].repeat(3, 1)
    model = SpatialActorCritic(obs_space, act_space)
    privileged = torch.ones(3, model.privileged_size)
    logits, values, predicted, state = model(telemetry, privileged=privileged, predict_rays=True)
    other_logits, other_values, _, _ = model(telemetry, privileged=-privileged)
    assert logits.shape == (3, 9)
    assert values.shape == (3,)
    assert predicted.shape == (3, 64)
    assert state.grid.shape == (3, 16, 16, 16)
    assert state.hidden.shape == (3, 256)
    assert state.scan.shape == (3, 64)
    assert all(torch.isfinite(x).all() for x in (logits, values, predicted, *state))
    torch.testing.assert_close(logits, other_logits)
    assert not torch.allclose(values, other_values)


def test_entity_permutation_invariance(spec):
    obs_space, act_space, obs = spec
    model = SpatialActorCritic(obs_space, act_space)
    telemetry = torch.from_numpy(pack_telemetry(obs))[None]
    order = np.random.default_rng(4).permutation(32)
    obs["visible_entities"] = {key: array[order] for key, array in obs["visible_entities"].items()}
    permuted = torch.from_numpy(pack_telemetry(obs))[None]
    torch.testing.assert_close(model(telemetry)[0], model(permuted)[0])


def test_grid_sample_backpropagates_through_time(spec):
    obs_space, act_space, obs = spec
    model = SpatialActorCritic(obs_space, act_space)
    telemetry = torch.from_numpy(pack_telemetry(obs))[None]
    _, _, _, first = model(telemetry)
    first.grid.retain_grad()
    logits, values, predicted, second = model(
        telemetry, first, privileged=torch.rand(1, model.privileged_size), predict_rays=True
    )
    (logits.square().mean() + values.square().mean() + predicted.mean()).backward()
    assert first.grid.grad is not None and torch.isfinite(first.grid.grad).all()
    assert torch.count_nonzero(first.grid.grad)
    assert torch.count_nonzero(model.project_rays.weight.grad)
    assert torch.isfinite(second.grid).all()


def test_ray_alignment_recovers_yaw(spec):
    obs_space, act_space, _ = spec
    model = SpatialActorCritic(obs_space, act_space)
    scan = torch.rand(1, 64)
    turned = scan.roll(-4, dims=-1)
    torch.testing.assert_close(model.estimate_yaw(scan, turned), model.yaw_angles[12:13], atol=0.035, rtol=0)


def test_batched_ppo_sequence_matches_recurrent_steps(spec):
    obs_space, act_space, obs = spec
    model = SpatialActorCritic(obs_space, act_space)
    telemetry = torch.from_numpy(pack_telemetry(obs)).expand(4, 2, -1).clone()
    telemetry[2, :, :64] = telemetry[2, :, :64].roll(3, dims=-1)
    privileged = torch.randn(4, 2, model.privileged_size)
    starts = torch.tensor([[False, False], [True, False], [False, False], [False, True]])
    state = model.initial_state(telemetry[0])
    state = model(telemetry[0], state)[3]
    batched = model.sequence(telemetry, state, starts, privileged)
    expected = []
    for frame, reset, features in zip(telemetry, starts, privileged):
        logits, values, rays, state = model(frame, state.reset_where(reset), features, predict_rays=True)
        expected.append((logits, values, rays))
    for batch, steps in zip(batched, zip(*expected)):
        torch.testing.assert_close(batch, torch.stack(steps))


def test_reset_replays_action_and_state(agent, spec):
    _, act_space, obs = spec
    torch.manual_seed(17)
    first_action = agent.act(obs)
    first_state = tuple(t.clone() for t in agent.state)
    agent.act(obs)
    agent.reset()
    torch.manual_seed(17)
    assert act_space.contains(first_action)
    np.testing.assert_array_equal(agent.act(obs), first_action)
    for initial, reset in zip(first_state, agent.state):
        torch.testing.assert_close(initial, reset)


def test_single_thread_step_latency(agent, spec):
    _, _, obs = spec
    for _ in range(15):
        agent.act(obs)
    steps = 100
    start = time.perf_counter()
    for _ in range(steps):
        agent.act(obs)
    milliseconds = (time.perf_counter() - start) * 1000 / steps
    assert milliseconds < 10, f"{milliseconds:.3f} ms/step"
