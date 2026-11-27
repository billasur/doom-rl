import numpy as np
import torch

from doom_env import action_space, observation_space
from models.v1_spatial_net import RAYS, TELEMETRY_SIZE, USE_ACTIONS, SpatialActorCritic, policy_width
from tools.gate_overlay.models.commute_moe import FrozenExpertGate
from train.fusion import EpisodeMix


def test_gate_ticks_both_experts_through_route_switch_and_masks_final_distribution():
    torch.manual_seed(97)
    obs, act = observation_space(), action_space()
    experts = [SpatialActorCritic(obs, act, categorical=True).state_dict() for _ in range(2)]
    gate = FrozenExpertGate(obs, act, experts, (.5, .85)).eval()
    state, independent = None, [None, None]
    with torch.inference_mode():
        for tick in range(6):
            packed = torch.zeros(1, policy_width(categorical=True))
            packed[..., :RAYS] = .2 + tick * .08
            packed[..., RAYS:2*RAYS] = 1
            previous = USE_ACTIONS[tick % 2] if tick % 3 else 1
            packed[..., TELEMETRY_SIZE + previous] = 1
            gate.gate[-1].bias[:2] = torch.tensor([80.,-80.]) * (-1 if tick % 2 else 1)
            logits = gate.gate_outputs(packed)[0]
            assert logits.argmax(-1).item() == tick % 2
            _, updated = gate.expert_log_probabilities(packed, state)
            for i, expert in enumerate(gate.experts):
                independent[i] = expert(packed, independent[i])[-1]
                torch.testing.assert_close(updated[i].grid, independent[i].grid)
                torch.testing.assert_close(updated[i].hidden, independent[i].hidden)
                if state is not None:
                    assert not torch.equal(state[i].grid, updated[i].grid)
                    assert not torch.equal(state[i].hidden, updated[i].hidden)
            state = updated
            unmasked = torch.full((1,2,22), 1/22.).log()
            dist = gate.mixture(packed, unmasked)[0].softmax(-1)
            for index in USE_ACTIONS:
                assert (dist[0,index].item() == 0) == (previous in USE_ACTIONS)


def test_gate_balances_each_workers_four_episode_block():
    names = ("freedoom", "obsidian", "tier3", "tier4")
    mix = EpisodeMix(dict.fromkeys(names,.25), ("procedural", "freedoom", "obsidian"), balanced=True)
    rng = np.random.default_rng(45)
    for _ in range(20):
        assert {mix.draw(rng) for _ in names} == set(names)
    assert mix.counts == dict.fromkeys(names,20)
