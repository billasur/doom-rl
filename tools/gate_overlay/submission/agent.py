"""Evaluation entry point for the spatial telemetry policy."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from models.commute_moe import MOE_KEY, FrozenExpertGate
from models.v0_net import RecurrentActorCritic, TelemetryEncoder
from models.v1_spatial_net import (
    ACTION_TABLE, USE_ACTIONS, ActionHistory, SpatialActorCritic, checkpoint_features, mask_use,
    pack_policy, policy_width,
)

WEIGHTS_PATH = Path(__file__).resolve().with_name("v0_weights.pt")
V1_WEIGHTS_PATH = WEIGHTS_PATH.with_name("v1_weights.pt")
V2_WEIGHTS_PATH = WEIGHTS_PATH.with_name("v2_weights.pt")
TEMPERATURE_KEY = "_policy_temperature"


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str):
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        self.observation_space = observation_space
        self.action_space = action_space
        self.temperature = 1.0
        checkpoint = next((path for path in (V2_WEIGHTS_PATH, V1_WEIGHTS_PATH, WEIGHTS_PATH) if path.is_file()), None)
        self.load_checkpoint(checkpoint)

    def load_checkpoint(self, checkpoint):
        weights = None if checkpoint is None else torch.load(
            checkpoint, map_location=self.device, weights_only=True
        )
        if weights is not None and TEMPERATURE_KEY in weights:
            temperature = float(weights.pop(TEMPERATURE_KEY).item())
            if not math.isfinite(temperature) or temperature < 0:
                raise ValueError("Checkpoint temperature must be finite and nonnegative")
            self.temperature = temperature
        self.moe = None
        if weights is not None and MOE_KEY in weights:
            self.moe = FrozenExpertGate.from_checkpoint(self.observation_space, self.action_space, weights)
            self.moe.to(self.device).eval()
            self.model = self.moe
            self.spatial = self.categorical = True
            self.depth = self.moe.depth
            with torch.inference_mode():
                width = policy_width(categorical=True, depth=self.depth, visits=self.moe.visits)
                self.moe.expert_log_probabilities(torch.zeros(1, width, device=self.device))
            self.reset()
            return
        self.spatial = weights is not None and "ray_type.weight" in weights
        self.depth = False
        if self.spatial:
            features = checkpoint_features(weights)
            self.depth = features["depth"]
            self.model = SpatialActorCritic(self.observation_space, self.action_space, **features)
        else:
            self.telemetry = TelemetryEncoder(self.observation_space)
            self.model = RecurrentActorCritic(self.telemetry.size, self.action_space)
        self.model.to(self.device)
        if weights is not None:
            self.model.load_state_dict(weights)
        self.model.eval()
        if self.spatial:
            with torch.inference_mode():
                # Initialize device kernels before timing the first actual observation.
                width = policy_width(**features)
                self.model(torch.zeros(1, width, device=self.device))
        self.reset()

    def reset(self) -> None:
        # None initializes the recurrent state and, in v1, the spatial grid and previous scan.
        self.state = None
        self.prev_action = None
        self.prev_used = False
        if self.moe is not None:
            self.history = self.moe.history()
            return
        self.categorical = self.spatial and self.model.categorical
        history = self.spatial and self.model.actor_history is not None
        visits = self.spatial and self.model.visit_bias is not None
        self.history = (ActionHistory(action_history=history, visits=visits, categorical=self.categorical)
                        if history or visits or self.categorical else None)

    @torch.inference_mode()
    def policy_logits(self, observation: dict) -> torch.Tensor:
        if self.moe is not None:
            packed = pack_policy(observation, self.history, self.depth)
            telemetry = torch.from_numpy(packed).to(self.device)[None]
            expert_logs, self.state = self.moe.expert_log_probabilities(telemetry, self.state)
            logits, _ = self.moe.mixture(telemetry, expert_logs)
            return logits[0]
        packed = pack_policy(observation, self.history, self.depth) if self.spatial else self.telemetry(observation)
        telemetry = torch.from_numpy(packed).to(self.device)
        if self.spatial:
            logits, _, _, self.state = self.model(telemetry[None], self.state)
        else:
            logits, _, self.state = self.model(telemetry[None, None], self.state)
        return logits.reshape(-1)

    @torch.inference_mode()
    def act(self, observation: dict) -> np.ndarray:
        logits = self.policy_logits(observation)
        if self.categorical:
            prev_used = torch.as_tensor(self.prev_used, device=self.device)
            scores = logits if self.temperature == 0 else logits / self.temperature
            scores = mask_use(scores, prev_used)
            choice = scores.argmax() if self.temperature == 0 else torch.distributions.Categorical(logits=scores).sample()
            self.prev_action = self.history.action = int(choice.item())
            self.prev_used = self.prev_action in USE_ACTIONS
            return ACTION_TABLE[self.prev_action].copy()
        pressed = logits >= 0 if self.temperature == 0 else torch.bernoulli((logits / self.temperature).sigmoid())
        action = pressed.to(torch.int8).cpu().numpy()
        if self.history is not None:
            self.history.action = action.copy()
        return action
