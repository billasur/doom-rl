"""Training-only, sector-aware progress toward the key, lock, and exit."""

from collections import defaultdict
from math import cos, dist, radians, sin, tau

import numpy as np
import torch
from torch import nn

from doom_env.sensors import RAY_DOOR, RAY_LOCKED, classify, ego_rotate
from doom_env.spaces import ENTITY_TYPES, RAY_RANGE

from eval.progression import sector_path
from models.v1_spatial_net import ENTITIES, RAYS, SpatialActorCritic
from train.train_v1 import CurriculumEnv

JUNCTION_STARTS = {None: 0, "branch": 1, "lock": 2, "room": 3, "junction": 4, "dead_end": 5}


def observable_coach_steps(observation, privileged, key_held):
    """Limit guidance to targets supported by the student's sensors."""
    entity_start = 2 * RAYS + 5 * ENTITIES
    entity_types = observation[..., entity_start:entity_start + ENTITIES]
    entity_mask = observation[..., entity_start + ENTITIES:entity_start + 2 * ENTITIES].bool()
    visible_key = ((entity_types == ENTITY_TYPES.index("key")) & entity_mask).any(-1)
    angles = torch.arange(RAYS, device=observation.device, dtype=torch.float32) * (tau / RAYS)
    bearings = torch.stack((angles.cos(), -angles.sin()))
    nearest_ray = (privileged[..., -4:-2].float() @ bearings).argmax(-1, keepdim=True)
    distance = observation[..., :RAYS].gather(-1, nearest_ray).squeeze(-1) * RAY_RANGE
    waypoint_range = privileged[..., -2] * 384
    clear_local_route = (waypoint_range > 0) & (waypoint_range < 384) & (distance >= waypoint_range - 32)
    return torch.where(key_held, clear_local_route, visible_key)


class JunctionCurriculum(CurriculumEnv):
    """Give dense PPO rewards without changing observations or action selection."""

    def __init__(self, *args, junction_scale, junction_reverse_penalty=0.0, junction_alignment=0.0,
                 junction_wrong_branch_penalty=0.0, junction_timing_bonus=0.0,
                 junction_exit_timing_bonus=0.0, junction_post_pickup_bonus=0.0,
                 junction_return_step_cost=0.0, junction_visible_lock_progress=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.junction_scale = junction_scale
        self.junction_reverse_penalty = junction_reverse_penalty
        self.junction_alignment = junction_alignment
        self.junction_wrong_branch_penalty = junction_wrong_branch_penalty
        self.junction_timing_bonus = junction_timing_bonus
        self.junction_exit_timing_bonus = junction_exit_timing_bonus
        self.junction_post_pickup_bonus = junction_post_pickup_bonus
        self.junction_return_step_cost = junction_return_step_cost
        self.junction_visible_lock_progress = junction_visible_lock_progress

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self.routes = {}
        self.progress = None
        self.lock_route = set()
        self.best_visible_lock_distance = 384.0
        reward_env = self.env.env
        self.key_pickup_tic = reward_env.previous["tic"] if info["keys_picked"] else None
        self.previous_sector = reward_env.last_objects[2]
        if self.tier == 2:
            geometry = reward_env.env.mapinfo.lines
            key = next((obj for obj in reward_env.env._game.get_state().objects
                        if classify(obj.name, obj.category) == "key"), None)
            if geometry is not None and len(reward_env.locked) == 1:
                lock = next(iter(reward_env.locked))
                neighbors, portals = defaultdict(set), defaultdict(list)
                for a, b, wall, p1, p2 in zip(geometry.front, geometry.back, geometry.impassable,
                                               geometry.p1, geometry.p2, strict=True):
                    if b < 0 or a == b or wall:
                        continue
                    a, b = int(a), int(b)
                    neighbors[a].add(b)
                    neighbors[b].add(a)
                    portals[frozenset((a, b))].append((p1 + p2) / 2)
                centers = {edge: tuple(sum(points) / len(points)) for edge, points in portals.items()}
                key_sector = int(key.sector_id) if key is not None else self.previous_sector
                self.lock_route = set(sector_path(neighbors, key_sector, {lock}))
                exits = set(reward_env.exits)
                exit_sectors = {int(back) for back, point in zip(geometry.back, (geometry.p1 + geometry.p2) / 2,
                                                               strict=True) if back >= 0 and tuple(point) in exits}
                exit_goals = {}
                for sector in exit_sectors:
                    borders = (geometry.front == sector) | (geometry.back == sector)
                    exit_goals[sector] = tuple(((geometry.p1[borders] + geometry.p2[borders]) / 2).mean(0))
                for source in neighbors:
                    if key is not None:
                        self.routes["key", source] = self.route(
                            neighbors, centers, source, int(key.sector_id), (key.position_x, key.position_y))
                    self.routes["lock", source] = self.route(neighbors, centers, source, lock)
                    exit_routes = [self.route(neighbors, centers, source, sector, point)
                                   for sector, point in exit_goals.items()]
                    self.routes["exit", source] = min((route for route in exit_routes if route is not None),
                                                      key=lambda route: route[1], default=None)
        goal = self.goal() if self.routes else None
        self.shaping(goal)
        self.junction_start = JUNCTION_STARTS.get(self.env.env.reverse_stage, 0)
        info["junction_start"] = self.junction_start
        return observation, self.add_hint(info, goal)

    @staticmethod
    def route(neighbors, centers, source, target, end=None):
        path = sector_path(neighbors, source, {target})
        points = [centers[frozenset((a, b))] for a, b in zip(path, path[1:])]
        if end is not None and path:
            points.append(end)
        if points:
            return points[0], sum(dist(a, b) for a, b in zip(points, points[1:]))

    def goal(self):
        env = self.env.env
        state = env.previous
        position = (state["x"], state["y"])
        sector = env.last_objects[2]
        if env.opened & env.locked and env.exits:
            phase = "exit"
            waypoint = self.routes.get((phase, sector))
            point, remaining = waypoint or (min(env.exits, key=lambda goal: dist(position, goal)), 0.0)
        else:
            phase = "lock" if state["keys"].any() else "key"
            waypoint = self.routes.get((phase, sector))
            if waypoint is None:
                return None
            point, remaining = waypoint
        return phase, position, point, remaining

    def add_hint(self, info, goal):
        if goal is not None:
            phase, position, point, _ = goal
            heading = radians(self.env.env.previous["angle"])
            forward, lateral = ego_rotate(point[0] - position[0], point[1] - position[1], heading)
            magnitude = max(dist(position, point), 1.0)
            info["privileged"][-4:] = (forward / magnitude, lateral / magnitude,
                                       min(magnitude / 384, 1.0),
                                       {"key": -1.0, "lock": 0.0, "exit": 1.0}[phase])
        elif self.routes:
            info["privileged"][-4:] = 0
        return info

    def shaping(self, goal):
        if goal is None:
            return 0.0
        phase, position, point, remaining = goal
        range_to_point = dist(position, point)
        distance = range_to_point + remaining
        alignment = 0.0
        if self.junction_alignment:
            angle = radians(self.env.env.previous["angle"])
            alignment = ((point[0] - position[0]) * cos(angle) + (point[1] - position[1]) * sin(angle)) / max(range_to_point, 48)
        if self.progress is None or self.progress[0] != phase:
            self.progress = (phase, distance, distance, alignment)
            return 0.0
        _, best, previous, previous_alignment = self.progress
        self.progress = (phase, min(distance, best), distance, alignment)
        gain = max(best - distance, 0.0)
        step_cost = 0.0
        if phase == "lock":
            if self.junction_return_step_cost:
                # Recovering from a detour is useful before the old distance record is beaten.
                gain = previous - distance
                step_cost = self.junction_return_step_cost
            else:
                gain -= self.junction_reverse_penalty * max(distance - previous, 0.0)
        return (self.junction_scale * gain / 512 - step_cost
                + self.junction_alignment * (.995 * alignment - previous_alignment))

    def step(self, action):
        reward_env = self.env.env
        if self.junction_timing_bonus or self.junction_post_pickup_bonus:
            had_key = reward_env.previous["keys"].any()
            had_unlock = bool(reward_env.opened & reward_env.locked)
        observation, reward, terminated, truncated, info = super().step(action)
        info["junction_start"] = self.junction_start
        if self.junction_post_pickup_bonus and self.routes:
            tic = reward_env.previous["tic"]
            if info["keys_picked"] and not had_key:
                self.key_pickup_tic = tic
            if info["locked_opened"] and not had_unlock and self.key_pickup_tic is not None:
                elapsed = tic - self.key_pickup_tic
                reward += self.junction_post_pickup_bonus * max(0.0, 1.0 - elapsed / 800)
        if (self.junction_exit_timing_bonus and self.routes and info["exit_reached"]
                and info["keys_picked"] and info["locked_opened"]):
            state = reward_env.previous
            remaining = max(0.0, 1.0 - state["tic"] / state["episode_ticks"])
            reward += self.junction_exit_timing_bonus * remaining
        if self.routes and not (terminated or truncated):
            if self.junction_timing_bonus:
                picked = info["keys_picked"] > 0 and not had_key
                unlocked = info["locked_opened"] > 0 and not had_unlock
                state = reward_env.previous
                remaining = max(0.0, 1.0 - state["tic"] / state["episode_ticks"])
                reward += self.junction_timing_bonus * (int(picked) + int(unlocked)) * remaining
            goal = self.goal()
            reward += self.shaping(goal)
            if self.junction_visible_lock_progress and info["keys_picked"] and not info["locked_opened"]:
                visible_lock = observation[RAYS:2 * RAYS] == RAY_LOCKED
                distance = float(observation[:RAYS][visible_lock].min(initial=1.0)) * RAY_RANGE
                previous = self.best_visible_lock_distance
                if distance < previous:
                    approach = (previous - distance) / 384.0
                    close = distance <= 96 < previous
                    reward += self.junction_visible_lock_progress * (approach + .25 * close)
                    self.best_visible_lock_distance = distance
            self.add_hint(info, goal)
            sector = reward_env.last_objects[2]
            if (self.junction_wrong_branch_penalty and info["keys_picked"] and not info["locked_opened"]
                    and self.previous_sector in self.lock_route and sector not in self.lock_route
                    and sector is not None):
                reward -= self.junction_wrong_branch_penalty
            self.previous_sector = sector
        return observation, reward, terminated, truncated, info


class PrivilegedJunctionPolicy(SpatialActorCritic):
    """A PPO teacher using waypoint hints during training and distillation."""

    def __init__(self, *args, hint_size=7, **kwargs):
        super().__init__(*args, **kwargs)
        self.hint_size = hint_size
        self.waypoint_policy = nn.Sequential(nn.Linear(hint_size, 64), nn.Tanh(), nn.Linear(64, self.actor.out_features))
        nn.init.zeros_(self.waypoint_policy[-1].weight)
        nn.init.zeros_(self.waypoint_policy[-1].bias)

    def hint_logits(self, telemetry, privileged):
        hint = privileged[..., -4:]
        if self.hint_size == 7:
            forward_type = telemetry[..., RAYS]
            front = torch.stack(((telemetry[..., 0] * 8).clamp(0, 1),
                                 forward_type == RAY_DOOR, forward_type == RAY_LOCKED), dim=-1)
            hint = torch.cat((hint, front), dim=-1)
        return self.waypoint_policy(hint)

    def forward(self, telemetry, state=None, privileged=None, predict_rays=False):
        logits, value, rays, following = super().forward(telemetry, state, privileged, predict_rays)
        return .35 * logits + self.hint_logits(telemetry, privileged), value, rays, following

    def sequence(self, telemetry, state, starts, privileged, *, predict_pose=False):
        logits, *rest = super().sequence(telemetry, state, starts, privileged, predict_pose=predict_pose)
        return (.35 * logits + self.hint_logits(telemetry, privileged), *rest)


class InferredJunctionPolicy(PrivilegedJunctionPolicy):
    """Use a recurrent waypoint prediction from the legal inputs to refine action logits."""

    def forward(self, telemetry, state=None, privileged=None, predict_rays=False):
        logits, value, prediction, following = SpatialActorCritic.forward(self, telemetry, state, privileged, True)
        inferred = 2 * prediction[..., :4] - 1
        logits = logits + .35 * self.hint_logits(telemetry, inferred)
        return logits, value, prediction if predict_rays else None, following

    def sequence(self, telemetry, state, starts, privileged, *, predict_pose=False):
        logits, values, predictions, *extra = SpatialActorCritic.sequence(
            self, telemetry, state, starts, privileged, predict_pose=predict_pose)
        inferred = 2 * predictions[..., :4] - 1
        return logits + .35 * self.hint_logits(telemetry, inferred), values, predictions, *extra
