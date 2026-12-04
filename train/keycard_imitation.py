"""Fit the keycard student using successful coach routes or recovery labels on student rollouts."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from doom_env import action_space, observation_space
from doom_env.sensors import RAY_LOCKED
from doom_env.spaces import BUTTONS, ENTITY_FEATURES, MAX_ENTITIES, RAY_RANGE, VITALS_FIELDS, VITALS_INDEX
from models.v1_spatial_net import (
    ACTION_TABLE, DEPTH_COLUMNS, DEPTH_ROWS, DEPTH_SIZE, RAYS, TELEMETRY_SIZE,
    SpatialActorCritic, SpatialState, USE_ACTIONS, checkpoint_features, load_spatial_weights, mask_use,
)
from train.keycard_junction import JunctionCurriculum, PrivilegedJunctionPolicy, observable_coach_steps


@torch.inference_mode()
def collect_examples(coach, maps, options, seed, deadline, *, student=None, student_rollin=0.0,
                     recovery=False, dead_end_start=False, route_takeover=False, fit_lock_adapter=False,
                     student_route_adapter=False):
    settings = {name: options[name] for name in ("action_history", "depth", "visits", "categorical")}
    reverse = {"reverse_stage": "dead_end", "reverse_maps": {"dead_end": maps}} if dead_end_start else {}
    env = JunctionCurriculum(((), (), maps, ()), (0, 0, 1, 0), 2100, junction_scale=1.0, **settings, **reverse)
    demonstrations = []
    attempted_steps = attempts = student_steps = corrections = failed_routes = 0
    coach_route_steps = 0
    preserved_return_routes = 0
    teacher_weight = .25 if student_route_adapter else 1.0 if route_takeover else .35
    rng = np.random.default_rng(seed)
    try:
        while len(demonstrations) < 24 and time.monotonic() < deadline:
            observation, info = env.reset(seed=seed + attempts)
            attempts += 1
            state, student_state, previous = None, None, 0
            observations, actions, targets = [], [], []
            anchor_targets = []
            episode_corrections = 0
            while True:
                telemetry = torch.from_numpy(observation).unsqueeze(0)
                hint = torch.from_numpy(info["privileged"]).unsqueeze(0)
                logits, _, _, state = coach(telemetry, state, hint)
                previous_use = torch.tensor([previous in USE_ACTIONS])
                coach_probs = (mask_use(logits, previous_use) / .7).softmax(-1)
                observations.append(observation.copy())
                if recovery:
                    student_logits, _, _, student_state = student(telemetry, student_state)
                    masked = mask_use(student_logits, previous_use)
                    student_probs = masked.softmax(-1)
                    key_held = torch.as_tensor([bool(info["keys_picked"])])
                    lock_rays = telemetry[..., RAYS:2 * RAYS] == RAY_LOCKED
                    nearby_lock = (lock_rays & (telemetry[..., :RAYS] <= 96 / RAY_RANGE)).any()
                    returning = key_held.item() and not info["locked_opened"]
                    if fit_lock_adapter:
                        eligible = returning and lock_rays.any().item()
                    else:
                        eligible = (returning and (route_takeover or not nearby_lock.item())
                                    and observable_coach_steps(telemetry, hint, key_held).item())
                    target = student_probs.lerp(coach_probs, teacher_weight) if eligible else student_probs
                    targets.append(target[0].numpy())
                    if student_route_adapter:
                        anchor_targets.append(student_probs[0].numpy())
                    episode_corrections += int(eligible)
                    intervening = route_takeover and returning and not student_route_adapter
                    behavior = coach_probs if intervening else (masked / .5).softmax(-1)
                    action = int(torch.multinomial(behavior, 1).item())
                    actions.append(action)
                    coach_route_steps += int(intervening)
                    student_steps += int(not intervening)
                else:
                    action = int(torch.multinomial(coach_probs, 1).item())
                    actions.append(action)
                if student is not None and not recovery:
                    student_logits, _, _, student_state = student(telemetry, student_state)
                    if rng.random() < student_rollin:
                        masked = mask_use(student_logits, previous_use)
                        action = int(torch.multinomial((masked / .5).softmax(-1), 1).item())
                        student_steps += 1
                previous = action
                observation, _, terminated, truncated, info = env.step(coach.action_table[action].numpy())
                if terminated or truncated:
                    attempted_steps += len(actions)
                    cleared = info["exit_reached"] and info["keys_picked"] and info["locked_opened"]
                    recovered = recovery and episode_corrections and (
                        student_route_adapter or not route_takeover or info["locked_opened"])
                    if recovered or (not recovery and cleared):
                        preserved = student_route_adapter and info["locked_opened"]
                        demonstrations.append((np.stack(observations), np.asarray(actions),
                                               np.stack(anchor_targets if preserved else targets) if recovery else None))
                        preserved_return_routes += int(bool(preserved))
                        if not preserved:
                            corrections += episode_corrections
                        failed_routes += int(not cleared)
                    break
    finally:
        env.close()
    return demonstrations, dict(coach_decisions=attempted_steps, student_steps=student_steps, coach_route_steps=coach_route_steps,
                                correction_steps=corrections, failed_routes_retained=failed_routes,
                                preserved_return_routes=preserved_return_routes)


def reflect_examples(examples, *, depth):
    """Mirror complete categorical demonstrations, including the previous action."""
    buttons = list(range(len(BUTTONS)))
    for left, right in (("MOVE_LEFT", "MOVE_RIGHT"), ("TURN_LEFT", "TURN_RIGHT")):
        a, b = BUTTONS.index(left), BUTTONS.index(right)
        buttons[a], buttons[b] = b, a
    action_indices = {tuple(row): index for index, row in enumerate(ACTION_TABLE)}
    actions_reflected = np.asarray([action_indices[tuple(row[buttons])] for row in ACTION_TABLE])
    rays_reflected = -np.arange(RAYS) % RAYS
    entity_width = len(ENTITY_FEATURES)
    lateral = [ENTITY_FEATURES.index(name) for name in ("sin_rel_angle", "rel_vel_right")]
    velocity_column = TELEMETRY_SIZE - len(VITALS_FIELDS) + VITALS_INDEX["vel_right"]
    entity_end = 2 * RAYS + MAX_ENTITIES * entity_width
    action_end = TELEMETRY_SIZE + len(ACTION_TABLE)
    mirrored = []
    for observation, actions, targets in examples:
        reflected = observation.copy()
        reflected[:, :RAYS] = observation[:, rays_reflected]
        reflected[:, RAYS:2 * RAYS] = observation[:, RAYS + rays_reflected]
        entities = reflected[:, 2 * RAYS:entity_end].reshape(-1, MAX_ENTITIES, entity_width)
        entities[..., lateral] *= -1
        reflected[:, velocity_column] *= -1
        reflected[:, TELEMETRY_SIZE:action_end] = observation[:, TELEMETRY_SIZE + actions_reflected]
        if depth:
            strips = observation[:, -DEPTH_SIZE:].reshape(-1, DEPTH_ROWS, DEPTH_COLUMNS)
            reflected[:, -DEPTH_SIZE:] = strips[:, :, ::-1].reshape(-1, DEPTH_SIZE)
        mirrored.append((reflected, actions_reflected[actions],
                         targets[:, actions_reflected] if targets is not None else None))
    return mirrored


def train_examples(student, examples, deadline, seed, *, recovery=False, fit_lock_adapter=False):
    rate = .0004 if fit_lock_adapter else .00006 if recovery else .00018
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=rate, eps=1e-5)
    rng = np.random.default_rng(seed)
    updates = exposures = 0
    final_loss = None
    while time.monotonic() < deadline:
        order = rng.permutation(len(examples))
        for first in range(0, len(order), 6):
            paths = [examples[index] for index in order[first:first + 6]]
            lengths = torch.tensor([len(actions) for _, actions, _ in paths])
            horizon, width = int(lengths.max()), paths[0][0].shape[-1]
            observation = torch.zeros((horizon, len(paths), width))
            actions = torch.zeros((horizon, len(paths)), dtype=torch.long)
            soft_targets = torch.zeros(horizon, len(paths), len(ACTION_TABLE)) if recovery else None
            for index, (recorded, chosen, targets) in enumerate(paths):
                observation[:len(chosen), index] = torch.from_numpy(recorded)
                actions[:len(chosen), index] = torch.from_numpy(chosen)
                if recovery:
                    soft_targets[:len(chosen), index] = torch.from_numpy(targets)
            used = (actions == USE_ACTIONS[0]) | (actions == USE_ACTIONS[1])
            history = slice(TELEMETRY_SIZE + USE_ACTIONS[0], TELEMETRY_SIZE + USE_ACTIONS[1] + 1)
            previous_use = observation[..., history].bool().any(-1)
            state = student.initial_state(observation[0])
            for tick in range(0, horizon, 16):
                if time.monotonic() >= deadline:
                    return updates, exposures, final_loss
                last = min(tick + 16, horizon)
                predictions = []
                for frame in observation[tick:last]:
                    logits, _, _, state = student(frame, state)
                    predictions.append(logits)
                logits = mask_use(torch.stack(predictions), previous_use[tick:last])
                valid = torch.arange(tick, last)[:, None] < lengths
                if fit_lock_adapter:
                    batch = observation[tick:last]
                    visible_lock = (batch[..., RAYS:2 * RAYS] == RAY_LOCKED).any(-1)
                    held_key = batch[..., TELEMETRY_SIZE - 9:TELEMETRY_SIZE - 3].bool().any(-1)
                    valid &= visible_lock & held_key
                    if not valid.any():
                        continue
                if recovery:
                    loss = F.cross_entropy(logits[valid], soft_targets[tick:last][valid])
                else:
                    weights = 1 + 2 * used[tick:last][valid]
                    per_step = F.cross_entropy(logits[valid], actions[tick:last][valid], reduction="none")
                    loss = (per_step * weights).sum() / weights.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, .5)
                optimizer.step()
                state = SpatialState(*(tensor.detach() for tensor in state))
                updates += 1
                exposures += int(valid.sum())
                final_loss = float(loss.detach())
    return updates, exposures, final_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reflect-demonstrations", action="store_true")
    parser.add_argument("--student-rollin", type=float, default=0.0, help="Fraction of demonstration steps driven by the student")
    parser.add_argument("--collection-seconds", type=int, default=42)
    parser.add_argument("--fit-seconds", type=int, default=83)
    parser.add_argument("--recovery-imitation", action="store_true", help="Train from the student's own rollouts")
    parser.add_argument("--recovery-maps", type=Path, help="Also collect rollouts from prepared dead-end starts")
    parser.add_argument("--route-takeover", action="store_true", help="Let the coach demonstrate key-to-lock recovery on student routes")
    parser.add_argument("--fit-lock-adapter", action="store_true", help="Fit only the neural adapter for visible locked doors")
    parser.add_argument("--student-route-adapter", action="store_true",
                        help="Coach the adapter on failed student returns while preserving successful returns")
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    spaces = observation_space(), action_space()
    teacher_weights = torch.load(args.teacher, map_location="cpu", weights_only=True)
    teacher_options = checkpoint_features(teacher_weights)
    waypoint_layer = teacher_weights.get("waypoint_policy.0.weight")
    if waypoint_layer is None:
        coach = SpatialActorCritic(*spaces, **teacher_options)
    else:
        coach = PrivilegedJunctionPolicy(*spaces, **teacher_options, hint_size=waypoint_layer.shape[1])
    coach.load_state_dict(teacher_weights)
    coach.eval()
    payload = torch.load(args.parent, map_location="cpu", weights_only=True)
    weights = payload.get("model", payload)
    student_options = checkpoint_features(weights)
    if args.student_route_adapter and not args.fit_lock_adapter:
        parser.error("Student-route correction requires the lock adapter")
    if args.fit_lock_adapter:
        if not args.route_takeover or not args.recovery_imitation:
            parser.error("The lock adapter requires coach takeover during recovery imitation")
        student_options["lock_adapter"] = True
    student = SpatialActorCritic(*spaces, **student_options)
    load_spatial_weights(student, weights, allow_new=args.fit_lock_adapter)
    if args.fit_lock_adapter:
        student.requires_grad_(False)
        student.lock_adapter.requires_grad_(True)
    if not 0 <= args.student_rollin <= 1:
        parser.error("The student roll-in fraction needs to be between zero and one")
    if min(args.collection_seconds, args.fit_seconds) < 1:
        parser.error("Collection and fitting durations must be positive")
    encoding_fields = ("categorical", "depth", "action_history", "visits")
    matched_encoding = all(teacher_options[key] == student_options[key] for key in encoding_fields)
    if args.recovery_imitation and (waypoint_layer is None or not student_options["categorical"] or not matched_encoding):
        parser.error("Recovery imitation needs a waypoint coach with the student's observation encoding")
    if (args.recovery_maps is not None or args.route_takeover) and not args.recovery_imitation:
        parser.error("Recovery maps and coach takeover require recovery imitation")
    maps = tuple(sorted(args.maps.glob("*.wad")))
    if not maps:
        raise ValueError("No keycard training maps for demonstrations")
    recovery_maps = tuple(sorted(args.recovery_maps.glob("*.wad"))) if args.recovery_maps else ()
    if args.recovery_maps and not recovery_maps:
        parser.error("No dead-end WADs found in the recovery maps directory")
    first_budget = args.collection_seconds * .60 if recovery_maps else args.collection_seconds
    examples, collection = collect_examples(
        coach, maps, teacher_options, args.seed, started + first_budget,
        student=student.eval() if args.student_rollin or args.recovery_imitation else None,
        student_rollin=args.student_rollin, recovery=args.recovery_imitation, route_takeover=args.route_takeover,
        fit_lock_adapter=args.fit_lock_adapter, student_route_adapter=args.student_route_adapter,
    )
    if recovery_maps:
        drills, counts = collect_examples(coach, recovery_maps, teacher_options, args.seed + 1733,
                                          started + args.collection_seconds, student=student,
                                          recovery=True, dead_end_start=True, route_takeover=args.route_takeover,
                                          fit_lock_adapter=args.fit_lock_adapter, student_route_adapter=args.student_route_adapter)
        examples += drills
        collection = {key: count + counts[key] for key, count in collection.items()}
    if len(examples) < 8:
        raise RuntimeError(f"Only {len(examples)} complete coach demonstrations were collected")
    original_count = len(examples)
    if args.reflect_demonstrations:
        if not teacher_options["categorical"]:
            raise ValueError("Reflected demonstrations require categorical policy observations")
        examples += reflect_examples(examples, depth=teacher_options["depth"])
    student.train()
    updates, exposures, loss = train_examples(student, examples, started + args.collection_seconds + args.fit_seconds,
                                              args.seed, recovery=args.recovery_imitation,
                                              fit_lock_adapter=args.fit_lock_adapter)
    if not updates or not np.isfinite(loss):
        raise RuntimeError("Demonstration warm-start did not produce a finite update")
    weights = {name: tensor.cpu() for name, tensor in student.state_dict().items()}
    if "model" in payload:
        payload.update(model=weights, optimizer=None, best_model=None, best_optimizer=None, best_eval_score=None,
                       best_eval_step=None, best_eval_protocol=None)
    else:
        payload = weights
    torch.save(payload, args.output)
    summary = dict(demonstrations=original_count, reflected_demonstrations=len(examples) - original_count,
                   **collection, waypoint_coach=waypoint_layer is not None,
                   imitation_examples=exposures, imitation_updates=updates, final_loss=loss)
    args.summary.write_text(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
