"""Compare keycard policies on matched layouts that vary the extra branch."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from doom_env.mapinfo import load_mapinfo
from doom_env.wad import map_lumps, read_wad
from eval.progression import sector_path
from maps.gen_wads import layout, textmap, write_wad

TIER = "tier3_keycard"
WINDOW = 2100
BLOCK = re.compile(r"(vertex|thing|sidedef|linedef)\s*\{([^}]+)\}")
FIELD = re.compile(r"(\w+)\s*=\s*([^;]+);")
POLICY = None
COACH = None


class ReflectedPolicy:
    """Evaluate the same neural policy through a left/right reflection of its API."""

    def __init__(self, policy):
        from doom_env.spaces import BUTTONS, ENTITY_FEATURES, NUM_RAYS, VITALS_INDEX

        self.policy = policy
        self.depth = policy.depth
        self.rays = -np.arange(NUM_RAYS) % NUM_RAYS
        self.entity_columns = [ENTITY_FEATURES.index(name) for name in ("sin_rel_angle", "rel_vel_right")]
        self.right_velocity = VITALS_INDEX["vel_right"]
        self.buttons = list(range(len(BUTTONS)))
        for left, right in (("MOVE_LEFT", "MOVE_RIGHT"), ("TURN_LEFT", "TURN_RIGHT")):
            a, b = BUTTONS.index(left), BUTTONS.index(right)
            self.buttons[a], self.buttons[b] = b, a

    def reset(self):
        self.policy.reset()

    def reflect_observation(self, observation):
        vitals = observation["vitals"].copy()
        vitals[self.right_velocity] *= -1
        entities = observation["visible_entities"]
        features = entities["features"].copy()
        features[..., self.entity_columns] *= -1
        return dict(observation, vitals=vitals, rgb=observation["rgb"][:, ::-1],
                    depth=observation["depth"][:, ::-1],
                    rays={name: data[self.rays] for name, data in observation["rays"].items()},
                    visible_entities=dict(entities, features=features))

    def act(self, observation):
        return self.policy.act(self.reflect_observation(observation))[self.buttons]


class AveragedReflectionPolicy(ReflectedPolicy):
    """Measure a single joint action distribution for both views of the same observation."""

    def __init__(self, policy):
        super().__init__(policy)
        from submission.cross_team_models.cross_gate import HOME_HISTORY, UNION
        from submission.cross_team_models.v1_spatial_net import pack_policy

        if policy.model.rgb_expert or policy.temperature <= 0:
            raise ValueError("Reflection averaging requires a sampled telemetry-only final gate")
        actions = {tuple(row): index for index, row in enumerate(UNION)}
        self.action_reflection = [actions[tuple(row[self.buttons])] for row in UNION]
        self.actions, self.history_columns, self.pack = UNION, HOME_HISTORY, pack_policy

    def reset(self):
        self.state = self.context = None
        self.histories = [self.policy.model.history(), self.policy.model.history()]
        self.previous = [0, 0]

    def act(self, observation):
        import torch

        model = self.policy.model
        views = observation, self.reflect_observation(observation)
        with torch.inference_mode():
            measurements = [np.concatenate((self.pack(view, history, True), [last]), dtype=np.float32)
                            for view, history, last in zip(views, self.histories, self.previous, strict=True)]
            packed = torch.from_numpy(np.stack(measurements)).to(self.policy.device)
            experts, self.state = model.expert_log_probabilities(packed, self.state)
            routes, _, self.context = model.gate_outputs(packed, self.context)
            action_temp = self.policy.temperature
            if model.mode == "hard":
                weights = (routes / self.policy.route_temperature).softmax(-1)
                logits = model.action_logits(experts, packed[:, None, :])
                distributions = (weights[..., None] * (logits / action_temp).softmax(-1)).sum(-2)
            else:
                mixed = ((routes / model.tau).softmax(-1)[..., None] * experts).sum(-2)
                distributions = (model.action_logits(mixed, packed) / action_temp).softmax(-1)
            mean = (distributions[0] + distributions[1, self.action_reflection]) * .5
            chosen = int(torch.multinomial(mean, 1).item())
        self.previous = [chosen, self.action_reflection[chosen]]
        for history, index in zip(self.histories, self.previous, strict=True):
            history.action = int(self.history_columns[index])
        return self.actions[chosen].copy()


class RoutingAudit:
    """Record the gate probabilities while leaving the policy's action sampling intact."""

    def __init__(self, policy):
        import torch
        from doom_env.sensors import RAY_LOCKED
        from doom_env.spaces import RAY_RANGE

        self.policy, self.depth = policy, policy.depth
        self.lock_type, self.ray_range = RAY_LOCKED, RAY_RANGE
        gate = policy.model.gate_outputs

        def record(packed, context=None):
            outputs = gate(packed, context)
            logits = outputs[0][0]
            if policy.model.mode == "hard" and policy.temperature == 0:
                probabilities = torch.nn.functional.one_hot(logits.argmax(), logits.numel())
            else:
                scale = policy.route_temperature if policy.model.mode == "hard" else policy.model.tau
                probabilities = (logits / scale).softmax(-1)
            self.trace.append(probabilities.tolist())
            return outputs

        policy.model.gate_outputs = record

    def reset(self):
        self.trace = []
        self.lock_ranges = []
        self.policy.reset()

    def act(self, observation):
        rays = observation["rays"]
        locked = rays["distance"][rays["hit_type"] == self.lock_type]
        self.lock_ranges.append(float(locked.min()) * self.ray_range if locked.size else np.inf)
        return self.policy.act(observation)

    def summarize(self, event):
        trace = np.asarray(self.trace)
        pickup = event.get("key_pickup", len(trace))
        unlock = event.get("unlock", len(trace))
        spans = {"before_pickup": slice(None, pickup), "after_pickup": slice(pickup, unlock), "after_unlock": slice(unlock, None)}
        report = {}
        for name, span in spans.items():
            rows = trace[span]
            if not len(rows):
                continue
            distances = np.asarray(self.lock_ranges[span])
            visible = np.flatnonzero(np.isfinite(distances))
            report[name] = dict(decisions=len(rows), mean_gate=rows.mean(axis=0).tolist(),
                                lock_visible_decisions=int(visible.size), lock_near_decisions=int((distances <= 96).sum()),
                                first_lock_seen=int(visible[0]) if visible.size else None)
        return report


class PersistentRoutingPolicy:
    """Measure whether keeping a neural routing choice reduces conflicting actions."""

    def __init__(self, policy, interval):
        from submission.cross_team_models.cross_gate import HOME_HISTORY, UNION
        from submission.cross_team_models.v1_spatial_net import pack_policy

        if policy.model.mode != "hard" or policy.model.rgb_expert:
            raise ValueError("Persistent routing requires a telemetry-only hard gate")
        self.policy, self.interval, self.depth = policy, interval, policy.depth
        self.actions, self.history_columns, self.pack = UNION, HOME_HISTORY, pack_policy

    def reset(self):
        self.policy.reset()
        self.remaining = 0

    def act(self, observation):
        import torch

        policy = self.policy
        model = policy.model
        with torch.inference_mode():
            base = self.pack(observation, policy.history, self.depth)
            packed = np.concatenate((base, [policy.previous]), dtype=np.float32)
            packed = torch.from_numpy(packed).to(policy.device)[None]
            experts, policy.state = model.expert_log_probabilities(packed, policy.state)
            routes, _, policy.context = model.gate_outputs(packed, policy.context)
            if self.remaining == 0:
                self.choice = (routes.argmax(-1) if policy.temperature == 0
                               else torch.multinomial((routes / policy.route_temperature).softmax(-1), 1).flatten())
                self.remaining = self.interval
            self.remaining -= 1
            logits = model.action_logits(experts[0, self.choice], packed)
            action = (logits.argmax(-1) if policy.temperature == 0
                      else torch.multinomial((logits / policy.temperature).softmax(-1), 1))
        policy.previous = int(action.item())
        policy.history.action = int(self.history_columns[policy.previous])
        return self.actions[policy.previous].copy()


def change_fields(body, changes, remove=()):
    fields = dict(FIELD.findall(body))
    fields.update(changes)
    for name in remove:
        fields.pop(name, None)
    return "\n    " + "\n    ".join(f"{name} = {value};" for name, value in fields.items()) + "\n"


def without_dead_end(text, source):
    geometry = load_mapinfo(source, "MAP01").lines
    neighbors = {}
    for front, back in zip(geometry.front, geometry.back):
        if back >= 0 and front != back:
            neighbors.setdefault(int(front), set()).add(int(back))
            neighbors.setdefault(int(back), set()).add(int(front))
    path = sector_path(neighbors, 1, {5})
    if len(path) < 2 or any(room in path for room in (0, 2, 3, 4)):
        raise ValueError(f"Expected a dead-end sixth room in {source}")
    side_sectors = []
    walls = set()

    def convert(match):
        kind, body = match.groups()
        fields = dict(FIELD.findall(body))
        if kind == "sidedef":
            side_sectors.append(int(fields["sector"]))
        if kind != "linedef" or "sideback" not in fields:
            return match[0]
        front = int(fields["sidefront"])
        back = int(fields["sideback"])
        if {side_sectors[front], side_sectors[back]} != {1, path[1]}:
            return match[0]
        # Preserve both sides so ViZDoom can still build the isolated sector geometry.
        walls.update((front, back))
        remove = {"special", "playeruse", "monsteruse", "repeatspecial"}
        remove.update(f"arg{index}" for index in range(5))
        return "linedef{" + change_fields(body, {"blocking": "true"}, remove) + "}"

    closed = BLOCK.sub(convert, text)
    if not walls:
        raise ValueError(f"No portal found from the junction into the dead end in {source}")
    side = -1

    def texture_wall(match):
        nonlocal side
        kind, body = match.groups()
        if kind == "sidedef":
            side += 1
            if side in walls:
                return "sidedef{" + change_fields(body, {"texturemiddle": '"STONE2"'}) + "}"
        return match[0]

    return BLOCK.sub(texture_wall, closed)


def mirror(text):
    def reflect(match):
        kind, body = match.groups()
        fields = dict(FIELD.findall(body))
        if kind in ("vertex", "thing"):
            changes = {"x": str(-int(fields["x"]))}
            if kind == "thing":
                changes["angle"] = str((180 - int(fields["angle"])) % 360)
        elif kind == "linedef":
            changes = {"v1": fields["v2"], "v2": fields["v1"]}
        else:
            return match[0]
        return kind + "{" + change_fields(body, changes) + "}"

    return BLOCK.sub(reflect, text)


def build_pairs(folder, first_seed, fresh_layouts, original, *, junction_start=False):
    folder.mkdir(parents=True, exist_ok=True)
    originals = []
    if original:
        wad = ROOT / "maps/eval" / TIER / "seed_90201.wad"
        originals.append((90201, map_lumps(read_wad(wad), "MAP01")["TEXTMAP"].decode("ascii")))
    seed = first_seed
    for _ in range(fresh_layouts):
        while len(layout(2, random.Random(seed))[0]) != 6:
            seed += 1
        originals.append((seed, textmap(2, seed, reverse_stage="junction" if junction_start else None)))
        seed += 1
    for seed, text in originals:
        open_wad = folder / f"{seed}_open.wad"
        write_wad(open_wad, text)
        closed = without_dead_end(text, open_wad)
        yield seed, "open", open_wad
        for variant, content in (("closed", closed), ("mirror_open", mirror(text)),
                                 ("mirror_closed", mirror(closed))):
            path = folder / f"{seed}_{variant}.wad"
            write_wad(path, content)
            yield seed, variant, path


def initialize(release, checkpoint, work, temperature, privileged_coach, inferred_student,
               reflect_policy=False, average_reflections=False, record_routing=False, routing_interval=None):
    global POLICY, COACH
    sys.path.insert(0, str(release))
    scratch = work / str(os.getpid())
    scratch.mkdir(exist_ok=True)
    os.chdir(scratch)
    from doom_env import action_space, observation_space

    if privileged_coach:
        import torch
        from models.v1_spatial_net import checkpoint_features
        from train.keycard_junction import PrivilegedJunctionPolicy

        torch.set_num_threads(1)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        options = checkpoint_features(weights)
        policy = PrivilegedJunctionPolicy(observation_space(), action_space(), **options,
                                         hint_size=weights["waypoint_policy.0.weight"].shape[1])
        policy.load_state_dict(weights)
        COACH = policy.eval(), options, temperature or .7
        return

    from submission.agent import DoomAgent

    POLICY = DoomAgent(observation_space(), action_space(), "cpu")
    if inferred_student:
        import torch
        from models.v1_spatial_net import checkpoint_features
        from train.keycard_junction import InferredJunctionPolicy

        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        features = checkpoint_features(weights)
        POLICY.model = InferredJunctionPolicy(POLICY.observation_space, POLICY.action_space, **features)
        POLICY.model.load_state_dict(weights)
        POLICY.model.eval()
        POLICY.spatial, POLICY.depth = True, features["depth"]
        POLICY.reset()
    elif checkpoint is not None:
        POLICY.load_checkpoint(checkpoint)
    if temperature is not None:
        POLICY.temperature = temperature
    if reflect_policy:
        POLICY = ReflectedPolicy(POLICY)
    elif average_reflections:
        POLICY = AveragedReflectionPolicy(POLICY)
    elif record_routing:
        POLICY = RoutingAudit(POLICY)
    elif routing_interval is not None:
        POLICY = PersistentRoutingPolicy(POLICY, routing_interval)


def evaluate_coach(job):
    import torch
    from models.v1_spatial_net import USE_ACTIONS, mask_use
    from train.keycard_junction import JunctionCurriculum

    map_seed, variant, wad, seed, _, ticks = job
    policy, options, temperature = COACH
    settings = {name: options[name] for name in ("action_history", "depth", "visits", "categorical")}
    env = JunctionCurriculum(((), (), (wad,), ()), (0, 0, 1, 0), ticks, junction_scale=1.0, **settings)
    row = dict(layout=map_seed, variant=variant, seed=seed, exit=False)
    torch.manual_seed(seed)
    try:
        observation, info = env.reset(seed=seed)
        state, last_action = None, 0
        with torch.inference_mode():
            for step in range(1, 1 + ticks):
                telemetry = torch.from_numpy(observation).unsqueeze(0)
                privileged = torch.from_numpy(info["privileged"]).unsqueeze(0)
                logits, _, _, state = policy(telemetry, state, privileged)
                logits = mask_use(logits, torch.tensor([last_action in USE_ACTIONS]))
                last_action = int(torch.multinomial((logits / temperature).softmax(-1), 1).item())
                observation, _, terminated, truncated, info = env.step(policy.action_table[last_action].numpy())
                if info["keys_picked"]:
                    row.setdefault("key_pickup", step)
                if info["locked_opened"]:
                    row.setdefault("unlock", step)
                if terminated or truncated:
                    row.update(steps=step, exit=bool(info["exit_reached"]))
                    return row
        raise RuntimeError("Training coach episode exceeded the engine timeout")
    finally:
        env.close()


def evaluate(job):
    if COACH is not None:
        return evaluate_coach(job)
    from eval.eval_suite import run_episode

    map_seed, variant, wad, seed, junction_start, ticks = job
    row, _, _ = run_episode(POLICY, wad, "MAP01", TIER, seed, ticks,
                            reverse_stage="junction" if junction_start else None)
    first = dict(layout=map_seed, variant=variant, seed=seed, steps=row["steps"], exit=row["exit"])
    if junction_start and row["keys_picked"]:
        first["key_pickup"] = 0
    for event in row["events"]:
        kind = event["event"]
        if kind in ("key_pickup", "branch_return", "unlock"):
            first.setdefault(kind, event["step"])
        elif kind == "lock_approach" and event["keys_held"]:
            first.setdefault("lock_with_key", event["step"])
        elif kind == "sector_transition" and event["sector"] == 5 and "key_pickup" in first:
            first.setdefault("dead_end_with_key", event["step"])
    if variant.endswith("closed") and "dead_end_with_key" in first:
        raise RuntimeError(f"Agent entered the sealed dead end in {wad}")
    if isinstance(POLICY, RoutingAudit):
        first["routing"] = POLICY.summarize(first)
    return first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--temperature", type=float)
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--privileged-coach", action="store_true", help="Evaluate a training-only waypoint coach")
    kind.add_argument("--inferred-student", action="store_true", help="Evaluate a student that predicts a waypoint")
    kind.add_argument("--reflect-policy", action="store_true", help="Mirror the observations and actions of the policy")
    kind.add_argument("--average-reflections", action="store_true", help="Average the two reflection views of a final gate")
    kind.add_argument("--record-routing", action="store_true", help="Record the final gate's phase-specific expert probabilities")
    kind.add_argument("--routing-interval", type=int, help="Resample the hard gate every N decisions")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=982100)
    parser.add_argument("--fresh-layouts", type=int, default=6)
    parser.add_argument("--original", action="store_true", help="Also include the three-layout suite's dead-end map")
    parser.add_argument("--open-only", action="store_true", help="Screen a checkpoint with the dead end available")
    parser.add_argument("--junction-start", action="store_true", help="Diagnose a policy beginning with the key at the junction")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--episode-ticks", type=int, help="Override the episode duration for a diagnostic audit")
    args = parser.parse_args()
    if args.fresh_layouts < 0 or not (args.fresh_layouts or args.original) or min(args.repeats, args.workers) < 1:
        parser.error("Provide a layout, at least one repeat, and a positive worker count")
    if args.privileged_coach and (not args.checkpoint or args.temperature is not None and args.temperature <= 0):
        parser.error("Coach evaluation requires a checkpoint and a positive temperature")
    if args.inferred_student and not args.checkpoint:
        parser.error("Inferred-waypoint evaluation requires a checkpoint")
    if args.junction_start and (args.original or args.privileged_coach):
        parser.error("Junction starts require generated layouts and a standard evaluation policy")
    if args.episode_ticks is not None and args.episode_ticks < 1:
        parser.error("Episode duration must be positive")
    if args.routing_interval is not None and args.routing_interval < 1:
        parser.error("The routing interval must be positive")
    release = args.release.resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.parent / f"{output.stem}_workers"
    scratch.mkdir(exist_ok=True)
    pairs = list(build_pairs(output.parent / f"{output.stem}_maps", args.first_seed, args.fresh_layouts, args.original,
                             junction_start=args.junction_start))
    if args.open_only:
        pairs = [(seed, variant, path) for seed, variant, path in pairs if variant.endswith("open")]
    ticks = args.episode_ticks or (1120 if args.junction_start else WINDOW)
    jobs = [(layout_seed, variant, path, (1918349587 + repeat * 104729) % (2**32), args.junction_start, ticks)
            for layout_seed, variant, path in pairs for repeat in range(args.repeats)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=initialize,
                             initargs=(release, checkpoint, scratch, args.temperature,
                                       args.privileged_coach, args.inferred_student,
                                       args.reflect_policy, args.average_reflections, args.record_routing,
                                       args.routing_interval)) as pool:
        rows = list(pool.map(evaluate, jobs))
    counts = {}
    for row in rows:
        key = row["variant"] if row["layout"] != 90201 else f"90201_{row['variant']}"
        score = counts.setdefault(key, Counter())
        score["episodes"] += 1
        for name in ("key_pickup", "branch_return", "lock_with_key", "dead_end_with_key", "unlock"):
            score[name] += name in row
        score["exit"] += row["exit"]
    report = dict(summary=counts, episodes=rows, episode_ticks=ticks)
    if args.routing_interval is not None:
        report["routing_interval"] = args.routing_interval
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
