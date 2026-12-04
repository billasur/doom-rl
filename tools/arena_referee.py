"""Score an arena round, isolate each team's export, and certify a single winner."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from championship import OUT, score
from championship_handoff import sha
from championship_metrics import aggregate, check_common_panels
from championship_teachers import _unlock_after_pickup
from arena_skill_evidence import save as save_skill_evidence
from arena_policy_source import snapshot
from arena_scoring import SELECTION_BASIS, checkpoint_ranking, score_panels, select_finalists, specialist_order, specialist_text, top_three_text
from cloud_common import fetch, identifier, load_environment, publish, relative, volume
from maps.gen_wads import TIERS
from remote_coord import provision
from v2_night import marker,read

TEAMS = ("A", "B", "C")
TEMPS = (.50, .70, .85)
START = {1: 1100, 2: 1200, 3: 1300}
OPEN = {1: "05:05", 2: "06:02", 3: "06:55"}
CUTOFF = {1: "05:12", 2: "06:10", 3: "07:08"}
ARENA = ROOT / "orchestrator/results/arena"


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def register(round_no, candidates, folder):
    field={c["team"] for c in candidates}
    allowed=set(TEAMS) | ({"L4","S1","CTRL"} if round_no==3 else set())
    if not set(TEAMS)<=field<=allowed:
        raise ValueError("Invalid arena entry classes")
    distilled=[c for c in candidates if c["team"]=="L4"]
    if any(c.get("family")!="distilled" for c in distilled) or len(distilled)>2:
        raise ValueError("Only the registered L4 distillation finalists can join the last round")
    if sum(c["team"]=="S1" for c in candidates)>3 or sum(c["team"]=="CTRL" for c in candidates)>2:
        raise ValueError("The championship has three Slot 1 and two control places")
    ids = [identifier(c["run_id"]) for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate run_id must be unique")
    cache = folder/"inputs"
    cache.mkdir(exist_ok=True)
    sources = {Path(c.get("code_root", ROOT)).resolve() for c in candidates}
    digests = {p: snapshot(p, cache) for p in sources}
    if round_no == 1 and len(set(digests.values())) != 1:
        raise ValueError("Round 1 requires identical inference source across teams")

    def download(path):
        local = cache / (hashlib.sha256(path.encode()).hexdigest() + ".pt")
        fetch(relative(path), local)
        return path, (local.name, sha(local))

    with ThreadPoolExecutor(12) as pool:
        weights = dict(pool.map(download, sorted({c["weights_path"] for c in candidates})))
    with volume().batch_upload(force=True) as batch:
        for digest in set(digests.values()):
            batch.put_file(cache/f"{digest}.tar.gz", f"arena/policies/{digest}.tar.gz")
    records = []
    for c in candidates:
        digest = digests[Path(c.get("code_root", ROOT)).resolve()]
        filename, weight_hash = weights[c["weights_path"]]
        origin=c.get("source_round",round_no) if c["team"]=="CTRL" else round_no
        if c["team"]=="CTRL":
            if digest!=c.get("policy_digest") or weight_hash!=c.get("weights_sha256"):
                raise ValueError(f"Historical control changed after certification: {c['run_id']}")
            fields=("export_sha256","archive_sha256","artifacts_path","volume_artifacts","local_exit_code",
                    "daytona_exit_code","local_p99_ms","daytona_p99_ms","certification_role","temperature")
            previous={k:c[k] for k in fields if k in c}
            c={k:v for k,v in c.items() if k not in fields}
            c["source_certificate"]=previous
        records.append(dict(c, source_round=origin, arena_round=round_no, code_root=str(Path(c.get("code_root", ROOT)).resolve()),
                            policy_digest=digest, weights_sha256=weight_hash, cached_weights=filename))
    write_json(folder/"scored_candidates.json", records)
    return records


def score_frozen(group,choices,repeats,start,deadline,temperatures=TEMPS):
    policies=[dict(path=f"arena/policies/{c['policy_digest']}.tar.gz",digest=c["policy_digest"],
                   weight_sha256=c["weights_sha256"]) for c in choices]
    score(group,choices,repeats,temperatures,start,policy_artifacts=policies,expires_at=deadline)


def preliminary(choices,group,folder):
    stage=folder/"preliminary"
    stage.mkdir(exist_ok=True)
    profile_path=stage/"profile.json"
    if profile_path.exists():
        profile=json.loads(profile_path.read_text())
    else:
        started=time.time()
        # Both observed 16,650-episode runs scored within 219 s including registration.
        # A late intake retains two paired seeds and all 37 maps, dropping the middle screen temperature.
        lean=started>=marker("06:56:15")
        profile=dict(started_at=started,lean=lean,temperatures=(.50,.85) if lean else TEMPS)
        write_json(profile_path,profile)
    temperatures=tuple(profile["temperatures"])
    group+=("_prelim_lean" if profile["lean"] else "_prelim")
    repeats,start=2,1280
    write_json(stage/"scored_candidates.json",choices)
    score_frozen(group,choices,repeats,start,marker("07:01"),temperatures)
    episodes=OUT/(group+"_episodes.jsonl")
    with episodes.open() as stream:
        raw=[json.loads(line) for line in stream]
    check_common_panels(choices,raw,repeats,temperatures,start)
    scores=score_panels(choices,raw,repeats,temperatures)
    del raw
    finalists,admitted=select_finalists(choices,scores)
    core_ids=[r["run_id"] for r in finalists]
    if (folder/"control3_registration.json").is_file():
        # Retain every requested GPU comparator for the paired ten-seed control table.
        for row in choices:
            if row["team"] in ("S1","L4") and row["run_id"] not in admitted:
                finalists.append(row)
                admitted[row["run_id"]]=[dict(reason="Control 3 paired GPU comparison")]
    write_json(stage/"composite_panel.json",dict(selection_basis=SELECTION_BASIS,ranking=scores))
    _,counts=save_skill_evidence(3,choices,episodes,[],repeats,temperatures,stage,scores)
    result=dict(repeats=repeats,repeat_start=start,temperatures=temperatures,entrants=len(choices),group=group,
                profile=profile,scored_at=time.time(),
                episodes_path=str(episodes),candidate_order=str(stage/"scored_candidates.json"),
                counts=counts,finalists=admitted,selected_finalists=core_ids,
                supplemental_control3_comparators=[r["run_id"] for r in finalists if r["run_id"] not in core_ids],
                full_panel_path=str(stage/"composite_panel.json"))
    write_json(stage/"selection.json",result)
    write_json(folder/"scored_candidates.json",finalists)
    return finalists,result


def continuations(candidates,folder):
    receipt=folder/"continuations.json"
    if not receipt.exists():return candidates
    updates=json.loads(receipt.read_text())
    def resolve(c):
        new=updates.get(c["run_id"])
        if not isinstance(new,dict) or not isinstance(new.get("step"),int) or new["step"]<=c["step"]:
            return c
        perf=c["run_id"]+"_perf"
        prefix=f"arena/team_{c['team'].lower()}/round_1/{perf}/training"
        best=new.get("best",False)
        if (not isinstance(best,bool) or new.get("state_path")!=prefix+"/state.pt"
                or new.get("weights_path")!=prefix+("/best_weights.pt" if best else "/final_weights.pt")):
            return c
        summary=read(prefix+"/train_summary.json") or {}
        if (summary.get("status")=="failed" or summary.get("run_id") not in (c["run_id"],perf)
                or summary.get("best_eval_step" if best else "global_step")!=new["step"]):
            return c
        return dict(c,step=new["step"],state_path=new["state_path"],weights_path=new["weights_path"],
                    best=best,mini=summary.get("best_eval_score"))
    with ThreadPoolExecutor(10) as pool:
        return list(pool.map(resolve,candidates))


def audit(choices, episode_path, repeats, start):
    with episode_path.open() as episodes:
        rows = [json.loads(line) for line in episodes]
    check_common_panels(choices,rows,repeats,TEMPS,start)
    panels = defaultdict(list)
    for row in rows:
        panels[int(row["checkpoint"]),row["temperature"]].append(row)
    ranking = []
    for i, c in enumerate(choices):
        # aggregate expects local candidate index zero.
        rows = [dict(r, checkpoint="0") for t in TEMPS for r in panels[i,t]]
        item = aggregate([c], rows, repeats, TEMPS)["ranking"][0]
        chosen = panels[i, item["temperature"]]
        per_map = defaultdict(list)
        proofs = []
        held_out = {p.name for p in (ROOT/"maps/eval"/TIERS[2]).glob("*.wad")}
        for row in chosen:
            if row["suite"] == "real":
                per_map[row["wad"]+"/"+row["map"]].append(row["competition_proxy"])
            if (row["tier"] == TIERS[2] and row["wad"] in held_out and row["keys_picked"] > 0
                    and row["locked_opened"] > 0 and _unlock_after_pickup(row)):
                proofs.append({k:row[k] for k in ("wad","map","repeat","seed","keys_picked","locked_opened")}
                              | {"events":[e for e in row["events"] if e["event"] in ("key_pickup","unlock")]})
        item.update(real_per_map={k:sum(v)/len(v) for k,v in sorted(per_map.items())}, wildcard_evidence=proofs)
        ranking.append(item)
    return sorted(ranking, key=lambda r:(-r["real_sum"], -r["obsidian_mean"], r["run_id"]))


def measure(log, text, status, linux):
    log.write_text(text)
    timings = re.findall(r"p99 ([\d.]+) ms", text)
    if status or not timings or (linux and "agent pinned to 1 CPU" not in text):
        raise ValueError(f"Validator failed, see {log}")
    result = max(map(float,timings))
    if linux and result >= 4:
        raise ValueError(f"Daytona p99 {result} ms exceeds gate, see {log}")
    return result


def certify(row, folder, sandbox, *, dest=None, volume_dest=None):
    cache = folder/"inputs"
    dest = folder/row["team"] if dest is None else dest
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="doom-arena-") as tmp:
        root = Path(tmp)/"repo"
        root.mkdir()
        with tarfile.open(cache/f"{row['policy_digest']}.tar.gz") as arc:
            arc.extractall(root,filter="data")
        for name in ("validate.py","docker/requirements.lock","maps/two_rooms.wad"):
            (root/name).parent.mkdir(exist_ok=True)
            shutil.copy2(ROOT/name, root/name)
        original = cache/row["cached_weights"]
        if sha(original) != row["weights_sha256"]:
            raise ValueError("Frozen checkpoint digest mismatch")
        weights = torch.load(original, map_location="cpu", weights_only=True)
        weights = {k:v.cpu() for k,v in weights.items()}
        weights["_policy_temperature"] = torch.tensor(row["temperature"], dtype=torch.float64)
        exported = root/"submission/v2_weights.pt"
        torch.save(weights, exported)
        archive = Path(tmp)/"team.tar.gz"
        with tarfile.open(archive,"w:gz") as tar:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    tar.add(file, arcname=file.relative_to(root),recursive=False)
        digest = sha(archive)
        remote = f"/tmp/doom-arena-{row['team']}-{uuid4().hex}"
        sandbox.fs.upload_file(str(archive), remote+".tar.gz")
        command = (f"mkdir {remote} && tar -xzf {remote}.tar.gz -C {remote} && cd {remote} && "
                   "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python validate.py --device cpu")
        remote_result = sandbox.process.exec(command, timeout=120)
        linux = measure(dest/"validate_daytona.log",remote_result.result,remote_result.exit_code,True)
        local = subprocess.run([sys.executable,"validate.py","--device","cpu"],cwd=root,
                               capture_output=True,text=True,timeout=120)
        mac = measure(dest/"validate_local.log",local.stdout+local.stderr,local.returncode,False)
        for name in ("submission","models"):
            if (root/name).exists():
                if (dest/name).exists():
                    shutil.rmtree(dest/name)
                shutil.copytree(root/name,dest/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        shutil.copy2(archive,dest/"export.tar.gz")
        row.update(daytona_p99_ms=linux,local_p99_ms=mac,local_exit_code=local.returncode,
                   daytona_exit_code=remote_result.exit_code,export_sha256=sha(exported),archive_sha256=digest,
                   artifacts_path=str(dest), volume_artifacts=volume_dest or f"arena/team_{row['team'].lower()}/{folder.name}")
        return row


def scoreboard(round_no, nominees, winner, wildcard, telemetry, standings, fusion=None, ranking=None):
    fusion=fusion or {}
    if round_no==1:
        header=f"Arena round 1 | champion {winner['team']} {winner['run_id']}"
    else:
        header=(f"Arena round {round_no} | user composite proxy {winner['composite_score']:.2f} | "
                f"champion {winner['team']} {winner['run_id']} @ {winner['temperature']:.2f}")
    if round_no==2 and fusion:
        header+=(f" | R3 parents Keycard {fusion['keycard']['run_id']} @ {fusion['keycard']['temperature']:.2f}"
                 f" and Real+Combat {fusion['real_combat']['run_id']} @ {fusion['real_combat']['temperature']:.2f}")
    if fusion.get("distilled"):
        best=fusion["distilled"]
        header+=f" | best L4 {best['run_id']} @ {best['temperature']:.2f} proxy {best['composite_score']:.2f}"
    if round_no==3 and "unified" in fusion:
        united=fusion["unified"]
        header+=((f" | unified {united['run_id']}@{united['temperature']:.2f} sum13 {united['real_sum']:.2f}"
                  f" ordered T3 {united['postkey_unlock_episodes']}/{united['t3_episodes']}") if united
                 else " | unified none meeting sum13 ≥580 and ordered T3 ≥25%")
    if fusion and ranking:
        header+=" | "+top_three_text(ranking)
    roles=specialist_text(fusion) if fusion else {}
    header+=(" | eligible wildcard " if round_no==2 else " | wildcard ")+(wildcard["run_id"] if wildcard else "none")
    lines=[header]
    for r in nominees:
        fire = r["attack_rate_when_enemy_visible"]
        totals = standings[r["team"]]
        composite=f"proxy {r['composite_score']:.2f} | " if "composite_score" in r else ""
        lines.append(f"{r['team']} {r['run_id']} t={r['temperature']:.2f} | {composite}real mean {r['real_mean']:.2f} "
                     f"sum13 {r['real_sum']:.2f} exits/deaths {r['real_exits']}/{r['real_deaths']} | "
                     f"T1–T4 exits {'/'.join(map(str,r['tier_exits']))} T3 keys/unlocks {r['t3_keys']}/{r['t3_unlocks']} "
                     f"| OBS {r['obsidian_mean']:.2f} visible fire {format(fire,'.1%') if fire is not None else 'n/a'} "
                     f"| Daytona p99 {r['daytona_p99_ms']:.1f} ms | points {totals['points']} wildcards {totals['verified_wildcards']}")
        for role,label in roles.items():
            if fusion[role]["team"]==r["team"]:
                lines[-1]+=" | "+label
    boxes = telemetry.get("active_boxes",{})
    credits = telemetry.get("modal_credits_usd")
    lines.append("E2B active " + " ".join(f"{t}={boxes.get(t,'unknown')}" for t in TEAMS)
                 + f" at {telemetry.get('observed_at','unknown')} | Modal credit "
                 + (f"${credits:.2f}" if credits is not None else "unknown")
                 + f" ({telemetry.get('credit_source','unavailable')})")
    for role,label in roles.items():
        if fusion[role]["team"] not in TEAMS:
            lines[-1]+=" | "+label
    return "\n".join(lines)+"\n"


def run(args):
    n = args.round
    folder = ARENA/f"round_{n}"
    folder.mkdir(parents=True,exist_ok=True)
    candidates = json.loads(args.candidates.read_text())
    repeats = 10 if n == 3 else 5
    if args.resume_score:
        choices = json.loads((folder/"scored_candidates.json").read_text())
        registration=json.loads((folder/"registration.json").read_text())
        group=registration["score_group"]
        if registration["requested"]!=candidates:
            raise ValueError("Requested candidates differ from the scored panel")
    else:
        if (folder/"decision.json").exists():
            raise ValueError("Round already decided")
        while (remaining:=marker(OPEN[n])-time.time())>0:
            time.sleep(min(remaining,45))
        if time.time()>marker(CUTOFF[n])-120:
            raise TimeoutError("Round evaluation window closed")
        started=time.time()
        requested=candidates
        if n==1:candidates=continuations(candidates,folder)
        group = f"arena_faceoff_{n}_" + hashlib.sha256(json.dumps(candidates,sort_keys=True).encode()).hexdigest()[:12]
        choices = register(n,candidates,folder)
        registration=dict(requested=requested,score_group=group,started_at=started)
        if n==3 and (folder/"control3_registration.json").is_file():
            registration["external_control"]=json.loads((folder/"control3_registration.json").read_text())
        write_json(folder/"registration.json",registration)
        if n==3 and len(choices)>8:
            choices,registration["preliminary"]=preliminary(choices,group,folder)
            write_json(folder/"registration.json",registration)
        score_frozen(group,choices,repeats,START[n],marker(CUTOFF[n]))
        registration["scored_at"]=time.time()
        write_json(folder/"registration.json",registration)
    episodes = OUT/(group+"_episodes.jsonl")
    if n==1:
        ranking=audit(choices,episodes,repeats,START[n])
        all_scores=ranking
    else:
        with episodes.open() as stream:
            raw=[json.loads(line) for line in stream]
        check_common_panels(choices,raw,repeats,TEMPS,START[n])
        all_scores=score_panels(choices,raw,repeats,TEMPS)
        del raw
        ranking=checkpoint_ranking(all_scores)
        write_json(folder/"composite_panel.json",dict(selection_basis=SELECTION_BASIS,ranking=all_scores))
    write_json(folder/"ranking.json",ranking)
    uploader=ThreadPoolExecutor(1)
    upload_episodes=uploader.submit(publish,episodes,f"arena/round_{n}/episodes.jsonl")
    sandbox=provision()
    failures=[]
    certified={}
    failed=set()

    def pick(ordered,role,team=None):
        for row in ordered:
            identity=(row["run_id"],row["temperature"])
            if identity in failed:
                continue
            if identity in certified:
                return certified[identity]
            suffix=f"{row['run_id']}_t{round(100*row['temperature']):03d}"
            dest=folder/team if team else folder/"specialists"/suffix
            prefix=f"arena/team_{team.lower()}/round_{n}" if team else f"arena/round_{n}/specialists/{suffix}"
            try:
                accepted=certify(row,folder,sandbox,dest=dest,volume_dest=prefix)
            except ValueError as error:
                failed.add(identity)
                failures.append(dict(role=role,run_id=row["run_id"],temperature=row["temperature"],error=str(error)))
                for log in dest.glob("validate_*.log"):
                    log.rename(log.with_name(suffix+"_"+log.name))
                write_json(folder/"validation_failures.json",failures)
                continue
            accepted["certification_role"]=role
            certified[identity]=accepted
            write_json(dest/"certification.json",accepted)
            return accepted
        raise RuntimeError(f"No certified export for {role}")

    nominees=[pick((r for r in all_scores if r["team"]==t),"team "+t,t) for t in TEAMS]
    fusion={}
    if n>=2:
        for role in ("real","combat","real_combat"):
            fusion[role]=pick(specialist_order(all_scores,role),role)
        key_order=specialist_order(all_scores,"keycard")
        if n==2:
            # Six or more of fifteen held-out episodes satisfy the 35 percent gate.
            threshold=[r for r in key_order if r["postkey_unlock_rate"]>=.35]
            try:
                key=pick(threshold,"keycard")
            except RuntimeError:
                path=ARENA/"round_1/specialists/arena_b_r1_09_t085/certification.json"
                key=json.loads(path.read_text())
                if (key["temperature"]!=.85 or key["local_exit_code"] or key["daytona_exit_code"]
                        or key["daytona_p99_ms"]>=4 or key["export_sha256"]!=sha(path.parent/"submission/v2_weights.pt")):
                    raise ValueError("R1 keycard fallback certification mismatch")
                key=dict(key,selection_reason="R2 had no certified 35% ordered-unlock policy; R1 B09 fallback")
            fusion["keycard"]=key
        else:
            fusion["keycard"]=pick(key_order,"keycard")
        if n==3 and any(r["team"]=="L4" for r in all_scores):
            fusion["distilled"]=pick(specialist_order(all_scores,"distilled"),"distilled")
        if n==3 and any(r["team"]=="S1" for r in all_scores):
            fusion["slot1"]=pick((r for r in all_scores if r["team"]=="S1"),"Slot 1")
        if n==3:
            compliant=[r for r in all_scores if r["real_sum"]>=580 and r["postkey_unlock_rate"]>=.25]
            try:
                fusion["unified"]=pick(compliant,"unified") if compliant else None
            except RuntimeError:
                fusion["unified"]=None
    valid={(r["run_id"],r["temperature"]) for r in nominees}
    if n==3:
        overall=pick(all_scores,"overall composite")
        valid.add((overall["run_id"],overall["temperature"]))
        valid.update((r["run_id"],r["temperature"]) for r in fusion.values() if r is not None)
    if "distilled" in fusion:
        valid.add((fusion["distilled"]["run_id"],fusion["distilled"]["temperature"]))
    order=[r for r in all_scores if (r["run_id"],r["temperature"]) in valid]
    winner=order[0]
    winner_policy=(winner["weights_sha256"],winner["policy_digest"])
    wildcard=max((r for r in order[1:] if r["team"] in TEAMS and r["wildcard_evidence"]
                  and (r["weights_sha256"],r["policy_digest"])!=winner_policy),
                 key=lambda r:(len(r["wildcard_evidence"]),r["real_sum"]),default=None)
    evidence_path,evidence_counts=save_skill_evidence(n,choices,episodes,list(certified.values()),repeats,TEMPS,
                                                     folder,all_scores if n>=2 else None)
    telemetry = json.loads(args.telemetry.read_text()) if args.telemetry else {}
    try:
        from arena_schedule import telemetry as observe
        latest=observe()
        if latest["modal_credits_usd"] is None and telemetry.get("modal_credits_usd") is not None:
            latest.update(modal_credits_usd=telemetry["modal_credits_usd"],
                          credit_source=f"{telemetry['credit_source']} as of {telemetry['observed_at']}")
        telemetry=latest
    except Exception:
        pass
    promoted_wildcard=None if n==2 else wildcard
    report = dict(round=n, winner=winner, wildcard=promoted_wildcard, eligible_wildcard=wildcard,
                  next_parent_ids=list(dict.fromkeys(fusion[k]["run_id"] for k in ("keycard","real_combat"))) if n==2
                                  else [winner["run_id"]] + ([promoted_wildcard["run_id"]] if promoted_wildcard else []),
                  fusion=fusion,
                  temperature=winner["temperature"],
                  nominees=nominees, ranking=ranking, qualified_ranking=order, complete=True, repeats=repeats, failures=failures,
                  score_group=group, episodes_path=str(episodes), candidates_path=str(folder/"scored_candidates.json"),
                  episodes_volume_path=f"arena/round_{n}/episodes.jsonl",
                  candidates_volume_path=f"arena/round_{n}/scored_candidates.json",
                  skill_evidence=dict(path=str(evidence_path),volume_path=f"arena/round_{n}/skill_evidence.json",
                                     counts=evidence_counts),
                  ranking_basis=SELECTION_BASIS if n>=2 else "13-real-map sum, OBSIDIAN mean, stable run ID",telemetry=telemetry,
                  episodes=str(episodes), candidates=str(folder/"scored_candidates.json"))
    if n>=2:
        report["all_temperatures_path"]=str(folder/"composite_panel.json")
        report["all_temperatures_volume_path"]=f"arena/round_{n}/composite_panel.json"
        report["distilled_entries"]=sum(c["team"]=="L4" for c in choices)
        write_json(folder/"fusion.json",fusion)
    if "external_control" in registration:
        report["external_control"]=registration["external_control"]
    if "preliminary" in registration:
        report["preliminary"]=registration["preliminary"]
        report["field_count"]=registration["preliminary"]["entrants"]
        reasons=registration["preliminary"]["finalists"]
        extra=[name for name,items in reasons.items() if all(r["reason"]=="Control 3 paired GPU comparison" for r in items)]
        report["selected_finalists"]=[name for name in reasons if name not in extra]
        report["supplemental_control3_comparators"]=extra
        report["finalist_count"]=len(report["selected_finalists"])
        report["paired_comparator_count"]=len(extra)
        report["ten_seed_panel_count"]=len(choices)
    now=time.time()
    report["timing"]=dict(open_at=marker(OPEN[n]),cutoff=marker(CUTOFF[n]),started_at=registration["started_at"],
                          scored_at=registration.get("scored_at"),certified_at=now,certified_by_cutoff=now<=marker(CUTOFF[n]))
    if n==3:
        gate=marker("07:05")
        report["timing"].update(fork_gate=gate,scored_by_fork_gate=registration["scored_at"]<=gate)
    prior = json.loads((ARENA/f"round_{n-1}"/"decision.json").read_text()) if n>1 else {}
    totals = prior.get("standings",{})
    report["standings"] = {team: {
        "points": totals.get(team,{}).get("points",0) + int(team==winner["team"]),
        "verified_wildcards": totals.get(team,{}).get("verified_wildcards",0) + int(bool(wildcard and team==wildcard["team"]))
    } for team in TEAMS}
    report_path = folder/"decision.pending.json"
    board = scoreboard(n,nominees,winner,wildcard,telemetry,report["standings"],fusion,ranking)
    if "preliminary" in registration:
        classes=f"{report['finalist_count']} selected finalists"
        if report["paired_comparator_count"]:
            classes+=f" + {report['paired_comparator_count']} paired comparators"
        board=board.replace("Arena round 3 |",f"Arena round 3 | {report['field_count']} screened, {classes} on ten seeds |",1)
    report["scoreboard"]=board.splitlines()
    write_json(report_path,report)
    (folder/"scoreboard.txt").write_text(board)
    upload_episodes.result()
    uploader.shutdown()
    with volume().batch_upload(force=True) as batch:
        for filename in ("scored_candidates.json","ranking.json","registration.json"):
            batch.put_file(folder/filename,f"arena/round_{n}/{filename}")
        if "preliminary" in registration:
            for local in (folder/"preliminary").iterdir():
                if local.is_file():batch.put_file(local,f"arena/round_{n}/preliminary/{local.name}")
            batch.put_file(Path(registration["preliminary"]["episodes_path"]),f"arena/round_{n}/preliminary/episodes.jsonl")
        if n>=2:
            for filename in ("composite_panel.json","fusion.json"):
                batch.put_file(folder/filename,f"arena/round_{n}/{filename}")
        for local in (folder/"specialists").rglob("*"):
            if local.is_file():
                batch.put_file(local,f"arena/round_{n}/specialists/{local.relative_to(folder/'specialists')}")
        for team in TEAMS:
            for local in (folder/team).rglob("*"):
                if local.is_file():
                    batch.put_file(local, f"arena/team_{team.lower()}/round_{n}/{local.relative_to(folder/team)}")
        batch.put_file(report_path,f"arena/round_{n}/decision.json")
        batch.put_file(folder/"scoreboard.txt",f"arena/round_{n}/scoreboard.txt")
        batch.put_file(evidence_path,f"arena/round_{n}/skill_evidence.json")
    report_path.replace(folder/"decision.json")
    print(board,end="",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round",type=int,required=True,choices=(1,2,3))
    parser.add_argument("--candidates",type=Path,required=True)
    parser.add_argument("--telemetry",type=Path)
    parser.add_argument("--resume-score",action="store_true")
    load_environment()
    run(parser.parse_args())
