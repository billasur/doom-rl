"""Audit keycard and combat outcomes for every scored arena policy and temperature."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from maps.gen_wads import TIERS


def ordered_unlock(row):
    pickup = next((e["step"] for e in row["events"] if e["event"]=="key_pickup"), None)
    if pickup is None or not row["keys_picked"] or not row["locked_opened"]:
        return None
    opened = next((e["step"] for e in row["events"] if e["event"]=="unlock" and pickup<e["step"]), None)
    if opened is None or opened>row["steps"]:
        return None
    exit_step = row["steps"] if row["exit"] and opened < row["steps"] else None
    return {"pickup_step":pickup,"unlock_step":opened,"exit_step":exit_step}


def combat_counts(rows):
    visible = sum(r["combat"]["enemy_visible_decisions"] for r in rows)
    attacks = sum(r["combat"]["attacks_with_enemy_visible"] for r in rows)
    return {"episodes":len(rows),"kills":sum(r["kills"] for r in rows),"deaths":sum(bool(r["dead"]) for r in rows),
            "exits":sum(bool(r["exit"]) for r in rows),"attacks_with_enemy_visible":attacks,
            "enemy_visible_decisions":visible,"attack_rate_when_enemy_visible":attacks/visible if visible else None}


def table(round_no, choices, episode_path, nominees, repeats, temperatures):
    grouped = defaultdict(list)
    content_hash = hashlib.sha256()
    holdouts = {p.name for p in (ROOT/"maps/eval"/TIERS[2]).glob("*.wad")}
    if len(holdouts)!=3:
        raise ValueError("Expected three held-out Tier 3 WADs")
    with episode_path.open("rb") as stream:
        for line in stream:
            content_hash.update(line)
            row=json.loads(line)
            proof=None
            if row["tier"]==TIERS[2]:
                if row["wad"] not in holdouts:
                    raise ValueError("Unexpected Tier 3 map")
                proof=ordered_unlock(row)
            # Only compact event evidence is needed for the aggregate tables.
            row.pop("events",None)
            if proof:
                proof.update({k:row[k] for k in ("wad","map","repeat","seed","keys_picked","locked_opened")})
            row["postkey_proof"]=proof
            grouped[row["checkpoint"],row["temperature"]].append(row)

    certified = {(n["run_id"],n["temperature"]):n for n in nominees}
    entries = []
    for i,c in enumerate(choices):
        for temp in temperatures:
            rows = grouped.pop((str(i),temp),[])
            outcomes = {(r["repeat"],r["tier"],r["wad"],r["map"],r["seed"]) for r in rows}
            if len(rows)!=37*repeats or len(outcomes)!=len(rows):
                raise ValueError(f"Missing or duplicate skill evidence for {c['run_id']} at {temp}")
            real = [r for r in rows if r["suite"]=="real"]
            t3 = [r for r in rows if r["tier"]==TIERS[2]]
            combat = [r for r in rows if r["tier"] in (TIERS[0],TIERS[3])]
            obsidian = [r for r in rows if r["tier"]=="obsidian"]
            if len(real)!=13*repeats or len(t3)!=3*repeats or len(obsidian)!=12*repeats:
                raise ValueError("Unexpected suite size in arena skill evidence")
            proofs = [r["postkey_proof"] for r in t3 if r["postkey_proof"]]
            proofs.sort(key=lambda p:(p["wad"],p["map"],p["repeat"]))
            completed = [p for p in proofs if p["exit_step"] is not None]
            unlock_maps = sorted({p["wad"]+"/"+p["map"] for p in proofs})
            exit_maps = sorted({p["wad"]+"/"+p["map"] for p in completed})
            certificate = certified.get((c["run_id"],temp))
            if certificate and (certificate["weights_sha256"]!=c["weights_sha256"]
                    or certificate["policy_digest"]!=c["policy_digest"] or certificate["daytona_exit_code"]!=0
                    or certificate["local_exit_code"]!=0 or certificate["daytona_p99_ms"]>=4):
                raise ValueError("Standalone certificate does not match the scored policy")
            real_sum=sum(r["competition_proxy"] for r in real)/repeats
            entries.append({
                "team":c["team"],"run_id":c["run_id"],"step":c["step"],"temperature":temp,
                "weights_path":c["weights_path"],"weights_sha256":c["weights_sha256"],"state_path":c["state_path"],
                "policy_digest":c["policy_digest"],"policy_volume_path":f"arena/policies/{c['policy_digest']}.tar.gz",
                "standalone_certified":bool(certificate),
                "certified_export_path":certificate["volume_artifacts"]+"/submission/v2_weights.pt" if certificate else None,
                "certification_role":certificate.get("certification_role","team nominee") if certificate else None,
                "real_sum":real_sum,"real_mean":real_sum/13,
                "obsidian_mean":sum(r["competition_proxy"] for r in obsidian)/len(obsidian),
                "real_combat":combat_counts(real),"tier1_tier4_combat":combat_counts(combat),"all_maps":combat_counts(rows),
                "holdout_t3_episodes":len(t3),"t3_key_episodes":sum(r["keys_picked"]>0 for r in t3),
                "t3_keys":sum(r["keys_picked"] for r in t3),"t3_unlocks":sum(r["locked_opened"] for r in t3),
                "postkey_unlock_episodes":len(proofs),"postkey_unlock_exit_episodes":len(completed),
                "postkey_unlock_maps":unlock_maps,"postkey_unlock_map_count":len(unlock_maps),
                "postkey_unlock_exit_maps":exit_maps,"postkey_unlock_exit_map_count":len(exit_maps),
                "ordered_t3_evidence":proofs,
            })
    if grouped:
        raise ValueError("Unregistered candidate or temperature in episode evidence")
    entries.sort(key=lambda r:(r["team"],r["run_id"],r["temperature"]))
    counts = {"scored_policies":len(choices),"candidate_temperatures":len(entries),
              "strict_postkey_unlock_episodes":sum(e["postkey_unlock_episodes"] for e in entries),
              "postkey_unlock_exit_episodes":sum(e["postkey_unlock_exit_episodes"] for e in entries),
              "distinct_checkpoint_ids_with_postkey_unlock":len({e["run_id"] for e in entries if e["postkey_unlock_episodes"]})}
    return {"round":round_no,"repeats":repeats,"temperatures":list(temperatures),"counts":counts,
            "episode_panel_sha256":content_hash.hexdigest(),"holdout_t3_wads":sorted(holdouts),
            "certification_basis":"Matching weight, inference source and evaluated temperature with both standalone validators passed",
            "ordered_event_basis":"Observed key pickup before an unlock in the same held-out episode, with exit measured at termination",
            "entries":entries}


def save(round_no,choices,episodes,nominees,repeats,temperatures,folder,scores=None):
    path=folder/"skill_evidence.json"
    evidence=table(round_no,choices,episodes,nominees,repeats,temperatures)
    if scores:
        by_policy={(r["run_id"],r["temperature"]):r for r in scores}
        for entry in evidence["entries"]:
            row=by_policy[entry["run_id"],entry["temperature"]]
            entry.update({k:row[k] for k in ("composite_score","component_sums","real_combat_kd",
                                            "real_combat_percentile_mean")})
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    return path,evidence["counts"]


if __name__=="__main__":
    from cloud_common import load_environment,publish
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round",type=int,choices=(1,2,3),required=True)
    args=parser.parse_args()
    folder=ROOT/f"orchestrator/results/arena/round_{args.round}"
    report=json.loads((folder/"decision.json").read_text())
    choices=json.loads(Path(report["candidates"]).read_text())
    if not report["complete"]:
        raise ValueError("Requires a certified round with complete matched scores")
    load_environment()
    certificates=list(report["nominees"])
    certificates.extend(json.loads(p.read_text()) for p in (folder/"specialists").glob("*/certification.json"))
    panel=folder/"composite_panel.json"
    scores=json.loads(panel.read_text())["ranking"] if panel.exists() else None
    path,counts=save(args.round,choices,Path(report["episodes"]),certificates,report["repeats"],(.50,.70,.85),folder,scores)
    publish(path,f"arena/round_{args.round}/skill_evidence.json")
    print(json.dumps(counts),flush=True)
