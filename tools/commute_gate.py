"""Choose the offline training branch from one paired ten-seed policy-temperature row."""
from datetime import datetime, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def select_fork(report):
    when = report["timing"]["scored_at"]
    cutoff = datetime.combine(datetime.fromtimestamp(when, IST).date(), time(7,5), IST).timestamp()
    cross=report.get("cross_team_gate",{})
    if cross.get("authorized"):
        return dict(mode="fusion_moe",cross_team=True,control=cross["control"],certificate=cross["certificate"],
                    subsets=cross["meaningful_subsets"],scored_at=when,cutoff=cutoff)
    row = report.get("fusion",{}).get("unified")
    passed = bool(report["complete"] and report["repeats"]==10 and when<=cutoff and row
                  and row.get("t3_episodes")==30 and row["real_sum"]>=580
                  and row["postkey_unlock_episodes"]/30>=.25
                  and row["local_exit_code"]==row["daytona_exit_code"]==0)
    return dict(mode="polish" if passed else "fusion_moe", parent=row if passed else None,
                scored_at=when, cutoff=cutoff, real_min=580, ordered_unlock_min=.25,
                basis="Single certified policy and temperature over 13 real maps and 30 held-out T3 episodes")


def polish_settings():
    return dict(
        fusion_episode_mix={"obsidian":.45,"freedoom":.30,"keycard":.10,"tier3":.10,"procedural":.05},
        keycard_drill_prob=.10,freedoom_random_start=True,branch_drills_only=True,reward_mode="v2_generalist",
        reward={"damage_dealt":.03,"kill":2.5,"key_pickup":8.,"locked_open":12.},
        tier4_reward={"damage_dealt":.03,"kill":2.5,"key_pickup":8.,"locked_open":12.})
