"""Project 1 challenger for survival during sustained combat exposure."""

STRATEGY_NAME = "exposed_lateral_movement"


def strategy_delta(config):
    """Offset up to one time-step penalty for strafing in sight of an enemy.

    The existing training reward scales this coefficient by lateral speed, capped
    at one. Generalist training routes Freedoom, OBSIDIAN and procedural Tier 4
    through tier4_reward. Other procedural tiers use the ordinary reward.
    """
    tier4 = dict(config.get("tier4_reward") or {})
    tier4["combat_strafe"] = 0.001
    return {"tier4_reward": tier4}
