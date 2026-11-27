"""Project 2 challenger for the return-from-branch to lock-approach transition."""

STRATEGY_NAME = "lock_distance_progress"


def strategy_delta(config):
    """Pay for new closest distances to a pending lock in the existing training reward.

    On single-key procedural maps, key collection (and the Stage B return trigger)
    precedes the lock phase. The maximum reward for one decision approaching the lock
    is 2 × 48 / 512. The wrapper tracks closest distance for the current target, so
    oscillating across the same corridor cannot repeatedly collect this reward.
    """
    return {"reward": {**config.get("reward", {}), "locked_progress": 2.0}}
