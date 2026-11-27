from doom_env import make_env

from tools.team_strategy_1 import strategy_delta
from train.universal_reward import UniversalReward


def test_lateral_reward_preserves_parent_and_cannot_outpay_time_cost():
    parent = {"reward": {"damage": 0.02, "kill": 2.5, "death": 5}, "tier4_reward": {"key_pickup": 8}}
    delta = strategy_delta(parent)
    assert delta == {"tier4_reward": {"key_pickup": 8, "combat_strafe": 0.001}}
    assert parent["tier4_reward"] == {"key_pickup": 8}
    for settings in (parent["reward"], {**parent["reward"], **delta["tier4_reward"]}):
        with UniversalReward(make_env("maps/two_rooms.wad", render_buffers=False),
                             reward_mode="v2_generalist", reward_settings=settings) as env:
            assert env.reward_settings["damage"] == 0.02
            assert env.reward_settings["kill"] == 2.5
            assert env.reward_settings["death"] == 5
            assert env.reward_settings["combat_strafe"] == settings.get("combat_strafe", 0)
            assert env.reward_settings["combat_strafe"] <= 0.001
