from tools.team_strategy_3 import STRATEGY_NAME, strategy_delta


def test_two_seeds_receive_only_the_credit_assignment_change():
    parent = {"gamma": .995, "gae_lambda": .95, "workers": 27, "sequence_steps": 32}
    a = dict(parent, seed=85221)
    b = dict(parent, seed=85222)
    assert STRATEGY_NAME and strategy_delta(a) == strategy_delta(b) == {"gae_lambda": .97}
    assert a["gae_lambda"] == b["gae_lambda"] == .95
    assert 1 / (1-parent["gamma"]*.97) > 1 / (1-parent["gamma"]*.95)
