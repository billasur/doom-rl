"""Project 3's two matched Wave 2 seeds share one GAE credit-assignment ablation."""

STRATEGY_NAME = "longer_navigation_credit"


def strategy_delta(config):
    """Test slower GAE decay on the existing mixed-map training stream."""
    return {"gae_lambda": 0.97}
