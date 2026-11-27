import numpy as np
import pytest
from gymnasium.vector import VectorEnv

from tools.arena_cpu_vector import BatchedInfoVectorEnv


@pytest.mark.parametrize("finished", [(), (1,), (0, 1, 2)])
def test_batched_rollout_info_matches_gymnasium(finished):
    reference = VectorEnv()
    batched = object.__new__(BatchedInfoVectorEnv)
    reference.num_envs = batched.num_envs = 3
    expected, actual = {}, {}
    for i in range(3):
        row = {"tier": i, "privileged": np.array([i, -i], dtype=np.float32), "dead": False}
        if i in finished:
            row.update(final_obs=np.array([i], dtype=np.float32), final_info={"exit_reached": False})
        expected = reference._add_info(expected, row, i)
        actual = batched._add_info(actual, row, i)
    assert actual.keys() == expected.keys()
    for key in actual:
        if key == "final_obs":
            for a, b in zip(actual[key], expected[key]):
                np.testing.assert_equal(a, b)
        else:
            np.testing.assert_equal(actual[key], expected[key])
