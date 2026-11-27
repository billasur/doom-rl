import pytest

from tools.championship_teachers import _unlock_after_pickup


@pytest.mark.parametrize(
    'events, expected',
    [
        ([('unlock', 1), ('key_pickup', 2)], False),
        ([('key_pickup', 2), ('unlock', 2)], False),
        ([('key_pickup', 2), ('unlock', 3)], True),
        ([('key_pickup', 2)], False),
        ([('unlock', 3)], False),
    ],
)
def test_postkey_evidence_requires_later_unlock_in_same_episode(events, expected):
    row = {'events': [{'event': event, 'step': step} for event, step in events]}
    assert _unlock_after_pickup(row) is expected
