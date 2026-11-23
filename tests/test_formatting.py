import pytest

from src.formatting import format_dollars


@pytest.mark.parametrize("value, text", [
    (0, "$0"), (950, "$950"), (14_000_000, "$14.0M"), (10_551_000_000, "$10.6B"), (9_747_000_000, "$9.75B"),
    (-310_000_000, "-$310M"), (999_960_000, "$1.00B"), (1.2e12, "$1.20T"), (82_700_000_000, "$82.7B"),
])
def test_format_dollars(value, text):
    assert format_dollars(value) == text
