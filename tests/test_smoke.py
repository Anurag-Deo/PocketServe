"""Package-level checks."""

import pocketserve


def test_version_is_defined() -> None:
    assert pocketserve.__version__ == "0.1.0"
