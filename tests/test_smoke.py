"""Package-level checks."""

import nano_infer


def test_version_is_defined() -> None:
    assert nano_infer.__version__ == "0.1.0"
