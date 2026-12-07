"""Create a feedback template without collecting or sending user data."""
from ._version import __version__


def feedback_template():
    return {
        "schema_version": "1", "package_version": __version__,
        "kind": "bug", "summary": "", "expected": "", "observed": "",
        "model": "", "method": "", "precision": "", "environment": {},
        "minimal_reproducer": "", "timing_includes_compilation": None,
        "review_before_sharing": True, "sent": False,
    }
