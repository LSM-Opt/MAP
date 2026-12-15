"""Explicit model preparation; importing this package does not import a vendor SDK."""

TOOL_VERSION = "1"


def compile_model(spec, *, registry, python=None, timeout=7200):
    """Compile in the selected Python and return a content-addressed artifact manifest."""
    from .service import compile_model as run
    return run(spec, registry=registry, python=python, timeout=timeout)


def validate_artifact(artifact_id, *, registry, python=None, validation=None, timeout=7200, baseline_id=None):
    """Run the build on a board and compare it with the CPU model; no approval flag can mark it valid.

    With ``baseline_id`` the reference is a build of the same profile without conversion passes.
    """
    from .service import validate_artifact as run
    return run(artifact_id, registry=registry, python=python, validation=validation, timeout=timeout,
               baseline_id=baseline_id)


__all__ = ["compile_model", "validate_artifact"]
