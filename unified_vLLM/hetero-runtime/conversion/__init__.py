"""Explicit model preparation; importing this package does not import a vendor SDK."""

TOOL_VERSION = "1"


def compile_model(spec, *, registry, python=None, timeout=7200):
    """Compile in the selected Python and return a content-addressed artifact manifest."""
    from .service import compile_model as run
    return run(spec, registry=registry, python=python, timeout=timeout)


__all__ = ["compile_model"]
