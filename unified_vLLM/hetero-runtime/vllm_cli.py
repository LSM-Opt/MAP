"""Runs the vLLM command of the Python environment that starts this file.

The runtime starts this file by its path with the engine Python (processes.script_path).
"""

from importlib.metadata import distribution
import os
import sys


def main():
    # Python puts the directory of the started file first in sys.path. Remove it so that the module
    # names of this directory (config, errors, ...) cannot hide packages of the engine environment.
    here = os.path.dirname(os.path.realpath(__file__))
    sys.path[:] = [path for path in sys.path if os.path.realpath(path) != here]
    entry = next(item for item in distribution("vllm").entry_points
                 if item.group == "console_scripts" and item.name == "vllm")
    return entry.load()()


if __name__ == "__main__":
    raise SystemExit(main())
