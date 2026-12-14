"""Write a CA22 experiment spec using the exact shape and passes of a local CPU artifact."""

import argparse
import json
from pathlib import Path

from hetero_runtime.conversion.ca22_mlp import make_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--source", required=True, help="torch-hf artifact ID")
    parser.add_argument("--device", type=int, required=True, help="CA22 SDK index")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = make_spec(args.registry, args.source, args.device)
    args.out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
