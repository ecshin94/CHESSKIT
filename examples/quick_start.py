"""Run build and sample with two edited CHESSKIT YAML configurations.

Usage: python examples/quick_start.py build.yaml sample.yaml
"""

import argparse

from chess.config import load_config
from chess.pipelines import build, sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_config", help="Build-stage YAML file")
    parser.add_argument("sample_config", help="Sample-stage YAML file")
    args = parser.parse_args()

    build_result = build(load_config(args.build_config))
    sample_config = load_config(args.sample_config)
    sample_config["paths"]["cache"] = build_result["cache_path"]
    sample_result = sample(sample_config)
    print(f"Selected {sample_result['n_selected']} frames")


if __name__ == "__main__":
    main()
