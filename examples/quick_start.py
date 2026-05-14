"""Quick start example: basic usage of CHESS selection."""

# Example 1: Generate a preset config
# $ python -m chesskit --preset build > config_build.yaml

# Example 2: Load and use featurizer directly
from chess.featurizers import FeaturizerRegistry
from chess.core import info

# Create a SevenNet featurizer
# (requires torch, sevenn installed)
try:
    featurizer = FeaturizerRegistry.create(
        "sevennet",
        model="7net-0",
        device="auto",
        cutoff=6.0,
    )
    info(f"Created featurizer: {featurizer.name}, dim={featurizer.embedding_dim}")
except SystemExit as e:
    info(f"Could not create featurizer (expected if sevenn not installed): {e}")

# Example 3: Load configuration
from chess.config import load_config

try:
    cfg = load_config("config_build.yaml")
    info(f"Loaded config with mode: {cfg.get('mode')}")
except FileNotFoundError:
    info("Config file not found (create with: python -m chesskit --preset build)")
