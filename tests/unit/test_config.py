"""Unit tests for config module."""

import pytest

from chess.config import _write_preset, load_config


def test_load_config(tmp_path):
  """Test loading YAML config."""
  config_file = tmp_path / "test_config.yaml"
  config_file.write_text(
    """
mode: build
paths:
  input: data.txt
  cache: cache.npz
featurizer:
  name: sevennet
"""
  )

  cfg = load_config(str(config_file))
  assert cfg["mode"] == "build"
  assert cfg["paths"]["input"] == "data.txt"
  assert cfg["featurizer"]["name"] == "sevennet"


def test_write_preset(tmp_path):
  """Test writing preset configs."""
  output_file = tmp_path / "preset.yaml"

  _write_preset("sevennet-build", str(output_file))
  assert output_file.exists()

  content = output_file.read_text()
  assert "mode: build" in content or "mode: sample" in content
  assert "featurizer" in content
  assert "#" in content  # commented template should include guidance


def test_write_preset_all_kinds(tmp_path):
  """Test all preset kinds."""
  for kind in ["sevennet-build", "wacsf-build", "chess-sample"]:
    output_file = tmp_path / f"preset_{kind}.yaml"
    _write_preset(kind, str(output_file))
    assert output_file.exists()
if __name__ == "__main__":
  pytest.main([__file__, "-v"])
