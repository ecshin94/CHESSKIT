"""Unit tests for config module."""

import pytest

from chess.config import _write_preset, load_config, write_preset
from chess.config import validate_mode_config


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
  for kind in [
    "sevennet-build", "wacsf-build", "kme-build", "chess-sample", "kme-sample",
  ]:
    output_file = tmp_path / f"preset_{kind}.yaml"
    _write_preset(kind, str(output_file))
    assert output_file.exists()

  kme_sample_content = (tmp_path / "preset_kme-sample.yaml").read_text()
  assert "sample:" in kme_sample_content
  assert "metric: kme" in kme_sample_content
  assert "rff_dim:" not in kme_sample_content
  assert "moment:" not in kme_sample_content
  assert "epsilon_R:" not in kme_sample_content
  assert "misc:\n    seed:" not in kme_sample_content

  kme_build_content = (tmp_path / "preset_kme-build.yaml").read_text()
  assert "name: kme" in kme_build_content
  assert "base_name:" in kme_build_content
  assert "rff_dim:" in kme_build_content
  for kind in ["sevennet-build", "wacsf-build", "kme-build"]:
    build_content = (tmp_path / f"preset_{kind}.yaml").read_text()
    assert "misc:\n    cache_dft_labels: false" in build_content
    assert "result_json:" in build_content
    assert "plot_graphs:" not in build_content
    assert "save_dat_files:" not in build_content

  chess_sample_content = (tmp_path / "preset_chess-sample.yaml").read_text()
  assert "boe_compute_device:" in chess_sample_content
  assert "soft_target_leakage:" in chess_sample_content
  assert "soft_top_m:" in chess_sample_content
  assert "soft_subsample_atoms:" in chess_sample_content
  assert "soft_bisect_tol:" in chess_sample_content
  assert "moment: 0" in chess_sample_content
  assert "epsilon_R: 0.0" in chess_sample_content
  assert "misc:\n    seed:" not in chess_sample_content


def test_write_preset_stdout_is_valid_yaml(capsys):
  """Redirectable preset output must contain YAML only, without log lines."""
  import yaml

  write_preset("kme-sample")
  captured = capsys.readouterr()
  parsed = yaml.safe_load(captured.out)

  assert captured.err == ""
  assert parsed["mode"] == "sample"
  assert parsed["sample"]["metric"] == "kme"


@pytest.mark.parametrize("metric", ["fr", "fisher-rao", "euclidean", "euc", "l2", "fps"])
def test_sample_rejects_removed_metric_aliases(metric):
  cfg = {
    "mode": "sample",
    "paths": {"cache": "cache.h5"},
    "sample": {"metric": metric},
  }
  with pytest.raises(ValueError, match="canonical values"):
    validate_mode_config(cfg)


def test_sample_rejects_legacy_chess_section():
  cfg = {
    "mode": "sample",
    "paths": {"cache": "cache.h5"},
    "chess": {"metric": "fisherrao"},
  }
  with pytest.raises(ValueError, match="top-level configuration"):
    validate_mode_config(cfg)


def test_kme_sample_rejects_moment_one():
  cfg = {
    "mode": "sample",
    "paths": {"cache": "cache.h5"},
    "sample": {"metric": "kme", "moment": 1},
  }
  with pytest.raises(ValueError, match="Hard CHESS"):
    validate_mode_config(cfg)


def test_sample_rejects_unknown_misc_key():
  cfg = {
    "mode": "sample",
    "paths": {"cache": "cache.h5"},
    "sample": {"metric": "fisherrao"},
    "misc": {"obsolete_diagnostic": {}},
  }
  with pytest.raises(ValueError, match="Unsupported mode=sample configuration"):
    validate_mode_config(cfg)


@pytest.mark.parametrize(
  ("section", "key"),
  [
    ("paths", "out_indices"),
    ("paths", "out_extxyz"),
    ("paths", "out_extxyz_remaining"),
    ("misc", "seed"),
    ("misc", "plot_graphs"),
    ("misc", "save_dat_files"),
  ],
)
def test_build_rejects_removed_legacy_keys(section, key):
  cfg = {
    "mode": "build",
    "paths": {"input": "data.extxyz"},
    "featurizer": {"name": "sevennet"},
  }
  cfg.setdefault(section, {})[key] = "legacy-value"

  with pytest.raises(ValueError, match="no longer accepts unused legacy keys"):
    validate_mode_config(cfg)


def test_build_rejects_non_boolean_cache_dft_labels():
  cfg = {
    "mode": "build",
    "paths": {"input": "data.extxyz"},
    "featurizer": {"name": "sevennet"},
    "misc": {"cache_dft_labels": "false"},
  }
  with pytest.raises(ValueError, match="cache_dft_labels must be true or false"):
    validate_mode_config(cfg)


@pytest.mark.parametrize("sample_cfg", [
  {"metric": "kme", "selector": "unsupported"},
  {"metric": "unsupported", "selector": "fps"},
])
def test_sample_rejects_unknown_selector_and_metric(sample_cfg):
  cfg = {
    "mode": "sample",
    "paths": {"cache": "cache.h5"},
    "sample": sample_cfg,
  }
  with pytest.raises(ValueError):
    validate_mode_config(cfg)


def test_sample_rejects_unknown_path_key():
  cfg = {
    "mode": "sample",
    "paths": {"cache": "build.h5", "unknown_path": "unused.h5"},
    "sample": {"metric": "fisherrao"},
  }
  with pytest.raises(ValueError, match="Unsupported mode=sample path"):
    validate_mode_config(cfg)


if __name__ == "__main__":
  pytest.main([__file__, "-v"])
