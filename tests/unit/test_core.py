"""Unit tests for core module."""

import pytest
from chess.core import (
    info,
    ensure_dir,
    abs_path,
    _pct_bin,
    fmt_progress,
    fmt_count,
    format_elapsed_time,
)


def test_info(capsys):
    """Test logging function."""
    info("test message")
    captured = capsys.readouterr()
    assert captured.out == "test message\n"


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "00h 00m 00.00s"),
        (5.2, "00h 00m 05.20s"),
        (65.23, "00h 01m 05.23s"),
        (3723.45, "01h 02m 03.45s"),
        (3599.999, "01h 00m 00.00s"),
    ],
)
def test_format_elapsed_time_always_includes_hours_minutes_seconds(seconds, expected):
    assert format_elapsed_time(seconds) == expected


def test_abs_path():
    """Test path conversion."""
    result = abs_path(None)
    assert result is None
    
    result = abs_path(".")
    assert result is not None
    assert len(result) > 0


def test_pct_bin():
    """Test percentage binning."""
    assert _pct_bin(0, 10) == 0
    assert _pct_bin(5, 10) == 0
    assert _pct_bin(10, 10) == 1
    assert _pct_bin(99, 10) == 9
    assert _pct_bin(100, 10) == 10


def test_progress_alignment():
    """Progress strings should keep separators aligned across rows."""
    s1 = fmt_progress(200000, 3104878, 6.44)
    s2 = fmt_progress(1000000, 3104878, 32.21)
    c1 = fmt_count(40788, 347770)
    c2 = fmt_count(105445, 347770)

    assert s1.index("/") == s2.index("/")
    assert c1.index("/") == c2.index("/")
    assert len(s1) == len(s2)
    assert len(c1) == len(c2)


def test_ensure_dir(tmp_path):
    """Test directory creation."""
    test_dir = tmp_path / "test_subdir"
    assert not test_dir.exists()
    
    ensure_dir(str(test_dir))
    assert test_dir.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
