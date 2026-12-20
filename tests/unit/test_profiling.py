"""Unit tests for the Profiler and @profile decorator."""

from __future__ import annotations

import pytest

from bice.core.profiling import MethodProfile, Profiler, profile


def test_profiler_inactive_and_nested_flattened_summary(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify Profiler inactive output, nested/flattened profiling summaries, and MethodProfile aggregation."""
    # Ensure inactive baseline
    Profiler._Profiler__start_time = None  # type: ignore[attr-defined]
    assert not Profiler.is_active()
    Profiler.print_summary()
    out_inactive = capsys.readouterr().out
    assert "Profiler is inactive." in out_inactive

    @profile
    def inner(x: int) -> int:
        return sum(range(x))

    @profile
    def outer(n: int) -> int:
        total = 0
        for _ in range(3):
            total += inner(n)
        return total

    # Reset root profile and start profiling
    Profiler._Profiler__root_profile = MethodProfile("")  # type: ignore[attr-defined]
    Profiler._current_profile = Profiler._Profiler__root_profile  # type: ignore[attr-defined]
    Profiler.start()
    try:
        assert Profiler.is_active()
        res = outer(200)
        assert res == 3 * sum(range(200))

        # Nested summary
        Profiler.print_summary(nested=True)
        nested_out = capsys.readouterr().out
        assert "Profiler results:" in nested_out
        assert "outer" in nested_out
        assert "inner" in nested_out

        # Flattened summary
        Profiler.print_summary(nested=False)
        flat_out = capsys.readouterr().out
        assert "outer" in flat_out
        assert "inner" in flat_out
    finally:
        # Always deactivate so subsequent tests aren't slowed down
        Profiler._Profiler__start_time = None  # type: ignore[attr-defined]
