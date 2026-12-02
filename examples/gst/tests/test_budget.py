"""The budget guard: no run starts unless its worst case fits what is left of the platform's credit."""

import pytest
from halo_gst.budget import Budget, BudgetExceeded


def _budget(tmp_path, spent=0.0, limit=200.0):
    cfg = tmp_path / "budget.yaml"
    cfg.write_text(
        "platforms:\n"
        f"  modal: {{credit_usd: {limit}, rates_usd_per_hour: {{H100: 4.0, CPU: 0.2}}}}\n"
        "  brev: {credit_usd: 100, rates_usd_per_hour: {H100: 3.0}}\n"
    )
    ledger = tmp_path / "ledger.jsonl"
    if spent:
        ledger.write_text(f'{{"platform": "modal", "name": "old", "usd": {spent}, "status": "done"}}\n')
    return Budget(cfg, ledger)


def test_worst_case_is_gpus_times_rate_times_timeout(tmp_path):
    b = _budget(tmp_path)
    assert b.worst_case("modal", "H100", gpus=2, timeout_hours=3) == 24.0


def test_run_within_credit_is_reserved(tmp_path):
    b = _budget(tmp_path)
    run = b.reserve("modal", "eval-base", "H100", gpus=1, timeout_hours=1)
    assert b.remaining("modal") == 196.0
    b.settle(run, actual_hours=0.5)
    assert b.remaining("modal") == 198.0


def test_run_past_credit_is_refused(tmp_path):
    b = _budget(tmp_path, spent=190.0)
    with pytest.raises(BudgetExceeded, match="modal"):
        b.reserve("modal", "train", "H100", gpus=8, timeout_hours=1)


def test_safety_margin_keeps_last_five_percent(tmp_path):
    b = _budget(tmp_path, spent=180.0)  # 20 left; the 5% margin of 200 keeps 10, so 10 usable
    with pytest.raises(BudgetExceeded):
        b.reserve("modal", "eval", "H100", gpus=1, timeout_hours=2.75)  # 11.0 > 10.0
    b.reserve("modal", "eval", "H100", gpus=1, timeout_hours=2.5)  # 10.0 fits


def test_unknown_platform_or_gpu_is_refused(tmp_path):
    b = _budget(tmp_path)
    with pytest.raises(BudgetExceeded, match="no credit"):
        b.reserve("baseten", "x", "H100", gpus=1, timeout_hours=1)
    with pytest.raises(BudgetExceeded, match="no rate"):
        b.reserve("modal", "x", "B200", gpus=1, timeout_hours=1)


def test_unsettled_reservation_counts_at_worst_case(tmp_path):
    b = _budget(tmp_path)
    b.reserve("modal", "crashed", "H100", gpus=1, timeout_hours=2)
    reopened = Budget(b.config_path, b.ledger_path)
    assert reopened.remaining("modal") == 192.0
