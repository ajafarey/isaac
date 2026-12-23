"""Benchmark & numerical integrity verification for larger datasets (150,000 rows) + ratio KPI invariant checks."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

from backend.ingestion.service import profile_dataframe
from backend.semantic.metrics_engine import compute_kpi_suite, safe_eval_kpi_formula


def test_ratio_kpi_recalculation_never_averages_rows():
    """Verify §9: ratio metrics (ROAS, CPM, CTR, CVR, CPA, AOV) must recalculate from totals, NEVER average row ratios."""
    df = pd.DataFrame({
        "spend": [100.0, 10000.0],
        "revenue": [1000.0, 20000.0],   # Row ROAS: 10.0x and 2.0x -> avg=6.0x (WRONG!), true=21000/10100=2.0792x (RIGHT!)
        "impressions": [10000, 500000],
        "clicks": [200, 5000],
        "conversions": [20, 250],
    })
    mappings = {"spend": "spend", "revenue": "revenue", "impressions": "impressions", "clicks": "clicks", "conversions": "conversions"}
    kpis = {k.metric_id: k.value for k in compute_kpi_suite(df, mappings)}
    expected_roas = 21000.0 / 10100.0
    assert abs(kpis["roas"] - expected_roas) < 1e-5
    assert abs(kpis["cpm"] - (10100.0 / 510000.0 * 1000.0)) < 1e-5
    assert abs(kpis["ctr"] - (5200.0 / 510000.0)) < 1e-6
    assert abs(kpis["cvr"] - (270.0 / 5200.0)) < 1e-6
    assert abs(kpis["cpa"] - (10100.0 / 270.0)) < 1e-5
    assert abs(kpis["aov"] - (21000.0 / 270.0)) < 1e-5

    # Safe custom KPI DSL must reject arbitrary code execution
    assert safe_eval_kpi_formula("__import__('os').system('echo hacked')", {"revenue": 100.0}) is None
    assert abs(safe_eval_kpi_formula("(SUM(revenue) - SUM(spend)) / SUM(spend)", {"revenue": 21000.0, "spend": 10100.0}) - (10900.0 / 10100.0)) < 1e-5


def test_owned_channel_email_sms_kpis():
    """Verify Owned Channels (Email & SMS/Text) KPIs recalculate accurately from totals."""
    df = pd.DataFrame({
        "sends": [100000, 50000],
        "deliveries": [98000, 49000],
        "opens": [24500, 14700],
        "clicks": [2450, 2205],
        "unsubscribes": [196, 147],
        "bounces": [2000, 1000],
        "revenue": [30000.0, 15000.0],
    })
    mappings = {c: c for c in df.columns}
    kpis = {k.metric_id: k.value for k in compute_kpi_suite(df, mappings)}
    assert abs(kpis["delivery_rate"] - (147000.0 / 150000.0)) < 1e-6
    assert abs(kpis["open_rate"] - (39200.0 / 147000.0)) < 1e-6
    assert abs(kpis["ctor"] - (4655.0 / 39200.0)) < 1e-6
    assert abs(kpis["unsubscribe_rate"] - (343.0 / 147000.0)) < 1e-6
    assert abs(kpis["bounce_rate"] - (3000.0 / 150000.0)) < 1e-6
    assert abs(kpis["revenue_per_send"] - (45000.0 / 150000.0)) < 1e-6


def test_scale_benchmark_150k_rows_profiling():
    """Benchmark profiling performance on 150,000 rows (3x the 50,000-row V1 floor)."""
    rng = np.random.default_rng(7)
    n = 150_000
    df = pd.DataFrame({
        "date": np.repeat(pd.date_range("2025-01-01", periods=300, freq="D").strftime("%Y-%m-%d"), 500),
        "channel": rng.choice(["Paid Social", "Search", "CTV", "Display", "Television"], size=n),
        "dma": rng.choice([f"DMA_{i:02d}" for i in range(25)], size=n),
        "spend": rng.lognormal(5.0, 0.5, size=n),
        "impressions": rng.integers(1000, 50000, size=n),
        "clicks": rng.integers(10, 800, size=n),
        "conversions": rng.integers(0, 40, size=n),
        "revenue": rng.lognormal(6.2, 0.6, size=n),
    })
    t0 = time.perf_counter()
    prof = profile_dataframe(df)
    elapsed = time.perf_counter() - t0
    assert prof["row_count"] == 150_000
    assert elapsed < 10.0, f"150k profiling took {elapsed:.2f}s (expected < 10s)"
