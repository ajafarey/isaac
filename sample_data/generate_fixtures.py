"""Generate the two authorized synthetic marketing benchmark datasets + geo lookup for Isaac.

1. weekly_media_sales_3yr.csv (156 weeks x 5 channels wide + long views):
   - Known ground-truth Adstock decay, Hill saturation (strong diminishing returns in Paid Social),
     annual seasonality, promotional spikes, and true incremental ROAS by channel.
2. daily_campaign_50k.csv (~52,000 rows):
   - Daily multi-channel, multi-DMA, multi-campaign, multi-creative performance with:
     * Planted November ROAS decline (CPM inflation + CVR drop + Paid Social creative fatigue on CR_SOC_014 + channel mix shift)
     * Intentional quality defects: ~1.5% missing values, 120 exact duplicate rows, 3 missing date periods, and 18 extreme spend outliers
3. dma_market_reference.csv (25 DMAs):
   - Clean 1:1 DMA demographic & population table for testing audited Data Joins and market penetration.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SAMPLE_DIR = Path(__file__).resolve().parent


def _geometric_adstock(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        out[i] = x[i] + (alpha * out[i - 1] if i > 0 else 0.0)
    return out


def _hill(x: np.ndarray, k: float, s: float) -> np.ndarray:
    x_pos = np.maximum(x, 0.0)
    return (x_pos ** s) / (k ** s + x_pos ** s + 1e-12)


def generate_weekly_media_sales_3yr(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_weeks = 156  # 3 full years
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks, dtype=float)

    # Annual seasonality + holiday Q4 lift + gentle organic growth
    seasonality = 1.0 + 0.16 * np.sin(2 * np.pi * t / 52.0 - 0.5) + 0.08 * np.cos(4 * np.pi * t / 52.0)
    holiday = np.where((dates.month == 11) | (dates.month == 12), 1.0, 0.0)
    promo_flag = (rng.random(n_weeks) < 0.18).astype(int)
    promo_flag = np.where(holiday == 1, np.maximum(promo_flag, (rng.random(n_weeks) < 0.5).astype(int)), promo_flag)
    price_index = 1.0 + 0.03 * np.sin(2 * np.pi * t / 26.0) - 0.06 * promo_flag + rng.normal(0, 0.01, n_weeks)

    # 5 channel weekly spends ($)
    tv_spend = np.clip(58000 + 18000 * seasonality + 14000 * holiday + rng.normal(0, 7500, n_weeks), 15000, 140000)
    paid_social_spend = np.clip(38000 + 16000 * (t / n_weeks) + 9000 * holiday + rng.normal(0, 8500, n_weeks), 8000, 115000)
    search_spend = np.clip(36000 + 8000 * seasonality + 12000 * holiday + rng.normal(0, 5500, n_weeks), 12000, 95000)
    ctv_spend = np.clip(28000 + 15000 * (t / n_weeks) + 7000 * holiday + rng.normal(0, 6000, n_weeks), 5000, 88000)
    display_spend = np.clip(19000 + 4000 * holiday + rng.normal(0, 4500, n_weeks), 3000, 48000)

    # Ground-truth Adstock + Hill saturation contributions
    tv_eff = 265000 * _hill(_geometric_adstock(tv_spend, 0.55), k=95000, s=1.6)
    # Paid social saturates sharply above ~$45k/wk (clear diminishing returns!)
    soc_eff = 148000 * _hill(_geometric_adstock(paid_social_spend, 0.20), k=36000, s=2.2)
    sea_eff = 175000 * _hill(_geometric_adstock(search_spend, 0.10), k=52000, s=1.4)
    ctv_eff = 190000 * _hill(_geometric_adstock(ctv_spend, 0.45), k=60000, s=1.5)
    dsp_eff = 52000 * _hill(_geometric_adstock(display_spend, 0.15), k=22000, s=1.8)

    base_sales = (340000 + 620 * t) * seasonality + 58000 * holiday + 42000 * promo_flag - 90000 * (price_index - 1.0)
    noise = rng.normal(0, 14500, n_weeks)
    revenue = np.maximum(base_sales + tv_eff + soc_eff + sea_eff + ctv_eff + dsp_eff + noise, 100000)

    total_spend = tv_spend + paid_social_spend + search_spend + ctv_spend + display_spend
    aov = np.clip(118.0 - 9.0 * promo_flag + 6.0 * holiday + rng.normal(0, 3.2, n_weeks), 85, 160)
    conversions = np.round(revenue / aov).astype(int)
    impressions = np.round(
        tv_spend / 24.0 * 1000
        + paid_social_spend / 11.5 * 1000
        + search_spend / 18.0 * 1000
        + ctv_spend / 29.0 * 1000
        + display_spend / 6.8 * 1000
    ).astype(int)
    clicks = np.round(
        impressions * np.clip(0.014 + 0.002 * promo_flag + rng.normal(0, 0.0012, n_weeks), 0.007, 0.025)
    ).astype(int)
    new_customers = np.round(conversions * np.clip(0.38 + 0.05 * promo_flag + rng.normal(0, 0.02, n_weeks), 0.22, 0.58)).astype(int)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "tv_spend": np.round(tv_spend, 2),
        "paid_social_spend": np.round(paid_social_spend, 2),
        "search_spend": np.round(search_spend, 2),
        "ctv_spend": np.round(ctv_spend, 2),
        "display_spend": np.round(display_spend, 2),
        "total_spend": np.round(total_spend, 2),
        "impressions": impressions,
        "clicks": clicks,
        "promo_flag": promo_flag,
        "holiday_flag": holiday.astype(int),
        "price_index": np.round(price_index, 4),
        "conversions": conversions,
        "new_customers": new_customers,
        "revenue": np.round(revenue, 2),
    })
    return df


def generate_daily_campaign_50k(seed: int = 101) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    dmas = [
        ("New York", "Northeast", 7450000, 89000),
        ("Los Angeles", "West", 5730000, 84000),
        ("Chicago", "Midwest", 3470000, 79000),
        ("Philadelphia", "Northeast", 2990000, 77000),
        ("Dallas-Ft. Worth", "South", 2960000, 78000),
        ("San Francisco", "West", 2650000, 118000),
        ("Atlanta", "South", 2640000, 76000),
        ("Houston", "South", 2610000, 74000),
        ("Washington DC", "Northeast", 2590000, 108000),
        ("Boston", "Northeast", 2490000, 99000),
        ("Phoenix", "West", 2150000, 75000),
        ("Seattle-Tacoma", "West", 2090000, 97000),
        ("Tampa-St. Pete", "South", 2040000, 68000),
        ("Minneapolis", "Midwest", 1780000, 86000),
        ("Denver", "West", 1750000, 91000),
        ("Miami-Ft. Laud", "South", 1740000, 71000),
        ("Orlando", "South", 1720000, 69000),
        ("Detroit", "Midwest", 1840000, 68000),
        ("Cleveland", "Midwest", 1500000, 65000),
        ("Charlotte", "South", 1310000, 75000),
        ("Austin", "South", 960000, 93000),
        ("Nashville", "South", 1140000, 77000),
        ("Portland", "West", 1290000, 84000),
        ("San Diego", "West", 1130000, 94000),
        ("Salt Lake City", "West", 1090000, 86000),
    ]
    dma_ref = pd.DataFrame(dmas, columns=["dma", "region", "eligible_population", "median_hh_income"])

    channel_specs = {
        "Paid Social": {"cpm": 12.5, "ctr": 0.0145, "cvr": 0.036, "aov": 112.0, "base_spend": 420.0, "creatives": ["CR_SOC_014", "CR_SOC_015", "CR_SOC_016"]},
        "Search": {"cpm": 22.0, "ctr": 0.048, "cvr": 0.052, "aov": 128.0, "base_spend": 380.0, "creatives": ["CR_SEA_001", "CR_SEA_002"]},
        "CTV": {"cpm": 31.0, "ctr": 0.0042, "cvr": 0.088, "aov": 146.0, "base_spend": 460.0, "creatives": ["CR_CTV_101", "CR_CTV_102"]},
        "Display": {"cpm": 7.2, "ctr": 0.0055, "cvr": 0.019, "aov": 96.0, "base_spend": 210.0, "creatives": ["CR_DSP_031", "CR_DSP_032"]},
        "Television": {"cpm": 25.5, "ctr": 0.0038, "cvr": 0.092, "aov": 152.0, "base_spend": 520.0, "creatives": ["CR_TV_201"]},
    }

    # 365 days in 2025, dropping 3 intentional missing-date gaps (2025-04-14, 2025-07-19, 2025-09-03)
    all_dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    missing_gaps = {pd.Timestamp("2025-04-14"), pd.Timestamp("2025-07-19"), pd.Timestamp("2025-09-03")}
    active_dates = [d for d in all_dates if d not in missing_gaps]

    # Build ~52,128 rows: 362 days * 24 combos/day ~ 52k using 144 DMA-channel-campaign combinations
    # Vectorized generation for speed
    combos = []
    for dma_idx, (dma_name, region, pop, income) in enumerate(dmas):
        pop_scale = pop / 2600000.0
        for ch_name, spec in channel_specs.items():
            for c_idx, creative_id in enumerate(spec["creatives"]):
                # Keep ~144 combos so 362 * 144 = 52,128 rows
                if (dma_idx + c_idx) % 2 == 0 or c_idx == 0:
                    combos.append((
                        dma_name,
                        region,
                        pop_scale,
                        ch_name,
                        f"CMP_{ch_name[:3].upper()}_{1 + (dma_idx % 3)}",
                        creative_id,
                        spec["cpm"],
                        spec["ctr"],
                        spec["cvr"],
                        spec["aov"],
                        spec["base_spend"],
                    ))

    # Trim to exactly 144 combos -> 362 * 144 = 52,128 rows
    combos = combos[:144]
    n_days = len(active_dates)
    n_combos = len(combos)
    total_rows = n_days * n_combos

    date_arr = np.repeat(np.array([d.strftime("%Y-%m-%d") for d in active_dates]), n_combos)
    month_arr = np.repeat(np.array([d.month for d in active_dates]), n_combos)
    day_idx_arr = np.repeat(np.arange(n_days, dtype=float), n_combos)

    combo_df = pd.DataFrame(
        combos,
        columns=["dma", "region", "pop_scale", "channel", "campaign_id", "creative_id", "base_cpm", "base_ctr", "base_cvr", "base_aov", "base_spend"],
    )
    rep_idx = np.tile(np.arange(n_combos), n_days)
    tiled = combo_df.iloc[rep_idx].reset_index(drop=True)

    is_nov = (month_arr == 11).astype(float)
    is_dec = (month_arr == 12).astype(float)
    is_fatigued_creative = (tiled["creative_id"].values == "CR_SOC_014").astype(float)
    is_display = (tiled["channel"].values == "Display").astype(float)

    # Seasonality + November shift (more Display spend, CPM spike +24% in Nov, CVR drop -14% in Nov, creative fatigue on CR_SOC_014)
    season_factor = 1.0 + 0.14 * np.sin(2 * np.pi * day_idx_arr / 365.0)
    spend = (
        tiled["base_spend"].values
        * (0.55 + 0.45 * tiled["pop_scale"].values)
        * season_factor
        * (1.0 + 0.20 * is_nov + 0.35 * is_nov * is_display + 0.25 * is_dec)
        * rng.lognormal(0.0, 0.18, total_rows)
    )
    cpm = (
        tiled["base_cpm"].values
        * (1.0 + 0.26 * is_nov + 0.18 * is_dec)
        * rng.lognormal(0.0, 0.08, total_rows)
    )
    impressions = np.maximum(np.round((spend / cpm) * 1000.0), 100.0)

    # Creative fatigue on CR_SOC_014 over time (CTR drops steadily after day 180)
    fatigue_penalty = 1.0 - 0.42 * is_fatigued_creative * np.clip((day_idx_arr - 160.0) / 180.0, 0.0, 1.0)
    ctr = np.clip(tiled["base_ctr"].values * fatigue_penalty * (1.0 - 0.07 * is_nov) * rng.lognormal(0.0, 0.12, total_rows), 0.0005, 0.20)
    clicks = np.maximum(np.round(impressions * ctr), 1.0)

    # Diminishing returns in Paid Social when daily spend is high
    is_social = (tiled["channel"].values == "Paid Social").astype(float)
    sat_penalty = 1.0 / (1.0 + 0.35 * is_social * np.maximum((spend - 500.0) / 400.0, 0.0))

    # Underperforming markets (Detroit, Cleveland) vs high-performing (Austin, Seattle)
    dma_mult = np.where(tiled["dma"].isin(["Detroit", "Cleveland"]), 0.78, np.where(tiled["dma"].isin(["Austin", "Seattle-Tacoma"]), 1.18, 1.0))

    cvr = np.clip(tiled["base_cvr"].values * sat_penalty * dma_mult * (1.0 - 0.16 * is_nov + 0.12 * is_dec) * rng.lognormal(0.0, 0.14, total_rows), 0.001, 0.35)
    conversions = np.round(clicks * cvr)
    aov = np.clip(tiled["base_aov"].values * (1.0 - 0.04 * is_nov + 0.05 * is_dec) * rng.lognormal(0.0, 0.07, total_rows), 40.0, 320.0)
    revenue = np.round(conversions * aov, 2)
    reach = np.maximum(np.round(impressions / rng.uniform(1.4, 3.8, total_rows)), 50.0)
    new_customers = np.round(conversions * rng.uniform(0.28, 0.52, total_rows))

    df = pd.DataFrame({
        "date": date_arr,
        "dma": tiled["dma"].values,
        "channel": tiled["channel"].values,
        "campaign_id": tiled["campaign_id"].values,
        "creative_id": tiled["creative_id"].values,
        "spend": np.round(spend, 2),
        "impressions": impressions.astype(int),
        "reach": reach.astype(int),
        "clicks": clicks.astype(int),
        "conversions": conversions.astype(int),
        "new_customers": new_customers.astype(int),
        "revenue": revenue,
    })

    # Plant realistic data quality defects for Explore & Hygiene verification:
    # 1) 18 extreme spend outliers
    outlier_idx = rng.choice(len(df), size=18, replace=False)
    df.loc[outlier_idx, "spend"] = np.round(df.loc[outlier_idx, "spend"] * 9.5, 2)

    # 2) ~1.2% missing values in clicks & reach
    miss_clicks = rng.choice(len(df), size=int(len(df) * 0.012), replace=False)
    miss_reach = rng.choice(len(df), size=int(len(df) * 0.015), replace=False)
    df["clicks"] = df["clicks"].astype("float64")
    df["reach"] = df["reach"].astype("float64")
    df.loc[miss_clicks, "clicks"] = np.nan
    df.loc[miss_reach, "reach"] = np.nan

    # 3) 120 exact duplicate rows
    dups = df.sample(n=120, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)

    return df, dma_ref


def generate_flagship_showcase_suite(seed: int = 2026) -> dict[str, pd.DataFrame]:
    """Generate the Meridian Consumer Goods — Complete Omnichannel Flagship Showcase Suite (3 coordinated datasets)
    engineered so every single Isaac capability (Explore, Ask Isaac, KPI Diagnostics, Creative Fatigue,
    Bayesian MMM, Causal DML/CATE, SHAP, Geo-Lift, A/B Test, Power Planner, Clean-Room Reach, Optimal-k
    Clustering, PCA, Lookalike Classification, BG/NBD Survival CLV, SyntheticUSA Spine, Engineer Multi-Join,
    Scenario Lab & L5 Activation Hub) produces rich, mathematically grounded findings."""
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Dataset 1: Meridian Omnichannel Performance (2-Yr Weekly Panel)
    # ------------------------------------------------------------------
    weeks = pd.date_range("2024-01-01", periods=104, freq="W-MON")
    states = [
        ("CA", "California", "West", 1.38),
        ("NY", "New York", "Northeast", 1.28),
        ("TX", "Texas", "South", 1.22),
        ("FL", "Florida", "South", 1.12),
        ("IL", "Illinois", "Midwest", 1.00),
        ("WA", "Washington", "West", 0.94),
        ("CO", "Colorado", "West", 0.90),
        ("GA", "Georgia", "South", 0.92),
        ("MA", "Massachusetts", "Northeast", 0.96),
        ("PA", "Pennsylvania", "Northeast", 0.95),
    ]
    channels = [
        # (name, base_wk_spend, cpm, ctr, cvr, aov, sat_k, hill_s, amp, creatives, is_owned)
        ("CTV", 2800.0, 26.5, 0.0045, 0.095, 148.0, 3600.0, 1.45, 15500.0, ["CR_CTV_BRAND_30S", "CR_CTV_PRODUCT_15S"], False),
        ("Paid Social", 2400.0, 11.8, 0.0155, 0.038, 114.0, 2100.0, 1.90, 9800.0, ["CR_SOC_HOLIDAY_V1", "CR_SOC_REELS_V2"], False),
        ("Paid Search", 2200.0, 19.5, 0.0520, 0.056, 132.0, 2900.0, 1.35, 13800.0, ["CR_SEA_BRAND_EXACT", "CR_SEA_NONBRAND"], False),
        ("Display", 1900.0, 6.8, 0.0052, 0.018, 94.0, 950.0, 2.30, 3200.0, ["CR_DSP_BANNER_A", "CR_DSP_NATIVE_B"], False),
        ("Email (Klaviyo)", 320.0, 2.2, 0.0380, 0.072, 118.0, 500.0, 1.25, 4400.0, ["CR_EML_VIP_DROP", "CR_EML_WINBACK"], True),
        ("SMS (Attentive)", 280.0, 4.5, 0.0620, 0.085, 108.0, 420.0, 1.30, 3600.0, ["CR_SMS_FLASH_VIP"], True),
    ]

    omni_rows: list[dict[str, object]] = []
    geo_lift_start = pd.Timestamp("2025-07-07")

    for w_idx, dt in enumerate(weeks):
        seas = 1.0 + 0.17 * np.sin(2.0 * np.pi * w_idx / 52.0 - 0.6) + 0.08 * np.cos(4.0 * np.pi * w_idx / 52.0)
        trend = 1.0 + 0.11 * (w_idx / 104.0)
        is_nov_2025 = (dt.year == 2025 and dt.month == 11)
        is_q4 = dt.month in (11, 12)
        macro_demand = round(float(100.0 * seas * trend + rng.normal(0.0, 2.0)), 2)

        for st_abbr, _st_full, reg, st_mult in states:
            # Confounded promo treatment for Double ML / Causal Forest CATE + A/B Testing
            loyalty_idx = round(float(rng.normal(0.0, 1.0)), 3)
            price_idx = round(float(100.0 + 4.5 * np.sin(w_idx / 10.0) + rng.normal(0.0, 1.8)), 2)
            prop_p = 1.0 / (1.0 + np.exp(-(0.45 * loyalty_idx - 0.03 * (price_idx - 100.0))))
            promo_treated = int(rng.random() < prop_p)
            is_geo_treated = (st_abbr in ("TX", "CO") and dt >= geo_lift_start)

            for ch_name, base_sp, base_cpm, base_ctr, base_cvr, base_aov, sat_k, hill_s, amp, crs, is_owned in channels:
                cr = crs[0] if (is_nov_2025 and ch_name == "Paid Social") else crs[(w_idx + len(st_abbr)) % len(crs)]
                spend = float(max(80.0, base_sp * st_mult * seas * (1.22 if is_q4 else 1.0) * rng.uniform(0.84, 1.18)))
                cpm = base_cpm * (1.38 if (is_nov_2025 and ch_name == "Paid Social") else rng.uniform(0.92, 1.08))
                ctr = base_ctr * rng.uniform(0.90, 1.10)
                cvr = base_cvr * rng.uniform(0.92, 1.08)

                # Planted steep creative fatigue on CR_SOC_HOLIDAY_V1 across final 14 weeks of 2025
                if cr == "CR_SOC_HOLIDAY_V1" and w_idx >= 88:
                    decay = max(0.42, 1.0 - 0.048 * (w_idx - 88))
                    ctr *= decay
                if is_nov_2025 and ch_name == "Paid Social":
                    cvr *= 0.78

                imps = int(max(100, round(spend / cpm * 1000.0)))
                # Concave reach saturation curve R(S)
                pop_cap = 2_400_000.0 * st_mult
                reach = int(max(50, round(pop_cap * (1.0 - np.exp(-0.00055 * (spend ** 0.68))) * rng.uniform(0.96, 1.04))))
                reach = min(reach, imps)
                clicks = int(max(5, round(imps * ctr)))

                # Ground-truth Hill response + Geo-Lift (+22% TX/CO) + Heterogeneous Promo Uplift
                hill_rev = amp * st_mult * ((spend ** hill_s) / ((sat_k * st_mult) ** hill_s + spend ** hill_s))
                base_rev = (1600.0 * st_mult * seas * trend) + hill_rev
                if is_geo_treated:
                    base_rev *= 1.22
                if promo_treated == 1:
                    base_rev += max(200.0, 950.0 + 750.0 * loyalty_idx)
                base_rev -= 35.0 * (price_idx - 100.0)
                if is_nov_2025 and ch_name == "Paid Social":
                    base_rev *= 0.68
                revenue = round(float(max(120.0, base_rev + rng.normal(0.0, 260.0))), 2)
                conversions = int(max(1, round(revenue / (base_aov * rng.uniform(0.93, 1.07)))))

                # Owned channel telemetry (Email & SMS)
                sends = int(imps * 0.95) if is_owned else 0
                deliveries = int(sends * rng.uniform(0.97, 0.992)) if is_owned else 0
                opens = int(deliveries * rng.uniform(0.34, 0.46)) if ch_name == "Email (Klaviyo)" else 0
                unsubs = int(deliveries * rng.uniform(0.0018, 0.0045)) if is_owned else 0
                bounces = max(0, sends - deliveries) if is_owned else 0

                omni_rows.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "state": st_abbr,
                    "territory": reg,
                    "channel": ch_name,
                    "campaign": f"MERIDIAN_{ch_name.split()[0].upper()}_{reg.upper()}",
                    "creative": cr,
                    "spend": round(spend, 2),
                    "impressions": imps,
                    "reach": reach,
                    "clicks": clicks,
                    "conversions": conversions,
                    "revenue": revenue,
                    "sends": sends,
                    "deliveries": deliveries,
                    "opens": opens,
                    "unsubscribes": unsubs,
                    "bounces": bounces,
                    "promo_treated": promo_treated,
                    "loyalty_index": loyalty_idx,
                    "price_index": price_idx,
                    "macro_demand": macro_demand,
                })

    omni_df = pd.DataFrame(omni_rows)

    # ------------------------------------------------------------------
    # Dataset 2: Meridian 1PD Customer Transactions & SyntheticUSA Spine
    # (Clustering k=3, PCA 2-Factor, Lookalike Classification, BG/NBD Survival CLV)
    # ------------------------------------------------------------------
    cust_rows: list[dict[str, object]] = []
    start_dt = pd.Timestamp("2024-01-08")
    cohort_specs = [
        ("VIP Loyalists", 100, 9.0, 7.5, 45, 168_000, ["CA", "NY", "MA", "WA"], "own", "bachelors_plus", True),
        ("Core Omnichannel", 110, 0.0, 0.0, 34, 86_000, ["TX", "IL", "CO", "FL"], "rent", "some_college", True),
        ("At-Risk Lapsed", 90, -8.5, -7.0, 24, 38_000, ["GA", "PA", "FL", "TX"], "rent", "high_school", False),
    ]
    cid_num = 0
    for tier, n_cust, c1, c2, age_mu, inc_mu, st_pool, home_own, edu, is_active in cohort_specs:
        f1 = rng.normal(c1, 0.85, size=n_cust)
        f2 = rng.normal(c2, 0.85, size=n_cust)
        for i in range(n_cust):
            cid_num += 1
            cid = f"MER_{cid_num:04d}"
            st = st_pool[i % len(st_pool)]
            zcode = f"{10001 + (cid_num * 37) % 88000:05d}"
            age = int(np.clip(rng.normal(age_mu, 4.0), 19, 76))
            hh_inc = round(float(max(18_000, rng.normal(inc_mu, 9_500))), 0)
            hh_size = int(rng.integers(1, 5))
            sp_int = round(float(55 + 4.2 * f1[i] + rng.normal(0, 0.35)), 2)
            ord_frq = round(float(26 + 2.1 * f1[i] + rng.normal(0, 0.25)), 2)
            bask_d = round(float(32 + 3.0 * f1[i] + rng.normal(0, 0.25)), 2)
            eml_op = round(float(42 + 3.1 * f2[i] + rng.normal(0, 0.30)), 2)
            app_s = round(float(36 + 2.6 * f2[i] + rng.normal(0, 0.25)), 2)
            web_r = round(float(46 + 3.4 * f2[i] + rng.normal(0, 0.30)), 2)

            if is_active:
                n_orders = int(rng.integers(6, 12)) if tier == "VIP Loyalists" else int(rng.integers(4, 8))
                order_wks = sorted(rng.choice(np.arange(0, 102), size=n_orders, replace=False).tolist())
            else:
                # Lapsed buyers bought early in 2024 then churned
                n_orders = int(rng.integers(2, 4))
                order_wks = sorted(rng.choice(np.arange(0, 22), size=n_orders, replace=False).tolist())

            for wk in order_wks:
                ord_dt = (start_dt + pd.Timedelta(days=int(wk * 7 + rng.integers(0, 5)))).strftime("%Y-%m-%d")
                ord_rev = round(float(max(35.0, 95.0 + 9.5 * f1[i] + 4.5 * f2[i] + rng.normal(0, 12.0))), 2)
                cust_rows.append({
                    "customer_id": cid,
                    "order_date": ord_dt,
                    "loyalty_tier": tier,
                    "state": st,
                    "zip": zcode,
                    "age": age,
                    "household_income": hh_inc,
                    "hh_size": hh_size,
                    "education": edu,
                    "homeownership": home_own,
                    "spend_intensity": sp_int,
                    "order_frequency": ord_frq,
                    "basket_depth": bask_d,
                    "email_open_rate": eml_op,
                    "app_sessions": app_s,
                    "web_recency_score": web_r,
                    "revenue": ord_rev,
                })

    cust_df = pd.DataFrame(cust_rows)

    # ------------------------------------------------------------------
    # Dataset 3: Meridian Daily Store POS & Loyalty Companion (Engineer Multi-Join)
    # Uses daily grain + full US State names ('California', 'New York') to showcase
    # AI Auto-Match, grain rollup (daily -> weekly) & state abbr normalization!
    # ------------------------------------------------------------------
    pos_days = pd.date_range("2024-01-01", periods=728, freq="D")
    pos_rows: list[dict[str, object]] = []
    for d_idx, dt in enumerate(pos_days):
        wk_seas = 1.0 + 0.14 * np.sin(2.0 * np.pi * d_idx / 7.0) + (0.22 if dt.month in (11, 12) else 0.0)
        for _st_abbr, st_full, _reg, st_mult in states:
            orders = int(max(10, round(85 * st_mult * wk_seas * rng.uniform(0.85, 1.15))))
            pos_rev = round(float(orders * rng.uniform(98.0, 126.0)), 2)
            pos_rows.append({
                "order_date": dt.strftime("%Y-%m-%d"),
                "state_name": st_full,
                "store_orders": orders,
                "pos_revenue": pos_rev,
                "loyalty_signups": int(max(1, round(orders * rng.uniform(0.14, 0.24)))),
                "returns_value": round(float(pos_rev * rng.uniform(0.03, 0.07)), 2),
            })
    pos_df = pd.DataFrame(pos_rows)

    return {
        "meridian_flagship_omnichannel": omni_df,
        "meridian_1pd_customers_clv": cust_df,
        "meridian_owned_pos_daily": pos_df,
    }


def generate_all(output_dir: Path | None = None) -> dict[str, str]:
    out = output_dir or SAMPLE_DIR
    out.mkdir(parents=True, exist_ok=True)

    weekly_df = generate_weekly_media_sales_3yr()
    weekly_csv = out / "weekly_media_sales_3yr.csv"
    weekly_df.to_csv(weekly_csv, index=False)

    daily_df, dma_ref = generate_daily_campaign_50k()
    daily_csv = out / "daily_campaign_50k.csv"
    daily_df.to_csv(daily_csv, index=False)

    dma_csv = out / "dma_market_reference.csv"
    dma_ref.to_csv(dma_csv, index=False)

    showcase = generate_flagship_showcase_suite()
    showcase_paths: dict[str, str] = {}
    for key, sdf in showcase.items():
        p = out / f"{key}.csv"
        sdf.to_csv(p, index=False)
        showcase_paths[key] = str(p)

    return {
        "weekly_media_sales_3yr": str(weekly_csv),
        "daily_campaign_50k": str(daily_csv),
        "dma_market_reference": str(dma_csv),
        **showcase_paths,
    }


if __name__ == "__main__":
    paths = generate_all()
    for name, path in paths.items():
        df = pd.read_csv(path)
        print(f"Generated {name}: {len(df):,} rows x {len(df.columns)} cols -> {path}")
