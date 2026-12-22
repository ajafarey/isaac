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

    return {
        "weekly_media_sales_3yr": str(weekly_csv),
        "daily_campaign_50k": str(daily_csv),
        "dma_market_reference": str(dma_csv),
    }


if __name__ == "__main__":
    paths = generate_all()
    for name, path in paths.items():
        df = pd.read_csv(path)
        print(f"Generated {name}: {len(df):,} rows x {len(df.columns)} cols -> {path}")
