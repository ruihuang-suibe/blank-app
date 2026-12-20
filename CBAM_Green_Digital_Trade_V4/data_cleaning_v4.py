# -*- coding: utf-8 -*-
"""
CBAM 碳合规与绿色数字贸易数据清洗与特征工程脚本
版本：V4.0.0 | 作者：黄蕊
"""
import numpy as np
import pandas as pd


def clean_and_engineer(raw_csv_path: str = "cbam_trade_raw_official_v4.csv",
                       out_csv_path: str = "cbam_trade_cleaned_v4.csv") -> pd.DataFrame:
    df = pd.read_csv(raw_csv_path)
    # 1. 按年份排序并去重
    df = df.sort_values("year").drop_duplicates(subset=["year"]).reset_index(drop=True)

    # 2. 缺失值标记与填充
    df["yoy_growth_missing_flag"] = df["yoy_growth_pct"].isna().astype(int)
    df["yoy_growth_pct_clean"] = df["yoy_growth_pct"].fillna(0.0)

    # 3. 贸易结构特征
    df["export_share_pct"] = (df["export_100m_cny"] / df["total_trade_100m_cny"] * 100).round(2)
    df["import_share_pct"] = (df["import_100m_cny"] / df["total_trade_100m_cny"] * 100).round(2)
    df["export_import_ratio"] = (df["export_100m_cny"] / df["import_100m_cny"]).round(2)

    # 4. 物理履约与碳排指标衍生
    dist_norm = df["avg_route_dist_km"] / 1000.0
    congestion = np.maximum(0, df["wh_iot_load_rate"] - 0.75) ** 2 * 18.0
    speed_drag = df["routing_speed_factor"] ** 2.2
    df["unit_carbon_kg"] = (
        1.85 * dist_norm * speed_drag + 0.45 * congestion - 1.60 * df["green_pkg_ratio"] + 2.2
    ).round(3)
    df["unit_energy_kwh"] = (
        4.20 * dist_norm * (df["routing_speed_factor"] ** 1.8)
        + 2.40 * (df["wh_iot_load_rate"] ** 1.6)
        - 1.10 * df["green_pkg_ratio"] + 4.5
    ).round(3)

    # 5. CBAM 有效碳价特征
    df["effective_cbam_price_eur"] = (
        df["cbam_active_flag"] * df["eu_ets_carbon_price_eur"]
        * (1.0 - df["eu_free_allocation_ratio"]) * df["cbam_scope_factor"]
    ).round(3)

    # 6. 时间趋势与滞后特征
    df["t_index"] = df["year"] - 2018
    df["lag1_total_trade"] = df["total_trade_100m_cny"].shift(1).bfill()

    df.to_csv(out_csv_path, index=False, encoding="utf-8-sig")
    print(f"[OK] 数据清洗完成，共输出 {len(df)} 行 × {df.shape[1]} 列 -> {out_csv_path}")
    return df


if __name__ == "__main__":
    clean_and_engineer()
