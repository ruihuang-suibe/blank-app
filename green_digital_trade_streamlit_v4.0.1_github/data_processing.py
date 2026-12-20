"""
数据处理模块 (data_processing.py)
负责加载 1,200 条官方基准校准数据，执行时间序列排序、分贸易场景聚合、滑动窗口与滞后特征构建。
"""
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
OFFICIAL_SOURCES = {
    "贸易流量基准": "UN Comtrade & Eurostat (ext_st_eu27_2020sitc)",
    "CBAM默认排放值与加价规则": "EU Implementing Regulation (EU) 2025/2621 & IR (EU) 2026/1740",
    "国内碳市场扩围依据": "中国生态环境部《全国碳排放权交易市场2025、2026年度钢铁、水泥、铝冶炼行业配额总量和分配方案》",
    "研究方法论": "vom Brocke et al. (2009) SLR五步框架 & Cooper (1988) 六维分类学"
}
def load_raw_data(path="green_digital_trade_raw_1200.csv"):
    p = Path(path)
    candidates = [
        p,
        BASE_DIR / p.name,
        Path.cwd() / "green_digital_trade_streamlit_v4.0.1_github" / p.name,
    ]
    for c in candidates:
        if c.exists():
            df = pd.read_csv(c)
            df["日期"] = pd.to_datetime(df["日期"])
            return df
    raise FileNotFoundError(f"未找到数据文件: {[str(x) for x in candidates]}")

def process_by_scenario_and_time(df: pd.DataFrame, sector_filter=None, scenario_filter=None, window=3):
    """按分贸易场景与时间顺序排序，构建移动平均与滞后特征"""
    data = df.copy()
    if sector_filter and "全部" not in sector_filter:
        data = data[data["行业类别"].isin(sector_filter)]
    if scenario_filter and "全部" not in scenario_filter:
        data = data[data["贸易场景"].isin(scenario_filter)]
    
    data = data.sort_values(["行业类别", "贸易场景", "日期"]).reset_index(drop=True)
    data["成交量_移动平均_kt"] = (
        data.groupby(["行业类别", "贸易场景"])["对欧成交量_kt"]
        .transform(lambda s: s.rolling(window, min_periods=1).mean())
        .round(2)
    )
    data["碳排放强度_滞后1期"] = (
        data.groupby(["行业类别", "贸易场景"])["单均碳排放_tCO2e_t"]
        .shift(1).bfill().round(4)
    )
    data["碳成本占比_pct"] = (
        (data["单均碳排放_tCO2e_t"] * data["EU_ETS碳价_EUR_t"]) / data["单均履约成本_EUR_t"] * 100
    ).round(2)
    return data
