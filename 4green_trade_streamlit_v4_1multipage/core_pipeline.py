import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from data_fetcher import (
    clean_and_map_real_data,
    fetch_public_logistics_orders,
    fetch_world_bank_macro,
)

VERSION_TAG = "版本号v3.0 | 日期:2026/12/16 | 作者:HuangRui"
LOCAL_CACHE_PATH = "data/real_public_logistics_cleaned.csv"

FEATURE_COLS = [
    "iot_vehicle_energy_idx",
    "cold_chain_power_idx",
    "warehouse_iot_load",
    "route_speed_factor",
    "distance_k_km",
    "order_surge_idx",
    "green_packaging_ratio",
]

FEATURE_LABELS = {
    "iot_vehicle_energy_idx": "车船能耗指数",
    "cold_chain_power_idx": "冷链传感功耗",
    "warehouse_iot_load": "仓储负载率",
    "route_speed_factor": "路由提速因子",
    "distance_k_km": "跨境运距(千km)",
    "order_surge_idx": "订单波峰指数",
    "green_packaging_ratio": "绿色包装比例",
}

TARGET_COLS = [
    "carbon_per_order_kg",
    "energy_per_order_kwh",
    "delivery_time_h",
    "cost_per_order_usd",
]

TARGET_LABELS = {
    "carbon_per_order_kg": "单均碳排放(kg)",
    "energy_per_order_kwh": "单均能耗(kWh)",
    "delivery_time_h": "配送履约时长(h)",
    "cost_per_order_usd": "单均履约成本($)",
}


def setup_chinese_font():
    """全局配置中文字体，彻底解决图表中文方块乱码"""
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "PingFang SC",
        "Arial Unicode MS",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def add_footer(fig):
    """在所有图表左下角统一标注版本、日期与作者"""
    fig.text(
        0.01,
        0.01,
        VERSION_TAG,
        fontsize=8.5,
        color="#555555",
        ha="left",
        va="bottom",
    )


def render_page_footer():
    st.markdown("---")
    st.caption(VERSION_TAG)


@st.cache_data(ttl=3600, show_spinner=False)
def load_real_public_dataset(max_rows: int = 1500) -> tuple[pd.DataFrame, dict]:
    """优先实时爬取公开真实物流数据；若网络受限则读取本地真实清洗缓存"""
    try:
        raw_df, src_name = fetch_public_logistics_orders(max_rows=max_rows)
        clean_df, stats = clean_and_map_real_data(raw_df, src_name)
        clean_df.to_csv(LOCAL_CACHE_PATH, index=False, encoding="utf-8-sig")
        return clean_df, stats
    except Exception as fetch_err:
        try:
            cached = pd.read_csv(LOCAL_CACHE_PATH)
            stats = {
                "source": f"本地真实清洗缓存 ({LOCAL_CACHE_PATH})",
                "raw_rows": len(cached),
                "after_dedup": len(cached),
                "clean_rows": len(cached),
                "note": f"实时抓取回退原因: {fetch_err}",
            }
            return cached, stats
        except Exception as cache_err:
            raise RuntimeError(f"无法获取公开真实数据且无本地缓存: {fetch_err} | {cache_err}")


@st.cache_data(ttl=3600, show_spinner=False)
def load_world_bank_real_macro() -> pd.DataFrame:
    return fetch_world_bank_macro()


def render_sidebar_controls() -> dict:
    """同 v2 一致的侧边栏全局控制面板"""
    with st.sidebar:
        st.header("全局模型与数据配置")
        uploaded = st.file_uploader("上传外部真实 CSV（可选）", type=["csv"])
        max_rows = st.slider("公开数据爬取样本上限", 500, 3000, 1500, 250)
        test_size = st.slider("测试集比例", 0.10, 0.40, 0.20, 0.05)

        st.subheader("核心模型超参数")
        gbdt_trees = st.slider("GBDT 决策树数量", 50, 400, 200, 50)
        lr = st.slider("GBDT 学习率", 0.01, 0.30, 0.06, 0.01)
        gbdt_depth = st.slider("GBDT 最大树深", 2, 8, 4, 1)
        rf_depth = st.slider("RF 最大树深", 4, 20, 12, 2)
        alpha = st.slider("Ridge 正则化系数", 0.1, 20.0, 1.0, 0.5)

        if st.button("刷新重新爬取公开真实数据"):
            st.cache_data.clear()
            st.rerun()

        st.markdown("---")
        st.caption(VERSION_TAG)

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        clean_df, stats = clean_and_map_real_data(raw_df, f"用户上传真实文件: {uploaded.name}")
    else:
        clean_df, stats = load_real_public_dataset(max_rows=max_rows)

    return {
        "df": clean_df,
        "stats": stats,
        "test_size": test_size,
        "gbdt_trees": gbdt_trees,
        "lr": lr,
        "gbdt_depth": gbdt_depth,
        "rf_depth": rf_depth,
        "alpha": alpha,
    }


@st.cache_resource
def train_multi_models(
    data_sig: str,
    df: pd.DataFrame,
    test_size: float,
    gbdt_trees: int,
    lr: float,
    gbdt_depth: int,
    rf_depth: int,
    alpha: float,
):
    X = df[FEATURE_COLS].values
    Y = df[TARGET_COLS].values

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Multi-Output GBDT": MultiOutputRegressor(
            GradientBoostingRegressor(
                n_estimators=gbdt_trees,
                learning_rate=lr,
                max_depth=gbdt_depth,
                random_state=42,
            )
        ),
        "Multi-Output RF": MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=rf_depth,
                random_state=42,
                n_jobs=-1,
            )
        ),
        "Ridge 线性基线": MultiOutputRegressor(Ridge(alpha=alpha)),
    }

    rows = []
    preds_map = {}
    for name, model in models.items():
        model.fit(X_train_s, Y_train)
        pred = model.predict(X_test_s)
        preds_map[name] = pred
        for idx, t_col in enumerate(TARGET_COLS):
            yt, yp = Y_test[:, idx], pred[:, idx]
            rows.append({
                "模型": name,
                "预测目标": TARGET_LABELS[t_col],
                "RMSE": round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
                "MAE": round(float(mean_absolute_error(yt, yp)), 4),
                "R2": round(float(r2_score(yt, yp)), 4),
            })

    return models, scaler, pd.DataFrame(rows), Y_test, preds_map
