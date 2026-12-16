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

VERSION_TAG = "版本号v3.0 | 日期:2026/12/16 | 作者:HuangRui"
DEFAULT_CSV_PATH = "data/green_trade_logistics_1200.csv"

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
    """自动适配常见中文字体，避免图表中文乱码或方框"""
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
    """在图表左下角添加固定版本备注"""
    fig.text(
        0.01,
        0.01,
        VERSION_TAG,
        fontsize=8.5,
        color="#555555",
        ha="left",
        va="bottom",
    )


def generate_fallback_df(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """无内置 CSV 时的兜底数据生成函数"""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "iot_vehicle_energy_idx": rng.uniform(0.6, 1.8, n_samples),
        "cold_chain_power_idx": rng.uniform(0.05, 0.95, n_samples),
        "warehouse_iot_load": rng.uniform(0.25, 0.98, n_samples),
        "route_speed_factor": rng.uniform(0.6, 1.45, n_samples),
        "distance_k_km": rng.uniform(1.0, 14.0, n_samples),
        "order_surge_idx": rng.uniform(0.7, 1.9, n_samples),
        "green_packaging_ratio": rng.uniform(0.1, 0.9, n_samples),
    })

    congestion = np.maximum(0.0, df["warehouse_iot_load"] - 0.75) * 18.0 + np.maximum(
        0.0, df["order_surge_idx"] - 1.4
    ) * 14.0
    speed_prem = np.power(np.maximum(df["route_speed_factor"], 0.4), 1.6)

    energy = (
        0.45 * df["distance_k_km"] * df["iot_vehicle_energy_idx"] * (0.75 + 0.35 * speed_prem)
        + 1.6 * df["cold_chain_power_idx"] * (1.0 + 0.12 * df["distance_k_km"])
        + 1.2 * df["warehouse_iot_load"] * df["order_surge_idx"]
        + rng.normal(0, 0.35, n_samples)
    )
    carbon = (
        energy * (0.68 - 0.22 * df["green_packaging_ratio"])
        + 0.4 * np.maximum(0.0, df["route_speed_factor"] - 1.0) * df["distance_k_km"]
        + rng.normal(0, 0.25, n_samples)
    )
    delivery_time = (
        18.0
        + 4.2 * df["distance_k_km"] / np.clip(df["route_speed_factor"], 0.5, 1.6)
        + congestion
        + rng.normal(0, 2.2, n_samples)
    )
    cost = (
        6.5
        + 1.85 * df["distance_k_km"]
        + 5.5 * np.power(np.maximum(0.0, df["route_speed_factor"] - 0.9), 1.4)
        + 3.2 * df["cold_chain_power_idx"]
        + 2.4 * df["green_packaging_ratio"]
        + 2.0 * np.maximum(0.0, df["order_surge_idx"] - 1.2)
        + rng.normal(0, 1.1, n_samples)
    )

    df["carbon_per_order_kg"] = np.clip(carbon, 0.2, None)
    df["energy_per_order_kwh"] = np.clip(energy, 0.5, None)
    df["delivery_time_h"] = np.clip(delivery_time, 12.0, None)
    df["cost_per_order_usd"] = np.clip(cost, 2.0, None)
    return df


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """数据清洗：字段对齐/衍生、去重、缺失值填补与分位数异常值处理"""
    df = raw_df.copy()
    stats = {"raw_rows": len(df)}

    alias_map = {
        "Distance_KM": "distance_k_km",
        "distance_km": "distance_k_km",
        "Carbon_Emission_kgCO2e": "carbon_per_order_kg",
        "carbon_emission": "carbon_per_order_kg",
        "Delivery_Days": "delivery_time_h",
        "Shipping_Cost": "cost_per_order_usd",
        "shipping_cost": "cost_per_order_usd",
    }
    for src, dst in alias_map.items():
        if src in df.columns and dst not in df.columns:
            if dst == "distance_k_km":
                df[dst] = pd.to_numeric(df[src], errors="coerce") / 1000.0
            elif dst == "delivery_time_h":
                df[dst] = pd.to_numeric(df[src], errors="coerce") * 24.0
            else:
                df[dst] = pd.to_numeric(df[src], errors="coerce")

    if "iot_vehicle_energy_idx" not in df.columns:
        eco = pd.to_numeric(df.get("Is_Eco_Friendly", 0), errors="coerce").fillna(0)
        df["iot_vehicle_energy_idx"] = np.where(eco > 0.5, 0.78, 1.25)

    if "cold_chain_power_idx" not in df.columns:
        weight = pd.to_numeric(df.get("Package_Weight_KG", 5.0), errors="coerce").fillna(5.0)
        df["cold_chain_power_idx"] = np.clip(weight / 25.0, 0.05, 0.95)

    if "warehouse_iot_load" not in df.columns:
        traffic_map = {"Low": 0.40, "Moderate": 0.62, "High": 0.80, "Severe": 0.94}
        if "Traffic_Conditions" in df.columns:
            df["warehouse_iot_load"] = df["Traffic_Conditions"].map(traffic_map).fillna(0.60)
        else:
            df["warehouse_iot_load"] = 0.60

    if "route_speed_factor" not in df.columns:
        df["route_speed_factor"] = 1.0
    if "distance_k_km" not in df.columns:
        df["distance_k_km"] = 5.0
    if "order_surge_idx" not in df.columns:
        weight = pd.to_numeric(df.get("Package_Weight_KG", 5.0), errors="coerce").fillna(5.0)
        df["order_surge_idx"] = np.clip(0.8 + weight / 15.0, 0.7, 1.9)
    if "green_packaging_ratio" not in df.columns:
        eco = pd.to_numeric(df.get("Is_Eco_Friendly", 0), errors="coerce").fillna(0)
        df["green_packaging_ratio"] = np.where(eco > 0.5, 0.75, 0.25)

    if "energy_per_order_kwh" not in df.columns:
        if "carbon_per_order_kg" in df.columns:
            df["energy_per_order_kwh"] = pd.to_numeric(df["carbon_per_order_kg"], errors="coerce") / 0.55
        else:
            df["energy_per_order_kwh"] = df["distance_k_km"] * df["iot_vehicle_energy_idx"] * 0.8

    if "carbon_per_order_kg" not in df.columns:
        df["carbon_per_order_kg"] = df["energy_per_order_kwh"] * (0.65 - 0.2 * df["green_packaging_ratio"])

    if "delivery_time_h" not in df.columns:
        df["delivery_time_h"] = 16.0 + 4.0 * df["distance_k_km"] / np.clip(df["route_speed_factor"], 0.5, 1.6)

    if "cost_per_order_usd" not in df.columns:
        df["cost_per_order_usd"] = 6.0 + 1.8 * df["distance_k_km"] + 3.0 * df["green_packaging_ratio"]

    before_dedup = len(df)
    df = df.drop_duplicates()
    stats["removed_duplicates"] = before_dedup - len(df)

    all_cols = FEATURE_COLS + TARGET_COLS
    for col in all_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in all_cols:
        low, high = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lower=low, upper=high)

    df["carbon_per_order_kg"] = df["carbon_per_order_kg"].clip(lower=0.2)
    df["energy_per_order_kwh"] = df["energy_per_order_kwh"].clip(lower=0.5)
    df["delivery_time_h"] = df["delivery_time_h"].clip(lower=12.0)
    df["cost_per_order_usd"] = df["cost_per_order_usd"].clip(lower=2.0)

    stats["clean_rows"] = len(df)
    return df[all_cols].reset_index(drop=True), stats


@st.cache_resource
def fit_all_models(
    df_hash_key: str,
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
    for name, model in models.items():
        model.fit(X_train_s, Y_train)
        pred = model.predict(X_test_s)
        for idx, t_col in enumerate(TARGET_COLS):
            yt, yp = Y_test[:, idx], pred[:, idx]
            rows.append({
                "模型": name,
                "目标指标": TARGET_LABELS[t_col],
                "RMSE": round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
                "MAE": round(float(mean_absolute_error(yt, yp)), 4),
                "R2": round(float(r2_score(yt, yp)), 4),
            })

    return models, scaler, pd.DataFrame(rows)


def build_heatmap(gbdt_model: MultiOutputRegressor):
    matrix = np.array([est.feature_importances_ for est in gbdt_model.estimators_])
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(FEATURE_COLS)))
    ax.set_xticklabels([FEATURE_LABELS[c] for c in FEATURE_COLS], rotation=22, ha="right")
    ax.set_yticks(range(len(TARGET_COLS)))
    ax.set_yticklabels([TARGET_LABELS[c] for c in TARGET_COLS])
    ax.set_title("多输出 GBDT 特征贡献度热力图")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="#111111", fontsize=8.5)
    fig.colorbar(im, ax=ax, label="特征重要性权重")
    fig.subplots_adjust(bottom=0.25)
    add_footer(fig)
    return fig


def build_scenario_chart(pred_fast: np.ndarray, pred_green: np.ndarray):
    labels = [TARGET_LABELS[c] for c in TARGET_COLS]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.bar(x - width / 2, pred_fast, width, label="激进提速低绿模式")
    ax.bar(x + width / 2, pred_green, width, label="绿色均衡调度模式")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("预测指标均值")
    ax.set_title("典型履约策略情景多维指标对比")
    ax.legend()
    fig.subplots_adjust(bottom=0.24)
    add_footer(fig)
    return fig


def main():
    st.set_page_config(page_title="绿色数字贸易履约多指标预测平台 v3.0", layout="wide")
    setup_chinese_font()

    st.title("绿色数字贸易履约多指标预测与权衡平台")
    st.caption(VERSION_TAG)

    with st.sidebar:
        st.header("数据源与划分设置")
        uploaded = st.file_uploader("上传 CSV 数据（可选）", type=["csv"])
        test_size = st.slider("测试集比例", 0.10, 0.40, 0.20, 0.05)

        st.header("模型超参数")
        gbdt_trees = st.slider("GBDT 决策树数量", 50, 400, 200, 50)
        lr = st.slider("GBDT 学习率", 0.01, 0.30, 0.06, 0.01)
        gbdt_depth = st.slider("GBDT 最大树深", 2, 8, 4, 1)
        rf_depth = st.slider("RF 最大树深", 4, 20, 12, 2)
        alpha = st.slider("Ridge 正则化系数", 0.1, 20.0, 1.0, 0.5)

        st.markdown("---")
        st.caption(VERSION_TAG)

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        source_note = f"已上传文件：{uploaded.name}"
    else:
        try:
            raw_df = pd.read_csv(DEFAULT_CSV_PATH)
            source_note = f"内置数据集：{DEFAULT_CSV_PATH}"
        except Exception:
            raw_df = generate_fallback_df(1200, 42)
            source_note = "内置仿真兜底数据集（1,200 条）"

    clean_df, stats = clean_dataset(raw_df)
    st.info(
        f"{source_note} | 原始 {stats['raw_rows']} 条，去重 {stats['removed_duplicates']} 条，清洗后有效样本 {stats['clean_rows']} 条。"
    )

    df_key = f"{len(clean_df)}_{round(float(clean_df[FEATURE_COLS].sum().sum()), 4)}"
    models, scaler, metrics_df = fit_all_models(
        df_key, clean_df, test_size, gbdt_trees, lr, gbdt_depth, rf_depth, alpha
    )

    tab1, tab2 = st.tabs(["模块一：实时预测与参数交互", "模块二：模型对比、归因与情景权衡"])

    with tab1:
        st.subheader("工况输入与四维指标实时预测")
        model_choice = st.selectbox("选择预测模型", list(models.keys()), index=0)

        c1, c2, c3 = st.columns(3)
        with c1:
            v_energy = st.slider("车船能耗指数", 0.60, 1.80, 1.15, 0.05)
            cold_power = st.slider("冷链传感功耗", 0.05, 0.95, 0.45, 0.05)
            wh_load = st.slider("仓储负载率", 0.25, 0.98, 0.65, 0.01)
        with c2:
            speed_factor = st.slider("路由提速因子", 0.60, 1.45, 1.05, 0.05)
            distance_k = st.slider("跨境运距(千km)", 1.0, 14.0, 6.5, 0.5)
        with c3:
            surge_idx = st.slider("订单波峰指数", 0.70, 1.90, 1.25, 0.05)
            green_ratio = st.slider("绿色包装比例", 0.10, 0.90, 0.50, 0.05)

        x_in = np.array([[v_energy, cold_power, wh_load, speed_factor, distance_k, surge_idx, green_ratio]])
        preds = models[model_choice].predict(scaler.transform(x_in))[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("单均碳排放(kg)", f"{preds[0]:.2f}")
        m2.metric("单均能耗(kWh)", f"{preds[1]:.2f}")
        m3.metric("配送履约时长(h)", f"{preds[2]:.2f}")
        m4.metric("单均履约成本($)", f"{preds[3]:.2f}")

    with tab2:
        st.subheader("一、 不同模型测试集精度对比（RMSE / MAE / R2）")
        st.dataframe(metrics_df, use_container_width=True)

        st.subheader("二、 多输出 GBDT 特征贡献度热力图")
        st.pyplot(build_heatmap(models["Multi-Output GBDT"]))

        st.subheader("三、 典型履约情景权衡对比")
        fast_x = np.array([[1.45, 0.70, 0.85, 1.35, distance_k, 1.60, 0.20]])
        green_x = np.array([[0.85, 0.35, 0.55, 0.92, distance_k, 1.05, 0.80]])
        pred_fast = models["Multi-Output GBDT"].predict(scaler.transform(fast_x))[0]
        pred_green = models["Multi-Output GBDT"].predict(scaler.transform(green_x))[0]

        comp_df = pd.DataFrame({
            "预测指标": [TARGET_LABELS[c] for c in TARGET_COLS],
            "激进提速低绿模式": np.round(pred_fast, 2),
            "绿色均衡调度模式": np.round(pred_green, 2),
            "差值(均衡 - 激进)": np.round(pred_green - pred_fast, 2),
        })
        st.dataframe(comp_df, use_container_width=True)
        st.pyplot(build_scenario_chart(pred_fast, pred_green))

    st.markdown("---")
    st.caption(VERSION_TAG)


if __name__ == "__main__":
    main()
