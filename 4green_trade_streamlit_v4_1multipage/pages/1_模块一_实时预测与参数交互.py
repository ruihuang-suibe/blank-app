import numpy as np
import pandas as pd
import streamlit as st
from core_pipeline import (
    FEATURE_COLS,
    FEATURE_LABELS,
    TARGET_COLS,
    TARGET_LABELS,
    VERSION_TAG,
    render_page_footer,
    render_sidebar_controls,
    setup_chinese_font,
    train_multi_models,
)

st.set_page_config(page_title="模块一：实时预测与参数交互", layout="wide")
setup_chinese_font()

st.title("模块一：实时预测与参数交互")
st.caption(VERSION_TAG)

cfg = render_sidebar_controls()
df = cfg["df"]
data_sig = f"{len(df)}_{round(float(df[FEATURE_COLS].sum().sum()), 4)}"
models, scaler, _, _, _ = train_multi_models(
    data_sig,
    df,
    cfg["test_size"],
    cfg["gbdt_trees"],
    cfg["lr"],
    cfg["gbdt_depth"],
    cfg["rf_depth"],
    cfg["alpha"],
)

model_choice = st.selectbox("选择预测模型", list(models.keys()), index=0)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**IoT 物理感知特征**")
    v_energy = st.slider("车船能耗指数", 0.60, 1.80, float(round(df["iot_vehicle_energy_idx"].median(), 2)), 0.05)
    cold_power = st.slider("冷链传感功耗", 0.05, 0.95, float(round(df["cold_chain_power_idx"].median(), 2)), 0.05)
    wh_load = st.slider("仓储负载率", 0.25, 0.98, float(round(df["warehouse_iot_load"].median(), 2)), 0.01)

with col2:
    st.markdown("**数字贸易路由特征**")
    speed_factor = st.slider("路由提速因子", 0.60, 1.45, float(round(df["route_speed_factor"].median(), 2)), 0.05)
    distance_k = st.slider("跨境运距(千km)", 1.0, 14.0, float(round(df["distance_k_km"].median(), 1)), 0.5)

with col3:
    st.markdown("**订单与低碳包装特征**")
    surge_idx = st.slider("订单波峰指数", 0.70, 1.90, float(round(df["order_surge_idx"].median(), 2)), 0.05)
    green_ratio = st.slider("绿色包装比例", 0.10, 0.90, float(round(df["green_packaging_ratio"].median(), 2)), 0.05)

x_input = np.array([[v_energy, cold_power, wh_load, speed_factor, distance_k, surge_idx, green_ratio]])
x_scaled = scaler.transform(x_input)

pred_selected = models[model_choice].predict(x_scaled)[0]

st.markdown("### 联合预测输出（当前选定模型）")
m1, m2, m3, m4 = st.columns(4)
m1.metric("单均碳排放(kg)", f"{pred_selected[0]:.2f}")
m2.metric("单均能耗(kWh)", f"{pred_selected[1]:.2f}")
m3.metric("配送履约时长(h)", f"{pred_selected[2]:.2f}")
m4.metric("单均履约成本($)", f"{pred_selected[3]:.2f}")

st.markdown("### 同一输入下三类模型横向预测对照")
comp_rows = []
for m_name, m_obj in models.items():
    p = m_obj.predict(x_scaled)[0]
    comp_rows.append({
        "模型": m_name,
        "单均碳排放(kg)": round(float(p[0]), 3),
        "单均能耗(kWh)": round(float(p[1]), 3),
        "配送履约时长(h)": round(float(p[2]), 3),
        "单均履约成本($)": round(float(p[3]), 3),
    })
st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

render_page_footer()
