"""
绿色数字贸易多指标预测与CBAM履约交互系统 (app.py)
版本: V.4.0.1 | 作者: 黄蕊 | 日期: 2026-12-20
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
from data_processing import load_raw_data, process_by_scenario_and_time, OFFICIAL_SOURCES
from model_pipeline import train_and_evaluate, FEATURE_COLS, TARGET_COLS
from forecasting import load_forecast_data, custom_scenario_simulation

# 1. 页面配置
st.set_page_config(
    page_title="绿色数字贸易多指标预测系统 V4.0.1",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* 全局淡黄色基调 + 明亮留白 */
    .stApp {
        background-color: #FFFDF5;
        color: #1D1D1F;
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #FAF5E4;
        border-right: 1px solid #EAE2C6;
    }
    /* 苹果风灵动岛 (Dynamic Island) */
    .dynamic-island {
        background: #1D1D1F;
        color: #FFFDF5;
        border-radius: 999px;
        padding: 10px 26px;
        display: inline-flex;
        align-items: center;
        gap: 18px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.14);
        margin-bottom: 18px;
        font-size: 0.92rem;
        letter-spacing: 0.02em;
    }
    .island-dot {
        width: 8px; height: 8px;
        border-radius: 50%;
        background: #34C759;
        display: inline-block;
        box-shadow: 0 0 8px #34C759;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #EFE8D0;
        border-radius: 18px;
        padding: 20px 22px;
        box-shadow: 0 4px 16px rgba(180, 160, 100, 0.08);
    }
    .kpi-label { font-size: 0.85rem; color: #6E6E73; margin-bottom: 6px; }
    .kpi-value { font-size: 1.75rem; font-weight: 700; color: #1D1D1F; }
    .kpi-sub { font-size: 0.78rem; color: #2D6A4F; margin-top: 4px; }
    .footer-meta {
        font-size: 0.78rem;
        color: #6E6E73;
        border-top: 1px solid #E6DEC2;
        padding-top: 12px;
        margin-top: 24px;
        line-height: 1.65;
    }
</style>
""", unsafe_allow_html=True)

# 加载基础数据
raw_df = load_raw_data(BASE_DIR / "green_digital_trade_raw_1200.csv")
forecast_df = load_forecast_data(BASE_DIR / "cbam_future_5year_forecast_2027_2031.csv")

# 侧边栏：图表替代导航 + 模型超参数 + 左下角版本信息
with st.sidebar:
    st.markdown("### 🌿 绿色数字贸易平台")
    nav = st.radio(
        "功能模块导航",
        [
            "🏠 项目介绍与SLR综述",
            "🧹 数据来源与处理",
            "🧠 模型介绍与实现",
            "📊 特征分布与归因",
            "📈 未来5年预测与仿真"
        ],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**⚙️ 模型参数配置（可修改重算）**")
    n_est = st.slider("GBDT 树数量 (n_estimators)", 80, 350, 220, step=20)
    lr = st.slider("学习率 (learning_rate)", 0.02, 0.20, 0.06, step=0.01)
    max_d = st.slider("最大树深 (max_depth)", 2, 8, 4, step=1)
    ma_win = st.slider("时间序列滑动窗口 (月)", 2, 6, 3, step=1)
    recalc_btn = st.button("🔄 应用参数并重新计算", use_container_width=True)

    st.markdown("""
    <div class="footer-meta">
        <b>版本V.4.0.1</b><br>
        日期：2026-12-20<br>
        作者：黄蕊
    </div>
    """, unsafe_allow_html=True)

# 顶部灵动岛
st.markdown(f"""
<div style="text-align:center;">
    <div class="dynamic-island">
        <span class="island-dot"></span>
        <span><b>CBAM 2026 正式开征</b></span>
        <span style="opacity:0.5;">|</span>
        <span>当前模块：{nav}</span>
        <span style="opacity:0.5;">|</span>
        <span>样本量：1,200 条（5年6大行业）</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 训练模型（缓存或在点击重算时更新）
@st.cache_resource
def get_models(n_estimators, learning_rate, max_depth):
    return train_and_evaluate(raw_df, n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth)

if recalc_btn:
    st.cache_resource.clear()

fitted_models, metrics_df, imp_df = get_models(n_est, lr, max_d)

# 页面路由
if nav == "🏠 项目介绍与SLR综述":
    st.title("中国绿色数字贸易应对欧盟碳关税（CBAM）多指标预测系统")
    st.markdown("基于 **vom Brocke et al. (2009) SLR 五步法** 与 **Multi-Output GBDT**，覆盖钢铁、铝、水泥、化肥、电力与氢气六大受控行业。")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="kpi-card"><div class="kpi-label">核心覆盖行业</div><div class="kpi-value">6 大行业</div><div class="kpi-sub">钢/铝/水泥/化肥/电/氢</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="kpi-card"><div class="kpi-label">官方校准样本量</div><div class="kpi-value">1,200 条</div><div class="kpi-sub">2022—2026 (60个月)</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="kpi-card"><div class="kpi-label">SLR 核心文献</div><div class="kpi-value">10 篇</div><div class="kpi-sub">中文4篇 + 外文6篇</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="kpi-card"><div class="kpi-label">未来预测跨度</div><div class="kpi-value">5 年</div><div class="kpi-sub">2027—2031 成交量走势</div></div>', unsafe_allow_html=True)
    
    st.markdown("### 官方政策与研究背景")
    for k, v in OFFICIAL_SOURCES.items():
        st.markdown(f"- **{k}**：{v}")

elif nav == "🧹 数据来源与处理":
    st.title("数据来源与时间序列—贸易场景处理")
    col1, col2 = st.columns(2)
    with col1:
        sec_sel = st.multiselect("筛选行业", ["全部"] + sorted(raw_df["行业类别"].unique().tolist()), default=["全部"])
    with col2:
        sc_sel = st.multiselect("筛选贸易场景", ["全部"] + sorted(raw_df["贸易场景"].unique().tolist()), default=["全部"])
    
    proc_df = process_by_scenario_and_time(raw_df, sec_sel, sc_sel, window=ma_win)
    st.markdown(f"当前筛选后记录数：**{len(proc_df)} 条**（已按行业类别 → 贸易场景 → 日期排序，并计算 {ma_win} 个月移动平均与滞后特征）")
    st.dataframe(proc_df.head(50), use_container_width=True)

elif nav == "🧠 模型介绍与实现":
    st.title("Multi-Output GBDT 模型对比与性能评估")
    st.markdown("对比 **Multi-Output Ridge（线性基线）**、**Multi-Output RF（Bagging 集成）** 与 **Multi-Output GBDT（核心 Boosting 模型）**。")
    st.dataframe(metrics_df, use_container_width=True)
    
    fig, ax = plt.subplots(figsize=(10, 4.2))
    sns.barplot(data=metrics_df, x="预测目标", y="R2", hue="模型", palette=["#C4A484", "#4A7C59", "#1D4E3E"], ax=ax)
    ax.set_ylim(0.5, 1.02)
    ax.set_title("各模型在四维履约目标上的 R² 决定系数对比")
    ax.set_facecolor("#FFFDF5")
    fig.patch.set_facecolor("#FFFDF5")
    st.pyplot(fig)

elif nav == "📊 特征分布与归因":
    st.title("特征分布与 GBDT 节点分裂特征贡献度")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.heatmap(imp_df, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax)
    ax.set_title("7 维 IoT/贸易输入特征对 4 维履约输出目标的贡献度热力图")
    fig.patch.set_facecolor("#FFFDF5")
    st.pyplot(fig)
    
    feat_pick = st.selectbox("选择查看分布的特征", FEATURE_COLS)
    fig2, ax2 = plt.subplots(figsize=(10, 3.6))
    sns.histplot(data=raw_df, x=feat_pick, hue="贸易场景", kde=True, palette="muted", ax=ax2)
    ax2.set_facecolor("#FFFDF5")
    fig2.patch.set_facecolor("#FFFDF5")
    st.pyplot(fig2)

elif nav == "📈 未来5年预测与仿真":
    st.title("2027—2031 未来5年对欧成交量预测与实时交互仿真")
    sec_f = st.selectbox("选择预测行业", sorted(forecast_df["行业类别"].unique().tolist()))
    sub_f = forecast_df[forecast_df["行业类别"] == sec_f]
    
    fig, ax = plt.subplots(figsize=(10, 4.2))
    sns.lineplot(data=sub_f, x="预测年份", y="预测对欧成交量_kt", hue="贸易场景", marker="o", linewidth=2.4, ax=ax)
    ax.set_title(f"{sec_f} 行业 2027—2031 年不同贸易场景下对欧成交量预测 (千吨 kt)")
    ax.set_facecolor("#FFFDF5")
    fig.patch.set_facecolor("#FFFDF5")
    st.pyplot(fig)
    st.dataframe(sub_f, use_container_width=True)
    
    st.markdown("### 🎛️ 实时多指标反事实仿真器")
    sc1, sc2, sc3, sc4 = st.columns(4)
    v_idx = sc1.slider("IoT车船能耗指数", 0.75, 1.35, 0.95)
    c_pow = sc2.slider("冷链传感功耗 (kW)", 1.2, 4.8, 2.5)
    w_ld = sc3.slider("仓储IoT负载率", 0.35, 0.98, 0.64)
    s_fac = sc4.slider("路由提速因子", 0.80, 1.40, 0.92)
    sc5, sc6, sc7 = st.columns(3)
    d_km = sc5.slider("跨境运距 (km)", 300.0, 9500.0, 2400.0)
    o_pk = sc6.slider("订单波峰指数", 0.60, 1.80, 1.05)
    g_pk = sc7.slider("绿色包装比例", 0.10, 0.90, 0.80)
    
    sim_res = custom_scenario_simulation(fitted_models["Multi-Output GBDT"], v_idx, c_pow, w_ld, s_fac, d_km, o_pk, g_pk)
    rc1, rc2, rc3, rc4 = st.columns(4)
    for col, (k, v) in zip([rc1, rc2, rc3, rc4], sim_res.items()):
        col.metric(k, v)
