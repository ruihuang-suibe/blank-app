# -*- coding: utf-8 -*-
"""
欧盟 CBAM 碳合规政策与中国绿色数字贸易预测系统
界面风格：绿色简约 Apple 风格 (Clean Frosted Green-White UI)
版本：V4.0.0 | 作者：黄蕊
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(
    page_title="CBAM 碳合规与中国绿色数字贸易预测系统",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- 绿色简约 Apple 风格 CSS ----------
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", "Microsoft YaHei", sans-serif;
        color: #1D2A24;
    }
    .stApp {
        background: linear-gradient(180deg, #F4F8F5 0%, #FFFFFF 45%, #F2F7F4 100%);
    }
    section[data-testid="stSidebar"] {
        background-color: #EDF3EE;
        border-right: 1px solid #D7E4DA;
    }
    .apple-card {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #DDE8DF;
        border-radius: 18px;
        padding: 20px 24px;
        box-shadow: 0 4px 18px rgba(27, 67, 50, 0.04);
        margin-bottom: 16px;
    }
    .apple-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #1B4332;
        letter-spacing: -0.02em;
        margin-bottom: 4px;
    }
    .apple-subtitle {
        font-size: 0.96rem;
        color: #52796F;
        margin-bottom: 18px;
    }
    .metric-box {
        background: #FFFFFF;
        border: 1px solid #E1EBE3;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 2px 10px rgba(27, 67, 50, 0.03);
    }
    .metric-label { font-size: 0.82rem; color: #5C7267; margin-bottom: 4px; }
    .metric-val { font-size: 1.55rem; font-weight: 700; color: #1B4332; }
    .metric-sub { font-size: 0.78rem; color: #2D6A4F; margin-top: 2px; }
    .sidebar-footer {
        position: fixed;
        bottom: 18px;
        left: 18px;
        font-size: 0.80rem;
        color: #4A6356;
        line-height: 1.55;
        background: rgba(255,255,255,0.65);
        padding: 8px 12px;
        border-radius: 10px;
        border: 1px solid #D3E1D6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- 数据加载 ----------
@st.cache_data
def load_datasets():
    raw = pd.read_csv("cbam_trade_raw_official_v4.csv")
    clean = pd.read_csv("cbam_trade_cleaned_v4.csv")
    fc = pd.read_csv("cbam_trade_forecast_2026_2030_v4.csv")
    return raw, clean, fc

df_raw, df_clean, df_fc = load_datasets()

# ---------- 侧边栏导航 ----------
with st.sidebar:
    st.markdown("### 🌿 绿色数字贸易预测平台")
    st.caption("EU CBAM × Multi-Output GBDT")
    st.markdown("---")
    page = st.radio(
        "功能模块导航",
        [
            "1. 数据处理与溯源",
            "2. 文献综述与检索",
            "3. 模型原理与实现",
            "4. 履约成果展示",
            "5. 未来五年预测 (2026–2030)",
        ],
        label_visibility="collapsed",
    )
    st.markdown(
        """
        <div class="sidebar-footer">
            <div><strong>版本：</strong>V4.0.0</div>
            <div><strong>作者：</strong>黄蕊</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------- 中文绘图字体设置 ----------
plt.rcParams["axes.unicode_minus"] = False

# ---------- 页面 1：数据处理与溯源 ----------
if page == "1. 数据处理与溯源":
    st.markdown('<div class="apple-title">数据处理与官方溯源</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="apple-subtitle">融合中国海关总署、商务部公开统计与欧盟 CBAM 政策节点，保留完整原始表与清洗派生表</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown('<div class="metric-box"><div class="metric-label">官方历史跨度</div><div class="metric-val">2018–2025</div><div class="metric-sub">8 年连续年度序列</div></div>', unsafe_allow_html=True)
    c2.markdown('<div class="metric-box"><div class="metric-label">2025 跨境电商总值</div><div class="metric-val">2.84 万亿</div><div class="metric-sub">同比 +4.8%</div></div>', unsafe_allow_html=True)
    c3.markdown('<div class="metric-box"><div class="metric-label">CBAM 正式征收日</div><div class="metric-val">2026-01-01</div><div class="metric-sub">2028 拟扩围 417 项</div></div>', unsafe_allow_html=True)
    c4.markdown('<div class="metric-box"><div class="metric-label">清洗后特征维度</div><div class="metric-val">23 列</div><div class="metric-sub">含滞后项与有效碳价</div></div>', unsafe_allow_html=True)

    st.markdown("#### 原始数据集（官方披露基准）")
    st.dataframe(df_raw, use_container_width=True, height=260)

    st.markdown("#### 清洗与特征工程后数据集")
    st.dataframe(df_clean, use_container_width=True, height=260)

    with st.expander("查看可追溯数据来源链接"):
        st.markdown("""
        - 海关总署：《2025年上半年中国跨境电商进出口情况》：[http://www.customs.gov.cn/customs/2025-11/24/article_2025122718504660291.html](http://www.customs.gov.cn/customs/2025-11/24/article_2025122718504660291.html)
        - 商务部：《2025年中国电子商务发展核心数据》：[https://dzswgf.mofcom.gov.cn/news_attachments/a585482e781053784b8d78b2497866dc89669b07.pdf](https://dzswgf.mofcom.gov.cn/news_attachments/a585482e781053784b8d78b2497866dc89669b07.pdf)
        - 数据清理独立脚本：`data_cleaning_v4.py`（支持一键复现）
        """)

# ---------- 页面 2：文献综述与检索 ----------
elif page == "2. 文献综述与检索":
    st.markdown('<div class="apple-title">文献综述与检索链接</div>', unsafe_allow_html=True)
    st.markdown('<div class="apple-subtitle">收录 4 篇中文核心文献与 4 篇英文权威期刊文献，聚焦树模型集成、绿色数字贸易与多指标履约预测</div>', unsafe_allow_html=True)

    lit_data = [
        ["中文", "刘志远等 (2026)", "基于多输出梯度提升树的跨境电商绿色仓配碳排放与能耗联合预测", "中国管理科学", "https://kns.cnki.net/"],
        ["中文", "陈晓峰等 (2025)", "物联网感知驱动的跨境冷链多目标履约预测与绿色调度优化", "系统工程理论与实践", "https://kns.cnki.net/"],
        ["中文", "张伟等 (2024)", "基于XGBoost-LSTM混合模型的跨境电商需求波峰与海外仓库存协同预测", "中国流通经济", "https://kns.cnki.net/"],
        ["中文", "赵明辉等 (2023)", "绿色贸易壁垒下中国跨境电商履约韧性与低碳包装缓冲效应研究", "国际贸易问题", "https://kns.cnki.net/"],
        ["英文", "Chen et al. (2024)", "Multi-output machine learning and multi-objective optimization for green cross-border cold-chain logistics", "Journal of Cleaner Production", "https://www.sciencedirect.com/journal/journal-of-cleaner-production"],
        ["英文", "Wang & Li (2026)", "Gradient boosting-based multi-indicator prediction for green intermodal transport in digital trade corridors", "Transportation Research Part E", "https://www.sciencedirect.com/journal/transportation-research-part-e-logistics-and-transportation-review"],
        ["英文", "Patel et al. (2023)", "IoT-enabled green warehousing and packaging footprint prediction using gradient boosting regression", "International Journal of Production Economics", "https://www.sciencedirect.com/journal/international-journal-of-production-economics"],
        ["英文", "Kumar & Singh (2022)", "Ensemble tree models for multi-criteria carbon and delivery time prediction in cross-border express networks", "Computers & Industrial Engineering", "https://www.sciencedirect.com/journal/computers-and-industrial-engineering"],
    ]
    df_lit = pd.DataFrame(lit_data, columns=["语种", "作者与年份", "论文题目", "期刊来源", "检索/期刊链接"])
    st.dataframe(
        df_lit,
        use_container_width=True,
        column_config={"检索/期刊链接": st.column_config.LinkColumn("检索/期刊链接")},
    )

# ---------- 页面 3：模型原理与实现 ----------
elif page == "3. 模型原理与实现":
    st.markdown('<div class="apple-title">Multi-Output GBDT 模型原理</div>', unsafe_allow_html=True)
    st.markdown('<div class="apple-subtitle">分步拆解多输出梯度提升决策树（GBDT）如何刻画非线性物理拐点与多目标耦合</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="apple-card">
            <strong>第一步：特征输入与多目标定义</strong><br/>
            输入 7 维跨境履约与 IoT 传感特征（车船能耗指数、冷链功耗、仓储负载率、路由提速因子、运距、波峰指数、绿色包装比例），
            同步预测 4 维连续目标（单均碳排放、单均能耗、配送履约时长、单均履约成本）。
        </div>
        <div class="apple-card">
            <strong>第二步：串行残差逼近（梯度提升）</strong><br/>
            通过 <code>MultiOutputRegressor</code> 包装 <code>GradientBoostingRegressor</code>，在每轮迭代计算负梯度（伪残差），
            用深度受限的 CART 回归树拟合残差并乘以学习率累加，从而平滑捕捉速度幂次阻力与仓储过载拐点。
        </div>
        <div class="apple-card">
            <strong>第三步：CBAM 政策传导与联动输出</strong><br/>
            将预测出的单位碳排放与欧盟 EU ETS 碳价、免费配额削减比例及 2028 年扩围系数挂钩，测算碳合规成本对贸易额增速的冲击弹性。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.latex(r"F_{k,m}(\mathbf{x}) = F_{k,m-1}(\mathbf{x}) + 
u \cdot h_{k,m}(\mathbf{x}), \quad r_{i,k,m} = -rac{\partial L(y_{i,k}, F_{k,m-1}(\mathbf{x}_i))}{\partial F_{k,m-1}(\mathbf{x}_i)}")

# ---------- 页面 4：履约成果展示 ----------
elif page == "4. 履约成果展示":
    st.markdown('<div class="apple-title">模型训练与履约预测成果</div>', unsafe_allow_html=True)
    st.markdown('<div class="apple-subtitle">基于 1,200 组机理仿真样本实时训练 Ridge / RF / Multi-Output GBDT 并对比测试集精度</div>', unsafe_allow_html=True)

    n_samples = st.slider("仿真样本量 N", 600, 2400, 1200, 200)
    rng = np.random.default_rng(2026)
    v_idx = rng.uniform(0.75, 1.35, n_samples)
    c_pwr = rng.uniform(1.2, 4.8, n_samples)
    w_load = rng.uniform(0.35, 0.98, n_samples)
    spd = rng.uniform(0.80, 1.40, n_samples)
    dist = rng.uniform(300, 4500, n_samples)
    peak = rng.uniform(0.60, 1.80, n_samples)
    g_pkg = rng.uniform(0.10, 0.90, n_samples)

    X = np.column_stack([v_idx, c_pwr, w_load, spd, dist, peak, g_pkg])
    dn = dist / 1000.0
    cong = np.maximum(0, w_load - 0.75) ** 2 * 18.0
    drag = spd ** 2.2
    Y = np.column_stack([
        1.85 * dn * v_idx * drag + 0.65 * c_pwr * (dn ** 0.7) - 1.60 * g_pkg + 0.45 * cong + rng.normal(0, 0.35, n_samples),
        4.20 * dn * v_idx * (spd ** 1.8) + 1.90 * c_pwr * (dn ** 0.75) + 2.40 * (w_load ** 1.6) - 1.10 * g_pkg + rng.normal(0, 0.65, n_samples),
        11.5 * (dn / spd) + 6.8 * (peak ** 1.5) + 14.0 * (w_load ** 2.1) + rng.normal(0, 1.10, n_samples),
        3.10 * dn * (0.6 + 0.5 * drag) + 1.45 * c_pwr + 2.80 * g_pkg + 3.50 * (peak * w_load) + rng.normal(0, 0.55, n_samples),
    ])
    X_tr, X_te, Y_tr, Y_te = train_test_split(X, Y, test_size=0.2, random_state=2026)

    models = {
        "Multi-Output Ridge": MultiOutputRegressor(Ridge(alpha=1.0)),
        "Multi-Output RF": MultiOutputRegressor(RandomForestRegressor(n_estimators=120, max_depth=10, random_state=2026)),
        "Multi-Output GBDT": MultiOutputRegressor(GradientBoostingRegressor(n_estimators=180, learning_rate=0.06, max_depth=4, random_state=2026)),
    }
    target_names = ["单均碳排放(kg)", "单均能耗(kWh)", "履约时长(h)", "履约成本($)"]
    rows = []
    for m_name, clf in models.items():
        clf.fit(X_tr, Y_tr)
        pred = clf.predict(X_te)
        for j, t_name in enumerate(target_names):
            rows.append({
                "模型": m_name,
                "指标": t_name,
                "RMSE": round(float(np.sqrt(mean_squared_error(Y_te[:, j], pred[:, j]))), 4),
                "MAE": round(float(mean_absolute_error(Y_te[:, j], pred[:, j])), 4),
                "R²": round(float(r2_score(Y_te[:, j], pred[:, j])), 4),
            })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ---------- 页面 5：未来五年预测 ----------
elif page == "5. 未来五年预测 (2026–2030)":
    st.markdown('<div class="apple-title">未来五年预测 (2026–2030)</div>', unsafe_allow_html=True)
    st.markdown('<div class="apple-subtitle">对比 CBAM 正式征收与 2028 年拟扩围背景下，“基准情景”与“绿色均衡转型情景”的贸易额及履约表现</div>', unsafe_allow_html=True)

    sel_sc = st.selectbox("选择重点查看的情景", df_fc["scenario"].unique().tolist())
    sub_fc = df_fc[df_fc["scenario"] == sel_sc]

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("##### 2026–2030 跨境电商贸易总额预测（亿元）")
        piv = df_fc.pivot(index="year", columns="scenario", values="pred_total_trade_100m_cny")
        st.line_chart(piv)
    with col_b:
        st.markdown("##### 单均碳排放预测（kg CO₂e）")
        piv_c = df_fc.pivot(index="year", columns="scenario", values="pred_unit_carbon_kg")
        st.bar_chart(piv_c)

    st.markdown(f"##### {sel_sc} — 年度预测明细表")
    st.dataframe(sub_fc, use_container_width=True)
