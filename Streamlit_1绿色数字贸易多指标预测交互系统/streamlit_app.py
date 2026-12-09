import streamlit as st
from gbdt_prediction_module import run_multioutput_ml_analysis
from scenario_tradeoff_module import run_scenario_tradeoff_simulation

st.set_page_config(
    page_title="绿色数字贸易跨境履约多指标预测与仿真平台",
    page_icon="🌿",
    layout="wide"
)

# 自定义页面样式与左下角固定版本/日期/作者角标
st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.65rem;
        font-weight: 700;
        color: #1B365D;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .footer-badge {
        position: fixed;
        left: 14px;
        bottom: 12px;
        z-index: 9999;
        background-color: rgba(248, 250, 252, 0.95);
        border: 1px solid #CBD5E1;
        border-left: 4px solid #1B365D;
        border-radius: 6px;
        padding: 6px 12px;
        font-size: 12px;
        color: #1E293B;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
        line-height: 1.45;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="main-header">🌿 树模型集成驱动的绿色数字贸易履约多指标预测与仿真平台</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">基于 Multi-Output GBDT 的四维履约绩效联合预测、特征归因与低碳调度反事实仿真</div>',
    unsafe_allow_html=True
)

# ==================== 侧边栏：功能模块选择与原有参数调整重算 ====================
with st.sidebar:
    st.header("⚙️ 功能模块与参数配置")
    func_choice = st.radio(
        "选择调用的功能模块",
        options=[
            "全部整合视图（模块1 + 模块2）",
            "模块1：多输出机器学习预测与特征归因",
            "模块2：绿色跨境履约情景权衡仿真"
        ],
        index=0
    )

    st.divider()
    with st.expander("📊 模块1参数：数据集与模型超参数", expanded=True):
        n_samples = st.slider("样本总量 (N)", min_value=400, max_value=3000, value=1200, step=100)
        test_size = st.slider("测试集比例", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
        gbdt_n_estimators = st.slider("GBDT 决策树数量 (n_estimators)", min_value=50, max_value=500, value=220, step=10)
        gbdt_learning_rate = st.slider("GBDT 学习率 (learning_rate)", min_value=0.01, max_value=0.20, value=0.06, step=0.01)
        gbdt_max_depth = st.slider("GBDT 最大树深 (max_depth)", min_value=2, max_value=8, value=4, step=1)
        rf_n_estimators = st.slider("RF 决策树数量", min_value=50, max_value=400, value=180, step=10)
        rf_max_depth = st.slider("RF 最大树深", min_value=4, max_value=16, value=10, step=1)
        ridge_alpha = st.number_input("Ridge 正则化系数 (alpha)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)

    with st.expander("🚚 模块2参数：跨境履约调度情景参数", expanded=True):
        distance_km = st.slider("跨境干线运距 (km)", min_value=300.0, max_value=4500.0, value=2400.0, step=100.0)
        st.markdown("**① 激进提速低绿模式**")
        agg_vehicle = st.slider("激进-IoT车船能耗指数", 0.75, 1.35, 1.18, 0.01)
        agg_cold = st.slider("激进-冷链传感功耗 (kW)", 1.2, 4.8, 3.8, 0.1)
        agg_wh = st.slider("激进-仓储IoT负载率", 0.35, 0.98, 0.88, 0.01)
        agg_speed = st.slider("激进-路由提速因子", 0.80, 1.40, 1.35, 0.01)
        agg_peak = st.slider("激进-订单波峰指数", 0.60, 1.80, 1.35, 0.05)
        agg_pkg = st.slider("激进-绿色包装比例", 0.10, 0.90, 0.20, 0.05)

        st.markdown("**② 绿色均衡调度模式**")
        grn_vehicle = st.slider("绿色-IoT车船能耗指数", 0.75, 1.35, 0.94, 0.01)
        grn_cold = st.slider("绿色-冷链传感功耗 (kW)", 1.2, 4.8, 2.3, 0.1)
        grn_wh = st.slider("绿色-仓储IoT负载率", 0.35, 0.98, 0.64, 0.01)
        grn_speed = st.slider("绿色-路由提速因子", 0.80, 1.40, 0.92, 0.01)
        grn_peak = st.slider("绿色-订单波峰指数", 0.60, 1.80, 1.15, 0.05)
        grn_pkg = st.slider("绿色-绿色包装比例", 0.10, 0.90, 0.80, 0.05)

    recompute_btn = st.button("🔄 应用参数并重新计算", type="primary", use_container_width=True)

    st.divider()
    with st.expander("ℹ️ 页面左下角信息设置", expanded=False):
        app_version = st.text_input("版本号", value="v1.0.0")
        app_date = st.text_input("日期", value="2026-12-08")
        app_author = st.text_input("作者", value="课程论文作者")

# ==================== 调用独立功能模块执行计算 ====================
# 模块1始终作为基础模型训练入口被调用，保证模块2可基于训练好的 GBDT 进行反事实推理
res_m1 = run_multioutput_ml_analysis(
    n_samples=n_samples,
    test_size=test_size,
    gbdt_n_estimators=gbdt_n_estimators,
    gbdt_learning_rate=gbdt_learning_rate,
    gbdt_max_depth=gbdt_max_depth,
    rf_n_estimators=rf_n_estimators,
    rf_max_depth=rf_max_depth,
    ridge_alpha=ridge_alpha
)

agg_dict = {
    "vehicle_idx": agg_vehicle,
    "cold_power": agg_cold,
    "wh_load": agg_wh,
    "speed_fac": agg_speed,
    "order_peak": agg_peak,
    "green_pkg": agg_pkg
}
grn_dict = {
    "vehicle_idx": grn_vehicle,
    "cold_power": grn_cold,
    "wh_load": grn_wh,
    "speed_fac": grn_speed,
    "order_peak": grn_peak,
    "green_pkg": grn_pkg
}

res_m2 = run_scenario_tradeoff_simulation(
    trained_gbdt=res_m1["trained_gbdt"],
    distance_km=distance_km,
    agg_params=agg_dict,
    grn_params=grn_dict
)

# ==================== 主界面图形与指标展示 ====================
if func_choice in ["全部整合视图（模块1 + 模块2）", "模块1：多输出机器学习预测与特征归因"]:
    st.subheader("📈 模块一：Multi-Output GBDT 多指标联合预测与特征贡献归因")
    gbdt_metrics = res_m1["metrics_df"][res_m1["metrics_df"]["对比模型"] == "Multi-Output GBDT (核心模型)"]
    cols = st.columns(4)
    for col, (_, row) in zip(cols, gbdt_metrics.iterrows()):
        col.metric(
            label=f"{row['预测目标指标']} 决定系数 R²",
            value=f"{row['R2']:.4f}",
            delta=f"RMSE: {row['RMSE']:.4f}"
        )

    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        st.pyplot(res_m1["fig_heatmap"], use_container_width=True)
    with col_right:
        st.markdown("**三组多输出模型测试集精度对比表**")
        st.dataframe(res_m1["metrics_df"], use_container_width=True, height=320, hide_index=True)

    st.markdown("**四维目标预测值与真实观测值拟合诊断图**")
    st.pyplot(res_m1["fig_fit"], use_container_width=True)

if func_choice in ["全部整合视图（模块1 + 模块2）", "模块2：绿色跨境履约情景权衡仿真"]:
    st.divider()
    st.subheader("⚖️ 模块二：跨境绿色履约调度策略反事实情景仿真与灵敏度权衡")
    comp_df = res_m2["comparison_df"]
    m_cols = st.columns(4)
    for col, (_, row) in zip(m_cols, comp_df.iterrows()):
        col.metric(
            label=f"{row['绩效指标']} (绿色调度)",
            value=f"{row['绿色均衡调度模式']:.2f}",
            delta=f"{row['变化幅度 (%)']:+.1f}% vs 激进模式",
            delta_color="inverse" if "时长" not in row["绩效指标"] else "normal"
        )

    st.pyplot(res_m2["fig_tradeoff"], use_container_width=True)

    col_c1, col_c2 = st.columns([1.45, 1.0])
    with col_c1:
        st.pyplot(res_m2["fig_curve"], use_container_width=True)
    with col_c2:
        st.markdown("**双调度策略四维预测数值对比明细**")
        st.dataframe(comp_df, use_container_width=True, height=230, hide_index=True)

# ==================== 左下角固定角标（版本号、日期、作者） ====================
st.markdown(
    f"""
    <div class="footer-badge">
        <strong>版本号：</strong>{app_version} &nbsp;|&nbsp;
        <strong>日期：</strong>{app_date} &nbsp;|&nbsp;
        <strong>作者：</strong>{app_author}
    </div>
    """,
    unsafe_allow_html=True
)
