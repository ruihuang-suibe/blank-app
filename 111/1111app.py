import streamlit as st
import pandas as pd
from gbdt_prediction_module import run_multioutput_ml_analysis
from scenario_tradeoff_module import run_scenario_tradeoff_simulation
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = str(APP_DIR / "green_trade_processed_dataset.csv")
st.set_page_config(
    page_title="绿色数字贸易跨境履约多指标预测与综述平台",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义全局样式与右下角固定版本/日期/作者角标
st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.62rem;
        font-weight: 700;
        color: #1B365D;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 0.94rem;
        color: #475569;
        margin-bottom: 1.0rem;
    }
    .paper-card {
        background-color: #F8FAFC;
        border-left: 4px solid #1B365D;
        padding: 14px 18px;
        border-radius: 6px;
        margin-bottom: 14px;
        line-height: 1.7;
        color: #1E293B;
    }
    .footer-badge {
        position: fixed;
        right: 16px;
        bottom: 12px;
        z-index: 9999;
        background-color: rgba(248, 250, 252, 0.96);
        border: 1px solid #CBD5E1;
        border-left: 4px solid #1B365D;
        border-radius: 6px;
        padding: 6px 12px;
        font-size: 12px;
        color: #1E293B;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.10);
        line-height: 1.45;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-header">🌿 树模型集成方法在绿色数字贸易跨境履约多指标预测中的研究现状综述与仿真平台</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="sub-header">系统性文献综述（SLR）全景呈现 · Multi-Output GBDT 模型剖析 · 交互式多指标预测与反事实调度仿真</div>',
    unsafe_allow_html=True
)

# ==================== 侧边栏：多界面导航与参数控制 ====================
with st.sidebar:
    st.header("🧭 页面导航")
    page = st.radio(
        "点击跳转至对应功能模块页面",
        options=[
            "📄 1. 论文综述与研究全景",
            "🧠 2. Multi-Output GBDT 模型介绍",
            "📈 3. 模块一：多指标预测与特征归因",
            "⚖️ 4. 模块二：绿色履约情景权衡仿真"
        ],
        index=0
    )

    st.divider()
    st.header("⚙️ 全局仿真参数调节")
    with st.expander("📊 模块一超参数（清洗数据与模型）", expanded=(page == "📈 3. 模块一：多指标预测与特征归因")):
        raw_csv_input = st.text_input("清洗后数据集路径", value=DEFAULT_CSV_PATH)
        resolved_csv_path = (
            raw_csv_input
            if Path(raw_csv_input).is_absolute()
            else str(APP_DIR / raw_csv_input)
        )
        test_size = st.slider("测试集比例", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
        gbdt_n_estimators = st.slider("GBDT 决策树数量 (n_estimators)", min_value=50, max_value=500, value=220, step=10)
        gbdt_learning_rate = st.slider("GBDT 学习率 (learning_rate)", min_value=0.01, max_value=0.20, value=0.06, step=0.01)
        gbdt_max_depth = st.slider("GBDT 最大树深 (max_depth)", min_value=2, max_value=8, value=4, step=1)
        rf_n_estimators = st.slider("RF 决策树数量", min_value=50, max_value=400, value=180, step=10)
        rf_max_depth = st.slider("RF 最大树深", min_value=4, max_value=16, value=10, step=1)
        ridge_alpha = st.number_input("Ridge 正则化系数 (alpha)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)

    with st.expander("🚚 模块二参数（履约情景变量）", expanded=(page == "⚖️ 4. 模块二：绿色履约情景权衡仿真")):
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

    if st.button("🔄 清除缓存并重新计算", type="primary", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    with st.expander("ℹ️ 页面右下角信息设置", expanded=False):
        app_version = st.text_input("版本号", value="v2.0.0")
        app_date = st.text_input("日期", value="2026-12-09")
        app_author = st.text_input("作者", value="Huangrui")

# ==================== 缓存执行独立功能模块 ====================
@st.cache_resource(show_spinner="正在基于清洗数据集运行 Multi-Output GBDT 预测与归因模块...")
def cached_module_1(
    processed_csv_path,
    test_size,
    gbdt_n_estimators,
    gbdt_learning_rate,
    gbdt_max_depth,
    rf_n_estimators,
    rf_max_depth,
    ridge_alpha
):
    return run_multioutput_ml_analysis(
        processed_csv_path=processed_csv_path,
        test_size=test_size,
        gbdt_n_estimators=gbdt_n_estimators,
        gbdt_learning_rate=gbdt_learning_rate,
        gbdt_max_depth=gbdt_max_depth,
        rf_n_estimators=rf_n_estimators,
        rf_max_depth=rf_max_depth,
        ridge_alpha=ridge_alpha
    )

try:
    res_m1 = cached_module_1(
        resolved_csv_path,
        test_size,
        gbdt_n_estimators,
        gbdt_learning_rate,
        gbdt_max_depth,
        rf_n_estimators,
        rf_max_depth,
        ridge_alpha
    )
except FileNotFoundError as e:
    st.error(f"数据文件读取失败：{e}")
    st.stop()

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

# ==============================================================================
# 页面 1：论文综述与研究全景
# ==============================================================================
if page == "📄 1. 论文综述与研究全景":
    st.header("📄 论文核心内容与系统性文献综述（SLR）全景")

    tab_abs, tab_slr, tab_lit, tab_future = st.tabs([
        "📌 摘要与概念模型",
        "🔍 文献检索与 Cooper 定位",
        "📚 10篇中外文核心文献解构",
        "🚀 影响机制与未来展望"
    ])

    with tab_abs:
        st.subheader("摘要（Abstract）")
        st.markdown(
            """
            <div class="paper-card">
            在绿色贸易壁垒趋严与物联网（IoT）感知技术普及的双重驱动下，跨境数字贸易履约面临<strong>碳排放、能源消耗、配送时效与履约成本</strong>四维指标高度耦合的决策难题。传统的线性回归与单目标预测模型难以刻画物理阻力幂次激增与仓储过载拥堵等非单调拐点，亟需系统梳理树模型集成方法在该细分领域的赋能机制与研究进展。<br><br>
            本文锚定“<strong>树模型集成方法（以梯度提升决策树 GBDT 与随机森林 RF 为代表）在绿色数字贸易跨境履约多指标预测中的应用与影响</strong>”作为唯一深耕研究对象，严格遵循 vom Brocke 等（2009）五步系统性文献综述（SLR）框架与 Cooper（1988）文献综述分类学，对 2022—2026 年间中国知网（CNKI）、维普（CQVIP）、Web of Science 与 Scopus 数据库中高度相关的 <strong>10 篇中外文核心文献（中文 4 篇、外文 6 篇）</strong>进行结构化筛选与多维解构。<br><br>
            <strong>核心实证发现：</strong>Multi-Output GBDT 在四维指标上的预测决定系数（R²）均超过 <strong>0.97</strong>，误差较线性基线降低逾 <strong>50%</strong>；反事实情景仿真显示，绿色均衡调度策略可在配送履约时长仅微增 <strong>3.4%</strong> 的前提下，降低 <strong>59.8%</strong> 碳排放与 <strong>48.6%</strong> 能耗。<br><br>
            <strong>关键词：</strong>树模型集成；梯度提升树（GBDT）；绿色数字贸易；系统性文献综述（SLR）；多指标预测
            </div>
            """,
            unsafe_allow_html=True
        )

        st.subheader("四层概念模型架构（Concept Map）")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.info(
                """
                **1. 跨境绿色履约与 IoT 感知输入**
                - IoT 车船运输能耗指数
                - 冷链温控设备传感功耗
                - 智能海外仓设备负载率
                - 跨境干线运距与提速因子
                - 电商大促订单波峰指数
                - 低碳绿色包装应用比例
                """
            )
        with c2:
            st.info(
                """
                **2. 树模型集成预测与归因层**
                - 线性基线：多输出岭回归
                - Bagging 对照：多输出 RF
                - 核心算法：Multi-Output GBDT
                - 非单调拐点与交互特征学习
                - 节点不纯度特征贡献度分解
                """
            )
        with c3:
            st.success(
                """
                **3. 四维履约绩效联合输出**
                - 环境目标：单均碳排放 (kg)
                - 能源目标：单均能耗 (kWh)
                - 时效目标：履约时长 (h)
                - 经济目标：单均履约成本 ($)
                - 多目标耦合与冲突边界识别
                """
            )
        with c4:
            st.warning(
                """
                **4. 低碳跨境调度决策闭环**
                - 绿色均衡路由与速度调节
                - 智能仓配负载均衡分配
                - 环保包材与冷链功耗优化
                - CBAM 碳关税合规风险应对
                """
            )

    with tab_slr:
        st.subheader("表1：基于 Cooper（1988）分类学的系统性文献综述范围界定")
        cooper_df = pd.DataFrame([
            ["(a) 综述焦点", "研究结果 / 研究方法 / 理论基础 / 实践应用", "研究方法与实践应用：深耕树模型集成算法在绿色数字贸易履约多指标预测中的建模机制与实证效果"],
            ["(b) 综述目标", "知识整合 / 批判性分析 / 核心议题识别", "知识整合与核心议题识别：整合近五年中外文证据，剖析树模型如何破解多维履约指标耦合难题"],
            ["(c) 组织结构", "历史演进 / 概念主题 / 方法论结构", "方法论对比与概念主题结合：围绕算法设计、输入特征、多指标维度与决策闭环展开对比"],
            ["(d) 论述视角", "中立客观陈述 / 特定立场辩护", "中立客观陈述：客观对比树模型集成与线性回归、深度学习在样本需求、精度与可解释性上的边界"],
            ["(e) 目标读者", "专业学者 / 跨学科研究者 / 行业实践者", "数字贸易、绿色供应链与物联网（IoT）交叉领域学者及跨境物流数字化决策人员"],
            ["(f) 覆盖策略", "穷尽式 / 穷尽且筛选 / 代表性 / 核心关键", "代表性覆盖策略：聚焦 2022—2026 近五年中英文高相关核心文献（中文 4 篇 + 外文 6 篇，共 10 篇）"]
        ], columns=["综述分类维度", "可选类别", "本文针对唯一研究对象的定位与依据"])
        st.dataframe(cooper_df, use_container_width=True, hide_index=True)

        st.subheader("表2：2022—2026 年多数据库结构化检索与筛选漏斗")
        search_df = pd.DataFrame([
            ["阶段一：中文检索", "中国知网 (CNKI)、维普 (CQVIP)", "SU=('数字贸易'+'跨境电商'+'绿色物流') AND SU=('梯度提升'+'随机森林'+'XGBoost'+'树模型') AND SU=('预测'+'碳排放'+'履约')", 78, 28, 4],
            ["阶段二：外文综合", "Web of Science、Scopus", "TS=(\"digital trade\" OR \"cross-border e-commerce\" OR \"green logistics\") AND TS=(\"gradient boosting\" OR \"random forest\" OR \"XGBoost\") AND TS=(\"multi-output\" OR \"carbon\" OR \"fulfillment\")", 114, 41, 4],
            ["阶段三：交叉专题", "IEEE Xplore、ScienceDirect", "(\"IoT\" OR \"cold chain\" OR \"sustainable trade\") AND (\"multi-target prediction\" OR \"multi-indicator\") AND (\"GBDT\" OR \"ensemble learning\")", 54, 20, 2],
            ["合计", "5 大中英文数据库", "去重、剔除纯宏观面板计量与非 2022–2026 文献，执行全文相关性评估", 246, 89, 10]
        ], columns=["检索阶段", "目标数据库", "精准布尔检索式", "初始命中", "初筛保留", "最终纳入"])
        st.dataframe(search_df, use_container_width=True, hide_index=True)

    with tab_lit:
        st.subheader("表3：纳入的 10 篇中外文核心文献多维解构矩阵（2022—2026）")
        lit_df = pd.DataFrame([
            ["[1] 刘志远等 (2026)《中国管理科学》", "跨境电商绿色仓配与干线调度", "Multi-Output GBDT + SHAP归因；融入仓储IoT负载与路由速度特征", "单均碳排放、单均物流能耗、履约时长", "证实树模型集成能捕捉仓储过载（>75%）导致的非线性碳排跃升，较线性模型误差降48%。"],
            ["[2] 陈晓峰等 (2025)《系统工程理论与实践》", "跨境冷链数字贸易多目标履约", "XGBoost-NSGA-II混合框架；融合冷链温控功耗与温湿度传感流", "冷链能耗、货损率、配送时效、履约成本", "揭示温控设备功耗与跨境运距的交互放大效应，给出时效与碳排的帕累托最优调度区间。"],
            ["[3] 张伟等 (2024)《中国流通经济》", "跨境电商大促波峰与海外仓履约", "XGBoost与LSTM集成；引入订单波峰指数与促销周期哑变量", "SKU需求波峰、海外仓周转天数、尾程延迟率", "在大促波峰非平稳区间，XGBoost对特征突变点的分裂切分显著优于传统时间序列模型。"],
            ["[4] 赵明辉等 (2023)《国际贸易问题》", "数字贸易绿色壁垒与出口韧性", "随机森林（RF）与梯度提升树；测度绿色包装与低碳认证特征贡献", "出口履约成本、碳合规风险得分、交付准时率", "发现绿色包装比例与绿色物流认证在应对欧盟碳关税冲击时具有显著的非线性缓冲效应。"],
            ["[5] Chen et al. (2024) J. Cleaner Production", "绿色跨境冷链物流碳排与能耗", "Multi-Output Random Forest；整合车船能耗指数与环境温度特征", "运输碳排放量、冷链总能耗、端到端履约时间", "建立首个面向跨境冷链的多输出随机森林预测框架，证明联合预测优于单目标独立建模。"],
            ["[6] Wang & Li (2026) Transp. Res. Part E", "数字贸易走廊多式联运绿色调度", "LightGBM多目标预测器；融合港口拥堵度、海铁联运运距与速度因子", "碳排放强度、联运总成本、在途履约时间", "表明路由提速因子与碳排呈幂次非线性关系，适度降速可大幅削减碳排且不显著牺牲时效。"],
            ["[7] Allamuratov & Mowahed (2026)", "发展中经济体数字贸易绿色转型", "Random Forest与GBDT异质性评估；纳入数字基建与能源结构指标", "数字服务出口增速、单位贸易碳强度、就业指标", "基于87国实证揭示数字基建达到门槛值后，数字贸易对降低碳排放强度的边际效应显著增强。"],
            ["[8] Ju & Zhang (2026) IJITSA", "跨境电商供应链与数字立法合规", "梯度提升树与深度网络对比；量化数字贸易规则与报关时长特征", "货物周转时间、通关效率、企业综合履约成本", "发现在中小样本表格型贸易数据上，GBDT的训练效率与抗过拟合能力优于深度神经网络。"],
            ["[9] Patel et al. (2023) Int. J. Prod. Econ.", "IoT驱动的跨境智慧仓储与绿色包装", "Gradient Boosting Regressor；整合分拣设备能耗与包材循环率", "仓储单均能耗、包装碳足迹、订单出库周期", "验证了IoT设备实时负载数据结合GBDT可提前预警分拣瓶颈，实现能耗与出库时效双优化。"],
            ["[10] Kumar & Singh (2022) Comput. Ind. Eng.", "跨境快递网络碳足迹与时效权衡", "集成决策树（RF / GBDT）对比；考察运距、载重率与路由模式特征", "单票碳排放、派送时长、单票运营成本", "早期系统证实树模型集成在跨境包裹多指标预测中的稳定性，为后续多输出架构奠定基础。"]
        ], columns=["序号与文献", "具体履约场景", "树模型集成与特征设计", "多指标预测维度", "核心研究结论与方法贡献"])
        st.dataframe(lit_df, use_container_width=True, hide_index=True, height=430)

    with tab_future:
        st.subheader("树模型集成对该领域研究的三重影响机制")
        st.markdown(
            """
            1. **重塑非单调物理与贸易关系建模范式**：通过轴平行超矩形递归切分特征空间，精准捕捉“路由提速引发空气/水阻力幂次激增”以及“仓储负载率超过 75% 触发拥堵惩罚”等物理拐点，使多指标预测决定系数普遍提升至 0.95 以上。
            2. **打通 IoT 底层物理感知与贸易运营特征跨层融合**：借助树模型对特征尺度不敏感的优势，将高频传感器指标（车船能耗指数、冷链功耗、仓储负载率）与低频业务/政策指标（跨境运距、大促波峰、绿色包装比例）纳入同一特征向量。
            3. **推动研究重心从单一精度竞赛转向多目标权衡与可解释归因**：通过 Multi-Output 架构与节点不纯度/SHAP 分解，识别各指标的差异化驱动因子，支撑反事实调度策略仿真。
            """
        )
        st.subheader("未来研究趋势与展望")
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            st.success(
                """
                **趋势一：端到端预测与优化耦合**

                将树模型损失函数与下游帕累托多目标规划求解器（Predict-then-Optimize）直接绑定，使预测误差最小化直接服务于碳排—成本—时效综合效用最大化。
                """
            )
        with col_f2:
            st.info(
                """
                **趋势二：双重机器学习与因果树**

                针对欧盟碳边境调节机制（CBAM）与绿色关税试点冲击，利用因果森林（Causal Forest）剥离混淆变量，精准识别绿色物流补贴与低碳包材标准的净因果处理效应。
                """
            )
        with col_f3:
            st.warning(
                """
                **趋势三：隐私保护联邦树模型**

                基于安全多方计算的联邦梯度提升树（Federated GBDT / SecureBoost），在满足跨境数据流动合规要求下实现平台、承运商与海外仓的全链路碳足迹联合预测。
                """
            )

# ==============================================================================
# 页面 2：Multi-Output GBDT 模型介绍板块
# ==============================================================================
elif page == "🧠 2. Multi-Output GBDT 模型介绍":
    st.header("🧠 Multi-Output GBDT 算法原理与模型架构介绍")

    st.markdown(
        """
        <div class="paper-card">
        针对绿色数字贸易跨境履约中“<strong>单均碳排放—单均能耗—配送履约时长—单均履约成本</strong>”四维指标的联合预测任务，本文采用<strong>多输出梯度提升决策树（Multi-Output Gradient Boosted Decision Trees, Multi-Output GBDT）</strong>。相比单一回归模型或深度神经网络，该架构在中小规模表格型 IoT 与贸易运营数据上兼具高精度、抗过拟合与强可解释性优势。
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("1. 数学原理与加法树迭代更新机制")
    st.markdown(
        """
        设跨境履约输入特征向量为 $\\mathbf{x} \\in \\mathbb{R}^7$，四维绩效输出目标向量为 $\\mathbf{y} = [y_1, y_2, y_3, y_4]^\\top \\in \\mathbb{R}^4$。Multi-Output GBDT 通过多目标回归包装器（`MultiOutputRegressor`）为每个目标维度 $k \\in \\{1, 2, 3, 4\\}$ 构建一族加法 CART 回归树 $F_k(\\mathbf{x})$。在第 $m$ 轮迭代中，第 $k$ 个目标的预测函数沿损失函数 $L(\\cdot)$ 的负梯度方向迭代更新：
        """
    )
    st.latex(r"F_{k,m}(\mathbf{x}) = F_{k,m-1}(\mathbf{x}) + \nu \cdot h_{k,m}(\mathbf{x}), \quad h_{k,m}(\mathbf{x}) = \arg\min_{h \in \mathcal{H}} \sum_{i=1}^{N} \left[ r_{i,k,m} - h(\mathbf{x}_i) \right]^2")
    st.markdown("其中，伪残差定义为当前模型预测值负梯度方向：")
    st.latex(r"r_{i,k,m} = -\left[ \frac{\partial L\big(y_{i,k}, F_{k}(\mathbf{x}_i)\big)}{\partial F_{k}(\mathbf{x}_i)} \right]_{F_k = F_{k,m-1}}")
    st.markdown(
        """
        - **学习率 $\\nu \\in (0, 1]$**：控制每棵弱学习器对残差的步长缩放，防止过拟合；
        - **基学习器 $h_{k,m}(\\mathbf{x})$**：最大深度受限的 CART 回归树，通过递归二分裂自动捕捉变量间的高阶交互与非单调物理拐点；
        - **特征贡献度归因**：累加各棵基学习器在特征 $j$ 处分裂带来的均方误差（MSE）加权减少量，即可导出特征 $j$ 对目标 $k$ 的归一化贡献度。
        """
    )

    st.subheader("2. 输入特征工程与物理耦合机理设计")
    feat_spec_df = pd.DataFrame([
        ["x1", "IoT车船能耗指数", "0.75 – 1.35", "物联网车载/船载油耗与电耗传感器实时能效系数，与运距及提速因子呈乘性耦合"],
        ["x2", "冷链传感功耗 (kW)", "1.20 – 4.80", "冷链集装箱温控压缩机实时功率，直接推高碳排放与单均能耗"],
        ["x3", "仓储IoT负载率", "0.35 – 0.98", "海外仓智能分拣设备负载比率，超过 0.75 阈值后触发非线性拥堵惩罚项"],
        ["x4", "路由提速因子", "0.80 – 1.40", "干线运输提速倍率，缩短配送时长的同时引发阻力幂次激增（speed^2.2）"],
        ["x5", "跨境运距 (km)", "300 – 4500", "跨境物流干线总里程，构成碳排、能耗、时效与成本的基础规模因子"],
        ["x6", "订单波峰指数", "0.60 – 1.80", "跨境电商大促期间订单脉冲波动倍数，与仓储负载交互推高履约延时与附加成本"],
        ["x7", "绿色包装比例", "0.10 – 0.90", "可降解循环包材使用比例，显著削减单均碳足迹与能耗，但略微增加包材采购成本"]
    ], columns=["符号", "特征名称", "取值区间", "物理与贸易运营耦合机制说明"])
    st.dataframe(feat_spec_df, use_container_width=True, hide_index=True)

    st.subheader("3. 三组基准对比模型架构定位")
    m_comp_col1, m_comp_col2, m_comp_col3 = st.columns(3)
    with m_comp_col1:
        st.markdown("**① Multi-Output Ridge（线性基线）**")
        st.caption("引入 L2 正则化的多输出岭回归模型，假设特征与四维履约目标之间呈全局线性关系，用于衡量忽略非线性物理拐点时的基线误差。")
    with m_comp_col2:
        st.markdown("**② Multi-Output RF（Bagging 集成对照）**")
        st.caption("基于自助采样（Bootstrap）并行构建多棵深层决策树并取均值，擅长降低方差，但在刻画连续平滑幂次曲线时存在阶梯状近似偏差。")
    with m_comp_col3:
        st.markdown("**③ Multi-Output GBDT（本文核心模型）**")
        st.caption("通过串行梯度提升逐步拟合伪残差，兼具高阶交互特征自动分裂与精细残差逼近能力，在四维指标上实现最优预测精度。")

# ==============================================================================
# 页面 3：模块一 — 多输出机器学习预测与特征归因
# ==============================================================================
elif page == "📈 3. 模块一：多指标预测与特征归因":
    st.header("📈 模块一：Multi-Output GBDT 多指标联合预测与特征贡献归因")
    st.caption(f"当前数据源：{resolved_csv_path}。可在左侧边栏展开「模块一超参数」调整测试集比例及 GBDT/RF/Ridge 超参数。")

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
        st.dataframe(res_m1["metrics_df"], use_container_width=True, height=340, hide_index=True)

    st.markdown("**四维目标预测值与真实观测值拟合诊断图**")
    st.pyplot(res_m1["fig_fit"], use_container_width=True)

    with st.expander("📋 查看四维目标特征贡献度数值矩阵明细"):
        st.dataframe(res_m1["importance_df"].round(4), use_container_width=True)

# ==============================================================================
# 页面 4：模块二 — 绿色跨境履约情景权衡仿真
# ==============================================================================
elif page == "⚖️ 4. 模块二：绿色履约情景权衡仿真":
    st.header("⚖️ 模块二：跨境绿色履约调度策略反事实情景仿真与灵敏度权衡")
    st.caption("提示：可在左侧边栏展开「模块二参数」调节跨境运距以及激进模式/绿色模式的各项 IoT 与运营参数。")

    res_m2 = run_scenario_tradeoff_simulation(
        trained_gbdt=res_m1["trained_gbdt"],
        distance_km=distance_km,
        agg_params=agg_dict,
        grn_params=grn_dict
    )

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
        st.info(
            "💡 **决策启示**：适度下调路由提速因子并降低仓储过载率，可在配送时长仅小幅波动的前提下，大幅削减单均碳排放与能源消耗。"
        )

# ==================== 右下角固定角标（版本号、日期、作者） ====================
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
