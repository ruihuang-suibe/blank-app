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

st.set_page_config(
    page_title="绿色数字贸易多指标预测交互系统 v3.0",
    layout="wide",
)
setup_chinese_font()

st.title("绿色数字贸易多指标预测交互系统（多页面版）")
st.caption(VERSION_TAG)

cfg = render_sidebar_controls()
df = cfg["df"]
stats = cfg["stats"]

data_sig = f"{len(df)}_{round(float(df[FEATURE_COLS].sum().sum()), 4)}"
models, scaler, metrics_df, _, _ = train_multi_models(
    data_sig,
    df,
    cfg["test_size"],
    cfg["gbdt_trees"],
    cfg["lr"],
    cfg["gbdt_depth"],
    cfg["rf_depth"],
    cfg["alpha"],
)

st.success(
    f"真实公开数据源：{stats['source']} | 原始记录 {stats['raw_rows']} 条 -> 去重后 {stats['after_dedup']} 条 -> 清洗有效样本 {stats['clean_rows']} 条"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("真实清洗样本量", f"{len(df)} 条")
c2.metric("输入特征维度", f"{len(FEATURE_COLS)} 维")
c3.metric("联合预测目标", f"{len(TARGET_COLS)} 维")
gbdt_r2 = metrics_df[metrics_df["模型"] == "Multi-Output GBDT"]["R2"].mean()
c4.metric("GBDT 平均 R2", f"{gbdt_r2:.4f}")

st.markdown("### 系统多页面导航说明（与 v2 架构保持一致）")
st.markdown(
    """
- **左侧页面 1（模块一：实时预测与参数交互）**：支持选择 `Multi-Output GBDT`、`Multi-Output RF` 或 `Ridge 线性基线`，实时调节 7 维物理与贸易特征并输出单均碳排放、单均能耗、配送履约时长与单均履约成本预测结果。
- **左侧页面 2（模块二：多维分析与策略权衡）**：展示三类模型测试集误差对比（RMSE / MAE / R2）、GBDT 特征贡献度热力图、真实 vs 预测拟合散点图，以及“激进提速低绿模式”与“绿色均衡调度模式”的策略对比。
- **左侧页面 3（数据爬取清洗与宏观基准）**：查看公开真实订单数据的清洗前后分布、字段映射口径，以及世界银行（World Bank Open API）主要贸易经济体真实物流绩效与碳排宏观对照。
"""
)

st.markdown("### 清洗后真实数据预览（前 15 条）")
preview_df = df.head(15).rename(columns={**FEATURE_LABELS, **TARGET_LABELS})
st.dataframe(preview_df, use_container_width=True)

render_page_footer()
