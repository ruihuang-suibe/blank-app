import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from core_pipeline import (
    FEATURE_COLS,
    FEATURE_LABELS,
    TARGET_COLS,
    TARGET_LABELS,
    VERSION_TAG,
    add_footer,
    load_world_bank_real_macro,
    render_page_footer,
    render_sidebar_controls,
    setup_chinese_font,
)

st.set_page_config(page_title="数据爬取清洗与宏观基准", layout="wide")
setup_chinese_font()

st.title("公开真实数据爬取清洗与宏观贸易基准")
st.caption(VERSION_TAG)

cfg = render_sidebar_controls()
df = cfg["df"]
stats = cfg["stats"]

st.subheader("一、 公开真实数据采集与清洗报告")
st.json(stats)

desc_df = df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3)
desc_df.index = [FEATURE_LABELS.get(i, TARGET_LABELS.get(i, i)) for i in desc_df.index]
st.dataframe(desc_df, use_container_width=True)

st.subheader("二、 四维真实预测目标分布直方图")
fig_dist, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for idx, t_col in enumerate(TARGET_COLS):
    ax = axes[idx]
    ax.hist(df[t_col], bins=24, edgecolor="white", alpha=0.85)
    ax.set_title(TARGET_LABELS[t_col], fontsize=10)
    ax.set_xlabel("数值", fontsize=8.5)
    if idx == 0:
        ax.set_ylabel("样本频数", fontsize=8.5)
fig_dist.suptitle("清洗后公开真实履约数据集四维目标分布", fontsize=11.5)
fig_dist.subplots_adjust(bottom=0.24, wspace=0.28)
add_footer(fig_dist)
st.pyplot(fig_dist)

st.subheader("三、 世界银行（World Bank Open API）真实物流绩效与碳排宏观数据")
try:
    wb_df = load_world_bank_real_macro()
    latest_wb = wb_df.sort_values("year").groupby("iso3", as_index=False).last()
    st.dataframe(latest_wb, use_container_width=True)
except Exception as e:
    st.warning(f"世界银行开放 API 暂时不可达（部署到 Streamlit Cloud 后可自动联网拉取）：{e}")

render_page_footer()
