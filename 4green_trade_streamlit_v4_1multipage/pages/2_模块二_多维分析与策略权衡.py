import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from core_pipeline import (
    FEATURE_COLS,
    FEATURE_LABELS,
    TARGET_COLS,
    TARGET_LABELS,
    VERSION_TAG,
    add_footer,
    render_page_footer,
    render_sidebar_controls,
    setup_chinese_font,
    train_multi_models,
)

st.set_page_config(page_title="模块二：多维分析与策略权衡", layout="wide")
setup_chinese_font()

st.title("模块二：多维分析与策略权衡")
st.caption(VERSION_TAG)

cfg = render_sidebar_controls()
df = cfg["df"]
data_sig = f"{len(df)}_{round(float(df[FEATURE_COLS].sum().sum()), 4)}"
models, scaler, metrics_df, Y_test, preds_map = train_multi_models(
    data_sig,
    df,
    cfg["test_size"],
    cfg["gbdt_trees"],
    cfg["lr"],
    cfg["gbdt_depth"],
    cfg["rf_depth"],
    cfg["alpha"],
)

st.subheader("一、 多模型测试集精度对比（RMSE / MAE / R2）")
st.dataframe(metrics_df, use_container_width=True)

st.subheader("二、 多输出 GBDT 特征贡献度热力图")
gbdt_est = models["Multi-Output GBDT"]
imp_mat = np.array([e.feature_importances_ for e in gbdt_est.estimators_])

fig_hm, ax_hm = plt.subplots(figsize=(9.0, 4.8))
im = ax_hm.imshow(imp_mat, cmap="YlGnBu", aspect="auto")
ax_hm.set_xticks(range(len(FEATURE_COLS)))
ax_hm.set_xticklabels([FEATURE_LABELS[c] for c in FEATURE_COLS], rotation=22, ha="right")
ax_hm.set_yticks(range(len(TARGET_COLS)))
ax_hm.set_yticklabels([TARGET_LABELS[c] for c in TARGET_COLS])
ax_hm.set_title("多输出 GBDT 特征贡献度热力图（基于公开真实数据）")
for i in range(imp_mat.shape[0]):
    for j in range(imp_mat.shape[1]):
        ax_hm.text(j, i, f"{imp_mat[i, j]:.2f}", ha="center", va="center", color="#111111", fontsize=8.5)
fig_hm.colorbar(im, ax=ax_hm, label="特征重要性权重")
fig_hm.subplots_adjust(bottom=0.25)
add_footer(fig_hm)
st.pyplot(fig_hm)

st.subheader("三、 测试集真实值与 GBDT 预测值拟合对比")
fig_sc, axes = plt.subplots(1, 4, figsize=(14, 3.8))
y_pred_gbdt = preds_map["Multi-Output GBDT"]
for idx, t_col in enumerate(TARGET_COLS):
    ax = axes[idx]
    yt = Y_test[:, idx]
    yp = y_pred_gbdt[:, idx]
    ax.scatter(yt, yp, alpha=0.45, s=16)
    mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.2)
    ax.set_title(TARGET_LABELS[t_col], fontsize=10)
    ax.set_xlabel("真实值", fontsize=8.5)
    if idx == 0:
        ax.set_ylabel("预测值", fontsize=8.5)
fig_sc.suptitle("Multi-Output GBDT 测试集预测拟合效果", fontsize=11.5)
fig_sc.subplots_adjust(bottom=0.24, wspace=0.28)
add_footer(fig_sc)
st.pyplot(fig_sc)

st.subheader("四、 典型履约调度策略情景权衡分析")
dist_ref = float(round(df["distance_k_km"].median(), 2))
fast_x = np.array([[1.45, 0.72, 0.86, 1.35, dist_ref, 1.60, 0.20]])
green_x = np.array([[0.82, 0.32, 0.54, 0.92, dist_ref, 1.05, 0.80]])

pred_fast = gbdt_est.predict(scaler.transform(fast_x))[0]
pred_green = gbdt_est.predict(scaler.transform(green_x))[0]

tradeoff_df = pd.DataFrame({
    "评估指标": [TARGET_LABELS[c] for c in TARGET_COLS],
    "激进提速低绿模式": np.round(pred_fast, 2),
    "绿色均衡调度模式": np.round(pred_green, 2),
    "差值(均衡 - 激进)": np.round(pred_green - pred_fast, 2),
})
st.dataframe(tradeoff_df, use_container_width=True)

fig_bar, ax_bar = plt.subplots(figsize=(8.8, 4.6))
x = np.arange(len(TARGET_COLS))
w = 0.35
ax_bar.bar(x - w / 2, pred_fast, w, label="激进提速低绿模式")
ax_bar.bar(x + w / 2, pred_green, w, label="绿色均衡调度模式")
ax_bar.set_xticks(x)
ax_bar.set_xticklabels([TARGET_LABELS[c] for c in TARGET_COLS], rotation=15, ha="right")
ax_bar.set_ylabel("指标预测值")
ax_bar.set_title("激进提速低绿模式 vs. 绿色均衡调度模式")
ax_bar.legend()
fig_bar.subplots_adjust(bottom=0.24)
add_footer(fig_bar)
st.pyplot(fig_bar)

render_page_footer()
