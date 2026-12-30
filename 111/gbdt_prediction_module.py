import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def configure_cn_font():
    font_candidates = [
        'C:/Windows/Fonts/msyh.ttc',
        'C:/Windows/Fonts/simhei.ttf',
        '/System/Library/Fonts/PingFang.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
    ]
    loaded_names = []
    for fp in font_candidates:
        if os.path.exists(fp):
            try:
                if hasattr(fm.fontManager, "addfont"):
                    fm.fontManager.addfont(fp)
                    prop = fm.FontProperties(fname=fp)
                    loaded_names.append(prop.get_name())
                elif hasattr(fm, "createFontList"):
                    fonts = fm.createFontList([fp])
                    fm.fontManager.ttflist.extend(fonts)
                    loaded_names.append(fonts[0].name)
            except Exception:
                pass

    plt.rcParams['font.sans-serif'] = loaded_names + [
        'Microsoft YaHei', 'SimHei', 'PingFang SC', 'DejaVu Sans'
    ]
    plt.rcParams['axes.unicode_minus'] = False


FEATURE_NAMES = [
    "IoT车船能耗指数", "冷链传感功耗", "仓储IoT负载率",
    "路由提速因子", "跨境运距", "订单波峰指数", "绿色包装比例"
]

TARGET_NAMES = [
    "单均碳排放 (kg)", "单均能耗 (kWh)", "配送履约时长 (h)", "单均履约成本 ($)"
]


def run_multioutput_ml_analysis(
    processed_csv_path: str = "green_trade_processed_dataset.csv",
    test_size: float = 0.2,
    gbdt_n_estimators: int = 220,
    gbdt_learning_rate: float = 0.06,
    gbdt_max_depth: int = 4,
    rf_n_estimators: int = 180,
    rf_max_depth: int = 10,
    ridge_alpha: float = 1.0,
    random_state: int = 2026
):
    """
    功能模块1：基于清洗后数据集的绿色数字贸易跨境履约四维指标多输出预测与特征贡献度分析
    """
    configure_cn_font()
    np.random.seed(random_state)

    if not os.path.exists(processed_csv_path):
        raise FileNotFoundError(
            f"未找到清洗后的数据集 {processed_csv_path}，请先运行数据处理代码生成该文件。"
        )

    proc_df = pd.read_csv(processed_csv_path)
    proc_df = proc_df.loc[:, ~proc_df.columns.str.startswith("Unnamed")]

    feature_cols = [
        "vehicle_energy_idx", "cold_chain_power_kw", "warehouse_load",
        "routing_speed_factor", "distance_km", "order_peak_idx", "green_pkg_ratio"
    ]
    target_cols = [
        "carbon_per_order_kg", "energy_per_order_kwh",
        "delivery_time_h", "cost_per_order_usd"
    ]

    X = proc_df[feature_cols].values
    Y = proc_df[target_cols].values

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )

    models = {
        "Multi-Output Ridge (线性基线)": MultiOutputRegressor(
            make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
        ),
        "Multi-Output RF (随机森林对照)": MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=rf_n_estimators,
                max_depth=rf_max_depth,
                random_state=random_state
            )
        ),
        "Multi-Output GBDT (核心模型)": MultiOutputRegressor(
            GradientBoostingRegressor(
                n_estimators=gbdt_n_estimators,
                learning_rate=gbdt_learning_rate,
                max_depth=gbdt_max_depth,
                random_state=random_state
            )
        )
    }

    metrics_rows = []
    predictions = {}
    for model_name, clf in models.items():
        clf.fit(X_train, Y_train)
        y_pred = clf.predict(X_test)
        predictions[model_name] = y_pred
        for idx, t_name in enumerate(TARGET_NAMES):
            rmse = float(np.sqrt(mean_squared_error(Y_test[:, idx], y_pred[:, idx])))
            mae = float(mean_absolute_error(Y_test[:, idx], y_pred[:, idx]))
            r2 = float(r2_score(Y_test[:, idx], y_pred[:, idx]))
            metrics_rows.append({
                "对比模型": model_name,
                "预测目标指标": t_name,
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "R2": round(r2, 4)
            })

    metrics_df = pd.DataFrame(metrics_rows)
    gbdt_clf = models["Multi-Output GBDT (核心模型)"]
    importance_matrix = np.array([est.feature_importances_ for est in gbdt_clf.estimators_])
    importance_df = pd.DataFrame(importance_matrix, index=TARGET_NAMES, columns=FEATURE_NAMES)

    # 图1：特征贡献度热力图
    fig_heatmap, ax = plt.subplots(figsize=(9.5, 4.2), dpi=160)
    im = ax.imshow(
        importance_matrix,
        cmap="YlGnBu",
        aspect="auto",
        vmin=0,
        vmax=max(0.55, importance_matrix.max())
    )
    ax.set_xticks(np.arange(len(FEATURE_NAMES)))
    ax.set_yticks(np.arange(len(TARGET_NAMES)))
    ax.set_xticklabels(FEATURE_NAMES, fontsize=9, rotation=15, ha="right", color="#0F172A")
    ax.set_yticklabels(TARGET_NAMES, fontsize=9.5, fontweight="bold", color="#0F172A")
    for i in range(len(TARGET_NAMES)):
        for j in range(len(FEATURE_NAMES)):
            val = importance_matrix[i, j]
            txt_color = "white" if val > 0.30 else "#0F172A"
            ax.text(
                j, i, f"{val:.3f}",
                ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold"
            )
    cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cbar.set_label("GBDT 节点分裂特征贡献度", fontsize=8.5)
    ax.set_title(
        "绿色数字贸易多指标预测特征贡献度热力图 (Multi-Output GBDT)",
        fontsize=11, fontweight="bold", pad=10
    )
    plt.tight_layout()

    # 图2：预测值 vs 真实值拟合散点诊断图
    fig_fit, axes = plt.subplots(1, 4, figsize=(12, 3.3), dpi=160)
    y_pred_gbdt = predictions["Multi-Output GBDT (核心模型)"]
    scatter_colors = ["#1F6E5C", "#2B5B84", "#D97706", "#7C3AED"]
    for idx, (ax, t_name, col) in enumerate(zip(axes, TARGET_NAMES, scatter_colors)):
        y_true_i = Y_test[:, idx]
        y_pred_i = y_pred_gbdt[:, idx]
        ax.scatter(y_true_i, y_pred_i, alpha=0.45, s=16, color=col, edgecolors="none")
        mn = min(y_true_i.min(), y_pred_i.min())
        mx = max(y_true_i.max(), y_pred_i.max())
        ax.plot([mn, mx], [mn, mx], "r--", lw=1.2, label="理想拟合线 y=x")
        r2_val = r2_score(y_true_i, y_pred_i)
        ax.set_title(f"{t_name}\n(R² = {r2_val:.4f})", fontsize=9, fontweight="bold")
        ax.set_xlabel("真实观测值", fontsize=8)
        if idx == 0:
            ax.set_ylabel("GBDT 预测值", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()

    return {
        "trained_gbdt": gbdt_clf,
        "metrics_df": metrics_df,
        "importance_df": importance_df,
        "fig_heatmap": fig_heatmap,
        "fig_fit": fig_fit
    }


res = run_multioutput_ml_analysis()
display(res["metrics_df"])
display(res["importance_df"])
display(res["fig_heatmap"])
display(res["fig_fit"])