import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gbdt_prediction_module import configure_cn_font, TARGET_NAMES

def run_scenario_tradeoff_simulation(
    trained_gbdt,
    distance_km: float = 2400.0,
    agg_params: dict = None,
    grn_params: dict = None
):
    """
    功能模块2：跨境绿色履约反事实情景仿真与路由提速因子灵敏度权衡分析
    """
    configure_cn_font()

    if agg_params is None:
        agg_params = {
            "vehicle_idx": 1.18,
            "cold_power": 3.8,
            "wh_load": 0.88,
            "speed_fac": 1.35,
            "order_peak": 1.35,
            "green_pkg": 0.20,
        }
    if grn_params is None:
        grn_params = {
            "vehicle_idx": 0.94,
            "cold_power": 2.3,
            "wh_load": 0.64,
            "speed_fac": 0.92,
            "order_peak": 1.15,
            "green_pkg": 0.80,
        }

    X_agg = np.array([[
        agg_params["vehicle_idx"], agg_params["cold_power"], agg_params["wh_load"],
        agg_params["speed_fac"], distance_km, agg_params["order_peak"], agg_params["green_pkg"]
    ]])
    X_grn = np.array([[
        grn_params["vehicle_idx"], grn_params["cold_power"], grn_params["wh_load"],
        grn_params["speed_fac"], distance_km, grn_params["order_peak"], grn_params["green_pkg"]
    ]])

    pred_agg = trained_gbdt.predict(X_agg)[0]
    pred_grn = trained_gbdt.predict(X_grn)[0]

    comparison_rows = []
    for idx, t_name in enumerate(TARGET_NAMES):
        v_agg = float(pred_agg[idx])
        v_grn = float(pred_grn[idx])
        pct = (v_grn - v_agg) / v_agg * 100.0 if v_agg != 0 else 0.0
        comparison_rows.append({
            "绩效指标": t_name,
            "激进提速低绿模式": round(v_agg, 2),
            "绿色均衡调度模式": round(v_grn, 2),
            "变化幅度 (%)": round(pct, 2)
        })
    comparison_df = pd.DataFrame(comparison_rows)

    # 图3：双模式四维指标柱状权衡对比图
    fig_tradeoff, axes = plt.subplots(1, 4, figsize=(11.5, 3.8), dpi=160)
    colors = ["#C05621", "#1F6E5C"]
    scenario_labels = ["激进提速\n低绿模式", "绿色均衡\n调度模式"]
    for idx, (ax, t_name) in enumerate(zip(axes, TARGET_NAMES)):
        vals = [pred_agg[idx], pred_grn[idx]]
        bars = ax.bar(scenario_labels, vals, color=colors, width=0.50)
        ax.set_title(t_name, fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
        ax.set_ylim(0, max(vals) * 1.30)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.03, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
        pct = (vals[1] - vals[0]) / vals[0] * 100.0
        badge_col = "#1F6E5C" if pct < 0 else "#B45309"
        ax.text(0.5, max(vals) * 1.18, f"变化: {pct:+.1f}%", ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=badge_col)
    fig_tradeoff.suptitle(f"跨境履约调度策略多指标预测权衡对比（运距 = {distance_km:.0f} km）",
                          fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()

    # 图4：路由提速因子连续扫描曲线（丰富图形输出效果：展现非线性物理拐点与时效-碳排冲突边界）
    speed_grid = np.linspace(0.80, 1.40, 35)
    X_sweep = np.tile(X_grn, (len(speed_grid), 1))
    X_sweep[:, 3] = speed_grid
    sweep_preds = trained_gbdt.predict(X_sweep)

    fig_curve, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.2, 3.6), dpi=160)
    ax_l.plot(speed_grid, sweep_preds[:, 0], color="#1F6E5C", lw=2.2, label="单均碳排放 (kg)")
    ax_l.set_xlabel("路由提速因子 (Speed Factor)", fontsize=9)
    ax_l.set_ylabel("单均碳排放 (kg)", color="#1F6E5C", fontsize=9, fontweight="bold")
    ax_l.tick_params(axis="y", labelcolor="#1F6E5C")
    ax_l.grid(True, linestyle="--", alpha=0.3)
    ax_l.spines["top"].set_visible(False)

    ax_l_twin = ax_l.twinx()
    ax_l_twin.plot(speed_grid, sweep_preds[:, 2], color="#D97706", lw=2.2, linestyle="--", label="配送履约时长 (h)")
    ax_l_twin.set_ylabel("配送履约时长 (h)", color="#D97706", fontsize=9, fontweight="bold")
    ax_l_twin.tick_params(axis="y", labelcolor="#D97706")
    ax_l_twin.spines["top"].set_visible(False)
    ax_l.set_title("路由提速因子对碳排放与履约时长的非线性权衡", fontsize=9.8, fontweight="bold")

    ax_r.plot(speed_grid, sweep_preds[:, 1], color="#2B5B84", lw=2.2, label="单均能耗 (kWh)")
    ax_r.set_xlabel("路由提速因子 (Speed Factor)", fontsize=9)
    ax_r.set_ylabel("单均能耗 (kWh)", color="#2B5B84", fontsize=9, fontweight="bold")
    ax_r.tick_params(axis="y", labelcolor="#2B5B84")
    ax_r.grid(True, linestyle="--", alpha=0.3)
    ax_r.spines["top"].set_visible(False)

    ax_r_twin = ax_r.twinx()
    ax_r_twin.plot(speed_grid, sweep_preds[:, 3], color="#7C3AED", lw=2.2, linestyle="-.", label="单均履约成本 ($)")
    ax_r_twin.set_ylabel("单均履约成本 ($)", color="#7C3AED", fontsize=9, fontweight="bold")
    ax_r_twin.tick_params(axis="y", labelcolor="#7C3AED")
    ax_r_twin.spines["top"].set_visible(False)
    ax_r.set_title("路由提速因子对能耗与履约成本的耦合响应", fontsize=9.8, fontweight="bold")

    plt.tight_layout()

    return {
        "comparison_df": comparison_df,
        "fig_tradeoff": fig_tradeoff,
        "fig_curve": fig_curve
    }
