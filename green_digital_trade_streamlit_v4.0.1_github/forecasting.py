"""
未来5年成交量预测模块 (forecasting.py)
整合 EU CBAM 2026-2031 渐进式惩罚加价机制 (+10%/+20%/+30%) 与分行业绿色调度弹性。
"""
from pathlib import Path
import pandas as pd
BASE_DIR = Path(__file__).resolve().parent
def load_forecast_data(path=None):
    target = Path(path) if path is not None else (BASE_DIR / "cbam_future_5year_forecast_2027_2031.csv")
    if not target.exists():
        target = BASE_DIR / target.name
    return pd.read_csv(target)

def custom_scenario_simulation(gbdt_model, vehicle_idx, cold_power, wh_load, speed_fac, dist_km, order_peak, green_pkg):
    import numpy as np
    x_input = np.array([[vehicle_idx, cold_power, wh_load, speed_fac, dist_km, order_peak, green_pkg]])
    pred = gbdt_model.predict(x_input)[0]
    return {
        "单均碳排放 (tCO₂e/t)": round(float(pred[0]), 4),
        "单均能耗 (kWh/t)": round(float(pred[1]), 2),
        "配送履约时长 (h)": round(float(pred[2]), 2),
        "单均履约成本 (€/t)": round(float(pred[3]), 2),
    }
