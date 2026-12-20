"""
模型构建与训练模块 (model_pipeline.py)
独立实现 Multi-Output Ridge、Multi-Output Random Forest 与 Multi-Output GBDT 训练、评估与特征归因。
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

FEATURE_COLS = [
    "IoT车船能耗指数", "冷链传感功耗_kW", "仓储IoT负载率",
    "路由提速因子", "跨境运距_km", "订单波峰指数", "绿色包装比例"
]
TARGET_COLS = [
    "单均碳排放_tCO2e_t", "单均能耗_kWh_t", "配送履约时长_h", "单均履约成本_EUR_t"
]

def train_and_evaluate(df: pd.DataFrame, n_estimators=220, learning_rate=0.06, max_depth=4, test_size=0.2, random_state=2026):
    X = df[FEATURE_COLS].values
    Y = df[TARGET_COLS].values
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=test_size, random_state=random_state)
    
    models = {
        "Multi-Output Ridge": MultiOutputRegressor(Ridge(alpha=1.0)),
        "Multi-Output RF": MultiOutputRegressor(
            RandomForestRegressor(n_estimators=max(50, n_estimators - 40), max_depth=max_depth + 4, random_state=random_state)
        ),
        "Multi-Output GBDT": MultiOutputRegressor(
            GradientBoostingRegressor(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, random_state=random_state)
        )
    }
    
    metrics_rows = []
    fitted = {}
    for name, clf in models.items():
        clf.fit(X_train, Y_train)
        pred = clf.predict(X_test)
        fitted[name] = clf
        for idx, tcol in enumerate(TARGET_COLS):
            rmse = np.sqrt(mean_squared_error(Y_test[:, idx], pred[:, idx]))
            mae = mean_absolute_error(Y_test[:, idx], pred[:, idx])
            r2 = r2_score(Y_test[:, idx], pred[:, idx])
            metrics_rows.append({
                "模型": name, "预测目标": tcol,
                "RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4)
            })
            
    metrics_df = pd.DataFrame(metrics_rows)
    
    # Feature importance matrix from Multi-Output GBDT
    gbdt = fitted["Multi-Output GBDT"]
    imp_matrix = np.array([est.feature_importances_ for est in gbdt.estimators_])
    imp_df = pd.DataFrame(imp_matrix, index=TARGET_COLS, columns=FEATURE_COLS).round(4)
    
    return fitted, metrics_df, imp_df
