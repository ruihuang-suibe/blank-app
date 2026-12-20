# 绿色数字贸易多指标预测与欧盟 CBAM 履约交互系统 (V.4.0.1)

作者：**黄蕊** | 日期：**2026-12-20**

## 项目结构（GitHub 直接部署 Streamlit Cloud）
- `app.py`：主交互界面（淡黄色苹果风 + 灵动岛导航 + 参数可修改重算）
- `data_processing.py`：1,200 条官方校准数据加载、时间序列排序与分贸易场景特征工程
- `model_pipeline.py`：Multi-Output Ridge / RF / GBDT 独立训练与评估模块
- `forecasting.py`：2027—2031 未来 5 年对欧成交量预测与实时反事实仿真
- `green_digital_trade_raw_1200.csv`：原始数据（5 年 6 大行业 1,200 条）
- `green_digital_trade_processed_1200.csv`：处理后时序特征数据
- `cbam_future_5year_forecast_2027_2031.csv`：未来 5 年成交量预测数据
- `requirements.txt`：运行依赖

## 本地运行
```bash
pip install -r requirements.txt
streamlit run app.py
```
