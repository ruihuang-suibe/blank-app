# 绿色数字贸易履约多指标预测与权衡平台（v3.0）

- **版本信息**：版本号v3.0 | 日期:2026/12/16 | 作者:HuangRui
- **核心模型**：Multi-Output GBDT（对照 Multi-Output RF 与 Ridge 线性基线）
- **预测目标**：单均碳排放(kg)、单均能耗(kWh)、配送履约时长(h)、单均履约成本($)

## GitHub + Streamlit 接入步骤

1. 将本文件夹内全部文件上传至你的 GitHub 仓库（建议 `app.py` 放在仓库根目录）。
2. 登录 [Streamlit Community Cloud](https://share.streamlit.io/)，关联该 GitHub 仓库与分支，主文件路径填 `app.py`。
3. 点击 **Deploy**，系统会自动安装 `requirements.txt` 与 `packages.txt` 中的依赖并启动应用。
