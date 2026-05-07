# 图像自监督学习 Streamlit 演示

这是一个基于 `Streamlit` 的课程实验项目，用 `CIFAR-10` 中的 `cat / dog` 子集演示两类简化的图像自监督学习任务：

- 图像变换类任务：旋转预测
- 重建类任务：简化版 MAE 遮挡重建

项目已经整理成适合上传 GitHub 和后续部署到 Streamlit 的结构，默认入口文件为 `streamlit_app.py`。

## 功能概览

- 展示内置猫狗数据集样本
- 通过侧边栏切换四个功能模块
- 在线调整训练轮数、学习率、样本数等参数
- 可视化输入图像、模型输出和训练曲线
- 对比两组不同实验设置的效果

## 项目结构

```text
.
├─ app.py                  # 主应用逻辑
├─ streamlit_app.py        # Streamlit 标准入口
├─ requirements.txt        # Python 依赖
├─ .streamlit/config.toml  # Streamlit 主题配置
├─ .gitignore              # Git 忽略规则
└─ README.md
```

## 本地运行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

首次运行会自动下载 `CIFAR-10` 数据到本地 `data/` 目录。

## 推送到 GitHub 前建议

这个仓库已经通过 `.gitignore` 忽略了以下内容，不建议提交：

- `data/` 数据集文件
- `__pycache__/`
- `*.log`
- 本地虚拟环境目录

如果你还没有初始化 Git，可以在项目根目录执行：

```bash
git init
git add .
git commit -m "Initial commit"
```

## 部署到 Streamlit

1. 把项目推送到 GitHub 仓库。
2. 在 Streamlit 平台选择该仓库。
3. 将主文件设置为 `streamlit_app.py`。
4. 平台会根据 `requirements.txt` 自动安装依赖。

## 使用建议

- 在线部署通常使用 CPU，建议先用默认参数运行，避免首次体验等待过久。
- 如果想展示更明显的训练效果，可以逐步增大 `epochs` 或 `subset_size`。
