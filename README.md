# 精鉴智眼 — 面向细颗粒缺陷审查的轻量高精度视觉算法

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-orange)](https://pytorch.org/)
[![YOLO](https://img.shields.io/badge/YOLO-v13-green)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-AGPL--3.0-red)](LICENSE)

> 中国大学生计算机设计大赛参赛作品（作品编号：2026065183）

## 项目简介

"精鉴智眼"是一款面向工业细颗粒缺陷审查的轻量高精度视觉检测算法与一体化平台。针对现有深度学习检测模型参数量大、推理速度慢、跨域迁移难等痛点，本作品基于改进YOLOv13架构，提出ShuffleNetV2+CAA+SlideLoss轻量化技术路线，在参数量仅2.36M的条件下实现mAP@50 80%+与93.5FPS的实时推理性能。

## 核心创新

| 模块 | 创新点 | 效果 |
|------|--------|------|
| **ShuffleNetV2主干** | 通道分离+组卷积替换CSPDarknet | 参数量降至2.36M，计算量降低60%+ |
| **CAA注意力模块** | h_conv/v_conv方向卷积捕获长程上下文 | 提升细长缺陷（裂纹、划痕）检出率 |
| **SlideLoss** | IoU自适应阈值动态加权损失 | 缓解类别不平衡，聚焦困难样本 |
| **HyperACE检测头** | 可学习尺度因子动态调整P3/P4/P5响应 | 优化多尺度缺陷检测 |
| **三策略训练** | 源域/迁移/微调覆盖全生命周期 | 跨域迁移mAP从31.2%提升至84.1% |

## 系统架构

```
用户交互层 (tkinter + Canvas自定义控件)
    ↓
功能模块层 (检测 / 训练 / 数据集分析 / 模型管理)
    ↓
算法核心层 (ShuffleNetV2 + CAA + SlideLoss + HyperACE)
    ↓
数据与模型层 (数据集 / 预训练权重 / 模型注册表)
    ↓
运行环境 (Python 3.12 + PyTorch 2.2.2 + CUDA 12.1)
```

## 技术栈

- **深度学习框架**: PyTorch 2.2.2 + Ultralytics YOLOv13
- **GUI框架**: tkinter + Canvas自定义控件
- **核心算法**: ShuffleNetV2, CAA, SlideLoss, HyperACE
- **运行环境**: Python 3.12, CUDA 12.1
- **依赖库**: Pillow, NumPy, OpenCV, pandas, PyYAML

## 性能指标

| 数据集 | 类别数 | mAP@50 | mAP@50:95 |
|--------|--------|--------|-----------|
| NEU带钢缺陷 | 6 | 80.2% | 62.8% |
| PCB缺陷 | 13 | 87.5% | 58.3% |
| 纺织品缺陷 | 23 | 84.1% | 51.6% |

- **参数量**: 2.36M
- **计算量**: 6.7 GFLOPs
- **推理速度**: 93.5 FPS (RTX 4060, batch=1)
- **显存占用**: 1.8GB

## 安装与运行

### 环境要求
- Windows 10/11 64位
- NVIDIA独立显卡，显存≥6GB（推荐RTX 3060/4060/4090）
- 无需额外安装Python，程序自带嵌入式运行时

### 运行步骤
1. 下载并解压项目到任意目录
2. （首次运行）右键以管理员身份运行 `install.bat`
3. 双击 `start_installed.bat` 启动程序（无控制台窗口）
4. 或双击 `run_desktop.bat` 启动程序（带控制台窗口，可查看日志）

### 典型使用流程
1. **导入模型**: 在"模型"标签页选择预训练权重，点击"切换为检测模型"
2. **导入数据集**: 在"数据"标签页选择YOLO格式的 `data.yaml`
3. **缺陷检测**: 在左侧检测面板选择图片/文件夹/视频，调整阈值后点击"检测"
4. **模型训练**: 切换到"训练"面板，选择源域/迁移/微调策略，配置参数后点击"开始训练"
5. **模型管理**: 训练完成后自动提示保存，支持版本切换与一键部署

## 项目结构

```
SSCA-Net-Competition-Package/
├── algorithm_core/          # 算法核心源码
│   └── ultralytics/         # YOLOv13改进模块
│       └── nn/AddModules/   # ShuffleNetV2.py, CAA.py
│       └── utils/loss.py    # SlideLoss
├── desktop_app/             # 桌面应用源码
│   ├── ssca_desktop.py      # 主界面
│   └── backend.py           # 业务逻辑
├── config/                  # 系统配置
├── models/                  # 模型结构与权重（权重需单独下载）
├── data/                    # 数据集与字体配置
├── docs/                    # 技术文档
├── runtime/                 # 嵌入式Python运行时（不纳入版本控制）
├── install.bat              # 安装脚本
├── start_installed.bat      # 正式运行脚本
├── run_desktop.bat          # 调试运行脚本
└── start.vbs                # 无黑框启动器
```

## 模型权重下载

由于GitHub文件大小限制，预训练模型权重（.pt文件）未纳入版本控制。如需下载模型权重，请通过以下方式获取：
- 百度网盘: [链接待补充]
- 阿里云盘: [链接待补充]

将下载的 `.pt` 文件放入 `models/weights/` 目录即可使用。

## 开源协议

本项目使用Ultralytics YOLOv13框架（AGPL-3.0许可证）作为算法基础，对其主干网络、Neck注意力机制及损失函数进行了符合许可证要求的修改。

本项目代码部分遵循AGPL-3.0协议开源。作品仅用于中国大学生计算机设计大赛参赛及学术展示，不涉及商业用途。

## 团队成员

- 黄金阳: 算法设计与平台开发
- 宋博: 模型训练与测试验证

## 致谢

感谢内蒙古智行慧联科技有限公司在人群识别项目中的合作支持。

## 联系方式

如有问题或建议，欢迎提交Issue或联系团队成员。
