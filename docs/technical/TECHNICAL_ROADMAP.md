# 精鉴智眼：技术路线文档

> 本文档面向竞赛评审与技术答辩，系统阐述平台的技术选型理由、核心实现方案与工程架构设计。

---

## 一、总体技术架构

平台采用**四层架构**：

```
┌─────────────────────────────────────────┐
│  表现层（Presentation）                  │
│  tkinter 桌面应用 · 深色科技风 UI         │
├─────────────────────────────────────────┤
│  业务层（Business Logic）                │
│  backend.py · 检测/训练/数据集/模型管理   │
├─────────────────────────────────────────┤
│  算法层（Algorithm Core）                │
│  ultralytics 8.3.63（修改版）+ SSCA 模块 │
├─────────────────────────────────────────┤
│  运行时层（Runtime）                     │
│  嵌入式 Python 3.12 + PyTorch 2.2.2 等   │
└─────────────────────────────────────────┘
```

| 层级 | 核心职责 | 关键技术 |
|------|----------|----------|
| 表现层 | 用户交互、图像预览、结果可视化、训练状态监控 | tkinter、PIL、自定义 Canvas 控件 |
| 业务层 | 模型加载、检测推理、数据集解析、训练任务调度、模型注册 | 多线程、子进程管理、JSON/YAML 持久化 |
| 算法层 | 神经网络前向/反向传播、损失计算、数据增强、后处理 | PyTorch、修改版 ultralytics、自定义 CUDA 算子 |
| 运行时层 | 提供零依赖的 Python 执行环境 | 嵌入式 Python 3.12、PyInstaller 打包 |

---

## 二、技术选型与答辩要点

### 2.1 深度学习框架：PyTorch 2.2.2

**选型理由**：
- 工业界与学术界最主流的选择，生态成熟，调试友好
- ultralytics 官方基于 PyTorch 开发，兼容性最佳
- 动态图机制便于论文阶段快速验证新模块（CAA、SlideLoss）

**为什么不选 TensorFlow / Paddle？**
- TensorFlow 静态图对自定义模块开发不够灵活
- Paddle 虽国产化，但 ultralytics 不支持，需重写大量基础设施
- 竞赛重点在算法创新，而非框架国产化替代

### 2.2 检测基线：YOLOv13

**选型理由**：
- YOLO 系列是工业缺陷检测的事实标准（实时性要求高，产线通常要求 >30 FPS）
- v13 在检测头（HyperACE）、Neck（FullPAD）上有显著改进，精度和速度平衡好
- 相比 v8/v9，v13 的模块化设计更利于插入自定义组件（CAA、ShuffleNetV2）

**为什么不选 RT-DETR / DINO？**
- RT-DETR 精度高但速度较慢，不适合边缘部署
- Transformer-based 检测器在小目标/低对比度缺陷上优势不明显，且参数量大
- 工业场景更看重"速度-精度-参数量"的综合平衡，YOLO 系列仍是首选

### 2.3 桌面端框架：tkinter（Python 内置）

**选型理由**（这是评委最可能质疑的点，需重点准备）：

| 维度 | tkinter 方案 | Web/Electron 方案 | 结论 |
|------|-------------|-------------------|------|
| 部署依赖 | 零（Python 内置） | 需 Node.js / Chromium | tkinter 更适合竞赛演示环境 |
| 运行稳定性 | 单进程，无浏览器兼容性 issues | 涉及前后端通信，故障点多 | 工业软件倾向本地原生 |
| 工控机适配 | Windows 工控机原生支持 | 内存占用高（Chromium ~200MB） | tkinter 内存占用 <50MB |
| 开发效率 | 与 backend.py 同语言，直接调用 | 需写 REST API 或 IPC | 单人开发效率更高 |
| UI 效果 | 通过 Canvas 自定义可达到精美效果 | 天然响应式、动画丰富 | 我们已通过圆角按钮、深色主题、emoji 图标弥补 |

**核心观点**：本项目定位是"算法研究与工程验证平台"而非"互联网产品"。竞赛评审现场环境不可控（可能无网络、无 Node.js），**零依赖、双击即运行**的桌面端是最稳妥的选择。UI 美观度通过自定义 Canvas 控件和配色方案解决，而非引入重型前端框架。

### 2.4 为什么修改 ultralytics 源码，而不是调用官方 API？

**核心原因：论文创新需要修改网络内部结构**

| 创新点 | 是否需要改源码 | 修改位置 |
|--------|---------------|----------|
| ShuffleNetV2 替换原始 Backbone | 是 | `nn/AddModules/ShuffleNetV2.py` + `nn/tasks.py` 注册 |
| CAA（Context-Anchor Attention）插入 Neck | 是 | `nn/AddModules/CAA.py` + YAML 配置 |
| SlideLoss 替换默认损失函数 | 是 | `utils/loss.py` 中新增 `SlideLoss` 类 |
| 三阶段迁移学习策略 | 否（配置层实现） | `backend.py` 中生成不同训练命令 |

ultralytics 的 YAML 配置机制允许通过字符串名称实例化模块，但前提是这些模块必须在 `globals()` 中注册。因此，修改源码是不可避免的——我们必须在 `nn/AddModules/` 中实现新模块，并在 `tasks.py` 的 `parse_model()` 中注册。

**工程上如何保证可维护性？**
- 所有修改集中在 `nn/AddModules/` 和 `utils/loss.py`，与 ultralytics 原文件边界清晰
- 通过 `__init__.py` 统一导出，便于管理
- 原始 ultralytics 结构保持完整，仅做最小侵入式修改

---

## 三、核心算法实现路线

### 3.1 轻量化：ShuffleNetV2 Backbone 替换

**问题**：YOLOv13 原始骨干参数量 2.50M，边缘部署压力大

**方案**：
1. 实现 `ShuffleNetV2` 模块（Channel Split + DW Conv + Channel Shuffle）
2. 在 `yolov13-ShuffleNetV2_CAA.yaml` 中指定 `backbone: shufflenetv2`
3. `parse_model()` 中识别 `shufflenetv2` 类型，实例化为骨干网络

**效果**：参数量降至 2.36M，FPS 从 77.0 提升至 93.5

### 3.2 困难样本补偿：SlideLoss

**问题**：轻量化后低对比度缺陷（crazing、rolled-in scale）的梯度被易样本淹没

**方案**：
1. 在 `utils/loss.py` 中实现 `SlideLoss` 类
2. 以 batch 平均 IoU（auto_iou）为阈值，三段式加权：
   - 高 IoU（易样本）：适度抑制
   - 中 IoU（过渡区）：指数增强
   - 低 IoU（困难样本）：保持关注
3. 在训练配置中通过 `loss=SlideLoss` 启用

**效果**：低对比度缺陷召回稳定性显著提升

### 3.3 方向性注意力：CAA（Context-Anchor Attention）

**问题**：通道分组削弱了对方向性缺陷（scratches）的空间感知

**方案**：
1. 实现 `CAA` 模块：AvgPool → 1x1Conv → h_conv(1,k) → v_conv(k,1) → 1x1Conv → Sigmoid
2. 在 YAML 中将 `CAA` 插入 Neck 层，作为 DSC3k2_CAA 的组成部分
3. `parse_model()` 中识别 `DSC3k2_CAA` 类型，注入 CAA 注意力

**效果**：增强方向性特征建模，补偿轻量骨干的定位精度损失

### 3.4 三阶段迁移学习

**问题**：产线、相机、材质差异导致分布偏移，小样本目标域易过拟合

**方案**（在 backend 层实现，无需改源码）：

| 阶段 | 策略 | 训练配置 | 目的 |
|------|------|----------|------|
| ① 源域预训练 | 从零训练 | `YOLO(yaml)` + 大规模 NEU 数据集 | 学习通用视觉表征 |
| ② 目标域迁移 | 冻结深层、微调浅层 | `freeze=10` + 目标域数据集 | 将表征对齐到目标域 |
| ③ 精细微调 | 解冻全部 | `lr0=0.0044` + SGD + 200 epochs | 任务特化微调 |

**效果**：目标域 mAP@50 从 54.4%（从头训练）→ 59.6%（迁移+微调），训练时间从 1.31h 降至 0.79h

---

## 四、平台工程设计

### 4.1 平台与数据分离

**设计思想**：工具属性 > 内容属性

- 平台启动**不依赖任何数据集**，启动后再导入
- 数据集路径在 `project_config.json` 中配置，而非硬编码
- 用户可通过「导入样本文件夹」加载任意图片集进行检测
- 训练时需用户指定 YOLO 格式的 `data.yaml`

**为什么这样设计？**
- 工业软件通常需要适配多种产线、多种缺陷类型
- 绑定特定数据集会限制平台的通用性和可扩展性
- 符合 MLOps 中"环境与环境配置分离"的原则

### 4.2 模型独立保存机制

**设计思想**：训练产物应该自描述、可迁移、不依赖原始环境

每次训练完成后，平台支持将模型保存为**独立包**：

```
data/model_packages/{model_id}/
├── best.pt              # 最佳权重（独立复制）
├── last.pt              # 最终权重（独立复制）
├── metadata.json        # 完整元数据
│   ├── 基础信息（名称、领域、类别）
│   ├── 训练配置（epochs、batch、lr、optimizer、freeze）
│   ├── 数据集信息（路径、图片数、类别分布）
│   ├── 指标摘要（best mAP@50、best epoch、final precision/recall）
│   └── 指标历史（完整 results.csv 数据）
```

**优势**：
- 即使原始训练目录（`runs/`）被删除，模型包仍可独立运行
- metadata.json 包含完整训练上下文，便于复现和对比实验
- 模型注册表（`model_registry.json`）统一管理所有模型，支持一键切换

### 4.3 训练任务管理

**设计**：生成 PowerShell 脚本 + 子进程执行

```
训练流程：
用户配置参数 → backend 生成 run_train.ps1 → subprocess.Popen 执行
                          ↓
                    每 3 秒轮询 results.csv
                          ↓
                    实时更新 epoch / ETA / mAP / loss
                          ↓
                    训练完成 → 自动提示保存模型
```

**为什么生成脚本而不是直接调用 Python API？**
- 训练过程耗时（数小时），子进程独立运行避免阻塞 UI
- 生成脚本便于用户审查命令、手动复现、调试
- `results.csv` 是标准格式，便于跨工具解析

---

## 五、部署方案

### 5.1 开发环境

```
操作系统：Windows 10/11
Python：3.12（嵌入式运行时）
GPU：NVIDIA CUDA 12.1（训练用，可选）
CPU：Intel/AMD x64（推理用，必须）
```

### 5.2 生产部署（竞赛演示）

**方案：嵌入式运行时 + PyInstaller 打包**

| 组件 | 说明 |
|------|------|
| `runtime/python/` | 预装 PyTorch、OpenCV、Pillow 等全部依赖的 Python 3.12 |
| `desktop_app/` | 主程序入口 |
| `models/weights/` | 预置源域模型权重 |
| `config/project_config.json` | 默认配置 |

**运行方式**：
```bash
# 开发模式
python desktop_app/ssca_desktop.py

# 生产模式（打包后）
SSCA-Net-Defect-Platform.exe
```

**打包配置**：`SSCA-Net-Defect-Platform.spec`（PyInstaller）
- 打包算法核心（`algorithm_core/`）为内部资源
- 打包模型权重和配置为内部资源
- 运行时自动解压到临时目录执行

### 5.3 跨机器迁移

平台支持两种迁移方式：
1. **完整包迁移**：复制整个项目目录（含 `runtime/`），在新机器上直接运行
2. **模型包迁移**：仅复制 `data/model_packages/{model_id}/`，在新平台上注册即可使用

---

## 六、关键技术难点与解决方案

### 难点 1：ultralytics 源码修改后的版本管理

**问题**：修改后的 ultralytics 如何与官方版本区分？后续如何升级？

**方案**：
- 修改范围严格限定在 `nn/AddModules/` 和 `utils/loss.py`
- `tasks.py` 中仅增加 `from .AddModules import *`，无其他侵入式修改
- 保留官方版本号（8.3.63），在 `__init__.py` 中标注为"SSCA-Net Custom Build"

### 难点 2：tkinter 的 UI 表现力不足

**问题**：评委可能质疑 tkinter 做不出现代化 UI

**方案**：
- 自定义 `RoundedButton`（Canvas 绘制圆角矩形 + 阴影 + 悬停效果）
- 全局深色主题（`#080d17` 背景 + `#38bdf8` 强调色）
- Emoji 图标替代传统图标字体，降低依赖
- 统计卡片、标签页、进度条全部自定义样式

### 难点 3：模型加载的 PYTHONPATH 注入

**问题**：运行时需要让 Python 找到 `algorithm_core/ultralytics`

**方案**：
- `backend.py` 中通过 `sys.path.insert(0, str(workspace))` 注入算法核心路径
- 打包后通过 `sys._MEIPASS` 或 `sys.executable` 自动定位资源路径
- 支持 `SSCA_PYTHON` 环境变量指定外部 Python 解释器（便于开发和调试）

### 难点 4：训练过程的无阻塞监控

**问题**：训练耗时数小时，UI 不能卡顿

**方案**：
- 训练子进程独立运行，stdout 重定向到日志文件
- UI 主线程通过 `root.after(3000, ...)` 定时轮询 `results.csv`
- 解析 CSV 最新行，实时更新 epoch、ETA、mAP@50、box_loss

---

## 七、技术亮点总结

| 亮点 | 体现 |
|------|------|
| **算法创新** | ShuffleNetV2 + SlideLoss + CAA 三模块协同，参数量 ↓5.6%，FPS ↑21.4%，mAP@50 ↑1.92% |
| **工程完整** | 从检测 → 训练 → 模型管理 → 再检测的完整闭环 |
| **零依赖部署** | 嵌入式 Python 运行时 + PyInstaller，双击即运行 |
| **数据无关** | 平台与数据集解耦，支持任意 YOLO 格式数据集导入和训练 |
| **模型自治** | 训练模型独立保存（权重 + 元数据 + 历史指标），不依赖原始环境 |
| **实时反馈** | 3 秒轮询训练状态，ETA 预估、mAP 曲线实时展示 |

---

## 八、答辩 Q&A 预案

**Q1：为什么不用 Vue/React + Electron 做桌面端？**
> 竞赛评审环境不可控（可能无网络、无 Node.js）。我们选择 tkinter + 嵌入式 Python 运行时，实现"复制文件夹 → 双击运行"的零依赖体验。UI 美观度通过自定义 Canvas 控件和全局主题系统解决，已验证在 1480x900 分辨率下有良好视觉效果。

**Q2：修改 ultralytics 源码会不会导致维护困难？**
> 修改范围高度集中：仅 `nn/AddModules/`（新增模块）和 `utils/loss.py`（新增损失）。`tasks.py` 只增加一行 `from .AddModules import *`。这种"插件化"修改方式与官方版本解耦，后续如需升级，只需将 AddModules 目录迁移到新版本即可。

**Q3：平台与数据分离的设计有什么好处？**
> 工业场景中，同一检测平台需要适配不同产线（钢铁、纺织、PCB 等）。绑定特定数据集会限制通用性。我们的设计让平台作为"纯工具"存在，用户导入自己的数据集即可扩展新领域，符合软件工程中"高内聚、低耦合"的原则。

**Q4：模型独立保存机制解决了什么问题？**
> 传统训练流程中，best.pt 散落在 `runs/` 目录下，一旦清理实验目录就丢失上下文。我们的模型包包含权重、训练配置、数据集信息、完整指标历史，即使原始目录被删也能独立运行和复现。这类似于 MLOps 中的 Model Registry 概念，但在单机环境下轻量实现。

**Q5：为什么用生成脚本 + 子进程的方式启动训练，而不是直接调用 `model.train()`？**
> 训练通常耗时数小时，直接调用会阻塞 UI 主线程。子进程方式让训练在后台独立运行，UI 通过轮询 `results.csv` 实时反馈进度。此外，生成的 `.ps1` 脚本便于用户审查命令、手动复现、调试超参。

---

> 文档版本：v1.0
> 更新日期：2026-05-04
> 适用范围：竞赛技术答辩、项目技术评审
