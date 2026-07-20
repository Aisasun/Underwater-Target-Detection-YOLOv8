# 基于机器学习的水下光学目标识别系统 (Underwater Optical Target Recognition System)


## 📌 项目简介
本项目针对水下图像色偏、低对比度等物理退化问题，搭建了基于“PC训练 - 边缘推理”的云边协同水下目标识别系统。上位机基于 YOLOv8n 完成训练，边缘端部署于树莓派 4B，结合灰度世界白平衡与 CLAHE 进行实时预处理。

---

## 🛠️ 系统架构与技术栈
* **硬件平台**：树莓派 4B (4GB) + CSI 摄像头 + 二自由度 SG90 舵机云台
* **软件与算法**：Python 3.9 / PyTorch 1.13 / Ultralytics YOLOv8 / OpenCV / ONNX Runtime / NCNN
* **测试数据集**：URPC 水下目标检测公开数据集（海参、海胆、扇贝、海星）

---

## 📈 实验结果与评估
模型在 URPC 数据集上训练 100 轮，指标如下：
* **mAP@0.5**：达到 **82.1%**（超过预设的 75% 目标）
* **最高单类 AP**：海星 (89.8%)，扇贝 (88.0%)

### 边缘部署性能与反思（实陆测试）
在树莓派 4B 边缘端部署测试中，发现以下关键瓶颈与结论：
1. **域偏移 (Domain Shift)**：真实水下训练集与实验室打印彩图水箱环境存在特征分布差异。
2. **算力与量化博弈**：ONNX Runtime 运行可保持精度但帧率较低（~2.3 FPS）；NCNN FP16 量化虽能提升至 11.4 FPS，但带来分类精度退化。

---

## 📁 目录结构说明
```text
├── underwater_detector/   # 树莓派端部署与推理代码
├── URPC_YOLO/            # 数据集转换与配置
├── coco2yolo.py           # 标注格式转换脚本
├── detector.py            # 主检测推理脚本
├── export_to_onnx.py      # 模型导出 ONNX 脚本
├── test_camera.py         # 摄像头驱动与测试
└── urpc.yaml              # YOLO 训练配置文件