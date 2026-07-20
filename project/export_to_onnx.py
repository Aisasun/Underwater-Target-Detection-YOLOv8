from ultralytics import YOLO

# 1. 加载训练好的模型
# 请确保路径指向你训练好的 best.pt 文件
model = YOLO('runs/detect/train2/weights/best.pt')

# 2. 导出为 ONNX 格式
model.export(
    format='onnx',
    imgsz=640,
    opset=12,        # 设置兼容的算子集版本
    dynamic=False,   # 禁用动态尺寸，简化模型
    simplify=False,  # 禁用简化，按要求避免引入额外库
    device='cpu',    # 强制使用 CPU 导出
    batch=1          # 批处理大小设为 1
)

print("ONNX导出完成，文件位置：runs/detect/train2/weights/best.onnx")