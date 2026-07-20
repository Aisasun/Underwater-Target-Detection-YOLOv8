from ultralytics import YOLO

# 加载你训练好的模型
model = YOLO("best.pt")

# 导出为 NCNN 格式
model.export(format="ncnn")