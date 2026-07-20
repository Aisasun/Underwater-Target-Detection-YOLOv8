import os
import cv2
import numpy as np
import onnxruntime as ort
import time

# ========== 配置参数 ==========
# 模型实际输出的类别顺序（与训练时打印的 model.names 一致）
class_names = ['echinus', 'starfish', 'holothurian', 'scallop']  # 海胆, 海星, 海参, 扇贝

# 正确的类别名称（与你训练时 urpc.yaml 中的 names 顺序一致）
expected_names = ['holothurian', 'echinus', 'scallop', 'starfish']

# 构建映射：模型输出名称 -> 正确名称
name_mapping = {
    'echinus': 'holothurian',
    'starfish': 'echinus',
    'holothurian': 'scallop',
    'scallop': 'starfish'
}

input_width = 640        # 模型输入宽度
input_height = 640       # 模型输入高度
confidence_threshold = 0.25   # 置信度阈值（可调，0.25 较宽松）
nms_threshold = 0.4      # 非极大值抑制阈值

# ========== 加载 ONNX 模型 ==========
# 假设 best.onnx 和本脚本在同一目录下
model_path = 'best.onnx'
# 使用 CPU 推理（树莓派上推荐）
sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
input_name = sess.get_inputs()[0].name

# ========== 图像预处理 ==========
def preprocess(image):
    """
    将输入图像缩放到 640x640，保持比例并用灰色填充，返回模型输入张量。
    参数：
        image: OpenCV 读取的图像 (BGR, H, W, C)
    返回：
        input_tensor: 形状 (1, 3, 640, 640) 的浮点数组，值域 0~1
        scale: 原始图像到缩放后图像的缩放因子
        pad_x, pad_y: 左右和上下的填充宽度（像素）
    """
    h, w = image.shape[:2]
    # 计算缩放比例，使较长边等于目标尺寸
    scale = min(input_width / w, input_height / h)
    nw = int(w * scale)      # 缩放后的宽度
    nh = int(h * scale)      # 缩放后的高度

    # 缩放图像
    image_resized = cv2.resize(image, (nw, nh))

    # 创建灰色画布 (114,114,114)，这是 YOLO 常用的填充值
    canvas = np.full((input_height, input_width, 3), 114, dtype=np.uint8)
    pad_x = (input_width - nw) // 2
    pad_y = (input_height - nh) // 2
    canvas[pad_y:pad_y+nh, pad_x:pad_x+nw] = image_resized

    # 归一化到 [0,1] 并转换格式 HWC -> CHW，增加 batch 维度
    input_tensor = canvas.astype(np.float32) / 255.0
    input_tensor = np.transpose(input_tensor, (2, 0, 1))   # (3, H, W)
    input_tensor = np.expand_dims(input_tensor, axis=0)    # (1, 3, H, W)
    return input_tensor, scale, pad_x, pad_y

# ========== 后处理 ==========
def postprocess(outputs, scale, pad_x, pad_y, frame_shape):
    """
    解析 YOLOv8 模型的输出，应用 NMS，返回检测框列表。
    参数：
        outputs: ONNX 模型输出，通常是一个列表，其中第一个元素 shape 为 (1, 84, 8400)
        scale, pad_x, pad_y: 预处理时计算的参数
        frame_shape: 原始图像尺寸 (height, width, ...)
    返回：
        final_boxes: 列表，每个元素为 {'bbox': [x1,y1,x2,y2], 'score': float, 'class_id': int}
    """
    predictions = np.squeeze(outputs[0]).T   # 转置为 (8400, 84)
    # 提取每个检测框的最大类别概率作为置信度
    scores = np.max(predictions[:, 4:], axis=1)
    # 过滤低置信度
    mask = scores > confidence_threshold
    predictions = predictions[mask]
    scores = scores[mask]
    if len(predictions) == 0:
        return []

    # 获取类别 ID
    class_ids = np.argmax(predictions[:, 4:], axis=1)
    # 提取边界框 (cx, cy, w, h) 格式，值为相对比例 (0~1)
    boxes = predictions[:, :4]

    # ---------- 将相对坐标转换为 640x640 画布上的绝对坐标 ----------
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    # 注意：原始 cx, cy, w, h 都是 0~1 的相对值，需要乘以输入尺寸
    x1 = (cx - w / 2) * input_width
    y1 = (cy - h / 2) * input_height
    x2 = (cx + w / 2) * input_width
    y2 = (cy + h / 2) * input_height
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # ---------- 将坐标从填充后的画布映射回原始图像 ----------
    boxes[:, 0] = (boxes[:, 0] - pad_x) / scale   # x1
    boxes[:, 2] = (boxes[:, 2] - pad_x) / scale   # x2
    boxes[:, 1] = (boxes[:, 1] - pad_y) / scale   # y1
    boxes[:, 3] = (boxes[:, 3] - pad_y) / scale   # y2

    # 边界裁剪，防止超出原始图像范围
    boxes[:, 0] = np.clip(boxes[:, 0], 0, frame_shape[1])
    boxes[:, 2] = np.clip(boxes[:, 2], 0, frame_shape[1])
    boxes[:, 1] = np.clip(boxes[:, 1], 0, frame_shape[0])
    boxes[:, 3] = np.clip(boxes[:, 3], 0, frame_shape[0])

    # ---------- 非极大值抑制 (NMS) ----------
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(),
                               confidence_threshold, nms_threshold)
    final_boxes = []
    if len(indices) > 0:
        for i in indices.flatten():
            final_boxes.append({
                'bbox': boxes[i].astype(int),   # 整数坐标
                'score': scores[i],
                'class_id': class_ids[i]
            })
    return final_boxes

# ========== 主程序 ==========
def main():
    # 打开摄像头（设备号 0 通常为 CSI 摄像头或第一个 USB 摄像头）
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # 可选：设置摄像头分辨率（部分摄像头可能不支持，可注释）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # 1. 预处理
        input_tensor, scale, pad_x, pad_y = preprocess(frame)

        # 2. 模型推理
        start = time.time()
        outputs = sess.run(None, {input_name: input_tensor})
        end = time.time()
        inference_time = end - start
        fps = 1.0 / inference_time

        # 3. 后处理
        detections = postprocess(outputs, scale, pad_x, pad_y, frame.shape)

        # 4. 绘制检测结果（使用名称映射显示正确类别）
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            # 获取模型输出的原始名称
            raw_name = class_names[det['class_id']]
            # 映射为正确的名称
            correct_name = name_mapping.get(raw_name, raw_name)
            label = f"{correct_name}: {det['score']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 显示 FPS
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 5. 显示图像
        cv2.imshow("Underwater Detection", frame)

        # 按 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()