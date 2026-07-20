import json
import os
import cv2
import shutil
from sklearn.model_selection import train_test_split

# ==================== 配置 ====================
data_root = "./URPC2020_DL"                 # 数据集根目录
image_dir = os.path.join(data_root, "images")  # 原始图像文件夹
output_root = "./URPC_YOLO"                 # 输出根目录

# 标注文件路径
train_ann = os.path.join(data_root, "annotations", "instances.train.json")
test_ann = os.path.join(data_root, "annotations", "instances.test.json")

# 修正：正确的类别列表（四个独立类别，注意逗号）
class_names = ['holothurian', 'echinus', 'scallop', 'starfish']
# =============================================

def load_coco_annotations(json_file):
    """加载 COCO 格式 JSON，返回图像信息字典和标注列表"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # 建立图像 ID -> 图像信息的映射
    images = {}
    for img in data['images']:
        images[img['id']] = {
            'file_name': img['file_name'],
            'width': img['width'],
            'height': img['height']
        }
    
    # 建立类别 ID -> 类别索引的映射（YOLO 要求从0开始的连续索引）
    cat_id_to_idx = {}
    for cat in data['categories']:
        if cat['name'] in class_names:
            cat_id_to_idx[cat['id']] = class_names.index(cat['name'])
        else:
            # 如果出现未知类别，可以忽略或打印警告
            print(f"Warning: unknown category {cat['name']} in JSON")
    
    # 按图像 ID 组织标注
    annotations_by_image = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        # COCO bbox 格式: [x, y, width, height]
        bbox = ann['bbox']
        category_id = ann['category_id']
        if category_id not in cat_id_to_idx:
            continue   # 忽略未知类别
        class_id = cat_id_to_idx[category_id]
        annotations_by_image[img_id].append({
            'class_id': class_id,
            'bbox': bbox   # [x, y, w, h] 像素单位
        })
    
    return images, annotations_by_image

def convert_bbox_to_yolo(bbox, img_width, img_height):
    """将 COCO 的 [x, y, w, h] 转换为 YOLO 归一化 [x_center, y_center, w, h]"""
    x, y, w, h = bbox
    x_center = (x + w/2) / img_width
    y_center = (y + h/2) / img_height
    w_norm = w / img_width
    h_norm = h / img_height
    # 确保坐标在 [0,1] 范围内（裁剪边界情况）
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w_norm = max(0.0, min(1.0, w_norm))
    h_norm = max(0.0, min(1.0, h_norm))
    return x_center, y_center, w_norm, h_norm

def process_split(images_dict, annotations_dict, output_img_dir, output_label_dir):
    """处理一个数据划分（训练或验证），将图像复制并生成标签"""
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_label_dir, exist_ok=True)
    
    for img_id, img_info in images_dict.items():
        # 源图像路径
        src_img_path = os.path.join(image_dir, img_info['file_name'])
        if not os.path.exists(src_img_path):
            print(f"Warning: image {src_img_path} not found, skip")
            continue
        
        # 目标图像路径
        dst_img_path = os.path.join(output_img_dir, img_info['file_name'])
        shutil.copy2(src_img_path, dst_img_path)
        
        # 生成标签文件
        label_file = os.path.join(output_label_dir, 
                                  img_info['file_name'].replace('.jpg', '.txt'))
        with open(label_file, 'w') as f:
            if img_id in annotations_dict:
                for ann in annotations_dict[img_id]:
                    xc, yc, w, h = convert_bbox_to_yolo(
                        ann['bbox'], 
                        img_info['width'], 
                        img_info['height']
                    )
                    f.write(f"{ann['class_id']} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
            # 如果没有标注，生成空文件（可选，YOLO训练时会忽略）
        print(f"Processed {img_info['file_name']}")

def main():
    # 1. 加载训练集标注
    print("Loading training annotations...")
    train_images, train_ann_by_img = load_coco_annotations(train_ann)
    print(f"Loaded {len(train_images)} training images.")
    
    # 2. 加载测试集标注（作为验证集）
    print("Loading test annotations...")
    test_images, test_ann_by_img = load_coco_annotations(test_ann)
    print(f"Loaded {len(test_images)} test images.")
    
    # 3. 处理训练集
    print("\nProcessing training set...")
    process_split(train_images, train_ann_by_img,
                  os.path.join(output_root, "images/train"),
                  os.path.join(output_root, "labels/train"))
    
    # 4. 处理验证集（使用测试集）
    print("\nProcessing validation set (using test images)...")
    process_split(test_images, test_ann_by_img,
                  os.path.join(output_root, "images/val"),
                  os.path.join(output_root, "labels/val"))
    
    print("\nDone. Output saved to", output_root)
    
    # 5. 生成类别文件（可选）
    with open(os.path.join(output_root, "classes.txt"), 'w') as f:
        for name in class_names:
            f.write(name + "\n")
    
    # 6. 打印类别映射（用于 yaml 文件）
    print("\nClass mapping:")
    for idx, name in enumerate(class_names):
        print(f"  {idx}: {name}")

if __name__ == "__main__":
    main()