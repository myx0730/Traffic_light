from ultralytics import YOLO
import cv2
import os
from pathlib import Path
import numpy as np
import time

def get_color_for_class(class_name):
    """根据类别名称返回对应的BGR颜色"""
    colors = {
        'red': (0, 0, 255),      # 红色 (BGR格式)
        'green': (0, 255, 0),    # 绿色
        'yellow': (0, 255, 255), # 黄色
        'off': (128, 128, 128),  # 灰色（关闭状态）
    }
    return colors.get(class_name.lower(), (255, 255, 255))  # 默认白色

def draw_detections_with_color(image, boxes, model, class_names=None):
    """
    绘制带颜色的检测框，颜色与交通信号灯实际颜色一致
    """
    img_copy = image.copy()
    
    if boxes is None or len(boxes) == 0:
        return img_copy
    
    for box in boxes:
        # 获取坐标
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        
        # 获取类别和置信度
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])
        
        # 获取颜色
        color = get_color_for_class(cls_name)
        
        # 绘制边界框
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 3)
        
        # 准备标签文本
        label = f"{cls_name} {conf:.2f}"
        
        # 计算标签大小
        (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        
        # 绘制标签背景
        cv2.rectangle(img_copy, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
        
        # 绘制标签文字（使用黑色或白色以提高可读性）
        if cls_name == 'yellow':
            text_color = (0, 0, 0)  # 黄色背景用黑色文字
        else:
            text_color = (255, 255, 255)  # 其他颜色用白色文字
            
        cv2.putText(img_copy, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
    
    return img_copy

def test_batch_images(model_path, image_dir, conf_thres=0.25, save_results=True):
    """
    批量测试多张图片并保存结果（带颜色标注）
    """
    print("="*60)
    print("YOLOv8 交通信号灯检测 - 批量图片测试（彩色标注）")
    print("="*60)
    
    # 检查模型
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        print(f"提示：请确认模型路径是否正确")
        return
    
    # 检查目录
    if not os.path.exists(image_dir):
        print(f"❌ 图片目录不存在: {image_dir}")
        return
    
    # 获取所有图片
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(image_dir).glob(f'*{ext}'))
        image_files.extend(Path(image_dir).glob(f'*{ext.upper()}'))
    
    image_files = list(set(image_files))
    image_files.sort()
    
    if len(image_files) == 0:
        print(f"❌ 在 {image_dir} 中没有找到图片")
        return
    
    print(f"\n📁 找到 {len(image_files)} 张图片")
    
    # 加载模型
    print(f"\n📦 加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 显示模型类别和对应颜色
    print(f"📋 模型可检测类别:")
    for class_name in model.names.values():
        color = get_color_for_class(class_name)
        print(f"   {class_name}: BGR{color}")
    
    # 创建保存目录
    if save_results:
        save_dir = 'test_results_batch_colored'
        os.makedirs(save_dir, exist_ok=True)
    
    # 统计变量
    total_detections = 0
    detection_times = []
    class_counts = {}
    images_with_detections = 0
    
    print("\n🔍 开始批量检测...\n")
    
    for i, img_path in enumerate(image_files, 1):
        print(f"\r处理中 [{i}/{len(image_files)}]: {img_path.name[:40]}", end="")
        
        # 读取图片
        img = cv2.imread(str(img_path))
        
        if img is None:
            print(f"\n⚠️ 无法读取图片: {img_path.name}")
            continue
        
        # 计时
        start_time = time.time()
        results = model(img, conf=conf_thres, verbose=False)
        inference_time = (time.time() - start_time) * 1000
        detection_times.append(inference_time)
        
        # 获取检测结果
        result = results[0]
        boxes = result.boxes
        
        # 统计
        if boxes is not None and len(boxes) > 0:
            num_det = len(boxes)
            total_detections += num_det
            images_with_detections += 1
            
            # 统计类别
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                if cls_name != 'off':  # 可选：忽略off类别
                    class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            
            # 使用彩色标注绘制结果
            annotated_frame = draw_detections_with_color(img, boxes, model)
            
            # 保存结果图片
            if save_results:
                save_path = os.path.join(save_dir, f"result_{img_path.name}")
                cv2.imwrite(save_path, annotated_frame)
    
    print("\n\n" + "="*60)
    print("📊 批量测试统计结果")
    print("="*60)
    
    # 性能指标
    if detection_times:
        avg_time = np.mean(detection_times)
        print(f"\n⚡ 性能指标:")
        print(f"  平均推理时间: {avg_time:.2f} ms")
        print(f"  最快: {min(detection_times):.2f} ms")
        print(f"  最慢: {max(detection_times):.2f} ms")
        print(f"  FPS: {1000/avg_time:.1f}")
    
    # 检测统计
    print(f"\n🎯 检测统计:")
    print(f"  总检测目标数: {total_detections}")
    print(f"  有目标的图片: {images_with_detections}/{len(image_files)} ({images_with_detections/len(image_files)*100:.1f}%)")
    
    # 类别分布
    if class_counts:
        print(f"\n📈 类别分布:")
        for cls_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = count / total_detections * 100
            color = get_color_for_class(cls_name)
            print(f"  {cls_name}: {count} 个 ({percentage:.1f}%) - 框颜色: BGR{color}")
    else:
        print(f"\n⚠️ 未检测到任何目标！")
        print(f"建议：")
        print(f"  1. 降低置信度阈值（当前conf_thres={conf_thres}）")
        print(f"  2. 检查图片是否包含交通信号灯")
        print(f"  3. 尝试使用 conf=0.1 重新测试")
    
    if save_results:
        print(f"\n✅ 结果图片已保存到: {save_dir}/")
        print(f"   - 红灯用红色框标注")
        print(f"   - 绿灯用绿色框标注")
        print(f"   - 黄灯用黄色框标注")

def quick_test(model_path, test_image):
    """快速测试单张图片（带颜色标注）"""
    print("\n🔍 快速测试模式（彩色标注）")
    print("="*60)
    
    if not os.path.exists(model_path):
        print(f"❌ 模型不存在: {model_path}")
        return
    
    if not os.path.exists(test_image):
        print(f"❌ 图片不存在: {test_image}")
        return
    
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    print(f"测试图片: {test_image}")
    img = cv2.imread(test_image)
    
    # 创建结果保存目录
    os.makedirs('quick_test_results', exist_ok=True)
    
    # 测试多个置信度
    for conf in [0.1, 0.2, 0.25, 0.3, 0.5]:
        results = model(img, conf=conf, verbose=False)
        result = results[0]
        boxes = result.boxes
        
        if boxes is not None and len(boxes) > 0:
            print(f"\n✅ 置信度 {conf}: 检测到 {len(boxes)} 个目标")
            
            # 使用彩色标注绘制
            annotated_img = draw_detections_with_color(img, boxes, model)
            
            # 保存结果
            save_path = f'quick_test_results/result_conf_{conf}_{Path(test_image).name}'
            cv2.imwrite(save_path, annotated_img)
            print(f"   结果已保存: {save_path}")
            
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf_score = float(box.conf[0])
                color = get_color_for_class(cls_name)
                print(f"   - {cls_name}: {conf_score:.3f} (框颜色: BGR{color})")
        else:
            print(f"❌ 置信度 {conf}: 未检测到目标")

def visualize_color_legend():
    """生成颜色图例说明"""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    fig, ax = plt.subplots(figsize=(8, 2))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    colors = [
        ('红灯 (Red)', 'red'),
        ('绿灯 (Green)', 'green'),
        ('黄灯 (Yellow)', 'gold'),
        ('关闭 (Off)', 'gray')
    ]
    
    for i, (label, color) in enumerate(colors):
        rect = patches.Rectangle((i*2, 0.3), 0.5, 0.4, linewidth=2, 
                                edgecolor='black', facecolor=color)
        ax.add_patch(rect)
        ax.text(i*2 + 0.7, 0.45, label, fontsize=10, va='center')
    
    plt.title('交通信号灯检测框颜色图例', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('color_legend.png', dpi=150, bbox_inches='tight')
    print("✅ 颜色图例已保存: color_legend.png")
    plt.show()

if __name__ == "__main__":
    # 使用正确的绝对路径
    model_path = r"E:\BaiduNetdiskDownload\KY001\Bosch_Small_Traffic_Lights_Dataset\runs\detect\traffic_light_v1_enhanced8\weights\best.pt"
    
    print("请选择测试模式：")
    print("1. 批量测试")
    print("2. 快速测试单张图片")
    print("3. 生成颜色图例")
    
    mode = input("请输入模式 (1, 2 或 3，默认1): ").strip() or '1'
    
    if mode == '2':
        # 快速测试模式
        test_image = input("请输入测试图片路径: ").strip()
        quick_test(model_path, test_image)
    elif mode == '3':
        # 生成颜色图例
        visualize_color_legend()
    else:
        # 批量测试模式
        image_dir = input("请输入测试图片目录路径: ").strip()
        conf_thres = float(input("请输入置信度阈值 (默认0.25，建议0.1): ").strip() or '0.1')
        test_batch_images(model_path, image_dir, conf_thres)