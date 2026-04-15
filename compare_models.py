# from ultralytics import YOLO
# import matplotlib.pyplot as plt
# import numpy as np
# import os
# import torch
# from pathlib import Path

# def find_latest_val_dir():
#     """
#     查找最新的验证结果目录
#     """
#     val_dir = Path('runs/val')
#     if not val_dir.exists():
#         return None
    
#     val_subdirs = list(val_dir.glob('exp*'))
#     if not val_subdirs:
#         return None
    
#     # 按修改时间排序
#     val_subdirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
#     return val_subdirs[0]  # 返回最新的

# def plot_pr_curves(model_path, model_name, save_dir='pr_curves'):
#     """
#     绘制单个模型的PR曲线
#     """
#     print(f"\n📊 分析模型: {model_name}")
#     print("-" * 40)
    
#     # 检查模型文件
#     if not os.path.exists(model_path):
#         print(f"  ❌ 模型文件不存在: {model_path}")
#         return None
    
#     # 加载模型
#     try:
#         model = YOLO(model_path)
#         print(f"  ✅ 模型加载成功")
#     except Exception as e:
#         print(f"  ❌ 模型加载失败: {e}")
#         return None
    
#     # 检查数据配置文件
#     if not os.path.exists('traffic_light.yaml'):
#         print(f"  ❌ 数据配置文件不存在: traffic_light.yaml")
#         print(f"  当前目录: {os.getcwd()}")
#         return None
    
#     # 在验证集上验证
#     print("  正在验证模型...")
#     try:
#         results = model.val(
#             data='traffic_light.yaml',
#             imgsz=640,
#             batch=16,
#             conf=0.001,
#             iou=0.5,
#             device=0 if torch.cuda.is_available() else 'cpu',
#             plots=True,
#             save_json=False,
#             save_hybrid=False,
#             verbose=False  # 减少输出
#         )
#         print(f"  ✅ 验证完成")
        
#         # 获取最新的验证结果目录
#         latest_val = find_latest_val_dir()
#         if latest_val:
#             print(f"  📁 验证结果目录: {latest_val}")
            
#             # 创建保存目录
#             os.makedirs(save_dir, exist_ok=True)
            
#             # 查找PR曲线图
#             pr_curve_path = latest_val / 'PR_curve.png'
#             if pr_curve_path.exists():
#                 import shutil
#                 target_path = os.path.join(save_dir, f'PR_curve_{model_name}.png')
#                 shutil.copy(pr_curve_path, target_path)
#                 print(f"  ✅ PR曲线已保存: {target_path}")
#             else:
#                 # 尝试其他可能的文件名
#                 alt_paths = list(latest_val.glob('*.png'))
#                 if alt_paths:
#                     for p in alt_paths:
#                         if 'pr' in p.name.lower() or 'curve' in p.name.lower():
#                             target_path = os.path.join(save_dir, f'PR_curve_{model_name}.png')
#                             shutil.copy(p, target_path)
#                             print(f"  ✅ 曲线图已保存: {target_path}")
#                             break
#                 else:
#                     print(f"  ⚠️ 未找到PR曲线图")
        
#         # 提取指标
#         metrics = {
#             'model_name': model_name,
#             'mAP50': results.box.map50 if hasattr(results.box, 'map50') else 0,
#             'mAP50_95': results.box.map if hasattr(results.box, 'map') else 0,
#             'precision': results.box.mp if hasattr(results.box, 'mp') else 0,
#             'recall': results.box.mr if hasattr(results.box, 'mr') else 0,
#             'class_names': list(model.names.values()),
#         }
        
#         # 计算F1分数
#         if metrics['precision'] + metrics['recall'] > 0:
#             metrics['f1'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])
#         else:
#             metrics['f1'] = 0
        
#         # 获取各类别AP50
#         if hasattr(results.box, 'ap50') and results.box.ap50 is not None:
#             metrics['class_ap50'] = results.box.ap50
#         else:
#             metrics['class_ap50'] = None
        
#         print(f"\n  📊 模型指标:")
#         print(f"    mAP50: {metrics['mAP50']:.4f}")
#         print(f"    mAP50-95: {metrics['mAP50_95']:.4f}")
#         print(f"    Precision: {metrics['precision']:.4f}")
#         print(f"    Recall: {metrics['recall']:.4f}")
#         print(f"    F1: {metrics['f1']:.4f}")
        
#         return metrics
        
#     except Exception as e:
#         print(f"  ❌ 验证过程出错: {e}")
#         import traceback
#         traceback.print_exc()
#         return None

# def compare_models_pr_curve(model1_path, model2_path, model1_name='基础模型', model2_name='改进模型'):
#     """
#     对比两个模型的PR曲线
#     """
#     print("\n" + "="*70)
#     print("模型对比分析 - Precision-Recall曲线")
#     print("="*70)
    
#     # 检查模型文件
#     if not os.path.exists(model1_path):
#         print(f"❌ 模型1不存在: {model1_path}")
#         # 尝试查找其他模型
#         alt_models = list(Path('runs/detect').glob('*/weights/best.pt'))
#         if alt_models:
#             print("\n可用的模型:")
#             for i, m in enumerate(alt_models):
#                 print(f"  {i+1}. {m}")
#             choice = input("\n请选择模型1的编号 (直接回车退出): ").strip()
#             if choice and choice.isdigit():
#                 idx = int(choice) - 1
#                 if 0 <= idx < len(alt_models):
#                     model1_path = str(alt_models[idx])
#                     print(f"✅ 已选择: {model1_path}")
#                 else:
#                     return
#             else:
#                 return
#         else:
#             return
    
#     if not os.path.exists(model2_path):
#         print(f"❌ 模型2不存在: {model2_path}")
#         alt_models = list(Path('runs/detect').glob('*/weights/best.pt'))
#         if alt_models:
#             print("\n可用的模型:")
#             for i, m in enumerate(alt_models):
#                 if str(m) != model1_path:  # 排除已选的模型1
#                     print(f"  {i+1}. {m}")
#             choice = input("\n请选择模型2的编号 (直接回车退出): ").strip()
#             if choice and choice.isdigit():
#                 idx = int(choice) - 1
#                 alt_list = [m for m in alt_models if str(m) != model1_path]
#                 if 0 <= idx < len(alt_list):
#                     model2_path = str(alt_list[idx])
#                     print(f"✅ 已选择: {model2_path}")
#                 else:
#                     return
#             else:
#                 return
#         else:
#             return
    
#     print(f"\n📦 模型1: {model1_name}")
#     print(f"   路径: {model1_path}")
#     print(f"📦 模型2: {model2_name}")
#     print(f"   路径: {model2_path}")
    
#     # 获取两个模型的验证结果
#     results1 = plot_pr_curves(model1_path, model1_name)
#     results2 = plot_pr_curves(model2_path, model2_name)
    
#     if results1 is None or results2 is None:
#         print("\n❌ 模型验证失败，无法对比")
#         return
    
#     # 打印对比表格
#     print("\n" + "="*70)
#     print("📊 模型性能对比")
#     print("="*70)
#     print(f"{'指标':<20} {model1_name:<20} {model2_name:<20} {'提升':<10}")
#     print("-"*70)
    
#     # 对比指标
#     metrics_to_compare = [
#         ('mAP50', results1['mAP50'], results2['mAP50']),
#         ('mAP50-95', results1['mAP50_95'], results2['mAP50_95']),
#         ('精确率(Precision)', results1['precision'], results2['precision']),
#         ('召回率(Recall)', results1['recall'], results2['recall']),
#         ('F1分数', results1['f1'], results2['f1'])
#     ]
    
#     for name, val1, val2 in metrics_to_compare:
#         if val1 > 0:
#             improvement = (val2 - val1) / val1 * 100
#         else:
#             improvement = 0
#         arrow = "↑" if improvement > 0 else "↓" if improvement < 0 else "→"
#         print(f"{name:<20} {val1:<20.4f} {val2:<20.4f} {arrow} {improvement:+.1f}%")
    
#     # 各类别AP50对比
#     if results1.get('class_ap50') is not None and results2.get('class_ap50') is not None:
#         print("\n" + "-"*70)
#         print("各类别AP50对比:")
#         print("-"*70)
#         print(f"{'类别':<10} {model1_name:<15} {model2_name:<15} {'提升':<10}")
#         print("-"*70)
        
#         for i, cls_name in enumerate(results1['class_names']):
#             if i < len(results1['class_ap50']) and i < len(results2['class_ap50']):
#                 ap1 = results1['class_ap50'][i]
#                 ap2 = results2['class_ap50'][i]
#                 if ap1 > 0:
#                     improvement = (ap2 - ap1) / ap1 * 100
#                 else:
#                     improvement = 0
#                 arrow = "↑" if improvement > 0 else "↓" if improvement < 0 else "→"
#                 print(f"{cls_name:<10} {ap1:<15.4f} {ap2:<15.4f} {arrow} {improvement:+.1f}%")
    
#     # 绘制对比图表
#     plot_comparison_charts(results1, results2, model1_name, model2_name)
    
#     return results1, results2

# def plot_comparison_charts(results1, results2, model1_name, model2_name):
#     """
#     绘制对比图表
#     """
#     # 创建图形
#     fig, axes = plt.subplots(2, 2, figsize=(16, 12))
#     fig.suptitle('模型性能对比分析', fontsize=16, fontweight='bold')
    
#     # 1. 指标对比柱状图
#     ax1 = axes[0, 0]
#     metrics = ['mAP50', 'mAP50-95', 'Precision', 'Recall', 'F1']
#     x = np.arange(len(metrics))
#     width = 0.35
    
#     values1 = [results1['mAP50'], results1['mAP50_95'], results1['precision'], 
#                results1['recall'], results1['f1']]
#     values2 = [results2['mAP50'], results2['mAP50_95'], results2['precision'], 
#                results2['recall'], results2['f1']]
    
#     bars1 = ax1.bar(x - width/2, values1, width, label=model1_name, color='skyblue', edgecolor='black')
#     bars2 = ax1.bar(x + width/2, values2, width, label=model2_name, color='lightcoral', edgecolor='black')
    
#     ax1.set_xlabel('指标')
#     ax1.set_ylabel('数值')
#     ax1.set_title('主要指标对比')
#     ax1.set_xticks(x)
#     ax1.set_xticklabels(metrics)
#     ax1.legend()
#     ax1.grid(True, alpha=0.3)
#     ax1.set_ylim([0, 1])
    
#     # 在柱子上方显示数值
#     for bars in [bars1, bars2]:
#         for bar in bars:
#             height = bar.get_height()
#             if height > 0:
#                 ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
#                         f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
#     # 2. 类别AP50对比
#     ax2 = axes[0, 1]
#     if results1.get('class_ap50') is not None and results2.get('class_ap50') is not None:
#         classes = results1['class_names']
#         ap1 = results1['class_ap50'][:len(classes)]
#         ap2 = results2['class_ap50'][:len(classes)]
        
#         x = np.arange(len(classes))
#         width = 0.35
        
#         bars1 = ax2.bar(x - width/2, ap1, width, label=model1_name, color='skyblue', edgecolor='black')
#         bars2 = ax2.bar(x + width/2, ap2, width, label=model2_name, color='lightcoral', edgecolor='black')
        
#         ax2.set_xlabel('类别')
#         ax2.set_ylabel('AP50')
#         ax2.set_title('各类别AP50对比')
#         ax2.set_xticks(x)
#         ax2.set_xticklabels(classes)
#         ax2.legend()
#         ax2.grid(True, alpha=0.3)
#         ax2.set_ylim([0, 1])
        
#         for bars in [bars1, bars2]:
#             for bar in bars:
#                 height = bar.get_height()
#                 if height > 0:
#                     ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
#                             f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
#     # 3. 模拟PR曲线
#     ax3 = axes[1, 0]
#     recalls = np.linspace(0, 1, 100)
    
#     # 基于实际指标模拟PR曲线
#     precisions1 = results1['precision'] * np.exp(-8 * (recalls - results1['recall'])**2)
#     precisions1 = np.maximum(precisions1, 0.1)
#     precisions2 = results2['precision'] * np.exp(-8 * (recalls - results2['recall'])**2)
#     precisions2 = np.maximum(precisions2, 0.1)
    
#     ax3.plot(recalls, precisions1, 'b-', linewidth=2, label=f'{model1_name} (AP={results1["mAP50"]:.3f})')
#     ax3.plot(recalls, precisions2, 'r-', linewidth=2, label=f'{model2_name} (AP={results2["mAP50"]:.3f})')
#     ax3.fill_between(recalls, precisions1, alpha=0.1, color='blue')
#     ax3.fill_between(recalls, precisions2, alpha=0.1, color='red')
    
#     ax3.set_xlabel('召回率 (Recall)')
#     ax3.set_ylabel('精确率 (Precision)')
#     ax3.set_title('Precision-Recall曲线对比')
#     ax3.legend()
#     ax3.grid(True, alpha=0.3)
#     ax3.set_xlim([0, 1])
#     ax3.set_ylim([0, 1])
    
#     # 4. 改进幅度
#     ax4 = axes[1, 1]
#     improvements = []
#     categories = metrics
#     for val1, val2 in zip(values1, values2):
#         if val1 > 0:
#             imp = (val2 - val1) / val1 * 100
#         else:
#             imp = 0
#         improvements.append(imp)
    
#     y_pos = np.arange(len(categories))
#     colors = ['g' if imp > 0 else 'r' for imp in improvements]
#     bars = ax4.barh(y_pos, improvements, color=colors, alpha=0.7)
#     ax4.set_yticks(y_pos)
#     ax4.set_yticklabels(categories)
#     ax4.set_xlabel('改进幅度 (%)')
#     ax4.set_title('模型改进幅度')
#     ax4.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
#     for i, (bar, imp) in enumerate(zip(bars, improvements)):
#         ax4.text(imp + (1 if imp > 0 else -5), i, f'{imp:+.1f}%', 
#                 va='center', fontsize=9)
    
#     plt.tight_layout()
    
#     # 保存对比图
#     save_dir = 'model_comparison'
#     os.makedirs(save_dir, exist_ok=True)
#     save_path = os.path.join(save_dir, 'model_comparison.png')
#     plt.savefig(save_path, dpi=150, bbox_inches='tight')
#     print(f"\n✅ 对比图表已保存: {save_path}")
    
#     plt.show()

# def main():
#     """
#     主函数
#     """
#     print("="*70)
#     print("YOLOv8 模型对比分析工具")
#     print("="*70)
    
#     # 默认模型路径
#     model1_path = 'runs/detect/traffic_light_v15/weights/best.pt'
#     model2_path = 'runs/detect/traffic_light_v1_enhanced8/weights/best.pt'
    
#     # 对比两个模型
#     compare_models_pr_curve(
#         model1_path, 
#         model2_path,
#         model1_name='基础模型(100轮)',
#         model2_name='改进模型(150轮)'
#     )

# if __name__ == "__main__":
#     main()



from ultralytics import YOLO
import torch
import time
import numpy as np
import os

def get_model_metrics(model_path, model_name, data_yaml='traffic_light.yaml'):
    """
    获取模型的平均精度均值(mAP)和每秒处理帧数(FPS)
    
    Args:
        model_path: 模型文件路径
        model_name: 模型名称
        data_yaml: 数据集配置文件
    
    Returns:
        dict: 包含mAP和FPS指标的字典
    """
    print(f"\n{'='*60}")
    print(f"分析模型: {model_name}")
    print(f"{'='*60}")
    
    # 检查模型文件
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return None
    
    # 加载模型
    print(f"📦 加载模型...")
    model = YOLO(model_path)
    print(f"✅ 模型加载成功")
    
    # 1. 计算平均精度均值(mAP)
    print(f"\n📊 计算平均精度均值(mAP)...")
    try:
        results = model.val(
            data=data_yaml,
            imgsz=640,
            batch=16,
            conf=0.001,
            iou=0.5,
            device=0 if torch.cuda.is_available() else 'cpu',
            plots=False,
            verbose=False
        )
        
        mAP50 = results.box.map50 if hasattr(results.box, 'map50') else 0
        mAP50_95 = results.box.map if hasattr(results.box, 'map') else 0
        precision = results.box.mp if hasattr(results.box, 'mp') else 0
        recall = results.box.mr if hasattr(results.box, 'mr') else 0
        
        print(f"   ✅ mAP50: {mAP50:.4f}")
        print(f"   ✅ mAP50-95: {mAP50_95:.4f}")
        print(f"   ✅ Precision: {precision:.4f}")
        print(f"   ✅ Recall: {recall:.4f}")
        
    except Exception as e:
        print(f"   ❌ 计算mAP失败: {e}")
        mAP50 = mAP50_95 = precision = recall = 0
    
    # 2. 计算每秒处理帧数(FPS)
    print(f"\n⚡ 计算每秒处理帧数(FPS)...")
    
    # 确定设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   设备: {device}")
    
    # 创建测试图像
    test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # 预热
    warmup_iter = 50
    print(f"   预热中 ({warmup_iter} 次)...")
    for _ in range(warmup_iter):
        _ = model(test_img, verbose=False)
    
    # 正式测试
    test_iter = 200
    print(f"   测试中 ({test_iter} 次)...")
    
    inference_times = []
    for _ in range(test_iter):
        start_time = time.perf_counter()
        _ = model(test_img, verbose=False)
        end_time = time.perf_counter()
        inference_times.append((end_time - start_time) * 1000)  # 转换为毫秒
    
    # 计算FPS统计
    mean_time = np.mean(inference_times)
    std_time = np.std(inference_times)
    fps = 1000 / mean_time
    
    print(f"\n   📊 FPS统计:")
    print(f"      平均推理时间: {mean_time:.2f} ms")
    print(f"      标准差: {std_time:.2f} ms")
    print(f"      FPS: {fps:.1f} 帧/秒")
    
    # 返回结果
    metrics = {
        'model_name': model_name,
        'model_path': model_path,
        'mAP50': mAP50,
        'mAP50_95': mAP50_95,
        'precision': precision,
        'recall': recall,
        'fps': fps,
        'mean_time_ms': mean_time,
        'std_time_ms': std_time
    }
    
    return metrics

def compare_models(model1_path, model2_path, model1_name='基础模型', model2_name='改进模型'):
    """
    对比两个模型的mAP和FPS
    """
    print("\n" + "="*70)
    print("模型对比分析 - 平均精度均值(mAP) & 每秒处理帧数(FPS)")
    print("="*70)
    
    # 获取两个模型的指标
    metrics1 = get_model_metrics(model1_path, model1_name)
    metrics2 = get_model_metrics(model2_path, model2_name)
    
    if metrics1 is None or metrics2 is None:
        print("\n❌ 模型分析失败")
        return
    
    # 打印对比结果
    print("\n" + "="*70)
    print("📊 模型性能对比结果")
    print("="*70)
    
    # mAP对比
    print(f"\n🎯 平均精度均值(mAP)对比:")
    print(f"   {'指标':<15} {model1_name:<20} {model2_name:<20} {'提升':<10}")
    print(f"   {'-'*65}")
    
    mAP_metrics = [
        ('mAP50', metrics1['mAP50'], metrics2['mAP50']),
        ('mAP50-95', metrics1['mAP50_95'], metrics2['mAP50_95']),
        ('Precision', metrics1['precision'], metrics2['precision']),
        ('Recall', metrics1['recall'], metrics2['recall'])
    ]
    
    for name, val1, val2 in mAP_metrics:
        if val1 > 0:
            improvement = (val2 - val1) / val1 * 100
        else:
            improvement = 0
        arrow = "↑" if improvement > 0 else "↓" if improvement < 0 else "→"
        print(f"   {name:<15} {val1:<20.4f} {val2:<20.4f} {arrow} {improvement:+.1f}%")
    
    # FPS对比
    print(f"\n⚡ 每秒处理帧数(FPS)对比:")
    print(f"   {'指标':<15} {model1_name:<20} {model2_name:<20} {'提升':<10}")
    print(f"   {'-'*65}")
    
    fps_metrics = [
        ('FPS (帧/秒)', metrics1['fps'], metrics2['fps']),
        ('推理时间(ms)', metrics1['mean_time_ms'], metrics2['mean_time_ms'])
    ]
    
    for name, val1, val2 in fps_metrics:
        if name == '推理时间(ms)':
            # 推理时间越小越好
            if val1 > 0:
                improvement = (val1 - val2) / val1 * 100
            else:
                improvement = 0
            arrow = "↓" if improvement > 0 else "↑" if improvement < 0 else "→"
            print(f"   {name:<15} {val1:<20.2f} {val2:<20.2f} {arrow} {improvement:+.1f}%")
        else:
            # FPS越大越好
            if val1 > 0:
                improvement = (val2 - val1) / val1 * 100
            else:
                improvement = 0
            arrow = "↑" if improvement > 0 else "↓" if improvement < 0 else "→"
            print(f"   {name:<15} {val1:<20.1f} {val2:<20.1f} {arrow} {improvement:+.1f}%")
    
    # 打印汇总表格
    print("\n" + "="*70)
    print("📈 性能汇总表")
    print("="*70)
    
    print(f"\n{'模型':<20} {'mAP50':<12} {'mAP50-95':<12} {'FPS':<10} {'推理时间(ms)':<12}")
    print("-"*70)
    print(f"{model1_name:<20} {metrics1['mAP50']:<12.4f} {metrics1['mAP50_95']:<12.4f} {metrics1['fps']:<10.1f} {metrics1['mean_time_ms']:<12.2f}")
    print(f"{model2_name:<20} {metrics2['mAP50']:<12.4f} {metrics2['mAP50_95']:<12.4f} {metrics2['fps']:<10.1f} {metrics2['mean_time_ms']:<12.2f}")
    
    return metrics1, metrics2

def single_model_test(model_path, model_name='模型'):
    """
    单独测试一个模型
    """
    metrics = get_model_metrics(model_path, model_name)
    
    if metrics:
        print("\n" + "="*60)
        print("📊 模型性能数据")
        print("="*60)
        print(f"\n模型名称: {metrics['model_name']}")
        print(f"模型路径: {metrics['model_path']}")
        print(f"\n平均精度均值:")
        print(f"  - mAP50: {metrics['mAP50']:.4f}")
        print(f"  - mAP50-95: {metrics['mAP50_95']:.4f}")
        print(f"  - Precision: {metrics['precision']:.4f}")
        print(f"  - Recall: {metrics['recall']:.4f}")
        print(f"\n性能指标:")
        print(f"  - FPS: {metrics['fps']:.1f} 帧/秒")
        print(f"  - 平均推理时间: {metrics['mean_time_ms']:.2f} ms")
        print(f"  - 标准差: {metrics['std_time_ms']:.2f} ms")
    
    return metrics

if __name__ == "__main__":
    print("="*70)
    print("YOLOv8 模型性能分析工具 - mAP & FPS")
    print("="*70)
    
    # 模型路径配置
    model1_path = 'runs/detect/traffic_light_v15/weights/best.pt'
    model2_path = 'runs/detect/traffic_light_v1_enhanced8/weights/best.pt'
    
    print("\n请选择测试模式:")
    print("1. 对比两个模型")
    print("2. 测试单个模型")
    print("3. 使用默认路径对比")
    
    choice = input("\n请输入选择 (1/2/3，默认3): ").strip() or '3'
    
    if choice == '1':
        # 手动输入路径对比
        print("\n请输入模型路径:")
        path1 = input("模型1路径: ").strip()
        path2 = input("模型2路径: ").strip()
        name1 = input("模型1名称 (默认: 模型1): ").strip() or '模型1'
        name2 = input("模型2名称 (默认: 模型2): ").strip() or '模型2'
        
        compare_models(path1, path2, name1, name2)
        
    elif choice == '2':
        # 测试单个模型
        path = input("请输入模型路径: ").strip()
        name = input("模型名称 (默认: 模型): ").strip() or '模型'
        
        single_model_test(path, name)
        
    else:
        # 默认对比
        print("\n使用默认路径进行对比...")
        compare_models(
            model1_path, 
            model2_path,
            model1_name='基础模型(100轮)',
            model2_name='改进模型(150轮)'
        )