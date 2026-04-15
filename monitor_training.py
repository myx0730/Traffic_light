import os
import time
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def monitor_training(run_dir):
    """
    监控训练进度并绘制图表
    """
    results_file = Path(run_dir) / 'results.csv'
    
    if not results_file.exists():
        print("等待训练开始...")
        return None
    
    # 读取训练结果
    df = pd.read_csv(results_file)
    
    # 创建图表
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 损失曲线
    axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Box Loss')
    axes[0, 0].set_title('训练边界框损失')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    
    axes[0, 1].plot(df['epoch'], df['train/cls_loss'], label='Class Loss')
    axes[0, 1].set_title('训练分类损失')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    
    axes[0, 2].plot(df['epoch'], df['val/box_loss'], label='Val Box Loss', color='red')
    axes[0, 2].set_title('验证边界框损失')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].legend()
    
    # mAP曲线
    axes[1, 0].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50')
    axes[1, 0].set_title('mAP50')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    
    axes[1, 1].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95')
    axes[1, 1].set_title('mAP50-95')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].legend()
    
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('training_monitor.png')
    plt.close()
    
    # 打印最新指标
    latest = df.iloc[-1]
    print(f"Epoch {latest['epoch']:.0f}:")
    print(f"  mAP50: {latest['metrics/mAP50(B)']:.4f}")
    print(f"  mAP50-95: {latest['metrics/mAP50-95(B)']:.4f}")
    print(f"  验证损失: {latest['val/box_loss']:.4f}")
    
    return df

if __name__ == "__main__":
    # 监控最新的训练
    runs_dir = Path('runs/detect')
    if runs_dir.exists():
        latest_run = max(runs_dir.glob('traffic_light*'), key=os.path.getctime)
        print(f"监控训练: {latest_run}")
        
        while True:
            df = monitor_training(latest_run)
            time.sleep(30)  # 每30秒更新一次
    else:
        print("没有找到训练目录")