from ultralytics import YOLO
import torch

def main():
    # 检查GPU
    if torch.cuda.is_available():
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("使用CPU训练（会很慢）")
        device = 'cpu'
    
    # 加载预训练模型
    model = YOLO('yolov8m.pt')  # 使用中等尺寸模型
    
    # 开始训练
    results = model.train(
        data='traffic_light.yaml',  # 数据集配置文件
        epochs=100,                  # 训练轮数
        imgsz=640,                   # 输入图像尺寸
        batch=16,                    # 批次大小（根据GPU内存调整）
        device=device,                # 使用GPU
        name='traffic_light_v1',      # 实验名称
        pretrained=True,              # 使用预训练权重
        optimizer='auto',              # 自动选择优化器
        lr0=0.01,                      # 初始学习率
        workers=4,                      # 数据加载线程数
        patience=50,                    # 早停耐心值
        save=True,                       # 保存模型
        save_period=10,                   # 每10轮保存一次
        verbose=True,                      # 打印详细信息
    )
    
    print("训练完成！")
    print(f"模型保存在: runs/detect/traffic_light_v1/weights/best.pt")

if __name__ == "__main__":
    main()