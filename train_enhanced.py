from ultralytics import YOLO
import torch

def main():
    # 检查GPU内存，动态调整batch size
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9  # GB
        print(f"GPU内存: {gpu_mem:.1f} GB")
        
        if gpu_mem > 8:
            batch = 16
            imgsz = 1280
        elif gpu_mem > 4:
            batch = 8
            imgsz = 640
        else:
            batch = 4
            imgsz = 640
    else:
        batch = 2
        imgsz = 640
    
    print(f"使用配置: imgsz={imgsz}, batch={batch}")
    
    # 加载预训练模型
    model = YOLO('yolov8m.pt')
    
    # 训练配置
    results = model.train(
        data='E:\\BaiduNetdiskDownload\\KY001\\Bosch_Small_Traffic_Lights_Dataset\\traffic_light.yaml',
        epochs=150,                      # 增加训练轮数
        imgsz=imgsz,                      # 动态输入尺寸
        batch=batch,                       # 动态批次大小
        device=0 if torch.cuda.is_available() else 'cpu',
        name='traffic_light_v1_enhanced',
        pretrained=True,
        lr0=0.01,
        
        # 数据增强（针对小目标优化）
        mosaic=1.0,                        # 马赛克增强
        mixup=0.2,                          # MixUp增强
        copy_paste=0.3,                      # 复制粘贴增强
        auto_augment='randaugment',           # 自动增强
        erasing=0.4,                           # 随机擦除
        crop_fraction=1.0,                      # 裁剪比例
        
        # 损失权重
        box=7.5,                                 # 边界框损失权重
        cls=0.5,                                  # 分类损失权重
        dfl=1.5,                                    # DFL损失权重
        
        # 其他参数
        warmup_epochs=3,                            # 预热轮数
        warmup_momentum=0.8,                          # 预热动量
        warmup_bias_lr=0.1,                             # 预热偏置学习率
        label_smoothing=0.0,                             # 标签平滑
        dropout=0.0,                                      # Dropout
    )
    
    # 导出模型为ONNX格式
    print("导出ONNX模型...")
    model.export(format='onnx', imgsz=[imgsz, imgsz])
    
    print("训练完成！")
    print("模型保存在: runs/detect/traffic_light_v1_enhanced/")

if __name__ == "__main__":
    main()