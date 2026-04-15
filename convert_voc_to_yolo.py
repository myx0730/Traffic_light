import xml.etree.ElementTree as ET
import os
from tqdm import tqdm

def convert_voc_to_yolo(xml_file, classes_list, output_dir):
    """
    将VOC格式XML标注文件转换为YOLO格式txt文件
    """
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # 获取图片尺寸
        size = root.find('size')
        if size is None:
            print(f"警告: {xml_file} 中没有size信息，跳过")
            return None
            
        img_w = int(size.find('width').text)
        img_h = int(size.find('height').text)
        
        # 生成输出文件名
        txt_filename = os.path.splitext(os.path.basename(xml_file))[0] + '.txt'
        txt_path = os.path.join(output_dir, txt_filename)
        
        yolo_lines = []
        has_valid_box = False
        
        for obj in root.iter('object'):
            cls_name = obj.find('name').text
            if cls_name not in classes_list:
                continue
                
            cls_id = classes_list.index(cls_name)
            
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)
            
            # 确保坐标在图像范围内
            xmin = max(0, min(xmin, img_w))
            ymin = max(0, min(ymin, img_h))
            xmax = max(0, min(xmax, img_w))
            ymax = max(0, min(ymax, img_h))
            
            # 检查框是否有效
            if xmax <= xmin or ymax <= ymin:
                continue
            
            # 计算归一化坐标
            x_center = (xmin + xmax) / 2.0 / img_w
            y_center = (ymin + ymax) / 2.0 / img_h
            width = (xmax - xmin) / img_w
            height = (ymax - ymin) / img_h
            
            # 确保坐标在0-1之间
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width = max(0, min(1, width))
            height = max(0, min(1, height))
            
            yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            has_valid_box = True
        
        # 保存标注文件
        with open(txt_path, 'w') as f:
            f.writelines(yolo_lines)
        
        return txt_path, has_valid_box
        
    except Exception as e:
        print(f"转换失败 {os.path.basename(xml_file)}: {e}")
        return None

def batch_convert(xml_dir, output_dir, classes_list):
    """
    批量转换所有XML文件
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取所有XML文件
    xml_files = [f for f in os.listdir(xml_dir) if f.endswith('.xml')]
    print(f"找到 {len(xml_files)} 个XML文件")
    
    converted = 0
    empty = 0
    failed = 0
    
    for xml_file in tqdm(xml_files, desc="转换中"):
        xml_path = os.path.join(xml_dir, xml_file)
        result = convert_voc_to_yolo(xml_path, classes_list, output_dir)
        
        if result:
            txt_path, has_box = result
            converted += 1
            if not has_box:
                empty += 1
        else:
            failed += 1
    
    print(f"\n转换完成！")
    print(f"成功: {converted} 个")
    print(f"  - 有标注: {converted - empty} 个")
    print(f"  - 无标注: {empty} 个")
    print(f"失败: {failed} 个")

def check_bosch_xml_structure(xml_dir):
    """
    检查Bosch数据集的XML结构
    """
    print("检查XML文件结构...")
    
    xml_files = [f for f in os.listdir(xml_dir) if f.endswith('.xml')]
    if not xml_files:
        print("❌ 没有找到XML文件")
        return
    
    # 查看第一个XML文件的结构
    sample_xml = os.path.join(xml_dir, xml_files[0])
    try:
        tree = ET.parse(sample_xml)
        root = tree.getroot()
        
        print(f"\n✅ 成功读取XML文件: {xml_files[0]}")
        print(f"根标签: {root.tag}")
        
        # 列出所有一级子标签
        print("\n一级子标签:")
        for child in root:
            print(f"  - {child.tag}")
        
        # 检查是否有size信息
        size = root.find('size')
        if size is not None:
            print(f"\n图像尺寸信息:")
            for dim in size:
                print(f"  {dim.tag}: {dim.text}")
        
        # 检查object标签
        objects = root.findall('object')
        print(f"\n目标数量: {len(objects)}")
        if objects:
            first_obj = objects[0]
            print(f"第一个目标结构:")
            for elem in first_obj:
                if elem.tag == 'name':
                    print(f"  类别: {elem.text}")
                elif elem.tag == 'bndbox':
                    print(f"  边界框:")
                    for coord in elem:
                        print(f"    {coord.tag}: {coord.text}")
        
        return True
        
    except Exception as e:
        print(f"❌ 读取XML失败: {e}")
        return False

if __name__ == "__main__":
    # ===== 根据你的实际情况修改这里的路径 =====
    
    # Bosch数据集根目录
    bosch_dir = r"E:\BaiduNetdiskDownload\KY001：博世Bosch交通信号灯 红绿灯检测数据集\Bosch_Small_Traffic_Lights_Dataset"
    
    # XML文件目录（我们刚才转换生成的）
    train_xml_dir = "E:\\BaiduNetdiskDownload\\KY001：博世Bosch交通信号灯红绿灯检测数据集\\Bosch_Small_Traffic_Lights_Dataset\\train\\Annotations"
    test_xml_dir = "E:\\BaiduNetdiskDownload\\KY001：博世Bosch交通信号灯红绿灯检测数据集\\Bosch_Small_Traffic_Lights_Dataset\\test\\Annotations"
    
    # YOLO标签输出目录
    train_label_dir = os.path.join(bosch_dir, "yolo_labels", "train")
    test_label_dir = os.path.join(bosch_dir, "yolo_labels", "test")
    
    # 类别列表（Bosch数据集的主要类别）
    classes = ['red', 'yellow', 'green', 'off']  # Bosch有4种主要状态
    
    # 或者如果你只想用红黄绿（忽略off）：
    # classes = ['red', 'yellow', 'green']
    
    # ===== 开始转换 =====
    
    # 1. 先检查XML目录是否存在
    print("="*60)
    print("检查XML目录...")
    print("="*60)
    
    if not os.path.exists(train_xml_dir):
        print(f"❌ 训练集XML目录不存在: {train_xml_dir}")
        print("请先运行 convert_bosch.py 生成XML文件")
    else:
        print(f"✅ 训练集XML目录: {train_xml_dir}")
        
        # 检查XML文件结构
        print("\n检查训练集XML结构...")
        check_bosch_xml_structure(train_xml_dir)
    
    if not os.path.exists(test_xml_dir):
        print(f"\n❌ 测试集XML目录不存在: {test_xml_dir}")
    else:
        print(f"\n✅ 测试集XML目录: {test_xml_dir}")
    
    # 2. 确认后开始转换
    print("\n" + "="*60)
    print("开始转换YOLO格式")
    print("="*60)
    
    confirm = input("\n是否开始转换？(y/n): ")
    if confirm.lower() == 'y':
        # 转换训练集
        if os.path.exists(train_xml_dir):
            print(f"\n转换训练集: {train_xml_dir}")
            batch_convert(
                xml_dir=train_xml_dir,
                output_dir=train_label_dir,
                classes_list=classes
            )
        
        # 转换测试集
        if os.path.exists(test_xml_dir):
            print(f"\n转换测试集: {test_xml_dir}")
            batch_convert(
                xml_dir=test_xml_dir,
                output_dir=test_label_dir,
                classes_list=classes
            )
        
        print("\n✅ 所有转换完成！")
        print(f"训练集标签保存在: {train_label_dir}")
        print(f"测试集标签保存在: {test_label_dir}")
        
        # 显示统计信息
        print("\n" + "="*60)
        print("转换结果统计")
        print("="*60)
        
        if os.path.exists(train_label_dir):
            train_labels = [f for f in os.listdir(train_label_dir) if f.endswith('.txt')]
            print(f"训练集标签文件数: {len(train_labels)}")
            
            # 统计类别分布
            class_counts = {cls: 0 for cls in classes}
            for label_file in train_labels[:100]:  # 只检查前100个
                with open(os.path.join(train_label_dir, label_file), 'r') as f:
                    for line in f:
                        if line.strip():
                            cls_id = int(line.split()[0])
                            if cls_id < len(classes):
                                class_counts[classes[cls_id]] += 1
            
            print("\n训练集类别分布（抽样统计）:")
            for cls_name, count in class_counts.items():
                print(f"  {cls_name}: {count}")
        
    else:
        print("已取消转换")