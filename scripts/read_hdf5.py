import h5py
import numpy as np
import os

# 文件路径
file_path = "/ssd/section/cosmos-predict2/datasets_libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5"

def print_structure(name, obj):
    """
    递归打印 HDF5 结构的辅助函数
    """
    indent = "  " * (name.count("/") - 1)
    if isinstance(obj, h5py.Dataset):
        print(f"{indent}📄 [Dataset] {name.split('/')[-1]} | Shape: {obj.shape} | Type: {obj.dtype}")
    elif isinstance(obj, h5py.Group):
        print(f"{indent}📂 [Group] {name.split('/')[-1]}")
        # 打印 Group 的属性 (Metadata)
        if len(obj.attrs) > 0:
            print(f"{indent}   Attributes: {dict(obj.attrs)}")

def analyze_hdf5(path):
    if not os.path.exists(path):
        print(f"错误: 文件不存在 -> {path}")
        return

    try:
        with h5py.File(path, 'r') as f:
            print(f"=== 正在分析文件: {os.path.basename(path)} ===")
            print(f"=== 文件根属性: {dict(f.attrs)} ===\n")
            
            # 1. 打印整体结构 (只打印前 20 行，防止太长，想看全部可以把 f.visititems 里的 print 打开)
            print("--- 文件结构预览 ---")
            # f.visititems(print_structure) # 如果想看完整结构，取消这行注释
            
            # 这里的逻辑是手动遍历顶层，通常是 'data'
            for key in f.keys():
                print(f"Root Key: {key}")
                if key == 'data':
                    # LIBERO 数据通常在 'data' 下面是一堆 demo_0, demo_1...
                    demos = list(f['data'].keys())
                    print(f"包含演示数量: {len(demos)}")
                    print(f"演示列表示例: {demos[:5]} ...")
                    
                    # 2. 深入读取第一个演示 (demo_0) 的详细信息
                    if 'demo_0' in demos:
                        demo0 = f['data']['demo_0']
                        print("\n--- 读取 'demo_0' 详细数据 ---")
                        
                        # 读取动作 (actions)
                        if 'actions' in demo0:
                            actions = demo0['actions'][:]
                            print(f"Actions Shape: {actions.shape}")
                            print(f"前5个动作数据:\n{actions[:5]}")
                        
                        # 读取观察 (observations)
                        if 'obs' in demo0:
                            print("\n[Observations 包含的键]:")
                            for obs_key in demo0['obs'].keys():
                                data_shape = demo0['obs'][obs_key].shape
                                print(f"  - {obs_key}: {data_shape}")
                            
                            # 尝试读取一张图片 (通常是 agentview_rgb)
                            if 'agentview_rgb' in demo0['obs']:
                                img = demo0['obs']['agentview_rgb'][0] # 取第一帧
                                print(f"\n检测到图像数据 'agentview_rgb', 第一帧形状: {img.shape}")
                                # 这里可以加代码保存图片
                                # import cv2
                                # cv2.imwrite('debug_frame.jpg', img[...,::-1]) # RGB转BGR保存

    except Exception as e:
        print(f"读取发生错误: {e}")

if __name__ == "__main__":
    analyze_hdf5(file_path)