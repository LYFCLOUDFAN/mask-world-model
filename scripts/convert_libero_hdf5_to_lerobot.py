#!/usr/bin/env python
# coding: utf-8
"""
将 LIBERO HDF5 数据集转换为 LeRobot 格式

从 HDF5 文件中读取数据，对 mask 进行彩色化处理，并保存为 LeRobot 格式。
包含以下字段：
- image: agentview_rgb_2 (256x256)
- wrist_image: eye_in_hand_rgb_2 (256x256)
- image_mask: 彩色化的 agentview_mask (256x256)
- wrist_image_mask: 彩色化的 eye_in_hand_mask (256x256)
- state: ee_states + gripper_states (8维)
- actions: 动作序列
- task: 任务描述

Usage:
    python convert_libero_hdf5_to_lerobot.py \
        --data_dir /path/to/libero/hdf5/files \
        --output_dir /path/to/output \
        --repo_name your_hf_username/libero
"""

import h5py
import numpy as np
import re
import ast
from pathlib import Path
from tqdm import tqdm
import argparse
from PIL import Image
import shutil

# 尝试导入 lerobot，如果失败则提供安装提示
try:
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    LEROBOT_AVAILABLE = True
except ImportError as e:
    print("=" * 60)
    print("错误: 未找到 lerobot 模块")
    print("=" * 60)
    print("请安装 lerobot:")
    print("  pip install lerobot")
    print("或者:")
    print("  pip install git+https://github.com/huggingface/lerobot.git")
    print("=" * 60)
    raise ImportError(
        "lerobot 模块未安装。请运行: pip install lerobot"
    ) from e

######################## 常量与参数 ########################
ROBOT_NAMES = ("MountedPanda0", "OnTheGroundPanda0")
GRIPPER_NAME = "gripper"

# 颜色配置（RGB, 0-255）
COLOR_PANDA = np.array([0, 255, 255], dtype=np.uint8)  # MountedPanda0 - 亮青色
COLOR_GRIPPER = np.array([255, 69, 0], dtype=np.uint8)  # gripper - 鲜橙色
COLOR_OBJECT = np.array([255, 255, 0], dtype=np.uint8)  # 其它目标物体 - 亮黄色

MASK_FLIP = True  # 是否对 mask 做上下+左右翻转

def prompt_from_filename(h5_name: str) -> str:
    """从文件名提取任务描述"""
    name = h5_name.replace(".hdf5", "")
    name = re.sub(r"_demo$", "", name)
    return name.replace("_", " ")


def normalize_name(name: str) -> str:
    """规范化物体名称，去掉 region 后缀"""
    base = re.sub(r"_[a-z]+_region$", "", name)
    base = re.sub(r"_region$", "", base)
    return base


def build_id2color(id_map: dict[str, int], objs_interest: list[str]) -> dict[int, np.ndarray]:
    """
    为感兴趣的物体分配固定颜色（选择性可视化）
    背景(ID=0)    -> 黑色 (0,0,0)
    MountedPanda0 -> 青色 (0,255,255)
    gripper       -> 橙色 (255,69,0)
    其余 objs_interest -> 亮黄色 (255,255,0)
    """
    id2color = {}
    
    # 确保背景为黑色
    id2color[0] = np.array([0, 0, 0], dtype=np.uint8)
    
    # 区域别名映射
    REGION_ALIAS = {
        "main_table_stove_front_region": "flat_stove_1",
        "flat_stove_1_cook_region": "flat_stove_1",
        "wooden_cabinet_1_top_region": "wooden_cabinet_1",
        "wooden_cabinet_1_top_side": "wooden_cabinet_1",
        "wine_rack_1_top_region": "wine_rack_1",
    }
    
    # 机械臂颜色分配
    for name in ROBOT_NAMES:
        if name in id_map:
            robot_id = id_map[name]
            id2color[robot_id] = COLOR_PANDA
    
    # 夹爪颜色分配
    if GRIPPER_NAME in id_map:
        gripper_id = id_map[GRIPPER_NAME]
        id2color[gripper_id] = COLOR_GRIPPER
    
    # 其它 object_of_interest 统一亮黄色
    for obj_name in objs_interest:
        if obj_name in ROBOT_NAMES + (GRIPPER_NAME,):
            continue
        obj_key = obj_name
        if obj_key not in id_map:
            normalized = normalize_name(obj_key)
            if normalized in id_map:
                obj_key = normalized
            else:
                alias = REGION_ALIAS.get(obj_key) or REGION_ALIAS.get(normalized)
                if alias in id_map:
                    obj_key = alias
        if obj_key in id_map:
            obj_id = id_map[obj_key]
            if obj_id not in id2color:
                id2color[obj_id] = COLOR_OBJECT
    
    return id2color


def colorize_mask(mask2d: np.ndarray, id2color: dict[int, np.ndarray]) -> np.ndarray:
    """
    将单帧 instance mask 转为彩色 RGB 图 (H,W,3)
    只对感兴趣的物体(包括机械臂和夹爪)分配颜色，其他物体保持黑色
    """
    H, W = mask2d.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)  # 默认全黑
    
    # 只为感兴趣的物体分配颜色
    for obj_id, color in id2color.items():
        rgb[mask2d == obj_id] = color
    
    return rgb


def parse_object_of_interest(raw_obj) -> list[str]:
    """解析 object_of_interest，兼容多种格式"""
    if isinstance(raw_obj, np.ndarray):
        return raw_obj.tolist()
    elif isinstance(raw_obj, str):
        try:
            parsed = ast.literal_eval(raw_obj)
            if isinstance(parsed, (list, tuple, np.ndarray)):
                return list(parsed)
            else:
                return [str(parsed)]
        except Exception:
            return [raw_obj]
    else:
        return [str(raw_obj)]


def process_single_h5(h5_path: Path, dataset: LeRobotDataset, fps: int = 10):
    """处理单个 hdf5 文件，转换为 LeRobot 格式"""
    with h5py.File(h5_path, "r") as f:
        if "data" not in f:
            print(f"[WARN] {h5_path} 缺少 'data' 键，跳过")
            return 0
        
        demos = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))
        prompt_text = prompt_from_filename(h5_path.stem)
        
        processed_frames = 0
        
        for demo_key in demos:
            grp = f["data"][demo_key]["obs"]
            
            # 1. 解析 object_of_interest & id_map
            raw_obj = grp["object_of_interest"].asstr()[()]
            objs_interest = parse_object_of_interest(raw_obj)
            id_map = ast.literal_eval(grp["mask_object_id"].asstr()[()])
            
            # 确保机器人和夹爪始终被包含在可视化中
            for robot_name in ROBOT_NAMES:
                if robot_name in id_map and robot_name not in objs_interest:
                    objs_interest.append(robot_name)
            if GRIPPER_NAME in id_map and GRIPPER_NAME not in objs_interest:
                objs_interest.append(GRIPPER_NAME)
            
            # 2. 检查必需的数据键
            missing_keys = []
            if "agentview_mask" not in grp:
                missing_keys.append("agentview_mask")
            if "agentview_rgb_2" not in grp:
                missing_keys.append("agentview_rgb_2")
            if "eye_in_hand_mask" not in grp:
                missing_keys.append("eye_in_hand_mask")
            if "eye_in_hand_rgb_2" not in grp:
                missing_keys.append("eye_in_hand_rgb_2")
            if "ee_states" not in grp:
                missing_keys.append("ee_states")
            if "gripper_states" not in grp:
                missing_keys.append("gripper_states")
            if "actions" not in f["data"][demo_key]:
                missing_keys.append("actions")
            
            if missing_keys:
                print(f"[WARN] {h5_path}::{demo_key} 缺少必需键: {missing_keys}")
                continue
            
            # 3. 读取数据
            agentview_masks = grp["agentview_mask"][()]  # (T, H, W, 1) or (T, H, W)
            agentview_rgbs = grp["agentview_rgb_2"][()]  # (T, H, W, 3)
            eye_in_hand_masks = grp["eye_in_hand_mask"][()]  # (T, H, W, 1) or (T, H, W)
            eye_in_hand_rgbs = grp["eye_in_hand_rgb_2"][()]  # (T, H, W, 3)
            ee_states = grp["ee_states"][()]  # (T, 6)
            gripper_states = grp["gripper_states"][()]  # (T, 2)
            actions = f["data"][demo_key]["actions"][()]  # (T, action_dim)
            
            # 处理 mask 维度：确保是 (T, H, W)
            if agentview_masks.ndim == 4:
                if agentview_masks.shape[-1] == 1:
                    agentview_masks = agentview_masks[..., 0]  # (T, H, W)
                else:
                    # 如果是多通道，取第一个通道
                    agentview_masks = agentview_masks[..., 0]
            elif agentview_masks.ndim == 3:
                pass  # 已经是 (T, H, W)
            else:
                raise ValueError(f"意外的 agentview_mask 维度: {agentview_masks.shape}")
            
            if eye_in_hand_masks.ndim == 4:
                if eye_in_hand_masks.shape[-1] == 1:
                    eye_in_hand_masks = eye_in_hand_masks[..., 0]  # (T, H, W)
                else:
                    eye_in_hand_masks = eye_in_hand_masks[..., 0]
            elif eye_in_hand_masks.ndim == 3:
                pass  # 已经是 (T, H, W)
            else:
                raise ValueError(f"意外的 eye_in_hand_mask 维度: {eye_in_hand_masks.shape}")
            
            T = agentview_rgbs.shape[0]
            if T < 1:
                print(f"[WARN] {h5_path}::{demo_key} 帧数不足 1，跳过")
                continue
            
            # 4. 构建颜色映射
            id2color = build_id2color(id_map, objs_interest)
            
            # 5. 处理每一帧
            for t in range(T):
                # 读取 RGB 图像
                agentview_rgb = agentview_rgbs[t].astype(np.uint8)  # (H, W, 3)
                eye_in_hand_rgb = eye_in_hand_rgbs[t].astype(np.uint8)  # (H, W, 3)
                
                # 处理 mask（翻转如果需要）
                agentview_mask = agentview_masks[t]
                eye_in_hand_mask = eye_in_hand_masks[t]
                
                if MASK_FLIP:
                    agentview_mask = agentview_mask[::-1, ::-1]
                    eye_in_hand_mask = eye_in_hand_mask[::-1, ::-1]
                    agentview_rgb = agentview_rgb[::-1, ::-1]
                    eye_in_hand_rgb = eye_in_hand_rgb[::-1, ::-1]
                
                # 彩色化 mask
                agentview_mask_colored = colorize_mask(agentview_mask, id2color)
                eye_in_hand_mask_colored = colorize_mask(eye_in_hand_mask, id2color)
                
                # 确保 mask 分辨率与 RGB 一致（应该都是256x256，但做检查）
                if agentview_mask_colored.shape[:2] != agentview_rgb.shape[:2]:
                    target_h, target_w = agentview_rgb.shape[:2]
                    agentview_mask_colored = np.array(
                        Image.fromarray(agentview_mask_colored).resize(
                            (target_w, target_h), resample=Image.NEAREST
                        )
                    )
                
                if eye_in_hand_mask_colored.shape[:2] != eye_in_hand_rgb.shape[:2]:
                    target_h, target_w = eye_in_hand_rgb.shape[:2]
                    eye_in_hand_mask_colored = np.array(
                        Image.fromarray(eye_in_hand_mask_colored).resize(
                            (target_w, target_h), resample=Image.NEAREST
                        )
                    )
                
                # 构建 state: ee_states (6) + gripper_states (2) = 8维
                state = np.concatenate([ee_states[t], gripper_states[t]], axis=0).astype(np.float32)
                
                # 获取 action（如果越界则用最后一帧）
                action_idx = min(t, actions.shape[0] - 1)
                action = actions[action_idx].astype(np.float32)
                
                # 添加到数据集
                dataset.add_frame(
                    {
                        "image": agentview_rgb,
                        "wrist_image": eye_in_hand_rgb,
                        "image_mask": agentview_mask_colored,
                        "wrist_image_mask": eye_in_hand_mask_colored,
                        "state": state,
                        "actions": action,
                        "task": prompt_text,
                    }
                )
                processed_frames += 1
            
            # 保存一个 episode
            dataset.save_episode()
        
        return processed_frames


def detect_action_dim(h5_files: list[Path]) -> int:
    """检测第一个可用HDF5文件中的action维度"""
    for h5_path in h5_files:
        try:
            with h5py.File(h5_path, "r") as f:
                if "data" not in f:
                    continue
                demos = list(f["data"].keys())
                if len(demos) == 0:
                    continue
                demo_key = demos[0]
                if "actions" in f["data"][demo_key]:
                    actions = f["data"][demo_key]["actions"]
                    if actions.shape:
                        action_dim = actions.shape[-1]
                        print(f"检测到 action 维度: {action_dim}")
                        return action_dim
        except Exception as e:
            print(f"[WARN] 检测 {h5_path} 的 action 维度时出错: {e}")
            continue
    # 默认值
    print("[WARN] 无法检测 action 维度，使用默认值 7")
    return 7


def main(
    data_dir: str,
    output_dir: str = None,
    repo_name: str = "libero/libero_hdf5",
    fps: int = 10,
    push_to_hub: bool = False,
    action_dim: int = None,
):
    """
    主函数：将 LIBERO HDF5 数据集转换为 LeRobot 格式
    
    Args:
        data_dir: HDF5 文件所在目录
        output_dir: 输出目录（如果为None，使用HF_LEROBOT_HOME）
        repo_name: LeRobot 数据集名称
        fps: 帧率
        push_to_hub: 是否推送到 Hugging Face Hub
        action_dim: action 维度（如果为None，自动检测）
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise ValueError(f"数据目录不存在: {data_dir}")
    
    # 收集所有 HDF5 文件
    h5_files = sorted(data_path.glob("*.hdf5"))
    if len(h5_files) == 0:
        raise ValueError(f"在 {data_dir} 中未找到 HDF5 文件")
    
    print(f"共发现 {len(h5_files)} 个 HDF5 文件")
    
    # 检测 action 维度
    if action_dim is None:
        action_dim = detect_action_dim(h5_files)
    
    # 设置输出路径
    if output_dir is None:
        output_path = HF_LEROBOT_HOME / repo_name
    else:
        output_path = Path(output_dir)
    
    # 清理已存在的数据集
    if output_path.exists():
        print(f"清理已存在的输出目录: {output_path}")
        shutil.rmtree(output_path)
    
    # 创建 LeRobot 数据集
    print(f"创建 LeRobot 数据集: {repo_name}")
    dataset = LeRobotDataset.create(
        repo_id=repo_name,
        robot_type="panda",
        fps=fps,
        features={
            "image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "image_mask": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image_mask": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (action_dim,),
                "names": ["actions"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )
    
    # 处理所有 HDF5 文件
    total_frames = 0
    for h5_path in tqdm(h5_files, desc="处理 HDF5 文件"):
        try:
            frames = process_single_h5(h5_path, dataset, fps=fps)
            total_frames += frames
        except Exception as e:
            print(f"[ERROR] 处理 {h5_path} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n处理完成！共处理 {total_frames} 帧")
    print(f"数据集保存在: {output_path}")
    
    # 可选：推送到 Hugging Face Hub
    if push_to_hub:
        print("推送到 Hugging Face Hub...")
        dataset.push_to_hub(
            tags=["libero", "panda", "hdf5", "mask"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )
        print("推送完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="将 LIBERO HDF5 数据集转换为 LeRobot 格式"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="HDF5 文件所在目录",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录（默认使用 HF_LEROBOT_HOME）",
    )
    parser.add_argument(
        "--repo_name",
        type=str,
        default="libero/libero_hdf5",
        help="LeRobot 数据集名称",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="帧率（默认 10）",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="推送到 Hugging Face Hub",
    )
    parser.add_argument(
        "--action_dim",
        type=int,
        default=None,
        help="action 维度（如果未指定，自动检测）",
    )
    
    args = parser.parse_args()
    
    main(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        repo_name=args.repo_name,
        fps=args.fps,
        push_to_hub=args.push_to_hub,
        action_dim=args.action_dim,
    )

