# 推理时记忆帧（Memory Frames）构造详解

## 概述

记忆帧是用于条件生成的历史帧，模型使用这些帧作为上下文来生成未来的帧。记忆帧的构造分为三个阶段：

1. **初始记忆帧构造**：从输入图像/视频编码为潜在表示
2. **记忆帧与噪声混合**：将记忆帧与随机噪声混合，创建条件掩码
3. **多 Chunk 记忆帧更新**：在生成长视频时，从已生成的视频中选择新的记忆帧

---

## 阶段一：初始记忆帧构造

### 位置：`custom_pipeline.py` 第 740-758 行

```python
# 输入图像处理
if len(image.shape) == 4:  # 单张图像
    image = image.unsqueeze(2)  # 添加时间维度
image = image.to(device=device, dtype=prompt_embeds.dtype)  
# 形状: (b v) c t h w，值范围: [-1, 1]

mem_size = image.shape[2]  # 输入帧数（记忆帧数量）

# 使用 VAE 编码图像为潜在表示
image = rearrange(image, "bv c t h w -> (bv t) c h w").unsqueeze(2)
init_latents = retrieve_latents(self.vae.encode(image), generator, sample_mode=sample_mode)
init_latents = self._normalize_latents(init_latents, self.vae.latents_mean, self.vae.latents_std)

# 处理记忆帧数量
if mem_size == 1 and n_prev > 1:
    # 情况1: 只有1帧输入，但需要n_prev帧记忆
    # 解决方案: 重复第一帧 n_prev 次
    init_latents = init_latents.repeat(1, 1, n_prev, 1, 1)
else:
    # 情况2: 输入帧数 >= n_prev
    # 解决方案: 直接使用所有输入帧
    init_latents = rearrange(init_latents, "(b t) c f h w -> b c (t f) h w", t=mem_size)
```

### 关键点：

1. **`mem_size`**: 输入图像的时间维度，即记忆帧的数量
2. **VAE 编码**: 将图像从像素空间编码到潜在空间
   - 空间压缩: `height/width → height/32, width/32`
   - 时间压缩: `frames → frames/8` (如果 VAE 有时间压缩)
3. **标准化**: 使用 VAE 的均值和标准差标准化潜在表示
4. **帧数处理**:
   - 如果只有1帧但需要多帧记忆 → **重复第一帧**
   - 如果输入帧数足够 → **使用所有输入帧**

### 示例：

```python
# 输入: 1张图像，n_prev=4
# 结果: 将同一张图像重复4次作为记忆帧

# 输入: 4帧视频，n_prev=4  
# 结果: 使用这4帧作为记忆帧

# 输入: 8帧视频，n_prev=4
# 结果: 使用前4帧或所有8帧（取决于实现）
```

---

## 阶段二：记忆帧与噪声混合

### 位置：`utils/data_utils.py` 第 272-323 行

### 函数：`gen_noise_from_condition_frame_latent`

```python
def gen_noise_from_condition_frame_latent(
    condition_frame_latent,  # 记忆帧的潜在表示: (b v) c m h w
    latent_num_frames,       # 总帧数（记忆帧 + 新生成帧）
    latent_height,          # 潜在空间高度
    latent_width,            # 潜在空间宽度
    generator=None,          # 随机数生成器
    noise_to_condition_frames=0.05  # 记忆帧的噪声水平
):
```

### 详细步骤：

#### 步骤1：确定形状和大小
```python
mem_size = condition_frame_latent.shape[2]  # 记忆帧数量 (m)
num_channels_latents = condition_frame_latent.shape[1]  # 通道数 (128)
batch_size = condition_frame_latent.size(0)  # 批次大小 (b v)

shape = (batch_size, num_channels_latents, latent_num_frames, latent_height, latent_width)
# 形状: (b v, 128, n_prev + chunk, H, W)
```

#### 步骤2：初始化潜在表示
```python
# 先用第一帧填充整个序列
init_latents = condition_frame_latent[:,:,:1].repeat(1, 1, latent_num_frames, 1, 1)
# 形状: (b v, 128, latent_num_frames, H, W)

# 将记忆帧放在前面
init_latents[:,:,:mem_size] = condition_frame_latent
# 前 mem_size 帧 = 记忆帧，后面 = 第一帧的重复
```

**可视化**：
```
init_latents = [
    [记忆帧1, 记忆帧2, ..., 记忆帧m, 第一帧, 第一帧, ..., 第一帧]
    ↑──────── mem_size ────────↑  ↑────────── 新帧位置 ──────────↑
]
```

#### 步骤3：创建条件掩码
```python
# 条件掩码：标记哪些位置是记忆帧
conditioning_mask = torch.zeros(mask_shape, ...)
conditioning_mask[:, :, :mem_size] = 1.0
# 形状: (b v, 1, latent_num_frames, H, W)
# 前 mem_size 帧 = 1.0（记忆帧），后面 = 0.0（新帧）

# 条件指示器：用于帧级时间步（非像素级）
cond_indicator = torch.zeros((1, 1, latent_num_frames, 1, 1), ...)
cond_indicator[:, :, :mem_size] = 1.0
# 形状: (1, 1, latent_num_frames, 1, 1)
```

**掩码示例**（mem_size=4, latent_num_frames=12）：
```
conditioning_mask = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
                    ↑──记忆帧──↑  ↑────新帧位置────↑
```

#### 步骤4：添加轻微噪声到记忆帧
```python
# 随机噪声水平（用于训练时的数据增强）
rand_noise_ff = random.random() * noise_to_condition_frames
# 例如: 0.0 ~ 0.05

# 创建第一帧掩码（记忆帧保留更多原始信息）
first_frame_mask = conditioning_mask.clone()
first_frame_mask[:, :, :mem_size] = 1.0 - rand_noise_ff
# 记忆帧: 95% ~ 100% 原始信息，5% ~ 0% 噪声
```

#### 步骤5：混合记忆帧和噪声
```python
# 生成随机噪声
noise = randn_tensor(shape, generator=generator, ...)
# 形状: (b v, 128, latent_num_frames, H, W)，标准正态分布

# 混合：记忆帧区域保留原始信息，新帧区域使用噪声
latents = init_latents * first_frame_mask + noise * (1 - first_frame_mask)
```

**混合公式**：
```
latents = {
    记忆帧区域: init_latents * (1 - rand_noise) + noise * rand_noise
    新帧区域:   noise  (纯噪声)
}
```

#### 步骤6：打包为 Transformer 输入
```python
# 打包：将 5D 张量转换为 3D token 序列
conditioning_mask = _pack_latents(conditioning_mask).squeeze(-1)
cond_indicator = _pack_latents(cond_indicator).squeeze(-1)
latents = _pack_latents(latents)

# 形状变换: (b v, c, f, h, w) → (b v, f*h*w, c)
```

### 返回值：

1. **`latents`**: 混合后的潜在表示
   - 形状: `(b v, sequence_length, feature_dim)`
   - 前 `mem_size` 帧: 记忆帧（轻微噪声）
   - 后 `chunk` 帧: 纯噪声

2. **`conditioning_mask`**: 像素级条件掩码
   - 形状: `(b v, sequence_length)`
   - 用于 `pixel_wise_timestep` 模式

3. **`cond_indicator`**: 帧级条件指示器
   - 形状: `(1, sequence_length)`
   - 用于非 `pixel_wise_timestep` 模式

---

## 阶段三：多 Chunk 记忆帧更新

### 位置：`custom_pipeline.py` 第 972-983 行

### 场景：生成长视频时，需要为下一个 chunk 准备新的记忆帧

```python
if i_chunk < n_chunk-1:  # 如果还有更多 chunk
    # 重置调度器
    self.scheduler._step_index = None
    
    # 从已生成的视频中选择记忆帧
    # 方法：均匀采样 n_prev 帧
    new_mem_idxs = torch.linspace(0, video_list.shape[2]-1, n_prev).round().long()
    # 例如: video_list 有 20 帧，n_prev=4
    # new_mem_idxs = [0, 6, 13, 19]  (均匀分布)
    
    # 提取这些帧
    new_mems = video_list[:, :, new_mem_idxs, :, :].clone()
    # 形状: (b v, c, n_prev, h, w)
    
    # 重新编码为潜在表示
    new_mems = rearrange(new_mems, "bv c t h w -> (bv t) c h w").unsqueeze(2)
    init_latents = retrieve_latents(self.vae.encode(new_mems), generator, sample_mode=sample_mode)
    init_latents = self._normalize_latents(init_latents, self.vae.latents_mean, self.vae.latents_std)
    init_latents = rearrange(init_latents, "(b t) c f h w -> b c (t f) h w", t=mem_size)
```

### 关键点：

1. **均匀采样**: 使用 `torch.linspace` 从已生成视频中均匀选择 `n_prev` 帧
   - 确保记忆帧覆盖整个已生成视频的时间范围
   - 提供更好的时间连续性

2. **重新编码**: 将像素空间的视频帧重新编码为潜在表示
   - 因为下一个 chunk 需要在潜在空间工作

3. **保持格式**: 确保新的 `init_latents` 格式与第一个 chunk 一致

### 示例：

```python
# Chunk 1 生成: 帧 0-7
# 选择记忆帧: [0, 2, 5, 7] (n_prev=4)
# Chunk 2 生成: 帧 8-15，使用 [0, 2, 5, 7] 作为条件

# Chunk 2 生成: 帧 8-15  
# 选择记忆帧: [8, 10, 13, 15] (从 Chunk 2 的结果中选择)
# Chunk 3 生成: 帧 16-23，使用 [8, 10, 13, 15] 作为条件
```

---

## 时间步处理中的记忆帧

### 位置：`custom_pipeline.py` 第 871-876 行

记忆帧在时间步处理中有特殊处理：

```python
# 广播时间步到批次维度
timestep = t.expand(latent_model_input.shape[0])

if pixel_wise_timestep:
    # 像素级时间步：记忆帧区域的时间步设为 0
    timestep = timestep.unsqueeze(-1) * (1 - conditioning_mask)
    # 记忆帧: timestep = 0 (完全去噪，保留原始信息)
    # 新帧:   timestep = t (正常去噪)
else:
    # 帧级时间步：记忆帧的时间步设为 0
    timestep = timestep.unsqueeze(-1) * (1 - cond_indicator)
```

### 原理：

- **时间步 = 0**: 表示完全去噪，保留原始信息
- **时间步 = t**: 表示当前去噪水平，需要继续去噪

通过将记忆帧的时间步设为 0，模型知道这些区域应该保持原始状态，只对新帧区域进行去噪。

---

## 完整流程总结

```
┌─────────────────────────────────────────────────────────┐
│ 阶段一：初始记忆帧构造                                    │
├─────────────────────────────────────────────────────────┤
│ 输入图像/视频                                            │
│   ↓                                                       │
│ VAE 编码 → 潜在表示                                       │
│   ↓                                                       │
│ 标准化                                                    │
│   ↓                                                       │
│ 处理帧数（重复或直接使用）                                │
│   ↓                                                       │
│ init_latents: (b v, c, mem_size, h, w)                   │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ 阶段二：记忆帧与噪声混合                                  │
├─────────────────────────────────────────────────────────┤
│ init_latents                                             │
│   ↓                                                       │
│ 创建完整序列: [记忆帧, 第一帧重复, ..., 第一帧重复]        │
│   ↓                                                       │
│ 生成随机噪声                                              │
│   ↓                                                       │
│ 混合: 记忆帧保留原始信息，新帧区域使用噪声                │
│   ↓                                                       │
│ 创建条件掩码                                              │
│   ↓                                                       │
│ 打包为 Transformer 输入                                   │
│   ↓                                                       │
│ latents: (b v, seq_len, feat_dim)                        │
│ conditioning_mask: (b v, seq_len)                        │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ 去噪循环                                                  │
├─────────────────────────────────────────────────────────┤
│ 对每个时间步:                                             │
│   - 记忆帧区域: timestep = 0 (保留原始)                   │
│   - 新帧区域:   timestep = t (去噪)                       │
│   - Transformer 预测噪声                                  │
│   - 调度器更新潜在表示（只更新新帧区域）                  │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ 阶段三：多 Chunk 记忆帧更新（如果 n_chunk > 1）           │
├─────────────────────────────────────────────────────────┤
│ 解码为视频帧                                             │
│   ↓                                                       │
│ 从已生成视频中均匀采样 n_prev 帧                          │
│   ↓                                                       │
│ 重新编码为潜在表示                                        │
│   ↓                                                       │
│ 作为下一个 chunk 的 init_latents                         │
└─────────────────────────────────────────────────────────┘
```

---

## 关键参数

- **`n_prev`**: 记忆帧数量（默认 4）
- **`mem_size`**: 输入帧数（通常等于 `n_prev`）
- **`chunk`**: 每个 chunk 生成的新帧数（默认 8）
- **`latent_num_frames`**: 潜在空间总帧数 = `n_prev + chunk`
- **`noise_to_condition_frames`**: 记忆帧的噪声水平（默认 0.05，推理时通常为 0）

---

## 设计原理

1. **条件生成**: 记忆帧作为条件，指导新帧的生成
2. **时间连续性**: 通过记忆帧保持视频的时间连贯性
3. **自回归生成**: 多 chunk 时，使用已生成帧作为新 chunk 的条件
4. **噪声混合**: 轻微噪声帮助模型学习利用条件信息（训练时）





