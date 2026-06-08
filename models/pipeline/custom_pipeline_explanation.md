# CustomPipeline 代码逐行解释

## 文件结构概览

这是一个用于视频/动作生成的扩散模型 Pipeline，基于 HuggingFace Diffusers 框架。

---

## 第一部分：导入和配置 (1-46行)

### 1-13行：版权声明
```python
# Copyright 2024 Lightricks and The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0
```
- Apache 2.0 许可证声明

### 15-23行：标准库导入
- `inspect`: 用于检查函数签名
- `os`, `sys`: 系统操作
- `importlib`: 动态导入模块
- `typing`: 类型注解
- `dataclasses`: 数据类装饰器
- `time`, `numpy`, `torch`: 基础库

### 25-32行：Diffusers 框架导入
- `DiffusionPipeline`: 扩散模型管道基类
- `FromSingleFileMixin`: 从单文件加载模型的混入类
- `FlowMatchEulerDiscreteScheduler`: Flow Matching 调度器
- `BaseOutput`: 输出基类

### 35-36行：项目内部导入
- `einops.rearrange`: 张量维度重排
- `gen_noise_from_condition_frame_latent`: 从条件帧生成噪声的工具函数

### 38-45行：XLA 支持检查
- 检查是否支持 PyTorch XLA（用于 TPU 加速）
- 设置 `XLA_AVAILABLE` 标志

---

## 第二部分：辅助类和函数 (48-169行)

### 48-58行：CustomPipelineOutput 数据类
```python
@dataclass
class CustomPipelineOutput(BaseOutput):
    frames: torch.Tensor
```
- 定义 Pipeline 的输出格式
- `frames`: 生成的视频帧张量

### 61-62行：cross_attn_judgement
```python
def cross_attn_judgement(timesteps):
    return timesteps>=0
```
- 判断是否使用交叉注意力
- 当 timesteps >= 0 时返回 True

### 64-75行：calculate_shift
```python
def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096, 
                     base_shift=0.5, max_shift=1.16):
```
- **作用**: 根据序列长度计算 shift 参数（用于 Flow Matching）
- **计算**: 线性插值 `mu = image_seq_len * m + b`
- **用途**: 调整调度器的噪声调度策略

### 78-135行：retrieve_timesteps
```python
def retrieve_timesteps(scheduler, num_inference_steps, device, timesteps, sigmas, **kwargs):
```
- **作用**: 从调度器获取时间步序列
- **逻辑**:
  - 如果提供了 `timesteps`，直接使用
  - 如果提供了 `sigmas`，使用 sigma 值
  - 否则使用 `num_inference_steps` 生成默认时间步
- **返回**: (timesteps, num_inference_steps) 元组

### 138-147行：retrieve_latents
```python
def retrieve_latents(encoder_output, generator, sample_mode="sample"):
```
- **作用**: 从 VAE 编码器输出中提取潜在表示
- **模式**:
  - `"sample"`: 从分布中采样
  - `"argmax"`: 使用分布的模式（确定性）

### 150-163行：get_end_id
```python
def get_end_id(latents, eps=0.001):
```
- **作用**: 检测视频生成是否应该停止
- **逻辑**: 检查潜在空间中是否有结束帧标记（全为 -1 的帧）
- **返回**: 结束帧索引，如果没有则返回 -1

### 166-168行：update_init_latents
```python
def update_init_latents(init_latents, n_prev, new_latents):
```
- **作用**: 更新初始潜在表示（用于自回归生成）
- **逻辑**: 拼接新潜在表示，保留最后 `n_prev` 帧

---

## 第三部分：CustomPipeline 类定义 (171-535行)

### 172-176行：类声明和类变量
```python
class CustomPipeline(DiffusionPipeline, FromSingleFileMixin):
    model_cpu_offload_seq = "text_encoder->transformer->vae"
    _optional_components = []
    _callback_tensor_inputs = ["latents", "prompt_embeds", "negative_prompt_embeds"]
```
- 继承自 `DiffusionPipeline` 和 `FromSingleFileMixin`
- `model_cpu_offload_seq`: CPU 卸载顺序
- `_callback_tensor_inputs`: 回调函数可访问的张量

### 178-229行：__init__ 方法
```python
def __init__(self, scheduler, vae, text_encoder, tokenizer, transformer, 
             scheduler_action=FlowMatchEulerDiscreteScheduler()):
```

**关键初始化步骤**:

1. **注册模块** (189-196行):
   - 注册 VAE、文本编码器、分词器、Transformer、调度器

2. **VAE 压缩比** (198-199行):
   - `vae_spatial_compression_ratio`: 空间压缩比（默认 32）
   - `vae_temporal_compression_ratio`: 时间压缩比（默认 8）

3. **Transformer Patch 大小** (201-225行):
   - 从 Transformer 配置中提取空间和时间 patch 大小
   - 支持多种配置格式（列表、元组、单个值）

4. **Tokenizer 最大长度** (228行):
   - 默认 128 tokens

### 231-276行：_get_t5_prompt_embeds
```python
def _get_t5_prompt_embeds(self, prompt, num_videos_per_prompt, max_sequence_length, device, dtype):
```

**功能**: 使用 T5 文本编码器将文本提示转换为嵌入向量

**步骤**:
1. **分词** (244-251行): 使用 tokenizer 将文本转换为 token IDs
2. **截断检查** (256-263行): 检查文本是否被截断，发出警告
3. **编码** (265-266行): 使用 text_encoder 生成嵌入
4. **复制** (269-271行): 为每个 prompt 生成多个视频时复制嵌入
5. **返回**: (prompt_embeds, prompt_attention_mask)

### 278-357行：encode_prompt
```python
def encode_prompt(self, prompt, negative_prompt, do_classifier_free_guidance, ...):
```

**功能**: 编码提示和负提示（用于分类器自由引导）

**逻辑**:
- 如果 `prompt_embeds` 未提供，调用 `_get_t5_prompt_embeds` 生成
- 如果使用分类器自由引导且 `negative_prompt_embeds` 未提供，生成负提示嵌入
- **返回**: (prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask)

### 359-406行：check_inputs
```python
def check_inputs(self, prompt, height, width, ...):
```

**功能**: 验证输入参数的有效性

**检查项**:
- 高度和宽度必须能被 32 整除
- prompt 和 prompt_embeds 不能同时提供
- 嵌入的形状必须匹配
- attention_mask 必须与 embeds 一起提供

### 408-430行：_pack_latents（静态方法）
```python
@staticmethod
def _pack_latents(latents, patch_size=1, patch_size_t=1):
```

**功能**: 将潜在表示打包成 Transformer 可以处理的 token 序列

**变换过程**:
- 输入: `[B, C, F, H, W]` (batch, channels, frames, height, width)
- 输出: `[B, S, D]` (batch, sequence_length, feature_dim)
- **原理**: 将时空维度折叠到序列维度，用于 Transformer 处理

### 432-441行：_unpack_latents（静态方法）
```python
@staticmethod
def _unpack_latents(latents, num_frames, height, width, patch_size, patch_size_t):
```

**功能**: `_pack_latents` 的逆操作，将 token 序列还原为视频潜在表示

### 443-450行：_normalize_latents（静态方法）
```python
@staticmethod
def _normalize_latents(latents, latents_mean, latents_std, scaling_factor=1.0):
```

**功能**: 标准化潜在表示
- 公式: `(latents - mean) * scaling_factor / std`

### 452-461行：_denormalize_latents（静态方法）
```python
@staticmethod
def _denormalize_latents(latents, latents_mean, latents_std, scaling_factor=1.0):
```

**功能**: 反标准化潜在表示
- 公式: `latents * std / scaling_factor + mean`

### 463-514行：prepare_latents
```python
def prepare_latents(self, image, batch_size, num_channels_latents, height, width, num_frames, ...):
```

**功能**: 准备初始潜在表示用于扩散过程

**步骤**:
1. **计算潜在空间尺寸** (476-478行): 根据 VAE 压缩比调整尺寸
2. **如果提供了 latents** (483-487行): 直接使用，创建条件掩码
3. **否则** (489-512行):
   - 使用 VAE 编码输入图像
   - 标准化潜在表示
   - 创建条件掩码（第一帧为条件）
   - 混合条件帧和噪声
   - 打包为 token 序列

### 516-534行：属性方法
- `guidance_scale`: 返回引导尺度
- `do_classifier_free_guidance`: 是否使用分类器自由引导
- `num_timesteps`: 返回时间步数量
- `attention_kwargs`: 返回注意力参数
- `interrupt`: 返回中断标志

### 537-559行：decode_to_frames
```python
def decode_to_frames(self, latents, dtype, generator, device, batch_size, decode_timestep, decode_noise_scale):
```

**功能**: 将潜在表示解码为视频帧

**步骤**:
1. **反标准化** (538行): 将潜在表示还原到原始分布
2. **时间步条件** (541-554行): 如果 VAE 支持，添加时间步条件噪声
3. **VAE 解码** (556行): 使用 VAE 解码器生成视频帧
4. **裁剪** (559行): 将值限制在 [-1, 1] 范围内

---

## 第四部分：核心推理方法 infer (563-1001行)

### 563-680行：方法签名和文档
```python
@torch.no_grad()
def infer(self, image, n_prev, prompt, negative_prompt, height, width, chunk, 
          frame_rate, num_inference_steps, timesteps, guidance_scale, ...):
```

**主要参数**:
- `image`: 输入图像/视频（条件）
- `n_prev`: 历史帧数量
- `prompt`: 文本提示
- `chunk`: 每个 chunk 生成的帧数
- `return_action`: 是否返回动作预测
- `return_video`: 是否返回视频
- `n_chunk`: chunk 数量（用于长视频生成）

### 683-692行：初始化和预计算
```python
if return_action:
    assert n_chunk==1  # 动作推理只支持单 chunk

self.transformer.eval()  # 设置为评估模式
latent_num_frames = n_prev + chunk  # 计算潜在空间帧数
latent_height = height // self.vae_spatial_compression_ratio
latent_width = width // self.vae_spatial_compression_ratio
video_sequence_length = latent_num_frames * latent_height * latent_width
```

### 696-708行：设置参数和批次大小
```python
self._guidance_scale = guidance_scale
self._attention_kwargs = attention_kwargs
self._interrupt = False
device = self._execution_device

# 确定批次大小
if prompt is not None and isinstance(prompt, str):
    batch_size = 1
elif prompt is not None and isinstance(prompt, list):
    batch_size = len(prompt)
else:
    batch_size = prompt_embeds.shape[0]
```

### 711-738行：准备文本嵌入
```python
if prompt_embeds is None:
    # 编码提示和负提示
    prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask = \
        self.encode_prompt(...)

# 如果使用分类器自由引导，拼接正负提示
if self.do_classifier_free_guidance:
    prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
    prompt_attention_mask = torch.cat([negative_prompt_attention_mask, prompt_attention_mask], dim=0)
```

### 740-767行：准备图像和潜在表示
```python
# 处理输入图像维度
if len(image.shape) == 4:  # 单张图像
    image = image.unsqueeze(2)  # 添加时间维度
image = image.to(device=device, dtype=prompt_embeds.dtype)

# 保存初始帧（如果需要）
if return_init:
    video_list = image.clone()

# 使用 VAE 编码图像为潜在表示
image = rearrange(image, "bv c t h w -> (bv t) c h w").unsqueeze(2)
init_latents = retrieve_latents(self.vae.encode(image), generator, sample_mode=sample_mode)
init_latents = self._normalize_latents(init_latents, self.vae.latents_mean, self.vae.latents_std)

# 处理历史帧
if mem_size == 1 and n_prev > 1:
    init_latents = init_latents.repeat(1, 1, n_prev, 1, 1)
else:
    init_latents = rearrange(init_latents, "(b t) c f h w -> b c (t f) h w", t=mem_size)

# 初始化动作（如果需要）
if return_action:
    actions = randn_tensor((batch_size, action_chunk, action_dim), ...)
```

### 770-801行：准备时间步
```python
# 计算 sigma 序列
sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)

# 计算 shift 参数（用于 Flow Matching）
mu = calculate_shift(video_sequence_length, ...)

# 从调度器获取时间步
timesteps, num_inference_steps = retrieve_timesteps(
    self.scheduler, num_inference_steps, device, timesteps, sigmas=sigmas, mu=mu
)

# 为动作调度器设置时间步
retrieve_timesteps(self.scheduler_action, ...)

# 处理最终 sigma（如果是 sigma_min 类型）
if getattr(self.scheduler.config, "final_sigmas_type", None) == "sigma_min":
    self.scheduler.sigmas[-1] = self.scheduler.sigmas[-2]
```

### 803-809行：准备微条件（RoPE 插值）
```python
latent_frame_rate = frame_rate / self.vae_temporal_compression_ratio
rope_interpolation_scale = (
    1 / latent_frame_rate,  # 时间维度
    self.vae_spatial_compression_ratio,  # 空间维度 H
    self.vae_spatial_compression_ratio,  # 空间维度 W
)
```
- **作用**: 为 Transformer 的旋转位置编码（RoPE）设置插值尺度

### 812-954行：去噪循环（核心部分）

#### 812-823行：初始化循环变量
```python
if noise_seed:
    video_generator = torch.Generator(device=device).manual_seed(noise_seed)
else:
    video_generator = generator

for i_chunk in range(n_chunk):  # 多 chunk 生成长视频
    # 从条件帧生成噪声潜在表示
    latents, conditioning_mask, cond_indicator = gen_noise_from_condition_frame_latent(
        init_latents, latent_num_frames, latent_height, latent_width, video_generator, ...
    )
    
    if self.do_classifier_free_guidance:
        conditioning_mask = torch.cat([conditioning_mask, conditioning_mask], dim=0)
```

#### 830-900行：时间步循环
```python
for i, t in enumerate(timesteps):
    # 准备模型输入
    latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents.clone()
    
    # 决定是否计算视频（优化：只在第一个时间步计算）
    compute_video = i == 0 or return_video
    store_buffer = i == 0 and not return_video
    
    # 准备动作输入（如果返回动作）
    if return_action:
        action_timesteps = t.clone().unsqueeze(-1).repeat(...)
        if self.do_classifier_free_guidance:
            actions_in = torch.cat([actions, actions])
            # ... 处理历史动作状态
        else:
            actions_in = actions.clone()
    
    # 准备时间步（像素级或帧级）
    timestep = t.expand(latent_model_input.shape[0])
    if pixel_wise_timestep:
        timestep = timestep.unsqueeze(-1) * (1 - conditioning_mask)  # 条件帧时间步为 0
    else:
        timestep = timestep.unsqueeze(-1) * (1 - cond_indicator)
    
    # 调用 Transformer 进行预测
    noise_pred = self.transformer(
        hidden_states=latent_model_input,
        encoder_hidden_states=prompt_embeds,
        timestep=timestep,
        encoder_attention_mask=prompt_attention_mask,
        num_frames=latent_num_frames,
        height=latent_height,
        width=latent_width,
        rope_interpolation_scale=rope_interpolation_scale,
        action_states=actions_in,
        action_timestep=action_timesteps,
        return_video=compute_video,
        return_action=return_action,
        n_view=n_view,
        video_states_buffer=video_states_buffer,
        history_action_state=history_action_state_in,
        condition_mask=conditioning_mask,
    )[0]
    
    # 存储视频状态缓冲区（用于优化）
    if store_buffer:
        video_states_buffer = noise_pred["video_states_buffer"]
```

#### 906-913行：处理动作预测
```python
if return_action:
    if self.do_classifier_free_guidance:
        # 分类器自由引导：uncond + guidance_scale * (cond - uncond)
        action_noise_pred_uncond, action_noise_pred = noise_pred["action"].float().chunk(2)
        action_noise_pred = action_noise_pred_uncond + self.guidance_scale * (action_noise_pred - action_noise_pred_uncond)
    else:
        action_noise_pred = noise_pred["action"].float()
    
    # 使用动作调度器更新动作
    actions = self.scheduler_action.step(action_noise_pred, t, actions, return_dict=False)[0]
```

#### 915-949行：处理视频预测
```python
if return_video:
    video_noise_pred = noise_pred["video"].float()
    
    # 分类器自由引导
    if self.do_classifier_free_guidance:
        noise_pred_uncond, noise_pred_text = video_noise_pred.chunk(2)
        video_noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)
    
    # 解包潜在表示
    video_noise_pred = self._unpack_latents(video_noise_pred, ...)
    latents = self._unpack_latents(latents, ...)
    
    # 只处理新生成的帧（保留历史帧）
    video_noise_pred = video_noise_pred[:, :, n_prev:]
    noise_latents = latents[:, :, n_prev:]
    
    # 使用视频调度器更新潜在表示
    pred_latents = self.scheduler.step(video_noise_pred, t, noise_latents, return_dict=False)[0]
    
    # 拼接历史帧和新预测帧
    latents = torch.cat([latents[:, :, :n_prev], pred_latents], dim=2)
    latents = self._pack_latents(latents, ...)  # 重新打包
```

### 955-983行：解码和准备下一个 chunk
```python
if return_video:
    # 解码潜在表示为视频帧
    clean_frames = self.decode_to_frames(
        pred_latents, dtype=prompt_embeds.dtype, generator=generator, 
        device=device, batch_size=batch_size * n_view,
        decode_timestep=decode_timestep, decode_noise_scale=decode_noise_scale,
    )
    
    # 拼接视频帧
    if video_list is None:
        video_list = clean_frames
    else:
        video_list = torch.cat((video_list, clean_frames), dim=2)
    
    # 如果还有更多 chunk，准备下一个 chunk 的初始潜在表示
    if i_chunk < n_chunk-1:
        self.scheduler._step_index = None  # 重置调度器
        
        # 从生成的视频中选择历史帧
        new_mem_idxs = torch.linspace(0, video_list.shape[2]-1, n_prev).round().long()
        new_mems = video_list[:, :, new_mem_idxs, :, :].clone()
        
        # 重新编码为潜在表示
        new_mems = rearrange(new_mems, "bv c t h w -> (bv t) c h w").unsqueeze(2)
        init_latents = retrieve_latents(self.vae.encode(new_mems), generator, sample_mode=sample_mode)
        init_latents = self._normalize_latents(init_latents, self.vae.latents_mean, self.vae.latents_std)
        init_latents = rearrange(init_latents, "(b t) c f h w -> b c (t f) h w", t=mem_size)
```

### 986-1001行：清理和返回结果
```python
# 卸载模型（释放内存）
self.maybe_free_model_hooks()

# 组织返回结果
if return_video:
    preds["video"] = video_list

if return_action:
    preds["action"] = actions

# 恢复 Transformer 为训练模式
self.transformer.train()

# 返回结果
if not return_dict:
    return (preds,)

return CustomPipelineOutput(frames=preds)
```

---

## 关键概念总结

### 1. **潜在空间 (Latent Space)**
- VAE 将图像/视频压缩到低维潜在空间
- 空间压缩比：32（高度/宽度缩小 32 倍）
- 时间压缩比：8（帧数减少 8 倍）

### 2. **Patch 打包/解包**
- Transformer 需要序列输入，所以将 5D 视频张量 `[B,C,F,H,W]` 打包成 3D token 序列 `[B,S,D]`
- 解包是逆过程

### 3. **分类器自由引导 (Classifier-Free Guidance)**
- 同时预测条件（有 prompt）和无条件（无 prompt）结果
- 最终预测 = uncond + scale * (cond - uncond)
- 增强 prompt 的控制力

### 4. **多 Chunk 生成**
- 长视频分多个 chunk 生成
- 每个 chunk 使用前一个 chunk 的最后几帧作为条件
- 实现自回归式长视频生成

### 5. **时间步处理**
- `pixel_wise_timestep`: 每个像素有独立时间步（条件帧为 0）
- `frame_wise_timestep`: 每帧有统一时间步

### 6. **动作和视频联合生成**
- 可以同时生成视频和动作序列
- 使用不同的调度器（`scheduler` 和 `scheduler_action`）
- 共享 Transformer 但输出不同头

---

## 执行流程总结

1. **初始化**: 加载模型组件（VAE、文本编码器、Transformer、调度器）
2. **编码**: 将文本和图像编码为嵌入和潜在表示
3. **准备**: 设置时间步、噪声、条件掩码
4. **去噪循环**: 
   - 对每个时间步：
     - Transformer 预测噪声
     - 调度器更新潜在表示/动作
   - 对每个 chunk：
     - 解码为视频帧
     - 准备下一个 chunk 的条件
5. **返回**: 返回生成的视频和/或动作序列





