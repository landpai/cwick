# 架构 —— 一个 C 进程，九个文本/多模态 checkpoint，一台 Mac

<p align="center"><a href="ARCHITECTURE.md">English</a> · <a href="ARCHITECTURE.zh-CN.md">简体中文</a></p>

CWICK 在一台 Apple Silicon Mac 上运行**完整、未剪枝**的 checkpoint：GLM-5.3-flash
（≈306 GiB）、DeepSeek-V4.1-Flash-1017（≈475 GiB）、MiniMax-M3.1-Flash（≈233 GiB）、
Qwen3.5-9B（≈18 GiB）、Qwen4-35B-A3B-FP8（≈56 GiB）、Inkling-2-Mini（≈18.18 GiB）、
WeMM-Video-35BA3B（≈67.39 GiB，完整 BF16）、NemoChonk-Nano-95B-A7B-Uncensored
（≈59 GiB，MXFP4 专家流式读）和 Muse-Glimmer-1.5-30B-Uncensored（≈55.46 GiB，
完整 BF16）—— 一个二进制、没有辅助进程、没有运行时
转换步骤。图像、视频、
音乐与实时语音管线共用同一个进程和常驻槽位。本文档把每个 C 组件映射到它所实现的
那部分模型，并说明哪些部分是共用的、哪些只属于某一个后端。

## 单进程设计

`main.c` 负责 CLI，`server.c` 负责 HTTP 接口层，`engine.c` 负责共享请求路径与 GLM
前向路径（渲染 → prefill → decode → 流式），`hub.c` 负责模型库，`webui.c` 提供控制台。
各家族引擎实现同样的 prefill/decode 契约。不存在内部 HTTP 调用，也不存在按 token
启动的辅助进程：进入 `/v1/chat/completions` 的请求不离开地址空间就摸到了权重。

## 模型契约

`model.c` 读取惰性 JSON，校验每一个性能关键的维度，并在打开任何权重数据之前就 fail
closed。四条质量守卫对九个文本/多模态 checkpoint 都成立：

- `tie_word_embeddings` 必须为 false；
- `num_experts_per_token` 完全按模型的定义使用（top-k 绝不缩减），并且每个 expert
  都必须存在于语料之中；
- 缺一个分片就是拒绝启动，而不是悄悄跑一个小一号的模型；
- dtype 与块大小按后端分别校验，不做假设：九个 checkpoint 并不共用同一套量化方案。

## 后端

家族在加载时解析一次，之后请求路径对常驻的那个后端调用同样的两个入口
（`prefill` / `decode`）。

| 家族 | 文件 | 权重 | attention |
|---|---|---|---|
| GLM-5.3-flash | `spine.c` `attention.c` `moe.c` | FP8-E4M3 + 每 128×128 的 F32 `weight_scale_inv` | MLA + DeltaNet（KDA）、DSA 池 |
| DeepSeek-V4.1 | `ds_model.c` `ds_quant.c` `ds_ops.c` `ds_engine.c` `ds_prompt.c` | 专家 FP4-E2M1 + E8M0，attention FP8 + block scale | 压缩 MLA + indexer |
| MiniMax-M3.1 | `mm_model.c` `mm_engine.c` `mm_prompt.c`（+ `mm.h`） | NVFP4 专家、FP8 稠密 | bf16 GQA，4 个 KV 头 |
| Qwen3.5-9B | `q35_model.c` `q35_engine.c` `q35_prompt.c` `q35_gpu.c` `q35_gpu.m` `q35_shader.c` | 稠密 BF16 | 24 Gated DeltaNet + 8 GQA |
| Qwen4-35B-A3B-FP8 | `q4_model.c` `q4_forward.c` `q4_engine.c` `q4_gpu.c` `q4_gpu.m` `q4_gpu_shader.c`（+ `q4.h`） | 原生 FP8-E4M3 路由专家（128×128 块缩放、即时反量化）+ BF16 稠密、四流超连接、PLE n-gram + 共用 Qwen-ViT 塔 | 30 Gated DeltaNet + 10 全注意，256 专家 top-8；GPU decode 装进一个 command buffer |
| Inkling-2-Mini | `ik.c` `ik_engine.c` `ik_prompt.c` `ik_vision.c`（+ `ik.h`） | 打包 NVFP4/MXFP8 专家 + 视觉塔 | 循环 attention + 视觉 |
| WeMM-Video-35BA3B | `wemm_model.c` `wemm_engine.c` `wemm_prompt.c` `wemm_media.c` `wemm_vision.c` `wemm_audio.c` `wemm_decode.m`（+ `wemm*.h`） | 完整 BF16，≈67.39 GiB | 30 Gated DeltaNet + 10 GQA；256 专家，top-8 |
| NemoChonk-Nano-95B-A7B-Uncensored | `nc_model.c` `nc_forward.c` `nc_engine.c` `nc_vision.c` `nc_prompt.c` `nc_tok.c`（+ `nc*.h`） | MXFP4 专家在 NEON 上原生解码、其余 BF16；从 SSD 流式读 | Mistral 风格 95B-A7B，256 专家，8 层 DSA；视觉塔 |
| Muse-Glimmer-1.5-30B-Uncensored | `mg_model.c` `mg_vision.c` `mg_prompt.c` `mg_engine.c`（+ `mg.h`），Metal kernel 在 `q35_shader.c` / `q35_gpu.m` | 稠密 BF16，≈55.46 GiB，整份常驻并 wired | 52 层：3 层滑窗 + 1 层全注意力 NoPE，32 Q / 2 KV head；50 层 ViT-G/14；整步 Metal decode |

`pfx.c`、`stream.c`、`sample.c`、`tokenizer.c`、`tools.c` 以及服务端是九者共用的；
加载器、精度处理、prompt 模板与内核按家族区分。Qwen4 的 chat 模板是自带的
（`encode_q4()`，由 `wemm_prompt_opts.q4` 选中），不能与 Qwen3.5 的互换；其前缀快照
按状态种类分组写，而非按层序（DECISIONS §179/§183）。它的 decode 把 40 层、两类
注意力、MoE 与输出头全编码进一个 Metal command buffer；所有层的 norm 共用一个常驻
buffer，不会在命令缓冲之间变旧（§194）。任意时刻只常驻一个 checkpoint 或生成/语音
管线；校验通过的切换会先释放旧引擎及其状态，再装载替换模型。

## WeMM-Video-35BA3B

WeMM 后端把 Qwen3.5-MoE 文本骨干与两个媒体塔包在同一个常驻引擎里。发布的 checkpoint
为 ≈67.39 GiB、17 个 safetensors 分片，矩阵使用 BF16，不量化、不剪枝专家。文本骨干
共 40 层：30 层 Gated DeltaNet 与 10 层完整 GQA；256 个路由专家，每次 top-8。视觉塔
是 27 层非因果 ViT，带四 patch 合并器；音频塔是 32 层 Whisper 编码器接两层 Q-Former。

`wemm_model.c` 校验外层 `wemm_qwen3_5_moe` 与内层 Qwen3.5-MoE 配置，映射全部分片、
绑定文本/媒体张量，并实现 BF16 投影、DeltaNet、GQA 与稀疏 MoE。`wemm_engine.c`
负责 prefill/decode 状态和媒体 prefill 入口。默认内存上限是 RAM 的 80%，且禁 swap：
完整 checkpoint、循环/KV 状态、scratch 与主机预留一起计入预算。装得下时，全部文本与
媒体权重会换入并 wire；装不下时，完整 checkpoint 保持映射、按 SSD 需求换页，而不是
丢弃专家。`start.sh wemm` 选择 131072 token 上下文与 Metal 后端。

`wemm_prompt.c` 渲染 checkpoint 的 chat/tool 模板。按 content 顺序，每个图像、音频或
视频 part 分别变成 `<|image_pad|>`、`<|audio_pad|>` 或 `<|video_pad|>`。
`wemm_media.c` 解析对应附件，解码、预处理并运行 ViT 或 Whisper/Q-Former，再把每个
占位符替换成展开后的 token 序列与 embedding。视频采样为 4–128 帧；有音轨时，音频
embedding 按时间戳与视觉 embedding 交织。文本使用普通顺序位置；图像/视频 token 使用
时间、高、宽三个 MRoPE 位置，音频使用顺序位置。展开后的 embedding 由精确 token span
定位，并在 `wemm_model_forward_media` 中替换，因此文本与媒体按请求顺序进入同一个
40 层前向。

`wemm_decode.m` 用原生 ImageIO 解码图像，用 AVFoundation 的 AVAssetImageGenerator +
VideoToolbox 做有界视频帧提取，并用 AVFoundation 的 AVAssetReader + AudioToolbox 转成
单声道 16 kHz float PCM 供音频塔使用。解码预算限制输入字节、帧数、像素与音频时长。远端媒体 URL 从不抓取；
所有 API 附件只能是内联 base64 或 base64 data URL。Chat Completions、Responses、
Messages 与 System One 都送入同一条有序媒体路径，具体线上形状见
[SERVER.zh-CN.md](SERVER.zh-CN.md)。

## Muse-Glimmer-1.5-30B-Uncensored

Muse 是 MoE 后端之外的稠密对照：52 层文本解码器，hidden 6656，32 个 query head、
2 个 KV head，无专家，≈55.46 GiB BF16 权重落在 80% 上限内并保持 wired。注意力组合是
三层滑窗（2048 key）后接一层关闭旋转的全注意力；Q/K 逐 head 做 RMSNorm（Q 再乘
3.87），注意力输出由 `sigmoid(gate_proj(x))` 门控，解码器 norm 为中心化形式
（`x * (1 + w)`），logits 在 20 处 tanh softcap。decode 用一条 Metal command buffer
覆盖 52 层与 LM head（`mg_gdec`），可稳定在内存总线的约 90%；`CWICK_MG_GDEC=0`
选 CPU 参考路径。

`mg_vision.c` 跑 50 层 ViT-G/14（hidden 1536、patch 14、时间维成对 2 帧、2×2 pixel
shuffle），随后是 6144→4096→6656 adapter。`mg_prompt.c` 渲染 checkpoint 自带的
`to=ROLE` 记录模板，而不是 `<think>` 标记：`to=self` 记录是推理，
`to=user`/`to=commentary` 是正文，其他接收者是工具调用，
`<|eom|>`/`<|eot|>`/`<|start|>` 是框架。`server.c` 里的 `muse_stream_segment` 是
这套语法的唯一消费者；它还会跨 delta 扣留不完整的 UTF-8 尾巴（byte-level BPE 会把
一个汉字拆进两个 token）并跳过前导闭合记录，因此每个 delta 都是合法 JSON 文本、
关闭思考时也能逐 token 流出。数字与回归测试见 [MUSE.zh-CN.md](MUSE.zh-CN.md)。

## 权重 spine（GLM 路径）

`spine.c` 以 mmap 方式映射 checkpoint：

```
config.json
resident/tensors/<name>.bin        BF16 稠密 spine（行优先 [out,in]）
resident/experts/expert-L-E.bin     每层/每个 expert 一个规范原始文件
resident-int8/tensors/<name>.i8     可选的 int8 数据（+ .s fp16 缩放）
```

逐层稠密张量包括：input norm、attention-residual norm/proj、post-attention norm、
MLP-residual norm/proj，以及 KDA 集合（`A_log`、`dt_bias`、q/k/v conv1d、`o_norm`、
q/k/v/g/fa/fb/b 投影、`o_proj`）或 MLA 集合（`q_a/q_b`、`kv_a/kv_b`、各个 norm、
`g_proj`、`o_proj`），然后是稠密 MLP（第 0 层）或 MoE spine（gate + correction bias +
routed down/up/norm + shared gate/up/down）。expert 语料在打开时做完整性校验——
缺少任何一个 expert 都会 fail closed（never-pruned 规则）。

另五个后端直接映射发布原样的 safetensors 分片；有专家的后端保持同一种切分：
每个 token 都要读的常驻，路由专家按该后端的内存策略流式或按需求换页。

## 计算

`tensor.c` 实现：

- 经 Accelerate（`cblas_sgemm`）的 fp32 GEMM，BF16 / row-int8 权重会反量化到一个
  执行用的 arena 中。
- RMSNorm、softmax 和 SiTU，运算顺序固定：
  `situ(g,u) = tanh(g/beta)*beta*sigmoid(g) * tanh(u/linear_beta)*linear_beta`，
  `rms_norm = w * x / sqrt(mean(x^2)+eps)`。
- 用于 routed-expert 路径的 NEON MXFP4 expert GEMV kernel：打包的 e2m1 nibble +
  e8m0 缩放，一个 256 行的 scale LUT 折叠进 fp32 的 top-16 半区，用 `vzip` 交织成
  元素顺序，再用 `vqtbl1q_u8` + `vshll` 重建。单元测试保留一份标量参考实现，对两条
  路径做交叉校验。

在此之上，每个后端各有自己的部分：

- **Metal**（`metal.c`、`metal_shader.c`、`metal_objc.m`）：零拷贝 arena。专家数据块与
  批式投影直接绑定到一次 dispatch，不做拷贝；换模型时用 `munmap` 释放 arena。
  GLM 与 DeepSeek 用它；MiniMax 在这些形状下实测更慢，留在 NEON 线程池上。
- **DeepSeek**：fp4 分组 GEMM（一次 4 个激活、每个 2 个向量累加器）、fp8 稠密 GEMM
  按 4 行 × 4 激活分块，以及一张本地的 e4m3→f32 表——那个转换函数里的 `build_luts`
  分支会主宰热循环。
- **MiniMax**：同样形状的 kernel 跑在 NVFP4（块 scale 是**除数**）与 fp8（per-row
  per-32 的 `U8(e8m0)` scale）上；一切按块做，绝不按 token 做——302 token 的 prompt
  拆成 34,428 次单行 GEMV 实测 67 GMAC/s，改成按块 GEMM 之后是 228 GMAC/s。
- **WeMM**：可用时 BF16 投影批次走 Metal BF16 路径，CPU 路径使用 Accelerate BF16
  GEMM/GEMV；prefill 按 token 数分组选中专家，decode 则把一个位置的选中专家投影
  合并执行。ViT、Whisper 与 Q-Former 在 CPU 上运行。

## Attention

`attention.c` 实现 GLM 的 kernel；另五个后端各有一份自己的文件，接口相同。

- **MLA**：潜变量 query（`q_a` + norm + `q_b`）、潜变量 KV（`kv_a_with_mqa` + norm +
  `kv_b`）、在 rope 切片上施加 RoPE、在 KV cache 上做完整 attention
  （`scale = 1/sqrt(qk_nope+qk_rope)`）、输出门控（`sigmoid(g_proj)`），最后 `o_proj`。
  GQA 把 q-head 映射到 kv-head。
- **KDA**：短卷积（4 个 tap、SiLU、三个 per-channel 状态）、L2 归一化的 query/key
  （query 额外除以 `/sqrt(head_dim)`）、门控衰减
  `gate_lower_bound * sigmoid(exp(A_log) * (gate_raw + dt_bias))`、按 beta 缩放的
  delta 规则、per-head RMSNorm 配 `o_norm`、输出门控、`o_proj`。
- **DeepSeek**：压缩 KV，加一个 indexer 决定稀疏 attention 读哪些位置；indexer 池是
  逐请求状态，靠快照而不是重算。
- **MiniMax**：bf16 GQA、4 个 KV 头，RoPE 只作用在每个头的前 64 维，norm 权重是
  `(1 + w)`（gemma 风格）——照搬别的后端会悄悄错一个尺度。
- **WeMM**：30 层 Gated DeltaNet、10 层完整 GQA。GQA 对图像/视频 token 使用时间、
  高、宽三个位置的多模态 RoPE（MRoPE）；普通文本与音频位置顺序推进。

prefill 的 attention 是同一套数学跑在一整块位置上；把内层循环向量化，是 MiniMax 上
398 ms/token → 30 ms/token 的来源，也是长 prompt 变成带宽受限而非算力受限的原因。

## MoE

`moe.c` 实现 GLM 的 router 与 expert 数学：

```
logits = gate(hidden)                    # [E]
scores = sigmoid(logits)
choice = scores + gate.e_score_correction_bias
top-k ids                                # num_experts_per_token，绝不缩减
weights = scores[ids] / (sum + 1e-20)    # moe_renormalize, routed_scaling_factor
routed_in = routed_down(hidden)          # [RH]
per expert: gate=w1(x), up=w3(x), h=situ(gate,up), y=w2(h)，再按 weight 缩放
out = routed_up(rms_norm(sum, routed_norm)) + shared_down(situ(shared_gate,
      shared_up))
```

各个 expert 按权威的 top-k 顺序被加载与组合。prefill 时一整块位置选中的专家会被并成
每个专家一次 GEMM；decode 一步则是每个专家一次 GEMV。这个差别——块 GEMM 对逐 token
GEMV——最高值 5 倍，也是 prefill 看起来慢时第一个该查的地方。

WeMM 在 `wemm_model.c` 中实现自己的稀疏 MoE：softmax router 从 256 个专家里选出并
重新归一化 checkpoint 规定的 top-8，再加上 sigmoid 门控的共享专家。prefill 把每个
活跃专家选中的 token 分组后做一组 BF16 投影；decode 合并执行一个位置选中的专家投影。
不省略任何专家，也绝不为了迁就内存把 top-8 调小。

## 层 tape 与 decode

`engine.c` 实现 GLM 路径的逐 token forward tape；`ds_engine.c` 与 `mm_engine.c` 是
同一个 tape，换成各自的 norm、attention 与量化 MLP。Qwen3.5、Inkling 与 WeMM 有各自的
前向 tape 与状态。

```
# 每层
attn_in = residual_combine(hidden, anchors, self_attn_res_norm * res_proj)
if layer % attn_res_block_size == 0: anchors.append(hidden); prefix = attn_out
else prefix = hidden + attn_out
normalized = rms_norm(attn_in, input_layernorm)
attn_out = attention(normalized)                    # MLA 或 KDA
mixed = residual_combine(prefix, anchors, mlp_res_norm * res_proj)
post = rms_norm(mixed, post_attention_layernorm)
mlp_out = dense_mlp(post) or moe(post)
hidden = prefix + mlp_out

# 尾部
mixed = residual_combine(hidden, anchors, output_attn_res_norm * res_proj)
logits = lm_head(rms_norm(mixed, final_norm))
```

这个 residual-anchor 库是逐 token 的状态（block residual）：每个 token 独立累积自己在
边界层的 pre-attention 行。decode 从最后一行的 logits 采样（`t<=0` 走 argmax，这是
一次运行可复现的原因）；prefill 按块推进——GLM 按自己的激活预算定块大小，DeepSeek 与
MiniMax 用 `MM_CHUNK` / `DS_CHUNK` = 1024——因为专家读取是按块计的成本，一个尾巴块
和满块一样贵。

## Server

`server.c` 实现 OpenAI 接口与它的 Anthropic 同族：`/v1/models`、`/v1/models/switch`、
`/v1/completions`、`/v1/chat/completions`、`/v1/responses`、`/v1/messages`
（以及 `/models` 别名）、SSE 流式（chat 是 begin chunk → content deltas → tool-call deltas →
finish frame → 可选的 usage frame → `data: [DONE]`；另两个是具名事件、没有终止哨兵），
以及对任何无法被精确履行的请求 fail closed 返回 400。Responses 与 Messages 都是适配器，
不是第二条流水线：Responses 的 `input` items 与 Anthropic 的 content blocks 都被翻译成 chat 校验器
产出的同一种会话，只有信封不同（`responses_body` / `resp_stream_*`、
`messages_body` / `msg_stream_*`）。WeMM 在三个适配器中保持文本/媒体 part 的顺序。
System One 是常驻引擎上的另一条读数路径。同一时间只做一次生成，按到达顺序：槽位是
单的，因为两个答案会互相腰斩带宽。其余一切都是并发的——`/v1/metrics`、`/v1/models`、
`/v1/config`、日志流、`/v1/hub/*`、控制台——这正是"能看着一次 30 分钟的 prefill"成立
的前提。换模型或关闭时返回 503 带 `Retry-After`；排队中断连的客户端会在烧掉一次
prefill 之前被移出队列。详见 [SERVER.zh-CN.md](SERVER.zh-CN.md)。

`metrics.c` 用 vLLM 兼容命名发布同一份状态；`auth.c` 管单用户会话与具名 API key
（只存哈希）；`logcap.c` 保存 `/v1/logs` 与 `/v1/logs/stream` 背后的环形缓冲。

可观测性与生命周期是契约的组成部分，而不是事后补上的东西：

- `log.c` —— 一个行原子的 logger 写到 stdout，带 `--verbose`（逐请求、逐步细节）与
  `--trace`（prompt、输出、tool 调用）两档级别，每行都带墙上时间，请求在飞时还带请求号；
- `main.c` —— 不带 `SA_RESTART` 的 `sigaction` 处理器加一条 self-pipe，这样一次
  Ctrl+C 会打断 `poll()`/生成，而不是等到下一个请求；
- `mem.c` —— 加载时的内存计划；`stream.c` —— 可裁剪的 expert pin 集合与让它待在
  计划之下的冷却阀门。

## 决策端点

`jev.c` 是常驻模型的第二种用法：不让它写，而是渲染一段决策 prompt、prefill，然后读
答案位置上选项字母的分布。不生成任何 token，所以整段延迟都是 prefill。

四件事，而且每一件都是按家族而不是全局：

- **语法** —— GLM 与 DeepSeek 用思考块已关闭的那一轮（`glm-chat-closed`、
  `deepseek-chat-closed`），MiniMax 用普通对话轮，Qwen3.5 用不思考轮，Inkling 用支持
  图像的对话轮，WeMM 用 `wemm-chat-closed` 轮；
- **读出** —— 字母表对着常驻 tokenizer 解析（最初三个 checkpoint 都是 26/26），
  所以切模型也就切了这个接口；
- **续算** —— 一个请求里的问题共享 `system` + `<state>` 那一轮，端点只 prefill 一次
  token 级最长公共前缀，每个问题通过 `cwick_engine_prefill_logits_at()` 从那里续算。
  这个续算只在跨 token 状态按位置寻址的模型上精确：MiniMax 是，GLM 与 DeepSeek 不是
  （`|dp|` 0.41 / 0.56，答案会变），所以那两个后端每个问题付一次完整 prefill。
  带媒体的请求也每个问题付一次完整 prefill；
- **媒体** —— Inkling 接受有序 `images`；WeMM 接受有序的顶层 `images`、`audios` 与
  `videos`。WeMM 每个请求只解码、嵌入附件一次，再用所得序列与 MRoPE 位置展开每个
  问题的 prompt；重置引擎状态后，每个问题做一次完整的媒体感知 prefill，不 decode
  任何 token。文本前缀复用的实测见 [DECISIONS.zh-CN.md](DECISIONS.zh-CN.md) §44。

## 控制台与模型库

`webui.c` 提供编译进二进制里的单页控制台（`src/webui_embed.c` 由 `tools/embed_web`
从 `web/` 生成，勿手改），所以 `--web` 不需要磁盘上的静态资源，也不需要第二个进程。
五个 tab：走 `/v1/chat/completions` 的对话、应用市场、模型库、本进程的 stdout/stderr、
设置——设置里有实时指标、趋势图、Prometheus 序列浏览器、常驻模型切换与只读配置。
对话编辑器支持 Chat Completions、Responses、Messages 与 System One，可添加多个本地
图像、音频、视频附件，显示预览并在发送前移除；历史回放会恢复有序附件。所有请求同源，
没有把控制台指向外部端点的选项。

`hub.c` 支撑模型库：`./models/<owner>/<name>/`、服务端任务表（暂停/继续/重试/取消）、
用 `Range` 续传的 `.incomplete` 文件、全程 64 位尺寸、只读的目录检索。五个端点都在
生成槽位之前应答，所以一个 400 GiB 的下载不会挡住聊天请求。

App5（`apps/music/`）是建立在共享常驻槽位上的 H5 客户端。WeMM 把主题或上传的参考音频
展开成按时长设计的 Structured Caption，带人声模式还会生成原创歌词。随后由所选的
MiniMax-Music3、YuE2-3B 或 ACE-Music-V1-Flash 后端通过 `/v1/generate` 生成曲目。由于常驻槽位只有一个，
应用在写描述、生成与回评之间显式切换模型。YuE2 带人声任务附带显式 ABC，纯音乐任务
使用 `cot:"off"`。ACE 任务只支持文本生成音乐（cover 与参考音频请求会被拒绝）。
生成完成后切回 WeMM：System One 从生成音频读取 clean、coherent、
pleasant 概率，带人声任务还要求可听人声存在；chat 请求提供书面质量摘要与修正建议。
回评失败不影响成品；应用建议只更新 caption，再次生成必须手动提交。

ACE-Music-V1-Flash 管线分为 `ace_lm.c`（循环 Qwen3.5-2B 语言模型：plan 阶段后每秒 25 个
music token，使用 checkpoint 自带的逐阶段采样）、`ace_dit.c`（三座 24 层文本/音频/refiner
塔，18 个 refiner 张量位于 18–23 层，以及用 Euler ODE 积分的 flow 求解器）和
`ace_decoder.c`（折叠的 2×2/3×3 上采样卷积、居中的 4096/480 STFT 头与逆 STFT 输出
48 kHz 立体声）。`music.c` 编排各阶段，映射到 `/v1/generate` 进度阶段（`load` / `plan` /
`global_lm` / `tokenize` / `flow` / `vocoder` / `wav`）并汇报逐阶段计时。权重保持 BF16；
DiT 锁为常驻 wired，LM、文本编码器与 decoder 保持映射。

YuE2 管线分为 `yue2_text.m`（tokenizer、阶段掩码与请求局部采样）、`yue2_model.c`
（28 层 MoT、独立 AR/NAR 分支与 midpoint flow matching）和 `yue2_vae.c`（FP32 Oobleck
decoder）。`yue2.c` 负责阶段编排、精确时长裁剪与 WAV 输出。父 checkpoint 保持 BF16，
激活与配套 decoder 保持 FP32。AR 与 NAR 使用独立 cache；每个声学 chunk 先重新 prefill
一份 AR cache，再进行双向 NAR attention。NAR 遵循发布协议 chunk 尺寸公式，FP32 attention 使用连续 Accelerate K/V 行与并行
softmax 行。每首歌曲使用单次语义生成与单次声学生成，适配器不拼接分别生成的片段。
长人声使用 melody 模式自动写谱；若原生生成提前结束，则明确拒绝，不屏蔽 EOS 强行续写。
seed 与步数不变，不施加降噪、限幅或归一化。

## 工具（沿用 checkpoint 协议，而非自创协议）

`tools.c` 把 OpenAI 的 tool 声明渲染成 GLM-5.3 自己训练时所用的那个 block——逐字抄自
`zai-org/GLM-5.3-Flash/chat_template.jinja`（`<tools>` + 每个函数一行 JSON，外加
`<tool_call><arg_key>/<arg_value>` 指令）——再把模型的回答解析回来。DeepSeek 与
MiniMax 各有自己的渲染器（`ds_prompt.c` / `mm_prompt.c` / `wemm_prompt.c`）。decode 从不施加约束，
因此格式错误的输出会被拒绝，而不是被转发。

## 本框架有意不包含的东西

- **不做多请求批式 prefill。** 单个请求使用分块 CPU GEMM，并在后端适用的位置使用
  Metal 投影批次；不同请求不会合并进一次前向。
- **不做并行 tokenization。** 一个 tokenizer，一次一个请求。
- **默认路径上没有草稿模型投机。** 块验证存在（`MM_SPEC`），相对它自己的块算术是精确
  的，但 n=8 时块 GEMM 会翻转近似并列的 argmax，而且 8 个位置一块要读约 2 倍于单步的
  专家字节——见 [DECISIONS.zh-CN.md](DECISIONS.zh-CN.md) §28。默认关闭。

已经就位的是完整的数学、完整的存储契约、完整的 server 契约，以及 Apple Silicon 的
计算路径（Accelerate + NEON + Metal）。验证套件在用到了每一种层的微型合成模型上证明
整条流水线。
