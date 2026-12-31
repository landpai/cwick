# CWICK — 开发交接说明

<p align="center"><a href="AGENTS.md">English</a> · <a href="AGENTS.zh-CN.md">简体中文</a></p>

本文档供 AI Agent 或开发者在**新设备上 clone 本仓库后**快速理解现状并继续开发。
面向使用者的说明见 [README.md](./README.md)（English）与 [README.zh-CN.md](./README.zh-CN.md)。
深度文档在 `docs/`：每篇都有英文 `X.md` 与中文 `X.zh-CN.md`，第 3 行互相切换。

## 1. 项目是什么

CWICK 在 Apple Silicon Mac 上实现了 **十六个 checkpoint**：十个文本/多模态模型
（GLM-5.3-flash、DeepSeek-V4.1-Flash-1017、MiniMax-M3.1-Flash、Qwen3.5-9B、
Qwen4-35B-A3B-FP8、Inkling-2-Mini、WeMM-Video-35BA3B、NemoChonk-Nano-95B-A7B-Uncensored、Muse-Glimmer-1.5-30B-Uncensored、miniMind-3o-moe）
和六条生成/语音管线（MiniMax-H3-Image、
MiniMax-H3、MiniMax-Music3、YuE2-3B、ACE-Music-V1-Flash、Sophon-Realtime-32B-Tag）。一个 C 二进制按发布原样读
checkpoint，不在运行时转换、不剪枝，内置 OpenAI 兼容服务端、单页控制台、模型库和五个
H5 应用。
大型文本模型的权重留在 SSD 上流式读，稠密及较小的多模态模型整份常驻。

**十六个 checkpoint 同一时刻只常驻一个模型。** 文本/多模态 checkpoint 整份运行：
不剪枝、不降 top-k、不降精度。常驻模型可通过 OpenAI 兼容 API 使用；启用 `--jev` 后还可
调用 `POST /v1/systemone`，从一次 prefill 的分布里读出类型化决策，不做 decode。图像、
视频、音乐和语音管线共用同一常驻槽位，加载前先释放前一个模型。

GLM / DeepSeek / MiniMax 的本机实测 decode 为 3.63 / 2.78 / 1.48 tok/s
（`--backend metal`，走完整 API 请求）。Qwen4 的 GPU 单步路径实测 800 token 上
34.34–34.97 tok/s、8000 token 上 33.93 tok/s，838 token 的应用侧 prefill 为
105.4 tok/s。Muse-Glimmer 以 30B 稠密 BF16 常驻，实测文本 prefill ≈65–84 tok/s、
稳态 decode ≈6.8 tok/s（约 400 GB/s 总线的 90%）。WeMM 等当前实测数据见
`docs/PERF.md`，WeMM 数据汇总在第 3 节。
NemoChonk-Nano 流式读它的 MXFP4 专家：`--backend metal` 实测 decode ≈10–12 tok/s、
prefill ≈34–45 tok/s（490 token 的 prompt ≈13.6 s），瓶颈是 CPU 上的 MXFP4 专家 decode
（`docs/NEMOCHONK*.md`）。

## 2. 硬约束（动手前先读，这些不是建议）

- **只用 C**。C11 + 九个 Objective-C 文件（`src/metal_objc.m`、`src/q35_gpu.m`、
  `src/q4_gpu.m`、`src/h3_gpu.m`、`src/h3v_gpu.m`、`src/h3v_mp4.m`、`src/wemm_decode.m`、
  `src/yue2_text.m`、`src/qr.m`），
  用于 Metal 桥、原生媒体解码和二维码。只链接 macOS 系统框架（Accelerate / Metal /
  Foundation / CoreImage / ImageIO / CoreGraphics / CoreVideo / CoreMedia /
  VideoToolbox / AudioToolbox / AVFoundation）与系统 `sqlite3` / `libcurl`
  （`Makefile:15-19`）。不引入第三方库、不用 Python、没有运行时权重转换步骤；
  Music3 使用预处理后的 checkpoint 布局。一次性验证工具也写纯 C（`tools/*.c`），
  shell 只负责驱动编译与运行。
- **十六条 checkpoint 路径**：十个文本/多模态后端和六条生成/语音管线共享进程、采样器和
  服务器。同一时刻只常驻一个 checkpoint 或管线；切换时先释放旧模型再加载新模型。
  各自持有加载器、前向路径及 prompt 或请求契约。加一个是「再加一条」，不是重写已有路径。
  - GLM-5.3-flash：`spine.c`（常驻权重/内存计划）、`engine.c`（请求→prefill/decode）、
    `attention.c`（MLA/GQA/DeltaNet）、`moe.c`（路由 + 专家 GEMV/GEMM）；
  - DeepSeek-V4.1：`ds_model.c` / `ds_engine.c` / `ds_ops.c` / `ds_quant.c` / `ds_prompt.c`；
  - MiniMax-M3.1：`mm_model.c` / `mm_engine.c` / `mm_prompt.c`（+ `mm.h`）；
  - Qwen3.5：`q35_model.c` / `q35_engine.c` / `q35_prompt.c`（+ `q35.h`），GPU decode 步在
    `q35_gpu.c` / `q35_gpu.m` / `q35_shader.c`。32 层里 24 层是
    Gated DeltaNet 的稠密 BF16，不流式读盘、不需要专家缓存。它小到可以整份放进核里：
    `q35_model_open` 在尺寸策略允许时把 17.98 GiB 全部装入并 wire（连 KV /
    DeltaNet 状态一起），prefill 则按 value head（delta 递推）并行——这段原本占 prefill 的 58%
    且只用一个核。attention 是**两次 GEMM**（score 与 output）走 Accelerate，因果掩码以
    -1e30 写进矩形里、softmax 的参数不变；手写分块在同一形状上只有 22 GMAC/s，cblas 是 750
    （`tools/attnbench`）。decode 是另一条路（`dec_scores`/`dec_out`）：只处理一个位置、十六个
    头，于是行走 K/V 行、让每行 4 KiB 服务十六个点积——按头调矩阵向量乘只读 4 KiB 里的 1 KiB，
    实测 13 GB/s。前缀缓存把它的状态当作 `kind = 3` 传输
    （`q35_prefix_pack`/`_apply`），而一个快照只有停在「下一轮开始分歧」的位置才有用——最后
    8 个 token 里搜思考标记就是为了这个。`CWICK_Q35_PROF=1` 打印每块的分相。
    这个 checkpoint 里有**两种**
    norm 约定：普通 RMSNorm 用 `1 + w`，DeltaNet 内部那个门控 norm 用 `w`；RoPE 是
    `rotate_half` 而不是相邻配对；`q_proj` 是**按 head 交错的 `q | gate`**。三者错时都
    不报错，所以都写进了 DECISIONS §51；驻留与并行分相在 §52，GEMM 重写与 f32 缓存是 §54。
    decode 走 GPU、整步装进一个 command buffer（§61）。投机校验是 `CWICK_Q35_VERIFY=k`
    （k 个连续位置、一趟权重 pass、不带草稿器——计时是真的、文本不是）和 `CWICK_Q35_SPEC=k`
    （k 份草稿 + 一趟 k+1 行校验；注意 k 是**草稿数**不是行数，`SPEC=1` 就是一份草稿 + 两行）。
    草稿器优先用检查点自带的 MTP 块（有 `model-mtp.safetensors` 时），否则回落到 prompt
    查表；`CWICK_Q35_MTP=0` 强制用查表。它实测在每种形状下都是亏的——20.21 对 20.66 tok/s
    ——所以默认关闭，数字在 §64。它的开关：`CWICK_Q35_MTP_FULL=1` 让草稿对全部 2.03 GiB
    词表投影而不是候选切片（散文上接受率 0.356 对 0.168，代价 5.5 ms）、`CWICK_Q35_CAND=n`
    定切片大小（默认 4096）、`CWICK_Q35_MTP_WIN=n` 定块自己 KV 窗口的行数（默认 512 行、
    4 MiB）、`CWICK_Q35_MTP_POSTNORM=0` 让融合吃残差流而不是最终 norm 之后的那份、
    `CWICK_Q35_MTP_SWAP=1` 反转融合顺序（会让接受率归零，别动）、`CWICK_Q35_MTP_NOATTN=1`
    关掉块的 attention 半边做消融、`CWICK_Q35_CAND_T=f` / `CWICK_Q35_CAND_LCAP=n` 定
    短名单里有多少来自上一步 logits（§65）、`CWICK_Q35_ROWFUSE=0` 把 k 行 pass 的逐行
    内核放回一行一次发射、`CWICK_Q35_GEMVN_RW=n` 扫 k 行 GEMV 的每线程组 simdgroup 数
    （实测是平的，§65）。`CWICK_Q35_GPU_CHECK=1`
    拿 k 行 pass 的每一行去对「同一条 GPU 路径逐行跑」，必须打印 `0.00000`；
    `CWICK_Q35_GEMVN_RP=1|2` 强制校验内核的「每个 simdgroup 负责几个权重行」以做同场 A/B，
    因为基线在会话之间会漂到 20%。`CWICK_Q35_SPEC_POISON=i` 故意把第 i 个草稿改坏，用来
    走部分接受那条路。校验内核的激活直接从 device 内存读、线程组是 128 线程；它由
    `tools/q35gemab` 做消融测量（`ABL=0..3`、`MODE`、`PF`、`RPF`、`TH`、`NSGV`），边际行的成本
    正是这样被追到激活流量而不是算术上的。§62 是校验与草稿，§63 是这个内核的每行成本。
  - miniMind-3o-moe（`mo_model.c` / `mo_vision.c` / `mo_prompt.c` / `mo_engine.c`）是
  0.77 GiB BF16 checkpoint：8 层 ChatML 解码器（768 宽，8 Q / 4 KV，逐头 Q/K
  RMSNorm，4 专家 top-1 SwiGLU MoE）+ 12 层 SigLIP2 P32-256 视觉塔（256×256 图像
  → 64 个 patch 行）。文本+图像经 Chat Completions、Responses、Anthropic Messages
  与 System One；整份常驻并 wired，文本原始权重一次性转成 `model.safetensors`，
  SigLIP2 放在同级目录。Prefill 走 Metal BF16 GEMM batch；单行 decode 的每投影
  一次 Metal 提交比 CPU 线程池更慢，因此 decode 默认回退 CPU（`CWICK_MO_METAL_DECODE=1`
  可强制 GPU）。QKV/O 投影改为 f32 预打包的 CPU GEMM（比补齐到 64 行的小 M Metal
  更快），MoE 把全部专家合并成两个 command buffer，SiLU 用向量 tanh，decode 使用
  独立的 5 worker 线程池。`--backend metal` 实测：图像 prompt（≈100 token）prefill
  ≈2.2–2.6k tok/s，236 token 的 System One prefill ≈3.6k tok/s，decode ≈465–490 tok/s；
  在 x86_64（macOS 10.14，Intel m3-7Y32，2 物理核）上，内嵌 shader 原先因
  该系统缺少 `<metal_simdgroup_matrix>` 头文件而编译失败。现用
  `CWICK_METAL_MMA` 门控矩阵单元内核（Apple Silicon 为 1、x86_64 为 0），
  并用 `cwick_u64` 别名承载 64 位偏移，`--backend metal` 在 Intel Mac 上
  也能启动 BF16 GEMV 路径。同一 64 token greedy 解码交替五轮实测：
  CPU AVX2 130.8–133.3 tok/s（中位 132.7），Metal 131.0–133.4 tok/s（中位
  131.6，另有一次 95.2 抖动），输出逐字节一致；CPU 有一轮受宿主机负载影响
  停顿 83 s。Intel 核显与 CPU 共用系统内存，带宽受限的 GEMV 没有加速，
  此处的结论是 Metal 与 CPU 持平。BF16 GEMV 原先退化为标量 double 循环。改用运行时分派的 AVX2+FMA 内核并将
  decode 线程池调为 2 worker 后，同一 64 token greedy 解码实测
  8.08 → 123–133 tok/s，输出逐字节一致；CWICK_MO_DECODE_THREADS=1/2/3/5
  分别为 132/133/122/81 tok/s（6 路并行在 2 核机器上过度订阅）。
  同级 `siglip2-base-p32-256-ve` 视觉塔就位后（常驻 0.77 GiB），图像对话实测
  单图编码 ≈1.9 s（90 prompt token）、decode ≈121 tok/s。AVX2 的 f32 累加在
  真实权重上与标量基线逐字节一致；`gemm == gemv` 单测使用的均匀随机 bf16
  位模式含 ~3e38 极值，x86_64 上与 Accelerate sgemm 的求和顺序差异会被放大。
  `./start.sh minimind-3o-moe`。同时修复了共享
  pre-tokenizer 的一个 bug：`\s*[\r\n]+` 必须停在换行后，不能吞掉其后的空格
  （`"\n thinking"` 应为 `"\n"` + `" th…"`），否则 prompt 变化会让回答退化。
  它的思考块是 HTML 标记对 ` thinking` / `</think>`（id 25/26），不是 GLM 的
  ` thinking` / `</think>`；渲染或切分用错标记会让整轮都归入 reasoning、正文为空。
- Qwen4-35B-A3B-FP8：`q4_model.c` / `q4_forward.c` / `q4_engine.c`（+ `q4.h` /
    `q4_engine.h`），GPU 单步路径在 `q4_gpu.c` / `q4_gpu.m` / `q4_gpu_shader.c`。
    这是原生 FP8 MoE checkpoint：40 层里 30 层 Gated DeltaNet 递推 + 10 层全注意，
    256 专家 top-8，专家用 FP8-E4M3（128×128 块缩放）即时反量化到 f32、稠密投影
    保持 BF16——不剪枝、不重量化成更宽的常驻副本。残差是四流超连接
    （`hc_count=4`、lowrank 256），第二层带 n-gram（PLE）嵌入，其历史哈希是主机状态。
    它与 WeMM 共用同一个 Qwen-ViT 塔做文本/图像/视频输入。三处错了不报错、都钉在
    DECISIONS 里：checkpoint 自带 chat 模板走 `encode_q4()`（工具标记 248058/248059，
    system 在工具块之前，`<think>` 里无填充换行——套 Qwen3.5 模板会直接乱码，§179）；
    前缀快照 `q4_prefix_pack` 必须**按状态种类分组**写（先所有递推层 ssm/conv，再所有
    全注意层 K/V，最后 PLE 环），`PFX_VERSION = 2`（§183/§184）；每层的 norm 小权重
    不能一次绑一个 buffer——它们在命令缓冲之间变旧、读回成 0，所以 40 层的 norm
    全放进一个常驻 `G.buf_normall`（约 1.25 MiB，§194）。`--context` 生效上限 262144。
    decode 装进一个 Metal command buffer、串行 encoder、激活零拷贝；
    `CWICK_Q4_GPU_STEP=0` 回落 CPU 池，`CWICK_Q4_GPU_CHECK=1` 对比两条路径，
    `CWICK_Q4_GPU_TIME=1` 打印每步 GPU 时间（§194/§196）。
  - Muse-Glimmer-1.5-30B-Uncensored：`mg_model.c` / `mg_vision.c` / `mg_prompt.c` /
    `mg_engine.c`（+ `mg.h`）。稠密 BF16（52 层、6656 宽、32 Q / 2 KV head，三层滑窗
    后接一层全注意力 NoPE），中心化解码器 norm、逐 head Q/K RMSNorm（Q 再乘 3.87）、
    sigmoid 输出门控、logit tanh softcap。50 层 ViT-G/14（1536 宽、14px patch、时间维
    成对 2 帧、2×2 pixel shuffle）把图像与视频帧变成 6656 宽的行，放进 `to=ROLE`
    记录模板的 `<|patch|>` / `<|video|>` 占位符。文本/图像/视频走 Chat Completions、
    Responses、Anthropic Messages 与 System One；KV 快照是 kind 5（`docs/MUSE*.md`）。
  - Inkling-2-Mini：`ik.c` / `ik_engine.c` / `ik_prompt.c` / `ik_vision.c`（+ `ik.h`）。
    完整的 24 层、三轮循环模型和视觉塔常驻并 wired；NVFP4/MXFP8 打包专家保持
    常驻，图像 prefill 把激活专家即时反量化到临时 BF16 缓冲，decode 使用打包
    Metal。Chat Completions、Responses 和 Anthropic Messages 共用同一套文本/图像/工具
    prompt 路径。
  - WeMM-Video-35BA3B：`wemm_model.c` / `wemm_engine.c` / `wemm_prompt.c` /
    `wemm_media.c` / `wemm_vision.c` / `wemm_audio.c` / `wemm_decode.m`（+ `wemm*.h`）。
    完整 BF16 ≈67.39 GiB；40 层 Qwen3.5-MoE（30 Gated DeltaNet + 10 GQA）、
    256 experts top-8，另有 ViT、Whisper/Q-Former 音频塔和原生视频解码。文本/图像/音频/
    视频共用一条有序 prompt 路径，支持 Chat Completions、Responses、Anthropic Messages
    和 System One。
  - NemoChonk-Nano-95B-A7B-Uncensored：`nc_model.c` / `nc_forward.c` / `nc_engine.c` /
    `nc_vision.c` / `nc_prompt.c` / `nc_tok.c`（+ `nc*.h`）。Mistral 风格 95B-A7B MoE，
    MXFP4 专家在 NEON 上原生解码、其余 BF16，另有支持文本+图像的视觉塔，所以它流式读
    打包专家而不整份常驻（`docs/NEMOCHONK*.md`）。它的 device GPU 引擎
    （`CWICK_NC_GPU_ENGINE`）**是 opt-in，生产必须关**：它自持的递推状态不会被分块
    prefill 播种，开启后图像描述退化、长「思考」跑成编号标题加外语乱码。`start.sh nc`
    绝不能设它。
    DFlash2 草稿器（`--drafter` / `CWICK_DRAFTER`，`src/nc_drafter.c`）与 `CWICK_NC_SPEC`
    投机解码已实现但**opt-in、默认关**（单独 `CWICK_NC_SPEC` 会被忽略，需同时
    `CWICK_NC_SPEC_EXPERIMENTAL=1`）：verify 走分块 prefill 算术，与逐 token decode 非逐位
    一致，所以非无损，且本机实测约 6.4× 更慢（`docs/NEMOCHONK*.md` §9）。生产不要开。
  - 生成/语音：MiniMax-H3-Image（`h3*.c/.m`，`/v1/images/generations` 与
    `/v1/images/edits`）、MiniMax-H3（`h3v*.c/.m`，`/v1/videos`）、MiniMax-Music3
    （`music.c`，`/v1/generate`）、YuE2-3B（`yue2*.c/.m`，`/v1/generate`）、
    ACE-Music-V1-Flash（`music.c` 后面的 `ace_lm.c` / `ace_dit.c` / `ace_decoder.c`，
    `/v1/generate`）与 Sophon-Realtime-32B-Tag（`rt_*.c`，`/v1/realtime`）。它们与
    十个文本/多模态后端共用同一单常驻槽位。
  接一个新 checkpoint = 新加载器 + 所需反量化 + 新 prompt 或请求契约 + 新内核，
  **不是改一个 config**。
- **质量铁律**：top-k 取 checkpoint 自己的 `num_experts_per_token`，专家不剪、
  embedding 不共享、缺分片 fail closed（宁可起不来，也不悄悄跑小一号的模型）。
- **文档口径**：注释与文档只写机制和实测数字，**不写参考过哪些工程**。这是硬约束，
  代码注释、`docs/`、`README` 和这两份交接文件都算。
- **文档双语**：`docs/X.md`（英文）+ `docs/X.zh-CN.md`（中文），第 3 行是同一行切换器；
  `README.md` / `README.zh-CN.md` 同理。新增文档要么同时给两版，要么别加。

## 3. 当前实现状态

### ✅ 已落地

- 十五个 checkpoint 已端到端接通：九个文本/多模态后端（GLM、DeepSeek、MiniMax-M3.1、
  Qwen3.5-9B、Qwen4-35B-A3B-FP8、Inkling-2-Mini、WeMM-Video-35BA3B、
  NemoChonk-Nano-95B-A7B-Uncensored、Muse-Glimmer-1.5-30B-Uncensored）加
  MiniMax-H3-Image、MiniMax-H3、
  MiniMax-Music3、YuE2-3B、ACE-Music-V1-Flash、Sophon-Realtime-32B-Tag。都走
  `/v1/models` 和同一套校验后切换路径，同一时刻只常驻一个。DeepSeek 在已验证链路中逐位一致；GLM 走 `doctor` 结构校验
  （见 `docs/PRECISION*.md`）。
- Inkling-2-Mini 走 Metal：完整循环模型与视觉塔常驻并 wired，Chat Completions、
  Responses、Anthropic Messages 和 `/v1/systemone` 支持文本/图像理解，支持流式/
  非流式工具调用、工具结果回放和 Web 图片上传。正确性锚点与全链路数据见
  `docs/PERF.md`；前向修复见 `docs/DECISIONS.md` §117，打包/图像策略与 GPU attention
  A/B 见 §118。GPU attention 仅显式开启（`CWICK_IK_GPU_ATTN=1`），默认走已验证
  正确性的 CPU 路径。
- WeMM-Video-35BA3B 以完整 BF16 ≈67.39 GiB 常驻并 wired。40 层 Qwen3.5-MoE
  主干（30 DeltaNet + 10 GQA、256 experts top-8）、ViT、Whisper/Q-Former 音频塔和
  原生视频解码器支持 Chat Completions、Responses、Anthropic Messages、System One
  的文本/图像/音频/视频输入。`start.sh wemm` 使用 131072 上下文；GQA/DeltaNet
  状态 ≈5.06 GiB，128 GiB 机器实测 RSS ≈73.6 GiB。附件只收 inline base64/data URL，
  远程 URL fail closed。
- NemoChonk-Nano-95B-A7B-Uncensored 经四条文本接口加 System One 跑通文本+图像
  （`nc_*.c`）：95B-A7B Mistral 风格 MoE，MXFP4 专家在 NEON 上原生解码、其余 BF16，
  从 SSD 流式读。`./start.sh nc`（8K 上下文；八个 DSA 层每位置保留 256 值的 f32 K/V 行）
  wire ≈58.9 GiB、无 swap、约 21 s 起来。`--backend metal` 实测 prefill ≈34–45 tok/s
  （490 token 约 13.6 s）、decode ≈10–12 tok/s（每 token 读 ~9.3 GB，对 ~110 GB/s 上限）。
  device GPU 引擎与 GPU prefill GEMM 均为 opt-in、默认关——它们会破坏 logits（图像噪声、
  思考退化）；正确路径是 CPU。数据、内核 A/B 与 Qwen4 对比见 `docs/NEMOCHONK*.md`。
- Muse-Glimmer-1.5-30B-Uncensored 以 BF16 ≈55.46 GiB 常驻并 wired（`mg_*.c`）：
  稠密 52 层解码器（6656 宽、32 Q / 2 KV head、三层滑窗后接一层全注意力 NoPE）
  加 50 层 ViT-G/14 视觉塔，文本+图像+视频走 Chat Completions、Responses、
  Anthropic Messages 与 System One，KV 快照 kind 5。`--backend metal` 实测文本
  prefill ≈65–84 tok/s（692 token 上 146 tok/s）、稳态 decode ≈6.8 tok/s
  （`CWICK_MG_GDEC=0` 走 CPU 路径），整步 Metal decode 达到内存总线的约 90%。
  它的 prompt/答案框架是 checkpoint 自带的 `to=ROLE` 记录语法，所以服务端保留
  Muse 切分器（`muse_stream_segment`）；流式 delta 要扣留不完整 UTF-8 尾巴并跳过
  前导闭合记录，否则汉字会变成 `◆`、关闭思考的答案会整体迟到一帧（数字与回归
  测试见 `docs/MUSE*.md`）。
- Qwen4-35B-A3B-FP8 整份运行（原生 FP8 专家 + BF16 稠密，不剪枝、不重量化），
  走完四条文本接口加 System One。GPU 单步 decode——一个 command buffer、串行
  encoder、激活零拷贝——实测 800 token 上 34.34–34.97 tok/s、8000 token 上
  33.93 tok/s；应用侧 prefill 在 838 token 上达 105.4 tok/s（服务端长上下文日志
  113–117）。三条文本接口逐字节一致，System One 给出结构化决策（p=0.929）。
  命令缓冲之间变旧的每层 norm buffer 已合并进单个常驻 `G.buf_normall`（§194）；
  模型驻留指标已接线（§195）；两者在干净生产实例上复核通过（§196）。需要时
  `CWICK_Q4_GPU_STEP=0` 可回落 CPU 池。
- WeMM 代表性全链路 prefill 为 27.72–35.25 tok/s，decode 为 12.02–14.38 tok/s；
  分组短 decode 为 17.30 tok/s。256-token prefill chunk 曾达 46.43 tok/s，
  但因正确性问题被否决，当前未启用。
- 内置 Web 输入区支持多张本地图片、多个音频和视频，使用有容量上限的 IndexedDB
  保存 blob，并按顺序在 Chat Completions、Responses、Anthropic Messages 中回放。
  System One 接收有序媒体数组，也可提交带问题和选项的仅含图片选择题。
- MiniMax-Music3、YuE2-3B、ACE-Music-V1-Flash 与 App5（`apps/music/`）支持纯音乐和带
  人声生成。源音频先由 WeMM 生成时长感知的 Structured Caption，随后单常驻槽位切到所选
  音乐模型。App5 默认选择 ACE（50 步），实时显示 `plan` / `global_lm` / `flow` /
  `vocoder` 进度、在线播放与下载。Music3 的两种模式均有已验收的 10 s 产物；固定样本
  YuE2 10 s 纯音乐为 100 分，带人声为 99 分（人声存在概率 0.9994）。生成音频交给 WeMM
  System One 质量门禁（clean / coherent / pleasant 加人声存在性，目标 **99** 分）回评，
  建议只用于改写描述，不自动重生成。带人声任务还必须通过可听人声存在性检查（≥ 0.5）。
  RVQ depth active-row QKV workspace bug 已修复：残差流保留八 codebook stride，打包
  QKV/MLP workspace 使用 `B*n`；旧布局会让前六个 residual codebook 读到零 V。一致性为
  hidden 0.9999915 / logits 0.9999950。
- ACE-Music-V1-Flash（`music.c` 后面的 `ace_lm.c` / `ace_dit.c` / `ace_decoder.c`）是经
  `/v1/generate` 接通的三段式 C 管线：循环 Qwen3.5-2B LM（24 层，18 线性注意力 + 6
  全注意力，循环深度 2）写出规划并按 25 帧/秒生成最多 4500 个音乐 token；两个 24 层
  Qwen3.5 文本塔编码描述与定时歌词；24 层 DiT（三塔、18–23 层上的 18 个 refiner
  张量、flow head）以分块 Accelerate BLAS GEMM 与按头并行注意力执行 50 步 Euler；
  decoder 把转置卷积折叠成 2×2/3×3 相位核，再逆变换 4096/480 居中 STFT 输出 48 kHz
  立体声 PCM。权重保持 BF16，DiT 权重 wired 常驻（5.47 GiB）；逐层帧嵌入与循环状态在
  加载时校验。经 App5（`input/sample.mp3`，请求 180 秒带人声、50 步、seed 20260101）
  的验收运行生成耗时 991.94 秒（16.53 分钟）：规划 15.18 秒 + 全局 LM 204.98 秒
  （4120 token，20.1 tok/s）+ 分词/编码 1.78 秒 + DiT flow 611.09 秒（6 窗口 × 50 步）
  + 解码器 174.07 秒 + WAV 0.02 秒。LM 在 4120/4500 token 提前结束，所以 WAV 为
  164.8 秒（48 kHz 立体声、削波样本 0、峰值 -1.19 dBFS）；热切到 WeMM 用 21.8 秒，
  System One 回评得 **99** 分（clean 0.9687、coherent 0.9984、pleasant 0.9966、
  vocals 0.9998；耗时 287.7 秒），首版描述为 98 分（1126.06 秒、180.000 秒、
  clean 0.9592）。
- YuE2-3B（`yue2*.c/.m`）保持 BF16 MoT 权重与 FP32 激活/VAE，AR 与双向 NAR 使用独立
  cache，输出精确时长的 48 kHz stereo WAV。NAR 遵循发布协议 chunk 公式，使用连续
  K/V 行与并行 softmax 的 FP32 Accelerate attention；固定 10 秒纯音乐复测耗时
  57.56 秒、回评 100 分。干净低 crest 的 180 秒纯音乐耗时 24.57 分钟、削波样本
  0、回评 100 分。干声 60 秒人声校准回评 100 分、人声存在概率 0.9999；ABC helper
  从描述解析 BPM、调性与小节数。长人声请求使用单次语义生成与单次声学生成。
  原生语义探针在 684 个 token（27.4 秒）自然结束；为凑满 180 秒强制继续生成会
  产生后段静音与裂纹。改为让 melody 模式自动写谱后，单次语义生成可达 4374 个
  token（175.0 秒）；长人声使用该路径，若模型提前结束则明确失败，不继续伪造 token。
  最终单次 180 秒人声耗时 24.81 分钟、削顶 0，WeMM 100 分、人声存在概率 0.9999；
  详细回评指出结尾硬切，尾奏时机仍在迭代。
  配套 decoder 从 `CWICK_YUE2_VAE` 或 `../YuE2-Vae` 解析；
  三个音乐目标都由 `/v1/config` 列出，并共用校验后单常驻切换闸门。
- Realtime 语音（`--rt`，`Sophon-Realtime-32B-Tag`）：WebSocket `/v1/realtime`，
  音频前端 + 64 层 thinker + talker/flow/HiFT，流式 PCM16 回复并逐轮给耗时；
  Metal 实机端到端验证（53 个音频 delta / 10.44 s 非静音语音，热轮 prefill
  2.83 s）。H5 TeachMe 在 `/apps/teachme/`。assistant prompt 必须停在裸的
  `<|im_start|>assistant\n`，多出的换行会让首个 token 变 EOS，于是回合
  「完成」却没声音（§82）。详见 `docs/REALTIME.zh-CN.md`。
- OpenAI 兼容 API：`/v1/models`、`/v1/models/<id>`、`/v1/completions`、
  `/v1/chat/completions`（SSE、`reasoning_content` 与 `content` 分离、
  `tool_calls` 按 checkpoint 自己的协议生成再解析回 OpenAI 形状）。
  流式工具调用在写出函数名时就开启，并逐片发送各方言的标准参数增量，
  增量会一直落到**参数值内部**，所以「只有一个长参数」的调用是逐段填充而不是
  最后整体出现（§59）。`delta.cwick_tool` 仍保留给内置控制台。两种工具 XML
  文法（扁平 `<arg_key>` 与嵌套 `<function=>`）都收，统一改写后交给同一个
  解析器（§58）。DeepSeek 的 DSML 方言**尚未解析**（§59）。
- Responses API（`POST /v1/responses`）：`input` items（message / function_call /
  function_call_output、扁平的 `function` tools）先翻译成服务端早就在校验的 chat 请求，
  再按 `response` 对象或 `response.*` 事件回答。是一个适配器而不是第二个引擎——prompt、
  队列、前缀缓存与思考预算完全复用。没有持久化存储：`previous_response_id` /
  `conversation` 一律按名拒绝。代码在 `server.c`（`responses_parse`、`responses_body`、
  `resp_stream_*`），测试钉住信封、item 转换与拒绝路径。
- Anthropic Messages API（`POST /v1/messages`）：`system`（字符串或 block 数组）、
  content blocks（`text` / `thinking` / `tool_use` / `tool_result`）、带 `input_schema`
  的扁平工具、`thinking.budget_tokens` → 思考强度，流是
  `message_start → content_block_* → message_delta → message_stop`，没有 `[DONE]`。
  同样的适配器规则：`anthropic_parse` 重建 chat body 后交给 `validate_body`，
  `messages_body` / `msg_stream_*` 只写信封。错误用 `{"type":"error","error":{…}}`；
  `x-api-key` 与 `Authorization: Bearer` 等效。Inkling 接收 base64 `image` block；
  WeMM 另接收 base64 `audio` / `video` source block。按名拒绝：非空 `stop_sequences`、
  文档 block、`tool_choice.any`。
- 决策接口（`--jev`）：`POST /v1/systemone`（也可用 `/inference/v1/systemone`）一次
  prefill 读选项字母的分布，不生成 token；两条路径的 `GET` 报告实时适配器（家族 /
  prompt 语法 / 可读字母数）。适配器在 tokenizer 加载与每次 `POST /v1/models/switch`
  后重新解析，所以切模型同时切接口；请求里写过期模型名会被 400 点名拒绝。
  `make jevprobe` 只读 tokenizer 打印字母表。报文格式按发布协议：`state` 可以是字符串
  或任意 JSON 值，`noul` 的 `criteria` 指定陈述两侧（真的一侧永远在前），`instructions`
  必填，`stream`/`reasoning_effort`/`thinking` 一律点名拒绝。Inkling 接受有序的
  `image`/`images`；WeMM 接受有序的 `images`/`audios`/`videos`；纯文本模型拒绝媒体。
  状态码区分 422（根本不是决策请求）与 400（合法但不提供）。十个问题与 26 个选项是
  有意保留的差异
  （`docs/DECISIONS.zh-CN.md` §48）。
- 决策 prefill（`jev.c` + `engine.c`，`docs/DECISIONS.zh-CN.md` §44）：一个请求里的问题
  先全部编码，取 token 级最长公共前缀只 prefill 一次，每个问题从那里续算。MiniMax：
  输入 1145 token → 实际 prefill 449，**213.8 → 102.0 s（2.10×）**，每个概率逐位相同；
  `usage` 报 `input_tokens` / `cached_input_tokens` / `prefilled_tokens` / `reused_tokens`。
  **复用只在 MiniMax 上打开**——在另两个后端强开，答案会变（§44 的表）。
  真正见效的是抬高块上限（550 token：109.3 → 95.5 s）；把 prompt 均匀切两半反而慢 4%，
  那个变体留在 `CWICK_JEV_CHUNK_EVEN=1` 后面。
- 上下文：`--context` 是 KV 容量，`serve` 默认 131072。`start.sh` 对 GLM/DeepSeek/
  WeMM/Qwen4 用 500000，MiniMax/Inkling 用 32768，Qwen3.5 用 131072，NemoChonk 用 8192
  （MiniMax/Inkling 的 KV 是 2.3 KiB/位置/层，500K 要 64 GiB；NemoChonk 的八个 DSA 层
  每位置保留 256 值 f32 K/V，8K 已是 64 MiB）。Qwen4 接受 500000
  的设置，但生效上限是 262144。
- 思考强度：关/低/中/高/超高/极致 → 0/512/2048/8192/16384/32768，
  **上限由引擎自己执行**（到顶时把闭合标记写进输出和上下文）。
  **请求不带思考字段时默认「关」**（`server.c` 的 `CWICK_THINK_DEFAULT_LEVEL`），
  与显式 `none` 等价；该档位作为真实 level 传给渲染器，不再传「未设定」哨兵。
  内置 Web 控制台会显式发送 `reasoning_effort`，不受影响。
- 前缀缓存（`pfx.c`）：每个 prompt 结束把推理状态快照到 `--prefix-cache-dir`，
  下轮同前缀直接回放。403 token 的 prompt：冷 169.4 s → 热 9.95 s。
- 内存计划（`spine.c` + `stream.c`）：上限默认 80% RAM，`--mem-fraction` /
  `--max-memory` 可改；spine 与专家 arena 默认 **wired**（`--allow-swap` 退出）；
  逼近上限时按冷却淘汰，不每步 trim。
- 服务端（`server.c`）：单槽 FIFO 队列 + 其余 endpoint 全并发；换模型/关闭时
  503 + `Retry-After`；排队中断连会被移出队列（不白烧一次 prefill）。
- 日志：stdout 一事件一行，带墙上时间与请求号；prefill 按层报进度（块大小
  `MM_CHUNK` / `DS_CHUNK` = 1024，典型决策 prompt 就是**一块**，满块在 60 层上要
  140–200 s，所以必须按层打，否则单块 prompt 几分钟 0 行），decode 的每步行与
  定期进度行都分 `decode(thinking)` / `decode(content)` / `decode(tools)`。
  阶段提示会推给全部七个 `engine.c` 托管的文本/多模态后端（`engine.c`：DS / MiniMax /
  Qwen3.5 / Qwen4 / GLM / Inkling / WeMM）；NemoChonk 由 `nc_engine.c` 自己打
  `decode: step=… phase=…`。切换行还带刚结束那一段的速率。Qwen3.5 的 prompt 以
  `<think>\n` 结尾，
  所以开标记要用 4 token 窗口找（§56）。Qwen4 自带 chat 模板（`encode_q4()`），
  与 Qwen3.5 的不同——两者不要互用（§179）。
- `/v1/metrics`：vLLM 命名，槽位忙时照样能读。
- 控制台（`webui.c` + `src/webui_embed.c`）：对话 / 应用 / 模型 / 日志 / 设置五个 tab；
  对话页**三种方言都支持**（`/v1/chat/completions`、`/v1/responses`、`/v1/messages`，
  由面板上的 `接口` 下拉逐轮选择），模型页驱动 `/v1/hub/*`。三种请求/响应的映射都是
  `web/app.js` 里的纯函数（`respInput` / `respEventToChat` / `respFullToChat`、
  `msgMessages` / `msgEventToChat` / `msgFullToChat`），收敛在 `postChat`：
  三条路径交给下面控件的事件形状相同，**不要再加第四套渲染**。设置 = 原控制台合并进来：
  实时指标 + 四张 canvas 趋势图（解码速度/常驻内存/两级缓存命中率/TTFT）、
  Prometheus 指标浏览器（HELP/TYPE、名称筛选、任选 4 个序列各自成图、原始值或每秒增量）、
  `cwick:model_info` 全标签、生成参数、只读运行配置、本地模型切换。全部同源，
  **不能**把控制台指向第三方 OpenAI 地址；`--lan` 给每个应用二维码。
- `apps/` 下有五个 H5 应用：井字棋（人先手，问「哪格赢的概率最大」，右侧栏画出各格
  读数）、3D 卡丁车（莫比乌斯环，实时洗牌的 12 选 1 决策以难度最大为目标，右侧栏是
  路障与车身统计）、imagegen（图像生成/编辑）、teachme（实时语音）、music
  （App5：ACE / Music3 / YuE2 + WeMM 描述/回评）。井字棋和卡丁车各自一个 sqlite（`store.c`，
  `--store DIR`，默认 `~/.cwick/apps`），都通过 `/v1/systemone` 决策；状态在服务端
  而不是 localStorage。
- 模型库（`hub.c`）：权重落 `./models/<owner>/<name>/`，`.incomplete` + Range 断点续传，
  后台任务表 + 目录只读检索；五个 `/v1/hub/*` 端点都在生成槽位之前应答。
  `DELETE /v1/hub/models/<name>` 删除已下载 checkpoint（递归、realpath 限制在库根内、
  拒绝常驻模型与正在下载的目录），同一请求内把 catalog 条目一并移除。
  `CWICK_HUB_ENDPOINT` / `HF_ENDPOINT` 覆盖目录服务地址；启动时扫描 `./models` 进 catalog。
- 鉴权：PBKDF2 单用户登录 + Bearer + HttpOnly cookie；`--api-key NAME` 给
  Agent 平台签发具名 key（只存哈希），`POST|GET|DELETE /v1/auth/keys` 管理。
- 热切换：`POST /v1/models/switch` 先做只读的模型契约 dry-run，通过后才释放旧模型。未知架构或
  config 不合法返回 400 且常驻模型不动；生成或排队中返回 409。`/v1/models` 与
  `/v1/hub/models` 都报 `supported`（发现目录时算好缓存，轮询不会在生成锁内读文件），
  `cwick:model_loaded` 是实时 1/0 指标。
- `make test`：**完整测试套件 PASS**（`./tests/test_cwick` 每项一行 `ok:`）。
- `cwick doctor`、`download_model.sh`（断点续传、>100 GiB、一行进度）。

### ⚠️ 已知但还算能用

- **GLM、DeepSeek、MiniMax 的 decode 都受带宽限制**：分别为 3.63 / 2.78 / 1.48 tok/s
  （最后一个是 `docs/DECISIONS.zh-CN.md` §27 那轮改动之后的数字）。实测成本随每步
  字节数对上同 shard 读天花板变化；roofline 推导见 `docs/PERF*.md`。
- `cwick doctor` 的张量清单按 `model.language_model.*` 命名写死（KDA / DSA / MLA
  三个分支都有）。换成别的前缀命名（MiniMax 就是），会打一串 `FAIL missing` ——
  那是**清单不匹配，不是权重坏了**；判定以 `serve` 能否加载 + `make test` 为准。
- 队列没有深度上限（`slot_acquire()` 不拒绝），`429` 只在关闭等极端路径可达。
- `/v1/metrics` 里没有 swap / 压缩器指标（vLLM 的 `num_requests_swapped` 是请求
  抢占，跟 OS swap 无关，别照抄）。
- MiniMax 走 CPU 线程池，不是 Metal —— GPU 在这些形状下实测更慢，别再"顺手接上"。
- **GLM 与 DeepSeek 不能原地续算 prefill。** 强开会让决策概率偏移 0.41（GLM）/
  0.56（DeepSeek），三个问题里变 1–2 个答案：压缩 KV 与未填满的 DSA 池不是只按位置
  寻址的；GLM 走快照回放好一些，也还有 `|dp| = 0.11`。所以 `/v1/systemone` 只在
  MiniMax 上共享前缀，另两个后端每个问题付一次完整 prefill。

### 实测边界与否决过的改动

- 当前启用的 WeMM 路径就是第 3 节的代表性速率；更快的 256-token chunk
  未通过正确性检查。
- DeepSeek 的专家缓存 **不要** wire：实测更慢（wire 之后命中率不变、步时变长）。
- MiniMax 上 GPU：在这些形状上实测更慢，不是换个 backend 开关就能用。

## 4. 目录速览

```text
src/
  main.c           CLI：setup | run | serve | doctor，参数解析，内置单实例锁
  server.c         HTTP/SSE、队列、鉴权、metrics、日志流、应用存储路由
  engine.c         请求 → 渲染 prompt → prefill/decode → 采样 → 流式
  spine.c          常驻权重、内存计划、专家 pin 缓存
  stream.c         F_NOCACHE SSD 流式、淘汰、预取、冷却阀门（steer_memory）
  attention.c      MLA / GQA / DeltaNet 内核（NEON）
  moe.c            路由 + 专家 GEMV/GEMM
  sample.c         采样（t<=0 argmax；top_k → top_p → 抽样，HF 顺序）
  pfx.c            前缀缓存快照（磁盘 KV checkpoint）
  models.c         十五个 checkpoint 的模型发现 + 对外别名
  tokenizer.c      BPE；log.c 日志；logcap.c 环形缓冲（/v1/logs）
  mem.c / pool.c   内存与 NEON 线程池；prof.c 分相计时（CWICK_PROFILE=1）
  metal*.c/.m      Metal 内核与零拷贝 arena
  ds_*.c           DeepSeek 后端（FP4 专家、FP8 attention、prompt 模板）
  mm_*.c           MiniMax 后端（NVFP4 专家、bf16 GQA、<mm:think> 标记）
  q35_*.c/.m       Qwen3.5 稠密 BF16 后端、GPU decode 与 shader
  q4_*.c/.h/.m     Qwen4 原生 FP8 MoE 后端、单 command buffer 的 GPU decode 与 shader
  ik_*.c           Inkling loop MoE、打包专家、prompt 与视觉塔
  wemm_*.c/.h/.m   WeMM Qwen3.5-MoE、prompt/media、ViT、Whisper/Q-Former、原生解码
  nc_*.c/.h        NemoChonk-Nano-95B-A7B MoE：MXFP4 专家（NEON）、分块 prefill、
                   视觉塔、prompt 与 Tekken tokenizer；device GPU 引擎 opt-in
  nc_drafter.c/.h  DFlash2 投机草稿器 loader + CPU block-diffusion 前向
                   （--drafter、CWICK_NC_SPEC；opt-in、默认关、实测更慢）
  mg_*.c/.h        Muse-Glimmer-1.5-30B 稠密 BF16 解码器 + ViT-G/14 视觉塔、
                   to=ROLE 记录 prompt、整步 Metal decode（kernel 在 q35_shader.c）
  h3*.c/.m         MiniMax-H3-Image 管线
  h3v*.c/.m        MiniMax-H3 视频管线与 MP4 封装
  music.c/.h       MiniMax-Music3 global/depth LM、flow DiT 与 Flow-VAE，以及 ACE 门面
  yue2*.c/.h/.m    YuE2-3B tokenizer/sampler、MoT AR/NAR、flow matching 与 Oobleck VAE
  ace_lm.c/.h      ACE 循环 Qwen3.5-2B prompt、plan/music 阶段与采样
  ace_dit.c/.h     ACE 文本塔、音频/refiner 塔与 flow 求解器
  ace_decoder.c/.h ACE 折叠卷积 decoder 与逆 STFT
  rt_*.c/.h        Sophon 实时音频前端、thinker、talker、flow 与 HiFT
  jev.c            决策端点：按家族选 prompt 语法、字母读出、请求内共享前缀
  hub.c            模型库：可续传下载（libcurl）+ 目录检索
  metrics.c        /v1/metrics 背后的 vLLM 命名计数器
  store.c          每应用一个 sqlite；auth.c API key/会话；qr.m 二维码
  webui.c          控制台后端；webui_embed.c 由 Makefile 生成（勿手改）
web/              控制台源码：index.html / app.js / app.css / login.html
apps/             五个 H5 应用（tictactoe、kart、imagegen、teachme、music）+ manifest.json
models/           在线下载的权重（gitignore，启动时扫描）
docs/             架构、存储、性能、决策、服务端、精度、DeepSeek 移植、图像、实时语音、
                  NemoChonk、Muse-Glimmer（中英各一份）
tests/test_cwick.c 完整回归套件
tools/            独立 C 探针：内核基准、分层测试、模型运行器；
                 musicprobe（Music3）、wemmprobe 与 wemmmediaprobe（WeMM）
start.sh          推荐入口：前缀缓存 + web + 局域网 + 八个文本/模型别名 + 五组管线目录
                  + 密码
```

## 5. 关键约定（Agent 必须遵守）

- **判内核行为前先 `make cwick`**。被 stale 二进制骗过不止一次。
- **保持构建零 warning**。`make` 必须**零** warning（以 `-Wall -Wextra` 编译）。新增
  warning 是缺陷不是噪声：在同一次改动里修掉——未用参数 `(void)` 强转、删掉死变量/局部量、
  给指针形参加 `const`、补全结构体初始化、把 `@available` 守卫写完整。绝不允许靠删
  `-Wall`/`-Wextra` 或到处撒 `#pragma` 来消音，也不要提交会新增 warning 的代码。
- 改 `web/` 或 `apps/` 之后必须 `make src/webui_embed.c && make cwick`，
  否则二进制里还是旧的静态资源（表现是 404 或页面没变）。
- **一次只改一件事**，放在默认关闭的开关后面，让对照臂就是同一个二进制的另一侧。
- **"更快"必须先过锚点**：固定 prompt 必须产出相同的 top-1 token id 与 logit。
  没有锚点，一个算错的内核也快 3 倍。
- **A/B 必须同场跑**。基线会漂 ~20%，间隔十分钟就可能差 2.3×；<30 步量到的是冷缓存。
- **本仓库的 bash `grep` 经常整条返回空**（实测多次），要搜文本用 `rg`/Grep 工具；
  `sed -i ''` 会报错，用 `sed -i.bak`。
- 模型目录在进程生命周期内被 `.cwick.lock` 持有：常驻服务在跑时 CLI 起不来。
  `CWICK_ALLOW_MULTI=1` 能绕过，**但别用** —— 两个进程互相把对方的页挤出去。
- 每请求状态必须显式推给 DS 的独立循环（`ds_engine_open` 里初始化；`eng->ds` 没被
  memset）。历史事故：think budget 只在 GLM 循环生效，DS 空转生成 16568 token。
- 改完跑 `make test`；**没被测试覆盖的修复不算完成**。
- 提交信息沿用仓库风格：`feat:` / `fix:` / `docs:` / `refactor:` + 中英描述；推送走人工。

## 6. 新设备快速启动

```sh
git clone <repo> cwick && cd cwick
make && make test                      # 完整回归套件

./download_model.sh deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    -o ./deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --include '*.safetensors' '*.json' -j 2

sh ./start.sh deepseek                 # 0.0.0.0:8001，密码 cwick-local
```

取 token 和第一条 curl 请求见 `README.md` 的「Usage → Chat over HTTP」。
没有整套权重时也可以先跑 `./cwick setup --root /tmp/synth` 生成合成模型，
把 `make test` 和服务端链路走通。

## 7. 已知坑与"别再试"

**块验证（`MM_SPEC`）与单 token decode 不是逐位一致的。** 机制在，相对块自身的算术
精确，配 `MM_CHUNK_CAP=1` 时能逐字节复现普通 greedy 输出——但 n=8 时投影走 chunk
GEMM，近似并列的 argmax 会翻转（`short` -> `shorter`）。默认关闭。经济账在
`docs/DECISIONS.zh-CN.md` §28：8 个位置的块要约 2 倍于单 token 一步的专家字节，
所以草稿器要在普通文本上做到每前向 > 2.5 个 token 才划算。

**读路径的实测边界**

- `dd` 测到的 6.7 GB/s 是页缓存；stream fd 带 `F_NOCACHE`，**3.4–4.0 GB/s 才是设备限**。
- 把专家读**按文件偏移排序**反而更慢（3.65 vs 3.98 GB/s）——顺序已经不是瓶颈。
- 预取默认关：实测亏，根因是字节不是核。`CWICK_PREFETCH` 只用于对照。

**内存**

- macOS 上 `madvise(MADV_DONTNEED)` 对**文件映射无效**，只有 `munmap` 真回收
  （热切换释放就靠它：DS→GLM RSS 99.7→17.6 GiB）。
- 每步 trim + `cwick_stream_limit` 会雪崩（90 GiB 的 cap 两秒归零，日志全是
  "released 0.00 GiB"）⇒ 必须 12 s 冷却 + 多裁 1 GiB + 下限 `max(cap/4, 256 MiB)`。
- 把稠密权重拷进匿名内存净亏：footprint 82→92 GiB，吃掉专家页缓存。

**内核（都实测否决过，别重开）**

- fp4 内核换 bf16 / fp16：指令数只从 12 降到 10（发射受限，不是 MAC 受限）；
  单线程 f32 16.8 / bf16 23.1 / fp16 38.5 GMAC/s 是不同口径，别直接换算。
- fp8 稠密走原生 e4m3：次正规 / NaN，已证伪。
- 8 激活一组的 fp4 分组 GEMM 比 4 激活慢（16 个累加器溢出寄存器）。
- Metal 单矩阵只有 ~80 GB/s，出路是**成批提交 + 延后等待**（`CWICK_DS_GPU` 默认 0）。
- 采样开销 0.10 ms/step，不是瓶颈；`t<=0` 走 argmax（要让输出可复现就靠这个）。

**决策 prefill（`/v1/systemone`，`docs/DECISIONS.zh-CN.md` §44）**

- prefill 的成本是**按块算的专家读取**，所以不要"均分" prompt：550 token 切成
  275+275 实测 113.6 s，而 512+38 是 109.3 s。该抬的是块上限（512 → 1024 换来 1.14×），
  代价是激活缓冲多 ~1.6 GiB。
- 共享前缀续算**只在 MiniMax 上精确**。GLM 与 DeepSeek 上会改答案（`|dp|` 0.41 / 0.56），
  GLM 走快照回放也还剩 0.11。**绝不能**为了让决策端点跑分好看就打开它——
  一个偶尔改变决策的 2× 是 bug，不是优化。
- 开关按家族写在 `jev_decide` 里（`CWICK_JEV_REUSE_ALL=1` 量已修好的后端，
  `CWICK_JEV_NO_PREFIX_REUSE=1` 强制走旧路径）。

**模型细节**

- MiniMax 的 think 标记是 **200059 / 200060 `<mm:think>`**，不是 200050
  （那个也在词表里，会踩）。
- `DS_CHUNK` 只在 `ds_model.h` 定义；在 `.c` 里再 `#define` 一次会触发
  `-Wmacro-redefined`，两个值随后互相打架。
- `ds_e4m3_to_f32()` 是带 `build_luts` 分支的函数调用，**热循环里必须换成本地表**
  （实测 2.6×）。
- 前缀缓存 off-by-one：`pfx_save_now` 需要另存 `nids-1` 的快照，
  `CWICK_PFX_MIN_TOKENS` 32；排错时把两轮渲染后的 prompt 逐字节 `cmp`，比读代码快。
- 输出看着不对，先找**可信基线**再怀疑内核：曾把"批式 prefill 乱码"查了半天，
  实际是贪心解码在重复 30 次的 prompt 上复读（`mechanical, mechanical,,`）。
- Qwen4 的 chat 模板与 Qwen3.5 **不同**，尽管共用 WeMM 编码器
  （`wemm_prompt_opts.q4` 由 `model_id_uses_q4()` 置位后走 `encode_q4()`）。
  套 Qwen3.5 模板会输出乱码；`<tool_call>` 是 token 248058（§179）。
  前缀快照必须**按状态种类分组**写，不按层序（§183/§184）。
- Qwen4 首个 decode 分叉是**每层 norm 小 buffer 在命令缓冲之间变旧**、读回成 0。
  把 40 层 norm 全放进一个常驻 MTLBuffer（`G.buf_normall`，§194）；
  不要一次绑一个 buffer 反复重绑。
- Muse 的输出是 **`to=ROLE` 记录流，不是 `<think>` 标记**：`to=self` 是推理，
  `to=user`/`to=commentary` 是正文，其他接收者是工具调用，`<|eom|>`/`<|eot|>`/
  `<|start|>` 是框架。只有 `server.c` 里的 `muse_stream_segment` 知道这件事；
  `muse_split_answer` 对缓冲回答跑同一个状态机，两条路径不会漂移。
- 该切分器必须跨 delta 扣留**不完整的 UTF-8 尾巴**：byte-level BPE 会把一个汉字拆进
  两个 token，JSON 写出器把半个字符换成 U+FFFD，控制台就显示成 `◆`
  （`标准的◆◆圆曲线`）。它还必须跳过**前导 `<|eom|>`**——关闭思考会先注入
  `<|eom|><|start|>assistant to=user<|message|>`，若把它当成不完整 header，整段
  答案会被扣到 final（只有一个迟到 delta，TTFT = 整段生成时间）。
  `test_muse_stream_split` 同时钉住两者；数字见 `docs/MUSE*.md`。
- Muse 的 tokenizer 是 **Llama-3 byte-level BPE + `ignore_merges`**：解码是追加原始
  字节，不要假设一个 token 就是一个字符。它的 `to=ROLE` 模板是 checkpoint 自带的，
  由 `mg_prompt.c` 渲染，不能与其他后端的模板互换。KV 前缀快照是 kind 5。
