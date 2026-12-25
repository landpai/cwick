<h1 align="center">CWICK</h1>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

**CWICK 在一台 Apple Silicon Mac 上跑完整、未剪枝的大模型。** 不是量化素描版，也不是蒸馏替身：整个 checkpoint，每个专家都在磁盘上，每个 token 都由模型自己决定。一个 C 二进制，没有第三方依赖，没有转换步骤，没有 Python——它按发布原样读取 checkpoint，并通过 OpenAI 兼容 API 提供服务。

服务 `:8001` · `./cwick run` · [运行时架构](docs/ARCHITECTURE.zh-CN.md) · [逐相性能](docs/PERF.zh-CN.md) · [决策记录](docs/DECISIONS.zh-CN.md) · [服务端参考](docs/SERVER.zh-CN.md) · [存储分层](docs/STORAGE.zh-CN.md) · [NemoChonk 适配](docs/NEMOCHONK.zh-CN.md) · [开发交接](AGENTS.zh-CN.md)

名字就是画面：灯芯是让一大块蜡持续燃烧的那根细线。这里的"蜡"是 SSD 上 18–475 GiB 的权重库，"灯芯"是每个 token 真正过总线的那几 GB。

目前端到端支持十五个 checkpoint——不是一份设计上封闭的清单，但每一个都需要自己的加载器、反量化、模板渲染与内核。九个是文本/多模态模型，另外六个是图像、视频、三套音乐与语音管线：

| 模型 | 磁盘占用 | 结构 | 为什么收它 |
| --- | --- | --- | --- |
| **GLM-5.3-flash** | ≈306 GiB，62 分片 | 45 层，288 路由专家，top-8，FP8-E4M3 | 最初的模型，≈320B 参数 |
| **DeepSeek-V4.1-Flash-1017** | ≈475 GiB，48 分片 | 40 层，384 路由专家 top-6，MLA + FP4 专家 + FP8 attention | 仍能进笔记本的最大一个 |
| **MiniMax-M3.1-Flash** | ≈233 GiB，48 分片 | 60 层（3 层稠密），128 专家 top-4，NVFP4 专家 + FP8 稠密 | MoE 三者中占用最小 |
| **DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic**（Qwen3.5-9B） | ≈18 GiB，4 分片 | 32 层：24 层 Gated DeltaNet + 8 层 GQA，稠密 BF16，无专家 | 混合线性注意力；唯一稠密文本模型，整份常驻内存，也是最快的一个 |
| **Inkling-2-Mini** | ≈18.18 GiB，1 分片 | 24 个存储层，循环核心执行 3 轮，128 专家 top-8，NVFP4/MXFP8 + 视觉塔 | 完整文本+图像理解，打包专家以 18.19 GiB 常驻 |
| **WeMM-Video-35BA3B** | ≈67.39 GiB，17 分片，完整 BF16 | Qwen3.5-MoE 文本骨干：40 层（30 层 Gated DeltaNet + 10 层 GQA），256 专家 top-8；27 层 ViT 视觉塔；Whisper + Q-Former 音频塔；原生视频解码 | 文本+图像+音频+视频理解 |
| **Qwen4-35B-A3B-FP8** | ≈56 GiB，33 分片，路由专家 FP8 + 稠密部分 BF16 | 40 层：30 层线性注意力（Gated DeltaNet）+ 10 层全注意力，256 专家 top-8，超连接（count 4 / lowrank 256），PLE n-gram；视觉塔与 WeMM 共用同一份 Qwen-ViT | 文本+图像+视频理解；按发布原样整份运行原生 FP8 checkpoint |
| **NemoChonk-Nano-95B-A7B-Uncensored** | ≈59 GiB，4 分片，专家 MXFP4 + 稠密 BF16 | Mistral 风格 95B-A7B MoE，打包 MXFP4 专家在 NEON 上原生解码、其余 BF16；8 层 DSA（每位置 256 值 f32 K/V 行）；视觉塔 | 文本+图像理解；打包专家从 SSD 流式读（`--backend metal` 实测 decode ≈10–12 tok/s、prefill ≈34–45 tok/s） |
| **Muse-Glimmer-1.5-30B-Uncensored** | ≈56 GiB，12 分片，BF16 | 稠密 52 层解码器（6656 宽，32 Q / 2 KV head，3 层滑窗 + 1 层全注意力 NoPE）+ 50 层 ViT-G/14（2×2 pixel shuffle） | 文本+图像+视频理解；整份常驻并 wired（`--backend metal` 实测文本 prefill ≈65–84 tok/s、稳态 decode ≈6.8 tok/s；整步 Metal decode 达 ≈400 GB/s 内存总线的 90%） |
| **minimind-3o-moe** | ≈0.77 GiB，BF16（文本 + SigLIP2） | 8 层 ChatML 解码器（768 宽，8 Q / 4 KV，逐头 Q/K RMSNorm）+ 4 专家 top-1 SwiGLU MoE，另有 12 层 SigLIP2 P32-256 视觉塔（64 个 patch 行） | 文本+图像理解；整份常驻并 wired（`--backend metal` 实测图像 prefill ≈2.2–2.6k tok/s、236 token 决策 prefill ≈3.6k tok/s、decode ≈465–490 tok/s；QKV/O 用 f32 预打包 CPU GEMM，MoE 走 Metal 批处理） |
| **MiniMax-H3-Image** | ≈190 GiB，两棵树 | Qwen3-VL 条件器 → 50 层 DiT → 分块 ViT VAE | 文生图与图像编辑，走 OpenAI 图像接口 |
| **MiniMax-H3** | ≈72 GiB 常驻（Ref2VA 子集） | 50 层 DiT（hidden 5376，24 个视频 latent）→ 分块视频 VAE + 音频 VAE → mp4 | 文生视频与参考图生视频，走异步 `/v1/videos` 任务接口 |
| **MiniMax-Music3** | ≈27.01 GiB wired | Qwen3 global LM → RVQ depth decoder → flow DiT → Flow-VAE → 32 kHz stereo | 文生音乐与参考 latent 翻唱，走异步 `/v1/generate` 任务接口 |
| **YuE2-3B** | ≈6.76 GiB BF16 + ≈0.49 GiB FP32 decoder | 28 层 Mixture-of-Transformers：ABC/codec AR → 64 通道 flow matching NAR → Oobleck VAE | 歌词/ABC 条件的纯音乐与带人声音乐，48 kHz stereo |
| **ACE-Music-V1-Flash** | ≈10 GiB 常驻（3.63 GiB LM + 0.19 GiB loop 状态 + 5.47 GiB DiT + 0.67 GiB decoder） | 循环 Qwen3.5-2B LM（24 层，循环深度 2）→ 两个 24 层 Qwen3.5 文本塔 → 24 层 DiT flow → 折叠 2-D 音频 decoder | 描述 + 定时歌词的文生音乐，48 kHz stereo，走异步 `/v1/generate` |
| **Sophon-Realtime-32B-Tag** | ≈42 GiB | 64 层 FP8 thinker → talker → flow + HiFT，24 kHz | 全双工语音走 WebSocket，同一轮里边听边说 |

十五个 checkpoint 共用一条铁律：**任何时刻只常驻一个模型**。图像、视频、音乐与语音管线和文本/多模态后端走同一个 `/v1/models/switch` 热切换，切换前先释放上一个管线。文本/多模态模型的质量铁律不可协商，且在加载期强制：**top-k 就是模型自己的 `num_experts_per_token`**（从不降低），专家从不剪枝，embedding 从不共享，分片缺失时直接失败，而不是悄悄跑一个小一点的模型。

# 目录

- [为什么](#为什么)
- [它是怎么造出来的：Agent 的闭环](#它是怎么造出来的agent-的闭环)
- [支持的硬件](#支持的硬件)
- [架构](#架构)
- [快速开始](#快速开始)
- [用法](#用法)
  - [用 Inkling-2-Mini 理解文本与图像](#用-inkling-2-mini-理解文本与图像)
  - [Qwen4 文本+图像+视频输入](#qwen4-文本图像视频输入)
  - [WeMM 多模态输入](#wemm-多模态输入)
  - [Muse-Glimmer 文本+图像+视频输入](#muse-glimmer-文本图像视频输入)
  - [音乐生成 MiniMax-Music3、YuE2-3B 与 ACE-Music-V1-Flash](#音乐生成-minimax-music3yue2-3b-与-ace-music-v1-flash)
- [配置](#配置)
- [API](#api)
- [模型、上下文与内存](#模型上下文与内存)
- [长 prompt 与前缀缓存](#长-prompt-与前缀缓存)
- [思考、流式与工具](#思考流式与工具)
- [图像、视频、音乐与语音管线](#图像视频音乐与语音管线)
- [速度](#速度)
- [验证](#验证)
- [详细文档](#详细文档)
- [FAQ](#faq)
- [目录结构](#目录结构)
- [许可证](#许可证)

## 为什么

这个实验问的是：一个完整的引擎——加载器、反量化、内核、服务端、web 控制台——能不能由 **AI Agent 从零**设计并写出来，而不是从通用 runtime 上改；以及这个 Agent 之后能不能自己把它改好：优化 → 编译 → 部署 → 反馈，每一轮结束时的产出是一个数字，而不是一个观点。引擎就是这个闭环的产物——一个项目能做到这个规模，原因也在这里。

由这件事推出两条不变的前提，其余一切都建立在这两条之上。**checkpoint 整份跑**——不剪枝、不降 top-k、不降精度——在 128 GiB 的机器上，把 SSD 当作内存层次的一部分，而不是例外。以及**同一个常驻模型有两种答法**：OpenAI 兼容的聊天 API，以及从一次 prefill 的分布里读出的类型化决策；于是已经部署好的模型不必重训、不必换权重、也不必换调用栈，就成了一个基于概率的决策服务。

下面几条是"为什么引擎必须长成这样"：

- 最好的开放权重现在装得进普通人能拥有的机器：128 GiB 的笔记本上放 233–475 GiB 的权重，是一个调度问题，不是"换个小模型"的理由。
- MoE 模型对专家量化的容忍度远高于稠密模型，所以稀疏部分可以放在磁盘上，而该精确的地方仍然精确。
- 只服务少数几个 checkpoint 的推理引擎，可以比通用 runner 简单得多，也可以诚实得多。

## 它是怎么造出来的：Agent 的闭环

这个引擎是为这几个 checkpoint 从零设计、从零写出来的：一个 AI Agent 与人协作完成。人定需求、判结论；Agent 写加载器、写内核、写服务端，以及写那套用来量它们的闭环。它不是对某个现成 runtime 的封装，也没有任何一段是从通用引擎搬过来的。

让它成立的并不是"能生成代码"，而是**每个改动都走同一条闭环**，而这条闭环便宜到一天能跑几十次：

```
假设 → 优化 → 编译 → 锚点 → 真机跑分 → 部署（起服务） → 反馈 → 假设
```

* **优化 / 编译**——一次只改一件事，放在默认关闭的开关后面，这样对照臂永远是同一个二进制。
* **锚点**——固定 prompt 必须产出相同的 top-1 token id 与 logit。这是"更快"有意义的前提；没有它，一个算错的内核同样会快 3 倍。
* **真机跑分**——就是这个线程池、这块 SSD、这个内存天花板。本文件里每个数字都来自这台机器，并且把条件写在数字旁边。
* **部署 → 反馈**——一个跑着的服务，它的 `/v1/metrics` 与请求日志就是下一个假设的输入：哪一相涨了、哪个缓存不再命中、哪个请求的时间全花在排队等那一次长 prefill 上。

产出是一张"活下来的改动"清单，和一张更长的"没活下来"清单（[docs/DECISIONS.zh-CN.md](docs/DECISIONS.zh-CN.md)）。活下来的三个都不是计划出来的，是闭环找出来的：attention 内层向量化（398 → 30 ms/token）、专家读盘与计算重叠（io 96 → 50 ms/token）、FP8 稠密 GEMM 做 4×4 分块（96 → 400 GMAC/s）。没活下来的三个当初看起来都很显然：投机预取、把专家读按文件偏移排序、把稠密权重拷进匿名内存——三个都实测更慢。

这条闭环可以不需要人在里面转——`make test`、一个固定锚点、一条跑分命令，就是一次判定。**判定是一个文件，不是一种感觉。**

## 支持的硬件

- **Apple Silicon**，以 128 GiB 为设计点。规划器启动时读取本机内存，把上限设在它的 80%，常驻 spine 与 KV 缓存先从这里出，剩下的全给专家缓存，其余留在 SSD。稳态因此落在上限之下：`swap` 保持平，不会一路涨到几十 GB，压缩器也碰不到每个 token 都要访问的那些页。
- **更小的 Mac** 走同一条路径——SSD 流式不是降级模式，它就是"模型比 RAM 大"时的运行方式。
- **Metal** 加速 GLM、DeepSeek、Qwen3.5、Inkling-2-Mini、Qwen4、WeMM 与 NemoChonk（专家 GEMV、批式投影、Inkling 打包专家、Qwen4 的批量专家与 lm_head；Qwen4 上 Metal 实测打平，不是 decode 收益），在 Apple Silicon 上就是默认后端，`--backend cpu` 强制走 CPU 路径。启动时它把 GPU 的 wired 内存上限提到 RAM 的 80%，并把推理状态（KV 缓存、索引器池、循环状态）锁成 wired——每个 token 都要碰的那些页既不被压缩也不被换出。住在 GPU arena 里的专家 blob 下一次 dispatch 直接绑定、不做拷贝，这正是统一内存在这里值得用的原因。H3 图像与视频 transformer 也用 Metal 张量核 GEMM；视频路径遇到不支持的形状可用 `CWICK_H3V_GPU=0` 逐次回退。MiniMax-M3.1 **文本**后端留在 CPU 线程池：它的内核在这些形状下实测**更慢**，数字在 [docs/DECISIONS.zh-CN.md](docs/DECISIONS.zh-CN.md)，而不是藏在一个开关后面。
- **不支持 NVIDIA 与 ROCm。** 这是为一类机器刻意做窄的引擎。

## 架构

```text
客户端（curl / 编程 Agent / 桌面聊天应用 / web 控制台 / WebSocket）
  └── HTTP :8001 ──► server.c
        ├── /v1/chat/completions ──► 队列（单槽，按到达顺序）
        │        └── engine.c ──► 渲染 prompt、prefill、decode、采样
        │              ├── GLM-5.3-flash : spine.c  attention.c  moe.c  pfx.c
        │              ├── DeepSeek-V4.1  : ds_model.c  ds_ops.c  ds_quant.c
        │              ├── MiniMax-M3.1   : mm_model.c  mm_prompt.c
        │              ├── Qwen3.5-9B     : q35_model.c  q35_prompt.c  q35_gpu.c
        │              ├── Inkling-2-Mini : ik.c  ik_engine.c  ik_prompt.c  ik_vision.c
        │              ├── Qwen4-35B-A3B-FP8 : q4_model.c  q4_forward.c  q4_engine.c
        │              ├── NemoChonk-Nano-95B-A7B : nc_model.c  nc_forward.c  nc_engine.c
        │              │        └── nc_vision.c  nc_prompt.c  nc_tok.c  (MXFP4 专家在 NEON)
        │              │        └── wemm_vision.c + wemm_media.c（共用 Qwen-ViT，图像+视频抽帧）
        │              └── WeMM-Video-35BA3B : wemm_model.c  wemm_engine.c  wemm_prompt.c
        │                       └── wemm_vision.c  wemm_audio.c  wemm_media.c  wemm_decode.m
        │                            原生图像/音频/视频解码 → 有序媒体 embedding
        ├── /v1/images/{generations,edits} ──► h3.c ──► 文本编码 → DiT → 分块 VAE
        ├── /v1/videos ──► h3v.c ──► 文本编码 → Ref2VA DiT → 分块视频 VAE + 音频 VAE → mp4
        ├── /v1/generate ──► music.c / yue2*.c / ace_*.c ──► Music3 flow、YuE2 AR/NAR + VAE 或 ACE LM + DiT + decoder → WAV
        ├── /v1/realtime（WebSocket）──► ws.c + rt_realtime.c ──► VAD + 会话状态
        │        └── rt_audio.c → rt_thinker.c → rt_talker.c → rt_flow.c → rt_hift.c
        ├── /v1/systemone ──► jev.c ──► 一次 prefill，读答案位置的分布
        ├── /v1/metrics  /v1/models  /v1/config  /v1/logs/stream
        │        └── 槽位忙时照样应答——"能看着一次 30 分钟的 prefill"就靠它
        ├── /v1/hub/*    ──► hub.c（下载任务、模型目录）
        └── /  ├── web/     单页控制台，构建时嵌进二进制
                └── apps/   五个 H5 应用，各自一个 sqlite 文件（store.c）
                └── models/ 在线下载的 checkpoint，启动时扫描

这台机器上的状态
  ├── 常驻   : bf16 spine + KV 缓存 + 索引器池（wired，不压缩不换出）
  ├── 专家   : 共享内存里的 pin 缓存 + SSD 上的 F_NOCACHE 直读
  ├── 快照   : pfx.c 写在 --prefix-cache-dir 的 checkpoint，复用而不是重算
  └── 计算   : pool.c（NEON 线程池）或 metal.c（零拷贝 arena blob）
```

- **语言与依赖**：C11，外加几个 Objective-C 文件做 Metal 桥与原生媒体解码。链接的只有 macOS 系统框架——Accelerate、Metal、CoreImage、ImageIO、CoreGraphics、AVFoundation、AudioToolbox、CoreMedia、VideoToolbox——以及系统自带的 `sqlite3`。没有 Python，没有 BLAS，没有运行期转换步骤。语音的 `.pt` 张量由一个纯 C 的 zip/pickle 读取器（`rt_torch.c`）就地读取，任何 checkpoint 都不做格式转换。
- **一个二进制，四个子命令**：`setup`（生成合成验证模型）、`run`（单条 prompt，或多条一起批解码）、`serve`（API 服务）、`doctor`（读一遍常驻字节并打印内存计划）。
- **web 控制台是编译进去的**（`src/webui_embed.c`），所以 `--web` 不需要磁盘上的静态资源，也没有第二个进程；应用是 `apps/` 下的文件，由同一个服务端托管，状态进 sqlite。
- **十五个 checkpoint 共用一条铁律：同一时刻只常驻一个模型。** 这是带宽决定，不是缺功能：两次生成会互相腰斩缓存。切到图像、视频、音乐或语音模型会先释放文本/多模态引擎，切回来再释放它。

## 快速开始

### 0. 前置条件

- Apple Silicon 上的 macOS，以及 `clang`。别的都不要——内存设计点见[支持的硬件](#支持的硬件)。
- 一个 checkpoint：文本/多模态模型要 ≈18 GiB（Qwen3.5 或 Inkling-2-Mini）、≈56 GiB（Qwen4）、≈59 GiB（NemoChonk）、≈67.39 GiB（WeMM）、≈233 GiB（MiniMax）、≈306 GiB（GLM）或 ≈475 GiB（DeepSeek）的空闲 SSD；图像模型 ≈190 GiB，视频模型常驻 ≈72 GiB（Ref2VA 子集，完整目录含两个分区），MiniMax-Music3 ≈27.01 GiB wired，YuE2-3B ≈6.76 GiB 加 ≈0.49 GiB 配套 decoder，语音模型 ≈42 GiB。全部按发布原样下载，没有转换步骤。

### 1. 构建与测试

```sh
git clone <this repo> cwick
cd cwick
make            # 生成 ./cwick
make test       # 验证套件：引擎、采样、前缀缓存、服务端、应用
```

### 2. 取一个 checkpoint

`download_model.sh` 是 curl 加 bash——断点续传、支持 100 GiB 以上的单文件、整个仓库只画一行进度而不是每个分片一条：

```sh
# 只看仓库里有什么、有多大，不下载
./download_model.sh deepseek-ai/DeepSeek-V4.1-Flash-1017 --list

# 48 分片，只要权重和 config，下到 start.sh 期望的目录
./download_model.sh deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    -o ./deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --include '*.safetensors' '*.json' -j 2
```

下载好的目录**本身就是**模型根目录：`config.json` 加分片就是加载器要的全部，契约校验器会拒绝那些质量参数被改过的 checkpoint。

文本+图像模型可这样下载：

```sh
./download_model.sh thinkingmachines/Inkling-2-Mini \
    -o ./models/thinkingmachines/Inkling-2-Mini \
    --include '*.safetensors' '*.json' -j 2
```

原生 FP8 的文本+图像+视频模型可这样下载：

```sh
./download_model.sh Qwen/Qwen4-35B-A3B-FP8 \
    -o ./models/Qwen/Qwen4-35B-A3B-FP8 \
    --include '*.safetensors' '*.json' -j 2
```

完整 BF16 的文本+图像+音频+视频模型可这样下载：

```sh
./download_model.sh tencent/WeMM-Video-35BA3B \
    -o ./models/tencent/WeMM-Video-35BA3B \
    --include '*.safetensors' '*.json' -j 2
```

MXFP4 的文本+图像模型（Mistral 风格 MoE，从 SSD 流式读）可这样下载：

```sh
./download_model.sh OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
    -o ./models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
    --include '*.safetensors' '*.json' 'tekken.json' -j 2
```

稠密 BF16 的文本+图像+视频模型（30B，整份常驻并 wire）：

```sh
./download_model.sh OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored \
    -o ./models/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored \
    --include '*.safetensors' '*.json' -j 2
```

### 3. 起服务

```sh
sh ./start.sh glm              # GLM-5.3-flash，      0.0.0.0:8001，500K 上下文
sh ./start.sh deepseek         # DeepSeek-V4.1-Flash，同上
sh ./start.sh minimax          # MiniMax-M3.1-Flash，32K 上下文（KV 是 2.3 KiB/位置/层）
sh ./start.sh qwen3.5-9b       # Qwen3.5-9B，128K 上下文（稠密 BF16，18 GiB 加载期即 wire 常驻）
sh ./start.sh wemm            # WeMM-Video-35BA3B，131072 上下文，--backend metal
sh ./start.sh qwen4           # Qwen4-35B-A3B-FP8，500K 上下文，--backend metal
sh ./start.sh nc              # NemoChonk-Nano-95B-A7B，8192 上下文，--backend metal（CPU 前向）
sh ./start.sh muse            # Muse-Glimmer-1.5-30B-Uncensored，131072 上下文，--backend metal

# 可选 DFlash2 草稿器（实验性、opt-in、默认关：实测约 6.4× 更慢，且与逐 token decode
# 非逐位一致——见 docs/NEMOCHONK.zh-CN.md §9）：
./cwick serve --root ./models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  --drafter ./models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 \
  --backend metal --context 8192 --port 8001 --jev   # 需 CWICK_NC_SPEC=8 且 CWICK_NC_SPEC_EXPERIMENTAL=1 才投机

# Inkling-2-Mini 使用独立的多模态服务配置
./cwick serve --root ./models/thinkingmachines/Inkling-2-Mini \
  --backend metal --context 32768 --port 8001 --web --jev

# 不用 start.sh 时，WeMM 使用相同上下文与后端：
./cwick serve --root ./models/tencent/WeMM-Video-35BA3B \
  --backend metal --context 131072 --port 8001 --web --jev
```

Qwen3.5 这个 checkpoint 对客户端暴露的名字是
`DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic`——请求 `model` 字段填它，`GET /v1/models` 也报它。它内部的 `model_type` 标签（`qwen3_5` / `qwen3_5_text`）只用于选择内核，为兼容起见仍被接受，但不再是展示名。

`start.sh` 同时传了 `--rt`、`--img`、`--videos` 和可重复的 `--music`，注册语音、图像、视频与三套音乐管线。`POST /v1/images/...`、`POST /v1/videos` 与 `POST /v1/generate` 首次调用时会通过同一个单模型切换闸门加载自己的管线；也可以从设置面板（或 `POST /v1/models/switch`）显式切换。`/v1/realtime` 仍需先切到 `Sophon-Realtime-32B-Tag`。另一种管线常驻或忙时这些接口返回 503——详见[图像、视频、音乐与语音管线](#图像视频音乐与语音管线)。

`start.sh` 是推荐的入口：它打开了前缀缓存、web 控制台、局域网共享、模型目录和密码——这些一项一项都容易忘。不用脚本时，同一个服务是：

```sh
./cwick serve --root ./zai-org/GLM-5.3-Flash --port 8001 --web --prefix-cache-dir ./pfxcache
```

二进制自己的默认端口是 8000，`start.sh` 服务的是 8001。之后换模型不用重启——`POST /v1/models/switch` 在同一进程里卸载一个、加载另一个。`--rt <目录>` 用同样方式注册语音管线，切到 `Sophon-Realtime-32B-Tag` 后 WebSocket 连接 `/v1/realtime?model=Sophon-Realtime-32B-Tag`，H5 TeachMe 应用在 `/apps/teachme/`。详见 [docs/REALTIME.zh-CN.md](docs/REALTIME.zh-CN.md)。

## 用法

### 起服务、跑单次、自检

```sh
./cwick run    --root ./zai-org/GLM-5.3-Flash --prompt "Explain MoE routing" --max-new 128
./cwick serve  --root ./zai-org/GLM-5.3-Flash --port 8001 --web --prefix-cache-dir ./pfxcache
./cwick doctor --root ./zai-org/GLM-5.3-Flash     # 读一遍常驻字节并报告内存计划
```

### 用 HTTP 聊天

```sh
# 单用户登录（start.sh 把密码设成 cwick-local）
TOKEN=$(curl -s localhost:8001/v1/auth/login -H 'Content-Type: application/json' \
  -d '{"password":"cwick-local"}' | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')

curl -N localhost:8001/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","stream":true,"max_tokens":128,
       "messages":[{"role":"user","content":"用一段话解释 MoE 路由。"}]}'
```

流式与非流式用的是同一个请求；加 `reasoning_effort` 就是调思考深度，加 `tools` 数组就会返回 `tool_calls`。任何 OpenAI 兼容客户端都能接上来——桌面聊天应用、编程 Agent，或内置控制台。`POST /v1/responses` 是同一个引擎的 Responses 方言（输入 `input` items，输出 `response` 对象或 `response.*` 事件），给说那套 API 的客户端用；字段与事件清单在 [docs/SERVER.zh-CN.md](docs/SERVER.zh-CN.md#responses-api)。`POST /v1/messages` 是 Anthropic 那一套——Claude Code 说的就是它——`system`、content blocks、`tool_use`/`tool_result`、`thinking.budget_tokens`，流是 `message_start…message_stop`。三种方言打的是同一个引擎，具名 API key 与 `x-api-key` 都能鉴权。内置控制台三种都说：面板上的**接口**选择决定这一轮发给哪个端点，而三种方言渲染进同一套气泡、工具卡片和统计行。

### 用 Inkling-2-Mini 理解文本与图像

`Inkling-2-Mini` 的四个接口都接受文本和本地图片。一轮可以带多张图片，也
可以只发图片。图片输入使用 base64 或 `data:image/...;base64,...` URL；远程
HTTP URL 会被拒绝。Chat Completions、Responses、Anthropic Messages 和
System One 共用同一套视觉塔与图片占位符展开逻辑。

```sh
IMAGE=$(base64 -i corn.jpg | tr -d '\n')

# OpenAI Chat Completions
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Inkling-2-Mini\",\"max_tokens\":128,
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"What vegetable is shown? Reply with one word.\"},
         {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMAGE\"}}]}]}"

# OpenAI Responses
curl -s http://127.0.0.1:8001/v1/responses \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Inkling-2-Mini\",\"max_output_tokens\":128,
       \"input\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"input_text\",\"text\":\"What vegetable is shown? Reply with one word.\"},
         {\"type\":\"input_image\",\"image_url\":\"data:image/jpeg;base64,$IMAGE\"}]}]}"

# Anthropic Messages
curl -s http://127.0.0.1:8001/v1/messages \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Inkling-2-Mini\",\"max_tokens\":128,
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"What vegetable is shown? Reply with one word.\"},
         {\"type\":\"image\",\"source\":{\"type\":\"base64\",
           \"media_type\":\"image/jpeg\",\"data\":\"$IMAGE\"}}]}]}"

# System One：只 prefill，不生成 token，stream/thinking 保持关闭
curl -s http://127.0.0.1:8001/v1/systemone \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Inkling-2-Mini\",\"state\":\"Image input.\",
       \"images\":[\"data:image/jpeg;base64,$IMAGE\"],
       \"questions\":{\"vegetable\":{\"type\":\"choice\",
         \"instructions\":\"What vegetable is shown in the image?\",
         \"criteria\":[\"corn\",\"carrot\",\"potato\"]}}}"
```

三种聊天方言也支持带图片的流式请求，SSE 事件形状不变。工具结果和
function-call output 可以在同一段历史里携带图片。内置 Web 控制台支持多图
选择、粘贴、拖放、预览/删除和纯图片轮次；图片 blob 以 64 MiB 上限存进
IndexedDB，localStorage 只存引用，因此刷新后历史仍能回放。System One 模式
发送同一份有序图片列表，并关闭 stream、tools 和 thinking。

Inkling 保留完整模型：全部 24 个存储层、三轮 loop、128 experts 与 top-8。
NVFP4/MXFP8 打包专家保持常驻（18.19 GiB wired）；图像 prefill 只把激活专家
即时反量化到临时 BF16 缓冲，decode 使用打包 Metal。全链路数据见
[docs/PERF.zh-CN.md](docs/PERF.zh-CN.md)，数值策略理由见
[docs/DECISIONS.zh-CN.md](docs/DECISIONS.zh-CN.md) §118。

### Qwen4 文本+图像+视频输入

`Qwen4-35B-A3B-FP8` 的四个接口都接受文本、图像与视频（**没有音频塔**——带音频附件会被 400 拒绝）。它按发布原样整份运行 FP8 checkpoint：40 层、256 专家 top-8，不剪枝、不改精度。三种聊天方言保留 content part 的顺序，System One 使用有序的顶层媒体数组——形状与 WeMM 相同，只是少了 `audio`：

| 接口 | Qwen4 媒体结构 |
| --- | --- |
| `POST /v1/chat/completions` | `messages[].content[]`：`image_url`（`image_url.url`）、`input_video`（`video_url`） |
| `POST /v1/responses` | `input[].content[]`：`input_image`（`image_url`）、`input_video`（`video_url`） |
| `POST /v1/messages` | `messages[].content[]`：`image` 与 `video` block，带 `source:{"type":"base64","media_type":"…","data":"…"}` |
| `POST /v1/systemone` | 顶层 `images` 与 `videos` 数组，元素为内联 payload |

所有媒体必须是内联 base64 或 base64 data URL；远程 HTTP(S) URL 会被拒绝。图像经 ImageIO 解码；视频经有界的 AVFoundation/VideoToolbox 抽帧，音轨丢弃。视觉塔与 WeMM 是同一份 Qwen-ViT，只是绑在 Qwen4 自己的 `model_type` 下。

```sh
IMAGE=$(base64 -i image.jpg | tr -d '\n')
VIDEO=$(base64 -i clip.mp4 | tr -d '\n')

# 同一轮有序 Chat Completions 请求，同时带文本+图像+视频。
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Qwen4-35B-A3B-FP8\",\"max_tokens\":128,
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"Describe the image and the video together.\"},
         {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMAGE\"}},
         {\"type\":\"input_video\",\"video_url\":\"data:video/mp4;base64,$VIDEO\"}]}]}"

# System One 从一次 prefill 读类型化决策，不做 decode。
curl -s http://127.0.0.1:8001/v1/systemone \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Qwen4-35B-A3B-FP8\",\"state\":\"Video input.\",
       \"images\":[\"data:image/jpeg;base64,$IMAGE\"],
       \"videos\":[\"data:video/mp4;base64,$VIDEO\"],
       \"questions\":{\"person\":{\"type\":\"noul\",\"instructions\":\"Does a person move in the video?\"}}}"
```

聊天三方言对流式的图片轮次同样用各自的 SSE 事件形状。System One 适配器是 `wemm-chat-closed`——与 WeMM 相同的 ChatML 语法，所以决策读出看到的 assistant 头是正确的。四接口实测见 [docs/DECISIONS.zh-CN.md](docs/DECISIONS.zh-CN.md) §150，prefill 优化见 §162。Qwen4 的 GDN/conv/PLE 递推是单向的，所以前缀快照在 prefill 内部抓取并直接复用，从不回退重算。

### WeMM 多模态输入

`WeMM-Video-35BA3B` 的四个接口都接受文本、图像、音频与视频。三种聊天方言
保留 content part 的顺序，因此文本与多个媒体附件可以交错排列。System One
使用有序的顶层媒体数组：

| 接口 | WeMM 媒体结构 |
| --- | --- |
| `POST /v1/chat/completions` | `messages[].content[]`：`image_url`（`image_url.url`）、`input_audio`（`input_audio.data` + `format`）、`input_video`（`video_url`） |
| `POST /v1/responses` | `input[].content[]`：`input_image`（`image_url`）、`input_audio`（`input_audio.data` + `format`）、`input_video`（`video_url`） |
| `POST /v1/messages` | `messages[].content[]`：`image`、`audio`、`video` block，每个都带 `source:{"type":"base64","media_type":"…","data":"…"}` |
| `POST /v1/systemone` | 顶层 `images`、`audios`、`videos` 数组，元素为内联 payload |

每个附件必须是内联 base64 或 base64 data URL；远程 HTTP(S) URL 会被拒绝，
也不会被抓取。图像经 ImageIO 解码；视频经 AVFoundation/VideoToolbox 做有界的
原生抽帧；音频经 AVAssetReader 提取，再由 AudioToolbox 下混并重采样为单声道
16 kHz PCM，送入 Whisper + Q-Former 塔。

```sh
IMAGE=$(base64 -i image.jpg | tr -d '\n')
AUDIO=$(base64 -i clip.wav | tr -d '\n')
VIDEO=$(base64 -i clip.mp4 | tr -d '\n')

# 同一轮有序 Chat Completions 请求，同时带三类媒体。
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"WeMM-Video-35BA3B\",\"max_tokens\":128,
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"Describe the image, audio and video together.\"},
         {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMAGE\"}},
         {\"type\":\"input_audio\",\"input_audio\":{\"data\":\"data:audio/wav;base64,$AUDIO\",\"format\":\"wav\"}},
         {\"type\":\"input_video\",\"video_url\":\"data:video/mp4;base64,$VIDEO\"}]}]}"
```

System One 仍然是**每个问题一次 prefill，不做 decode**；stream、tools 与
thinking 保持关闭。内置 Web 控制台支持多图、多音频与多视频上传，可预览/删除，
并在三种聊天方言与 System One 中回放历史附件。

### Muse-Glimmer 文本+图像+视频输入

`Muse-Glimmer-1.5-30B-Uncensored` 是稠密 30B 模型：52 层文本解码器（6656 宽、
32 Q / 2 KV head，三层滑窗后接一层全注意力 NoPE）加 50 层 ViT-G/14 视觉塔。
`/v1/chat/completions`、`/v1/responses`、`/v1/messages` 与 `/v1/systemone`
都接受文本、图像和视频；附件必须是内联 base64 或 data URL，远程 URL 会被拒绝。

```sh
IMAGE=$(base64 -i input/sample_1024.png | tr -d '\n')

curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Muse-Glimmer-1.5-30B-Uncensored\",\"max_tokens\":256,
       \"reasoning_effort\":\"medium\",
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"用两句话中文描述这张图片。\"},
         {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$IMAGE\"}}]}]}"
```

回答就是 checkpoint 自己的 `to=ROLE` 记录流：`to=self` 是推理，
`to=user`/`to=commentary` 是正文，其他接收者是工具调用，
`<|eom|>`/`<|eot|>`/`<|start|>` 只是框架、绝不上线。每个流式 delta 本身都是
完整的 UTF-8 字符串（被拆进两个 byte-level token 的汉字会留到下一个 delta），
关闭思考时也是逐 token 流出，而不是整段答案挤在最后一个迟到帧里——两条都由
`test_muse_stream_split` 钉住，数字见 [docs/MUSE.zh-CN.md](docs/MUSE.zh-CN.md)。
思考深度沿用与其他后端相同的请求字段；预算用尽时引擎写入训练格式的闭合记录，
所以被截断的一轮仍然给答案，不会返回空的 `content`。

### 音乐生成 MiniMax-Music3、YuE2-3B 与 ACE-Music-V1-Flash

用 `--music DIR`（或 `CWICK_MUSIC_MODEL`）注册 Music3 checkpoint。它与文本、图像、视频和语音共用同一个单模型槽位：首个有效的 `/v1/generate` 请求会先释放旧管线，再映射并 wire ≈27.01 GiB 的音乐模型，随后在工作线程上运行任务。

```sh
./cwick serve --root ./models/thinkingmachines/Inkling-2-Mini \
  --backend metal --context 32768 --port 8001 --web \
  --music ./models/MiniMaxAI/MiniMax-Music3
```

`POST /v1/generate` 接受 `prompt`、`lyrics`、`duration`/`seconds`、`steps`、`seed`、`cfg_scale`、`temperature`、`top_k`，也接受 Suno 风格的 `style`、`title`、`customMode`、`instrumental` 与 `audioWeight`。`customMode:true` 时 `style` 作为音乐描述，`lyrics`（或 `prompt`）作为演唱文本；`instrumental:true` 强制走纯音乐指令。`style` 上限 4000 字节，应当写成含 Global Metadata / Vocal Details / Arrangement 三段的英文 Structured Caption：主唱要求写在 Vocal Details 里。只给 `warm acoustic pop, 96 BPM` 这样的标签列表接口也会接受，但模型没有拿到人声契约，通常返回纯音乐。响应为 HTTP 200，外层是 `{code,msg,data:{taskId}}`，`data` 同时带本地任务字段：

```sh
curl -s http://127.0.0.1:8001/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"MiniMax-Music3","customMode":true,"instrumental":false,
       "style":"warm acoustic pop, 96 BPM","title":"Morning Light",
       "lyrics":"[Verse]\nMorning light\n[Chorus]\nSoftly we breathe",
       "duration":20,"steps":30,"seed":7,"audioWeight":0.85}'
```

```json
{"code":200,"msg":"success","data":{"taskId":"music_12_1"}}
```

把 `data.taskId` 记为 `TASK_ID`，轮询 `GET http://127.0.0.1:8001/v1/generate/$TASK_ID`（Suno 风格别名是 `GET /v1/generate/record-generation?id=$TASK_ID`）；`status` 变为 `completed` 后，从 `GET http://127.0.0.1:8001/v1/generate/$TASK_ID/content` 下载 **32 kHz、16-bit、立体声 WAV**。任务详情含 `stage_history`、`timing`、输出字节数/时长与 `content_url`；stdout 会逐阶段记录 load、tokenize、reference encode、global LM、depth、condition、flow、vocoder 与 WAV。

翻唱模式使用 `task:"cover"`，参考音频可放在 `audio`、`reference_audio` 或 `uploadUrl`，值必须是 WAV 的 base64 或 data URL；也可用 `POST /v1/generate/upload-cover` 别名。已完成的本地任务可用 `taskId` + `audioId` 复用（两者都是本地任务 id）。Music3 是生成模型而非音轨分离模型：cover 路径先用 Flow-VAE encoder 编码参考音频，生成新 latent，再按 `audioWeight` 混回参考 latent（默认 `0.85`，`1.0` 最接近重建）。**不支持远程 HTTP `uploadUrl` 与 callbacks**，也不静默忽略这些 Suno 专属控件。

YuE2-3B 是同一路由上的第二个可选后端。再用一次 `--music` 注册父模型与配套
decoder，最多接受三个音乐目标（Music3、YuE2-3B、ACE-Music-V1-Flash）：

```sh
./cwick serve --root ./models/tencent/WeMM-Video-35BA3B \
  --backend metal --context 32768 --port 8001 --web \
  --music ./models/MiniMaxAI/MiniMax-Music3 \
  --music ./models/m-a-p/YuE2-3B
```

decoder 依次从 `CWICK_YUE2_VAE`、同级 `../YuE2-Vae` 目录解析。父模型缺少必需的
tokenizer、generation config、权重或 decoder 时会被标为 incomplete，不会切入。
`GET /v1/config` 的 `music_models` 同时报告三个目标的 `backend`、`vae_dir`、
`complete` 与 `loaded`；`/v1/models/switch`、设置页和应用 5 选择器都通过同一个
单模型槽位在 `MiniMax-Music3`、`YuE2-3B` 与 `ACE-Music-V1-Flash` 之间热切换。

YuE2 接受 `style` 或 `prompt`、`lyrics`、`duration`/`seconds`、`steps`、`seed`、
`instrumental`、`cot`（`full`、`melody` 或 `off`）、可选显式 `abc`、`cfg_scale`，
以及分阶段的 `abc_sampling` / `semantic_sampling` 对象。纯音乐请求不得包含唱词。
`steps` 默认 32 步 midpoint ODE；权重保持 BF16、decoder 保持 FP32，不剪枝，也不
降低 top-k。模型按需先生成 ABC，再生成离散 codec token、64 通道声学 latent 和
48 kHz stereo 波形。给定正时长后会固定语义帧预算，并将 decoder 的自然输出裁到
精确采样数。产物是 48 kHz、16-bit、立体声 WAV。任务详情与 stdout 分别报告 load、
tokenize、ABC、semantic、NAR、VAE、WAV 阶段；`/v1/metrics` 导出带模型标签的计数。

```sh
curl http://127.0.0.1:8001/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"YuE2-3B","style":"instrumental jazz, 100 BPM, saxophone and piano",
       "duration":10,"steps":32,"seed":7,"instrumental":true,"cot":"off"}'
```

Music3 专属的 cover 与 AR 控件在 YuE2 请求中会直接报错，不会静默忽略。

ACE-Music-V1-Flash 是同一路由、同一常驻槽位上的第三个音乐后端。它是三段式
纯 C 管线：循环执行的 Qwen3.5-2B 语言模型写出规划并按 25 帧/秒生成最多 4500 个
音乐 token，两个 24 层 Qwen3.5 文本塔编码描述与歌词，24 层 DiT 用 50 步 Euler
积分 flow，折叠的 2-D 解码器把 128 通道 latent 还原成 48 kHz 立体声 PCM。
权重保持 BF16，不剪枝、不量化、无运行时转换；LM 循环与 DiT 权重常驻（≈10 GiB），
切换前先释放上一个管线。

```sh
./cwick serve --root ./models/tencent/WeMM-Video-35BA3B \
  --backend metal --context 65536 --port 8001 --web --jev \
  --music ./models/ACE-Music/ACE-Music-V1-Flash \
  --music ./models/MiniMaxAI/MiniMax-Music3 \
  --music ./models/m-a-p/YuE2-3B

curl http://127.0.0.1:8001/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"ACE-Music-V1-Flash","customMode":true,"instrumental":false,
       "style":"Global Metadata\n...\nVocal Details\n...\nArrangement\n...",
       "title":"Morning Light","lyrics":"Verse 1\n...\nChorus\n...",
       "duration":180,"steps":50,"seed":20260101}'
```

ACE 接受 `prompt` 或 `style`、`lyrics`、`duration`/`seconds`（1–360）、
`steps`（默认 50）、`seed`、`title`、`customMode` 与 `instrumental`。带人声请求
必须提供歌词；`instrumental:true` 提交纯音乐。产物为 48 kHz、16-bit 立体声 WAV，
由任务 content 接口下载。任务详情与 stdout 实时报告 `load`、`plan`、`global_lm`、
`tokenize`、`flow`（`steps_done`/`steps_total`）、`vocoder`、`wav` 阶段及
token/窗口计数；`/v1/config` 列出该目标（`backend:"ace"`、`loaded`）。

内置 App5 默认选择 ACE（50 步）：读取源音频，让常驻文本/多模态模型生成时长感知的
Structured Caption 与歌词，然后提交任务并实时显示阶段进度、在线播放与下载。歌曲
完成后 App5 热切换到 WeMM，执行 System One 音质门禁（clean / coherent / pleasant
加人声存在性），目标 **99** 分；带人声任务还要求存在概率 ≥ 0.5。

### 日志与指标

服务端把每条诊断打到 **stdout**，一事件一行，带墙上时间，请求在飞时还带请求号，所以并发日志照样能 grep：

```
cwick: 2026-10-29 21:52:01.902 [info +183.71s] [req 4] stream=true thinking=高 (effort=High)
cwick: 2026-10-29 21:52:02.654 [info +184.46s] [req 4] [prefill] ~310/333 tokens (93.1%), layer 56/60 — 4.5 tok/s, eta 5s
cwick: 2026-10-29 21:53:15.215 [info +251.55s] [req 6] decode(content) 12/24 tokens (50.0%) — 690 ms/step, 1.45 tok/s, eta 8s
cwick: 2026-10-29 21:53:30.104 [info +266.44s] [req 6] POST /v1/chat/completions -> 200 in 12014.7ms prompt=201 completion=18 finish=stop think=12 tools=0 content=6
```

decode 行会说明自己在数哪一段：`decode(thinking)`、`decode(content)` 或 `decode(tools)`。prefill 行没有这个区分，所以它报的是层号，token 数前面带 `~`——那是按完成的层数估出来的，不是数出来的。阶段切换会结算刚结束那一段的 token 数、耗时与速率（`decode phase: thinking -> content after 8 tokens (1.1s, 7.01 tok/s)`）；该状态会推给全部七个 `engine.c` 托管的文本/多模态后端（NemoChonk 由 `nc_engine.c` 自己打 `decode: step=… phase=…`），所以进度行上的标签与切换行始终一致（DECISIONS §56）。

`--verbose` 增加每步细节和内存预算；`--trace` 还会打印渲染后的 prompt、输出和每次工具调用（默认关闭：它会把用户内容打到 stdout）。`Ctrl+C` 任何时候都能干净停下——生成中则在下一个 token 处中断，在飞请求得到 503，快照落盘，最后一行会说明。

`/v1/metrics` 用 vLLM 兼容的命名发布同一份状态，可以被抓取，也可以直接在**设置**标签页里看。视频任务额外发布 `cwick:video_stage_seconds_total{stage=...}`（text、pack、encode、dit、vae、audio_vae、mux、load、total）、用于实时采样进度条的 `cwick:video_dit_steps_done` / `_total`、任务/帧/字节计数器以及 `cwick:video_last_total_seconds`。`encode` 阶段是参考图的视觉 VAE 编码，纯文本任务保持为零。完成的任务在 `GET /v1/videos/{id}` 的 `cwick` 对象里返回同样的分阶段数据，其中 `encode_ms` 对应首帧条件注入。DiT 与视觉 VAE 也支持 `--backend metal`（BF16 / F32 张量核 GEMM 加分块注意力）；`CWICK_H3V_GPU=0` 可强制 CPU 路径做 A/B 对比。音乐任务发布 `cwick:music_*` 阶段与输出指标，并用 `cwick:music_jobs_ended_early_total`、`cwick:music_ar_retries_total`、`cwick:music_jobs_short_total`、`cwick:music_last_duration_ratio`、最近/请求帧数与尝试次数指标和 `cwick:music_dense_lyrics_total` 暴露时长与人声密度回退。global LM 尊重自然音频结束 token，对过早结束最多重试三次，若仍不足请求帧数的 25% 则明确失败，不再强行续唱；它只投影连续的 16,389 行音频词表头，`CWICK_MUSIC_FULL_HEAD=1` 可恢复完整 200,000 行投影做 A/B 对比。global LM 每层 Q/K/V 合并为一个 Metal command buffer；`CWICK_MUSIC_LM_QKV_LEGACY=1` 可恢复分开提交。

### Web 控制台、模型库与应用市场

`--web` 由二进制自己提供单页控制台——磁盘上没有静态资源，没有第二个进程，和 API 同端口。五个标签页：**对话**（流式，端点在 `/v1/chat/completions`、`/v1/responses`、`/v1/messages` 之间由面板上的**接口**选择切换，三者走同一条渲染路径，reasoning 与 tool calls 分区显示）。输入区支持文件选择或拖放多图、多音频与多视频（图片也可粘贴），可预览/删除，附件以 IndexedDB 保存并在刷新后回放；System One 模式可发送带图/音频/视频的决策并渲染选项与概率结果。**应用**（应用市场）、**模型**（模型库）、**日志**（本进程的 stdout/stderr，环形缓冲，所以浏览器能跟住一个长期运行的 serve）、**设置**（控制台与设置合一）。设置页同时承载实时 `/v1/metrics`：解码速度、常驻内存、专家/前缀缓存命中率、TTFT 的四分钟趋势图；还有一个 Prometheus 指标浏览器：列出 `/v1/metrics` 全部序列的
HELP/TYPE 与当前值，可按名筛选、点选任意指标（最多 4 个）为它单独画趋势，计数器还能切成每秒
增量；再加 `cwick:model_info` 的全部标签、`cwick:model_loaded` 实时状态位、生成参数自定义、
只读运行配置，以及本地模型切换（本构建无法装载的条目标为不支持且不可选）。设置页另有图像模型面板：显示 `image_model.dir` / `loaded`，可热装载 `MiniMax-H3-Image`。顶栏的**中 / EN**切换会原地重绘文案、让内容区淡入、把焦点移到视图标题；卡片入场、背景渐变与当前语言按钮的光晕构成动效，`prefers-reduced-motion` 下自动关闭。所有请求都是同源的，**没有**把控制台指向外部 OpenAI 兼容地址的选项；仍可签发具名 API key 供其他客户端接入本机 cwick。

**模型**标签页列出 `./models` 下已下载的权重、正在下载的任务（进度、速率、ETA），并提供模型目录的只读检索。下载由服务端后台执行：可暂停、继续、失败重试、取消；中断留下的部分文件在重启后用 Range 请求续传。单分片超过 100 GiB、整个仓库几百 GiB 全程用 64 位尺寸处理。五个接口与落盘布局见 `docs/SERVER.zh-CN.md`。

市场里随 `apps/` 带五个 H5 应用，各自有 sqlite 库和 manifest。**井字棋**你执 X 先手，机器每一手都把棋盘与各空格的战术事实交给 `POST /v1/systemone`，问「落在哪一格赢的概率最大」，右侧栏画出每个空格的概率读数与双方的对弈过程。**3D 卡丁车**在莫比乌斯环上跑圈，模型实时随机决策在前方生成路障：每次重新洗牌 12 个选项、换随机种子与加压点，目标是把跑圈难度拉满；右侧栏分别是 AI 路障统计与卡丁车统计。**H5 图像生成**接受提示词与可选的头像/服装/姿势上传，第一步调用 `/v1/images/edits`（纯文本时走 `/v1/images/generations`）生成图片，第二步把该图与视频提示词交给 `/v1/videos`；两步都有进度、在线预览与下载，配对尺寸档让两张画布一一对应。**TeachMe** 把麦克风采到的 16 kHz PCM 经 `/v1/realtime` WebSocket 送出：模型边听边把回答说出来，服务端 VAD 负责免提轮转与插话打断，右侧栏显示每轮的耳/预填充/解码/合成耗时。两个游戏应用调用 `POST /v1/systemone`，图像应用调用图像与视频接口，TeachMe 调用语音接口；对话页走面板上**接口**选中的那个端点。控制台只负责托管，每个应用在手机屏和桌面屏上各自排版。开 `--lan` 后每个应用有二维码，同 Wi-Fi 的手机不用知道地址就能打开。

模型被问的是**决策**而不是文案；每个应用把自己那份状态（一局棋、一份决策日志、一圈成绩）写进 `--store` 下自己的 sqlite 文件。

`--password`（或 `--lan`，它要求必须有密码）打开单用户登录：PBKDF2 哈希、Bearer token、HttpOnly session cookie。给第三方 Agent 平台用的话，`--api-key NAME` 签发一个具名 key（创建时打印一次，只存哈希），可用 `DELETE /v1/auth/keys` 吊销。

### 并发与排队

生成是单槽的：一次只答一个，因为两个会互相腰斩带宽、谁也跑不完。其余一切都是并发的——一个慢生成不会挡住 `/v1/metrics`、`/v1/models`、日志流或 web 控制台，这也是"能看着一次 30 分钟的 prefill"成立的前提。

请求按到达顺序排队，每个都跑到完成。排队中已断开连接的客户端会被检测并移出队列，而不是先烧掉一次 prefill；正在换模型时返回 503 带 `Retry-After`，关闭服务时同理，所以调用方总能知道该不该重试，而不是对着超时猜。

## 配置

多数开关是 `serve`（或 `run`）的参数；常驻服务常用的那几个还有环境变量孪生：

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--root DIR` | — | 模型根目录：`config.json` 加按发布原样的分片 |
| `--host` / `--port` | `127.0.0.1` / `8000` | `start.sh` 绑 `0.0.0.0:8001` |
| `--context N` | 131072 | KV 容量（token，>100K）；`run` 默认 4096。`start.sh` 用 500000，MiniMax/Inkling 用 32768，WeMM 用 131072 |
| `--max-tokens N` | 1000000 | 请求没带 `max_tokens` 时的默认值，会被窗口裁到剩余空间；`start.sh` 传 8192 |
| `--backend metal\|cpu` | Apple Silicon 上为 metal | 专家 GEMV、批式投影、Inkling 打包专家、WeMM、Qwen4 的批量专家+lm_head，以及 Qwen3.5 的整个 decode 步都在 GPU 上 |
| `--mem-fraction PCT` | 80 | 本进程可占用的宿主内存比例 |
| `--max-memory GiB` | — | 绝对上限，更小时优先 |
| `--allow-swap` | 关 | 不再锁 wired（只用于调试放不下的计划） |
| `--prefix-cache-dir` / `--prefix-cache-gib` | 关 / 8 | 磁盘上的 KV 快照及其预算 |
| `--warmup N` | 0 | 开端口前先跑 N 个 token，把冷启动付掉 |
| `--verbose` / `--trace` | 关 | 每步细节 / 把 prompt 与输出打到 stdout |
| `--web` / `--lan` | 关 | 内置控制台 / 绑 `0.0.0.0` + 二维码分享 + 强制登录 |
| `--jev` / `--no-jev` | 关 | 打开 `POST|GET /v1/systemone`；`start.sh` 已打开 |
| `--password P` / `--api-key NAME` | — | 单用户登录 / 给 Agent 平台的具名 key |
| `--models-dir DIR` | — | 额外列出（最多 8 个）可切换的 checkpoint，一次只加载一个 |
| `--img DIR` | `CWICK_IMAGE_MODEL` | 图像 checkpoint 目录；提供 `POST /v1/images/generations` 与 `/v1/images/edits`，并允许按需切换到 `MiniMax-H3-Image` |
| `--videos DIR` | `CWICK_VIDEO_MODEL` | 视频 checkpoint 目录；提供 `POST /v1/videos`、`GET /v1/videos/{id}` 与 `/content`，并允许按需切换到 `MiniMax-H3` |
| `--music DIR` | `CWICK_MUSIC_MODEL` | 音乐 checkpoint 目录；最多重复三次以注册 MiniMax-Music3、YuE2-3B 与 ACE-Music-V1-Flash，提供异步 `POST /v1/generate`、轮询、WAV 下载与热切换 |
| `--rt DIR` | `CWICK_REALTIME_MODEL` | 语音 checkpoint 目录；提供 `/v1/realtime` WebSocket，并允许切换到 `Sophon-Realtime-32B-Tag` |
| `--store DIR` | `~/.cwick/apps` | 每个应用一个 sqlite，外加 `auth.db` |

环境变量孪生：`CWICK_MEM_PCT`、`CWICK_MEM_MAX_GIB`、`CWICK_STORE`、`CWICK_PASSWORD`、`CWICK_API_KEY`、`CWICK_WARMUP`、`CWICK_WEB`、`CWICK_METAL`、`CWICK_IMAGE_MODEL`、`CWICK_VIDEO_MODEL`、`CWICK_MUSIC_MODEL`、`CWICK_REALTIME_MODEL`、`CWICK_SEED`（采样种子，让一次运行可复现）、`CWICK_HUB_ENDPOINT` / `HF_ENDPOINT`（**模型**标签页的目录服务地址）。两者都设置时 `--img` / `--videos` / `--music` / `--rt` 优先。视频专用开关有 `CWICK_H3V_GPU=0`（CPU 回退）、`CWICK_H3V_WIRE=0/1`（是否 wire DiT/VAE）与 `CWICK_H3V_REF_EDGE=N`（按参考图自身短边编码），完整清单见 [docs/SERVER.zh-CN.md](docs/SERVER.zh-CN.md)。在线下载一律写入 `./models`，该目录已在 `.gitignore` 中。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/v1/models` | 常驻模型，加上 `--models-dir` / `--img` / `--videos` / `--music` / `--rt` 下找到的模型；每条带 `supported` / `unsupported_reason`，非文本管线带 `cwick.kind` |
| GET | `/v1/realtime` | WebSocket 全双工语音（`?model=…`）；需要 `--rt`，base64 PCM16 入、`response.audio.delta` 出 |
| POST | `/v1/models/switch` | 先校验目标，再卸一个、映射另一个；本构建无法装载的架构返回 400（常驻模型不动），生成或排队中返回 409。图像、视频、音乐与语音管线改为热装载，不触碰文本模型 |
| POST | `/v1/images/generations` | 由 JSON prompt 返回 `b64_json` 图像；需要 `--img` / `CWICK_IMAGE_MODEL` 或按需切换图像模型 |
| POST | `/v1/images/edits` | `multipart/form-data`，`image` 字段可重复；返回同样的图像响应 |
| POST | `/v1/generate` | 接收 MiniMax-Music3 文生音乐/翻唱、YuE2-3B 或 ACE-Music-V1-Flash 纯音乐/带人声任务；返回 Suno 风格 `code/msg/data.taskId` 外层与本地任务字段 |
| GET | `/v1/generate/{id}` | 任务状态、阶段历史、按后端区分的全链路计时与输出元数据 |
| GET | `/v1/generate/{id}/content` | 下载完成的 16-bit 立体声 WAV：Music3 为 32 kHz，YuE2 与 ACE 为 48 kHz |
| POST | `/v1/generate/upload-cover` | 翻唱别名；`uploadUrl` 接受本地 WAV 的 base64/data URL，或已完成的本地 `taskId` + `audioId` |
| GET | `/v1/generate/record-generation?id=…` | Suno 风格的本地任务轮询别名 |
| POST | `/v1/videos` | 异步视频任务；JSON 传 `prompt`、`size`（`WxH`，每轴 256–2560、32 的倍数）、`seconds`、可选 `steps`（1–30，0 = 30 步）、`lora`（布尔值/模型名：装载少步适配器；`Pika-H3-Flex-Turbo-LoRA` 按 `steps` 选择 2/4/8 步 Ref2VA 文件，`TaoMate-R1` 用四状态蒸馏调度并固定 3 步）与 `image`（base64/data URL 参考图）；只有 `variant:"Ref2VA"`；需要 `--videos` / `CWICK_VIDEO_MODEL` |
| GET | `/v1/videos/{id}` | 轮询任务：`status`、`progress`、`phase`、`steps_done` / `steps_total`；完成后带 `cwick` 对象，含逐阶段计时、`spatial_corr`、`snr_db`、`suspect_noise` |
| GET | `/v1/videos/{id}/content` | 流式返回完成的 mp4 |
| POST | `/v1/completions` | 纯文本补全，流式或非流式 |
| POST | `/v1/chat/completions` | messages、`stream`、`tools`、`reasoning_effort`；Inkling 支持有序文本+图片 content；Qwen4 支持有序 `image_url` / `input_video`；WeMM 支持有序 `image_url` / `input_audio` / `input_video` content |
| POST | `/v1/responses` | Responses 方言：输入 `input` items，输出 `response` 对象 / `response.*` 事件；Inkling 支持 `input_image`；Qwen4 支持 `input_image` / `input_video`；WeMM 支持 `input_image` / `input_audio` / `input_video` |
| POST | `/v1/messages` | Anthropic 方言：输入 `system` + content blocks，输出 `message` 对象 / `message_start…message_stop`；Inkling 支持 base64 `image`；Qwen4 支持 base64 `image` / `video`；WeMM 支持 base64 `image` / `audio` / `video` source block |
| POST | `/v1/systemone` | 每个问题一次 prefill 读出类型化决策（choice / score / noul），不做 decode；需要 `--jev`；Inkling 支持有序 `image` / `images`；Qwen4 支持顶层 `images` / `videos`；WeMM 支持顶层 `images` / `audios` / `videos`；也可用 `/inference/v1/systemone` |
| GET | `/v1/systemone` | 当前决策适配器：家族、prompt 语法、可读字母、各项上限 |
| GET | `/v1/hub/models` | `./models` 下已下载的 checkpoint，含大小与完整状态 |
| DELETE | `/v1/hub/models/<name>` | 删除已下载的 checkpoint（递归，限制在 `./models` 内）；常驻模型或正在下载时返回 409 |
| GET | `/v1/hub/downloads` | 下载任务实时状态：进度、速率、ETA、错误 |
| GET | `/v1/hub/search?q=…` | 模型目录只读检索（默认 hf-mirror） |
| POST | `/v1/hub/download` | 启动/续传 `{"repo":"owner/name"}` 到 `./models/owner/name` |
| POST | `/v1/hub/download/<id>/<动作>` | `pause` / `resume` / `retry` / `cancel` |
| GET | `/v1/metrics` | 也可用 `/metrics` 与 `/health`；vLLM 兼容命名 |
| GET | `/v1/config` | 设置面板读写的配置 |
| POST | `/v1/auth/login` | 密码 → Bearer token（12 小时）+ `cwick_session` cookie |
| POST/GET/DELETE | `/v1/auth/keys` | 签发、列出、吊销 API Key（需要登录会话） |
| GET | `/v1/logs`、`/v1/logs/stream` | 本进程的 stdout/stderr，尾部或跟随 |
| GET | `/v1/store` | 应用存储布局、文件与行数 |
| PUT/POST/GET | `/v1/apps/<id>/{state,events,games}` | 每应用 sqlite，清浏览器数据不会清掉历史 |
| GET | `/v1/share/qr` | 局域网分享用的二维码 |

完整参考——鉴权规则、错误结构、存储表、应用端点——在 [docs/SERVER.zh-CN.md](docs/SERVER.zh-CN.md)。

### 决策：`POST /v1/systemone`

`--jev` 给常驻模型加了第二种用法。不再让它写出一段答案，而是读答案位置的分布，直接返回
类型化的结果：选了哪个选项、每个选项概率多少、这次判断有多集中。一个问题一次 prefill，
不生成任何 token。

```bash
curl -s http://127.0.0.1:8001/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"我的订单到货时已经破损，我今天就要换货。",
       "questions":{"intent":{"type":"choice","instructions":"客户想要什么？",
                              "criteria":{"refund":"退款","replace":"换货",
                                          "info":"只是问信息"}}}}'
```

三种题型：`choice` 返回选中项和全部分布；`score` 返回概率加权的档位索引与 legend；
`noul` 返回"陈述成立"的概率（两侧由 `criteria` 的 `{"true": …, "false": …}` 指定）。
`state` 可以是字符串，也可以是任意 JSON 值；每个问题的 `instructions` 必填。一次请求
最多十个问题，每个问题最多 26 个选项。使用 `Inkling-2-Mini` 时，顶层 `image` 或
`images` 接受与聊天接口相同的本地 base64/data URL；纯图片 state 默认使用
`Image input.`。使用 `Qwen4-35B-A3B-FP8` 时，顶层 `images` 与 `videos` 数组按顺序
接受内联 base64/data URL 附件，音频会被拒绝。使用 `WeMM-Video-35BA3B` 时，顶层
`images`、`audios`、`videos` 数组按各数组内的顺序接受内联 base64/data URL 附件；
远程 URL 会被拒绝。对外发布的路径是 `/inference/v1/systemone`，`/v1/systemone` 是短写法。

**它跟着模型走。** 每个受支持的 checkpoint 有自己的 prompt 语法与答案拼写：GLM 与
DeepSeek 用"思考块已关闭"的那一轮（`glm-chat-closed`、`deepseek-chat-closed`），MiniMax
用它的普通对话轮（`minimax-chat-plain`），Inkling 用 `inkling2-chat-plain`，WeMM 与
Qwen4 都用 `wemm-chat-closed`。适配器在 tokenizer 加载时解析一次，之后每次
`POST /v1/models/switch` 都重新解析——切换模型就是切换这个端点底下的接口，不存在"拿
MiniMax 的 prompt 去读 GLM logits"的路径。`GET /v1/systemone` 公布当前生效的那一个；
`make jevprobe` 只读 tokenizer、不加载权重，逐字母打印 token 表（七个自带文本/多模态
checkpoint 都是 26/26、带前导空格）。

请求里写了服务端已不再服务的模型名，会被 400 拒绝并点名当前常驻模型。这是有意的：一个
跨过一次切换缓存了模型 id 的应用，不该拿到新模型的决策却挂在旧模型的名字下。

数字的含义比 JSON 形状更重要。概率是模型自己的下一个 token 分布，只截取到选项字母上——
它**没有校准**；`confidence` 是集中度（0 = 所有选项等概率，1 = 全压在一个上），不是
"答对的概率"。分布很平时，那就是模型对这个问题的诚实回答，所以返回整个分布而不是只返回
argmax。

成本是每个问题一次 prefill；同一问题的所有选项共用那一次前向，所以九宫格和两选一的代价
一样。这台机器上，MiniMax 上 550 token 的一次决策是 95.5 s，320B 权重上一个三问请求是
306 s——几乎全部都是 prefill，因为这个端点不生成 token，也没有别的东西可以摊薄。
Inkling 的 550-token 三问请求为 20.92 s（26.30 tok/s），233-token 图像决策为
32.81 s（含视觉，7.10 tok/s）。

**一个请求里的问题共用同一段 prefill。** 每个问题都以同样的 `system` + `<state>` 那一轮开头，
所以端点先把所有问题编码一遍，取 token 级最长公共前缀，只 prefill 一次，再从这里续着算每个
问题。三个问题共享 348 token 前缀（输入 1145 token）时实际只 prefill 449：
**213.8 s → 102.0 s（2.10×）**，每个概率都与不复用的那一轮逐位相同。

续算只在能精确复现的那个后端上打开，这是量出来的边界而不是策略：MiniMax 上原地续写把分布
复现到 `|dp| = 0.0`，而在 GLM 与 DeepSeek 上强行打开会让某个概率偏移 0.41 和 0.56、并改变
答案（压缩 KV 与未填满的 attention 池不是只按位置寻址的）。这两个后端仍然每个问题一次完整
prefill；`usage` 照样报 `input_tokens`、`cached_input_tokens`、`prefilled_tokens`、`reused_tokens`，省了多少——或者
一点没省——是每个请求可见的，而不是靠推断。

其中两个内置应用使用这个接口：井字棋按「哪个空格赢的概率最大」在空格上做一次选择，取概率最高的落子；卡丁车的路障来自「种类 × 车道」的 12 选 1，每次请求的选项顺序都会重新洗牌。没有一个在生成需要浏览器解析的对象，每个都保留本地兜底，用于被拒或过慢的决策。第三个应用「H5 图像生成」走的是两个图像接口（`/v1/images/edits` 与 `/v1/images/generations`），以提示词加可选的头像/服装/姿势上传生成图像，支持进度、在线预览与 PNG 下载。

## 模型、上下文与内存

| 模型 | 上下文（`start.sh`） | KV 缓存 | 每步专家 | decode |
| --- | --- | --- | --- | --- |
| GLM-5.3-flash | 500K | MLA latent + DeltaNet 状态 | 8/288 × 42 层 | 3.6 tok/s 常驻，1.7 流式 |
| DeepSeek-V4.1-Flash-1017 | 500K | 压缩 MLA | 6/384 × 40 层 | 2.8 tok/s |
| MiniMax-M3.1-Flash | 32K | bf16 GQA，2.3 KiB/位置/层 | 4/128 × 57 层 | 1.48 tok/s |
| Qwen3.5-9B | 128K | f32 GQA 64 KiB/位置 + 50 MiB DeltaNet 状态 | 无——稠密，整份常驻内存 | **20.0 tok/s** |
| Inkling-2-Mini | 32K | 2.32 GiB KV + 卷积状态 | 8/128，NVFP4/MXFP8 打包 | **8.5–9.4 tok/s** |
| Qwen4-35B-A3B-FP8 | 500K（生效上限 262144） | GDN 递推 + 全注意力 KV + PLE n-gram 状态 | 8/256 × 40 层，FP8 | **34.34–34.97 tok/s**（GPU 单步路径，800 token；8000 token 上 33.93）。CPU 池回落实测 16.55–16.89 tok/s（§194/§196） |
| WeMM-Video-35BA3B | 131072（128K） | 128K 时 GQA/DeltaNet 总状态 ≈5.06 GiB | 8/256 × 40 层 | 见下方 WeMM 实测表 |
| Muse-Glimmer-1.5-30B-Uncensored | 131072（128K） | 13.0 GiB f32 KV arena（kind 5 快照） | 无——稠密 BF16，52 层全部 wired | **≈6.8 tok/s** 稳态（约 400 GB/s 总线的 90%）；整步 Metal decode，`CWICK_MG_GDEC=0` 回落 CPU |

上下文不抽象，也不免费：MiniMax 上 500K 位置就是 64 GiB 的 KV，直接从专家缓存里出，也就是直接从 token 速率里出。这就是 `start.sh minimax` 把它压在 32K 的原因——量过，不是拍脑袋。

内存计划在启动时做一次决定：**RAM 的 80% 是天花板**，常驻 spine 和 KV 缓存先从这里出，剩下的全给专家 pin 缓存。`--mem-fraction` 改这个比例，`--max-memory GiB` 直接给绝对值——留给"机器上还有别的进程要内存"这种情况。逼近天花板时 runtime 会回收缓存，并带冷却，避免阀门一路塌到零。要点是稳态 footprint 保持在天花板之下、`swap` 不动、压缩器不必攥着工作集——踩到被压缩页的一步，和踩到 SSD 的一步看起来一模一样，也一样慢。

正因为如此，pin 缓存**不会**因为装得下就填到天花板：过了大约 RAM 的四分之一，压缩器开始收页，命中率还在涨而整个步反而变长，所以上限是 `host / 6`，背后的实测数字在 [docs/DECISIONS.zh-CN.md](docs/DECISIONS.zh-CN.md) §27。

只待在天花板之下还不够，所以 spine 与专家 arena 默认**锁成 wired**：VM 既不能压缩也不能换出每个 token 都要读的那些字节。`--allow-swap` 可以关掉它，那是用来调试"计划放不下"的，不是用来长期跑的。

Inkling-2-Mini 小到可以整份常驻：冷启动 3.57 s，18.19 GiB 打包权重与
2.32 GiB 推理状态一起 wired。最终基准进程 physical footprint 为 22.4 GiB，
`swapped_out=0K`。图像请求不长期保留第二份 BF16 专家副本，只为激活专家创建
临时 BF16 缓冲。`CWICK_IK_DUAL_EXPERTS=1` 仅用于调试，不是默认，因为更大的
工作集会让 packed prefill 明显变慢。

Qwen4-35B-A3B-FP8 的 56 GiB 权重按发布原样保留——路由专家 FP8、稠密部分 BF16——内存计划同样受 **80% 上限与默认禁止 swap 策略**约束。实测稳态常驻 footprint ≈56.3 GiB；四接口图像+视频那轮把宿主 wired 内存停在 64.4 GiB、上限 102.4 GiB，未启用压缩或 swap。它的单向 GDN/conv/PLE 递推在 prefill 内部做快照（前缀缓存 kind 4）后直接复用，从不回退重算。**没有**预反量化的专家副本：实测 FP8→BF16 探针在内核上快约 2×，但会把峰值 RSS 从 60.75 GB 推到约 120 GB，因此被否决（DECISIONS §162）。

WeMM-Video-35BA3B 使用同一条硬性 **RAM 80% 上限与默认禁止 swap 策略**：
完整 BF16 权重与推理状态保持 wired，`swap` 保持平稳。131072 上下文下，
GQA/DeltaNet 状态为 ≈5.06 GiB；在 128 GiB 设计点机器上，实测进程 RSS 为
≈73.6 GiB。`--allow-swap` 仍只是调试用退出开关，不是运行策略。

## 长 prompt 与前缀缓存

Agent 会话每轮都重发同一段几千 token 的系统提示。重新 prefill 它**就是**首 token 时延，所以引擎在每个 prompt 结束时把推理状态快照下来，下一个请求开头相同时直接复用。同一个 403 token 的 prompt，跑两次：

| 请求 | 耗时 | 发生了什么 |
| --- | --- | --- |
| 第一次（冷） | 169.4 s | 完整 prefill，然后 `prefix cached: 403 tokens (83 ms)` |
| 第二次（完全相同） | **9.95 s** | `prefix cache hit: 402 of 403 prompt tokens replayed` —— 这 9.95 s 是 16 步 decode |

快照是写进 `--prefix-cache-dir` 的推理状态 **checkpoint**，不是文本缓存：29,798 token 的 prompt 约 0.9 GB KV，读回约 0.3 s，对应的是几个小时的 prefill。淘汰策略刻意不是 LRU：会话的 prompt 每轮都在变长，按时间淘汰会把每轮都还要用的那段短基础提示扔掉。排序依次是"服务过多少次复用、长度、时间"。

## 思考、流式与工具

**请求不带 `reasoning_effort`（或 `thinking` / `reasoning` / `enable_thinking`）字段时默认不思考**：默认档位是「关」，与显式传 `reasoning_effort:"none"` 完全等价。没听说过这个字段的客户端拿到的是答案，而不是一段 32768 token 的思考块。思考深度是请求字段，映射到一个 token 上限，而**引擎自己执行**这个上限：到达上限时引擎把闭合标记同时写进输出和上下文，所以预算用尽的这一轮仍然给答案，而不是返回 `content=""`。

| 档位 | 关 | 低 | 中 | 高 | 超高 | 极致 |
| --- | --- | --- | --- | --- | --- | --- |
| 预算 | 0 | 512 | 2048 | 8192 | 16384 | 32768 |

`reasoning_content` 与 `content` 在流式和非流式两条路径上都分离，且来自同一个判断——checkpoint 自己的推理标记（GLM 与 DeepSeek 是 `<think>`，MiniMax 是 `<mm:think>`，Muse 是 `to=self` / `to=user` 记录），不是写死的字符串。Muse 的记录语法同时决定工具：除 `self`/`user`/`commentary` 之外的接收者会开启工具解析器，框架字节不会进入任何一个字段。工具声明被渲染进各 checkpoint 自己的 `<tools>`/`<tool_call>` 协议，再解析回 OpenAI `tool_calls`；工具调用正在生成时，流被标成 `decode(tools)`，而不是漏进正文。

**流式工具调用在生成过程中就可见**：模型一写出函数名，三个方言就各自用空的 `arguments` 开启调用，随后追加参数增量（chat 是 `delta.tool_calls[].function.arguments`、Responses 是 `response.function_call_arguments.delta`、Messages 是 `input_json_delta`）。增量会继续落在**参数值内部**，因此「一个很长参数」的工具调用（一段 shell 脚本、一个文件正文）是逐段填充的，而不是最后整体出现。增量拼接结果与最终 payload 逐字节一致；私有进度字段 `delta.cwick_tool` 仍发给内置控制台。实测与结算规则见 DECISIONS §58、§59。

## 图像、视频、音乐与语音管线

另外六个 checkpoint 走各自的接口。它们和文本/多模态模型一样是**单模型常驻**：切过去会先释放文本/多模态引擎，切回来再释放它。`--img DIR` / `--videos DIR` / `--music DIR` / `--rt DIR`（或 `CWICK_IMAGE_MODEL` / `CWICK_VIDEO_MODEL` / `CWICK_MUSIC_MODEL` / `CWICK_REALTIME_MODEL`）把它们注册成切换目标，`start.sh` 都传了。另一种管线常驻时访问这些接口会返回 503。

**图像**——`POST /v1/images/generations` 收 JSON prompt，返回 `{"created":…,"data":[{"b64_json":"…"}]}`；`POST /v1/images/edits` 是 `multipart/form-data`，`image` 字段可重复，响应形状相同。`MiniMax-H3-Image` 跑一个 Qwen3-VL 条件器、一个 50 层 DiT 和一个分块 ViT VAE 解码器。两条权重规则要紧：这个 checkpoint 只在约 4 MP 以上才出干净图，所以任何请求都渲染在 2048² 画布上再 Lanczos 缩回请求尺寸（512² 的开销和 2048² 相同）；VAE 必须按 256 px 分块、带重叠与交叉淡入解码，整张一次解会出可见网格。两个响应都带逐阶段的 `cwick` 计时对象，每个阶段发生时都打一行带时间戳的 `[image]` stdout 日志。参数限制（6 步、`guidance_scale: 1`、只支持 `b64_json`）与完整数值对齐在 [docs/IMAGE.zh-CN.md](docs/IMAGE.zh-CN.md)。

**视频**——`POST /v1/videos` 返回 `202` 与任务 `id`；`GET /v1/videos/{id}` 轮询 `status` / `progress` / `phase` / `steps_done` / `steps_total`，`status` 变成 `completed` 后用 `GET /v1/videos/{id}/content` 流式取 mp4。任务收 JSON `prompt`、`size`（`WxH`，每轴 256–2560、32 的倍数）、`seconds`，以及可选 `steps`（1–30；0 保留 30 步调度）、可选 `lora`（布尔值或模型名字符串——`Pika-H3-Flex-Turbo-LoRA` 按 `steps` 选择 2 步草稿、4 步标准或 8 步高清 Ref2VA 文件，`TaoMate-R1` 使用分 bank 的 F32 适配器并把步数固定为 3；BF16 增量走 Metal GEMM 路径；可用 `CWICK_H3V_LORA` 覆盖路径、`CWICK_H3V_LORA_BANK` 给分 bank 适配器选 bank）与 `image`（base64 或 data URL 参考图）。完成的任务回显 `lora`，stdout 输出一行 `PERF`，含各阶段与适配器类型、装载的文件/bank。`MiniMax-H3` **只用 Ref2VA** transformer：参考图折进文本呈现，首帧/尾帧分区既不探测也不接受，`variant` 指定它会得到 HTTP 400。50 层 DiT（hidden 5376、24 个视频 latent）按需打开，占 61.73 GiB，VAE 与文本编码器保持映射；DiT 和视频 VAE 在 Metal 上走 BF16/F32 张量核 GEMM，`CWICK_H3V_GPU=0` 回退 CPU。权重阶段装得下内存上限时 wire 常驻，`cwick:model_resident_bytes` / `cwick:model_wired` 回报决策。DiT 行数随画布近似平方增长，2K 全 30 步要数小时——`steps:2..4` 给出几分钟的验证片段。每个任务的 `cwick` 对象带逐阶段计时（含参考图 VAE 的 `encode_ms`）与 `spatial_corr`、`snr_db`、`suspect_noise`；阶段以 `[video]` 行进 stdout，`cwick:video_*` 进 `/v1/metrics`。完整请求规则见 [docs/SERVER.zh-CN.md](docs/SERVER.zh-CN.md)，实测结论见 `docs/DECISIONS.zh-CN.md` §89–§103。

```sh
# 4 步 256x256 验证片段；机器上有代理时必须带 --noproxy '*'
TOKEN=$(curl -s --noproxy '*' localhost:8001/v1/auth/login \
  -H 'Content-Type: application/json' -d '{"password":"cwick-local"}' \
  | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
JOB=$(curl -s --noproxy '*' -X POST localhost:8001/v1/videos \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"prompt":"镜头缓慢扫过安静街道","size":"256x256","seconds":4,"steps":4}' \
  | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
# 轮询 GET /v1/videos/$JOB 直到 status == completed，然后：
curl -s --noproxy '*' localhost:8001/v1/videos/$JOB/content -o clip.mp4
```

**语音**——`/v1/realtime` 是 WebSocket：16 kHz 的 base64 PCM16 用 `input_audio_buffer.append` 送入，`response.audio.delta` 把 24 kHz PCM 送回。`Sophon-Realtime-32B-Tag` 跑一个 64 层 FP8 thinker（逐行 scale 直接从映射的分片读），接 talker、flow 和 HiFT 声码器；`.pt` 张量由 `rt_torch.c` 就地读取，不做转换。每个 `response.done` 都带 `cwick` 对象，给出全链路拆分（`ear_s`、`prefill_s`、`decode_s`、`talker_s`、`turn_s`、`first_audio_s`、音频 token 数、`pcm_chunks`），同一份数字也进 stdout 和 `/v1/metrics` 的 `cwick:realtime_*`。服务端 VAD 用释放迟滞和 100 ms 短片段门限，所以词内轻声不会断句、咔哒声不会开一轮（`CWICK_RT_VAD_LEGACY=1` 恢复旧的单阈值）。事件、指标、两个已知故障模式见 [docs/REALTIME.zh-CN.md](docs/REALTIME.zh-CN.md)，全链路数字在下面。

## 速度

在这台 M3 Max、128 GiB、`--backend metal`、某个 commit 上测得——不是每个后续改动的重测。条件比数字重要："常驻"是一次回复需要的专家已经 pin 在内存里，"流式"是同一个请求从 SSD 读，同一个二进制上两者差 2×。MiniMax 的两行比其余的新：decode 是 [docs/DECISIONS.zh-CN.md](docs/DECISIONS.zh-CN.md) §27 那轮改动后的默认 21 GiB 缓存，prefill 是 §44 的决策路径改动（1024 token 一块）。

| 模型 | 阶段 | 耗时 | tok/s | 备注 |
| --- | --- | --- | --- | --- |
| GLM-5.3-flash | decode，专家常驻 | 275 ms | **3.63** | 10 token 的回复 |
| GLM-5.3-flash | decode，流式 | 590 ms | 1.69 | 83 GiB 缓存，80 步 |
| GLM-5.3-flash | prefill，403 token 冷启动 | 169 s | 2.4 | 第二次同样请求 9.95 s |
| DeepSeek-V4.1 | decode | 360 ms | 2.78 | 内存重构后的稳态 |
| MiniMax-M3.1 | decode | 677 ms | **1.48** | 23 步，默认 21 GiB 缓存 |
| MiniMax-M3.1 | prefill，550 token 的一次决策 | 95.5 s | **5.8** | 1024 token 一块；512 时是 109.3 s |
| Qwen3.5-9B | decode，整步在 GPU 上 | 49 ms | **20.4** | 32 层装进一个 command buffer（DECISIONS §61）；`CWICK_Q35_GPU=0` 时 7.0 tok/s |
| Qwen3.5-9B | decode，CPU 池 | 139 ms | **7.2** | 17.98 GiB 整份常驻并 wire；31K 上下文时 6.2 tok/s |
| Qwen3.5-9B | prefill，760 token 的 prompt | 10.0 s | **76.2** | 512 位置一块；两段 attention 都是 GEMM |
| Qwen3.5-9B | prefill，7,600 token 的 prompt | 94.8 s | **80.2** | 上下文涨十倍、速率不变 |
| Qwen3.5-9B | prefill，14,060 token 的 prompt | 184 s | **76.2** | 平的：两段 attention 都是 GEMM（DECISIONS §54） |
| Qwen3.5-9B | prefill，30,970 token 的 prompt | 436 s | **71.0** | 30K 处仍有平地的 94%——一块里 attention 2.3 s、投影 4.5 s |
| Qwen3.5-9B | 决策，3 题 / 525 token | 9.44 s | **55.6** | 三次 prefill，无 decode（见 [docs/PERF.zh-CN.md](docs/PERF.zh-CN.md)） |
| Inkling-2-Mini | 文本 prefill，86 token | 3.5–3.7 s | **23.3–24.8** | 全链路流式基准，`max_tokens=64` |
| Inkling-2-Mini | 文本 decode | 106–117 ms/token | **8.5–9.4** | 同一批请求，packed Metal 专家 |
| Inkling-2-Mini | 图像 prefill，126 token（96 图像） | 13.5–14.5 s | **8.7–9.3** | 视觉 + 激活专家按需 BF16 Metal GEMM |
| Inkling-2-Mini | 图像 decode | 110–124 ms/token | **8.1–9.1** | 同一批请求，完整回答 `Corn` |
| Inkling-2-Mini | 文本决策，3 题 / 550 token | 20.92 s | **26.3** | 无 decode |
| Inkling-2-Mini | 图像决策，1 题 / 233 token | 32.81 s | **7.1** | `corn` p=0.999928，无 decode |
| Qwen4-35B-A3B-FP8 | prefill，335-token prompt | 7.1 s | **47.2–48.7** | 512-token 分块 + 真 GEMM + 256 宽反量化 tile；`CWICK_Q4_PF_XGPU=1` 把 routed 波搬成每波一个 Metal 批量，`CWICK_Q4_PF_GPUGEMM=1` 再把稠密投影放上矩阵单元，两者合起来实测 **74.8**（+57%），但都与 pool 路径不逐字节一致，故均保持 opt-in（§169/§170/§171）。长 prompt 也不再塌：预填充注意力是跑在矩阵单元上的 flash-attention 内核（`CWICK_Q4_PF_ATTN_GPU`，默认开，`=0` 回到 CPU 循环；`CWICK_Q4_ATTN_TC=0` 选回早先的标量 GPU 内核），87K token 的提示从 3.1 h 降到 28 min，叠加上面两个开关是 **5.4K 处 81.3 tok/s、16.7K 处 79.0**（§174 修掉了桥为一个内核根本不读的 537 MB 缓冲在每个 dispatch 上付 54 ms 的问题；§175 去掉了头维度拆分——32 个累加器从来不是寄存器溢出，是累加器数组被一处没展开的循环下沉到线程内存——87K 每层注意力 255 → 146 ms；§176 把 routed 专家按组交给矩阵单元，每层权重只读一遍而不被 16 个 token 各读一次，routed 4.15 → 1.64 ms/token）。**86,408 token 的提示现在预填充 88.1 tok/s**（§173 当时判定的「87K 上 70 不可达」因此作废），5,408 处 97.7、43,208 处 92.7，见 §172/§173/§174/§175/§176 |
| Qwen4-35B-A3B-FP8 | prefill，约 670-token prompt | — | **35.12** | 同一二进制，更长 prompt |
| Qwen4-35B-A3B-FP8 | decode，GPU 单步，800 token | — | **34.34–34.97** | 40 层 + 两类注意力 + MoE + lm_head 全编码进**一个** Metal command buffer、串行 encoder、激活零拷贝；每层 norm 小 buffer 读回成 0 的问题已合并进常驻 `G.buf_normall`（§194），干净实例复测保持（§196）；8000 token 上 33.93 tok/s |
| Qwen4-35B-A3B-FP8 | decode，200 步长跑，CPU 池 | 12.0 s | **16.55–16.89** | 批量 CPU 专家 GEMV + Metal lm_head；串行 GDN/HC/conv 移出调用线程（§159/§165/§168），两个注意力循环也按头切开（§171）；`CWICK_Q4_GPU_STEP=0` 选这条路径 |
| Qwen4-35B-A3B-FP8 | decode，2.9K token 上下文 | — | **14.70** | 同一二进制；按头并行的注意力现在从第一个 token 起就开，§168 之前是 7.46 |
| Qwen4-35B-A3B-FP8 | GPU 下限，一张 token 的全部投影 | — | **16.70 ms** 融合 / **39.24 ms** 按层 | 5.17 GiB @ 309.9 GB/s，忽略依赖；`make q4gpufloor`，仅测量（§167） |
| Qwen4-35B-A3B-FP8 | 单流 1/2/4/8 行 decode | — | **13.00 / 13.19 / 13.02 / 13.04** 聚合 | 同流多行：边际行 74.71 ms、首行 76.90 ms，多加一行就是多跑一整步（§165） |
| Qwen4-35B-A3B-FP8 | 1/2/4/6/8/12 路独立流 decode | — | **3.88 / 7.61 / 14.78 / 21.64 / 25.54 / 24.46** 聚合 | 每路一核、权重全驻留；6 路越过 20 tok/s，各路输出与单流逐字节一致。**仅为评估，数据来自已撤除的临时探针——goal.md §14 要求服务保持单槽**（§166） |

### Qwen4-35B-A3B-FP8 四接口实测

同样的两个附件（`input/sample_1024.png` 与
`output/app3-sample1024-30step-final.mp4`）在 **M3 Max、128 GiB、`--backend metal`**
上分别走四个接口。这些是逐次请求的实测值，不是平均值或目标速率（DECISIONS §150）：

| 接口 | prompt token | 媒体编码 | prefill | decode |
| --- | --- | --- | --- | --- |
| `/v1/chat/completions`（图像+视频） | 4010 | 67.0 s | 6.43 tok/s（624 s） | 4.96 tok/s（58 token） |
| `/v1/chat/completions`（图像） | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s（48 token） |
| `/v1/responses`（图像） | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s（48 token） |
| `/v1/messages`（图像） | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s（48 token） |
| `/v1/systemone`（图像+视频） | 4104 | 67.8 s | 5.76 tok/s（713 s） | 无（只读出） |
| `/v1/systemone`（纯文本） | 708 | — | 8.45 tok/s（84 s） | 无（只读出） |

四个接口都返回 HTTP 200；图像+视频决策回答"是，视频里有人移动"，p=0.9023。上表的 prefill 是带媒体的 prompt，比纯文本 40 tok/s 低，因为图像/视频 token 展开与共用视觉塔都算在请求里。这一轮宿主 wired 内存停在 64.4 GiB、上限 102.4 GiB。

### Muse-Glimmer-1.5-30B-Uncensored 实测

**M3 Max、128 GiB、`--backend metal`** 上的单次完整 API 请求（temperature 0、
单实例常驻、页缓存已热）。decode 行是整步 Metal 路径；`CWICK_MG_GDEC=0` 选 CPU
参考路径，两者只差 f32 累加顺序。

| 路径 | 数字 |
|---|---|
| 服务启动到监听 | ≈13.6 s（引擎 ready ≈12.4 s，residency set 0.48 s） |
| 文本 prefill，177–187 token | 1.70–1.77 s，**101.9–109.8 tok/s** |
| 文本 prefill，692 token | 4.73 s，**146.3 tok/s** |
| 文本 decode，稳态 | 146.9 ms/token，**6.81 tok/s** |
| 图像编码（1024² → 36×36 合并网格，1296 行） | ≈50.6 s，50 层 ViT |
| 图像 prompt prefill（1464 token） | 10.13 s，144.5 tok/s |
| 图像请求端到端（28 个输出 token） | ≈67.5 s |
| 视频编码（10 s、18 帧、9 组） | ≈37.7 s |
| 视频 prompt prefill（1539 token） | 11.00 s，139.9 tok/s |
| 视频请求端到端（28 个输出 token） | ≈55.0 s |
| systemone 文本决策（279 token） | 一次 2.49 s prefill（≈111.8 tok/s），无 decode |
| 前缀缓存，第二次相同 prompt | 169 token 中回放 168（prefill ≈0.2 s） |

真正决定上限的是 roofline：一个 decode token 读 52 层文本（46.87 GiB）加 LM head
（2.50 GiB）共 53.0 GB，对 ≈400 GB/s 的内存带宽，天花板是 ≈7.5 tok/s。实测
6.81 tok/s 稳定在 ≈361 GB/s——**总线的 90%**，这就是这个尺寸 BF16 checkpoint 的
极限。prefill 则是计算受限：一行权重每 64 token 的 tile 只重读一次，所以
177–187 token 的 prompt 约 105 tok/s，692 token 能到 146。媒体理解（1024² 图像
约 50 s 的 ViT）和 decode 仍占实际时钟的大头。逐相拆分、精度审计（磁盘上 1436
个张量全 BF16、不剪枝、f32 累加）与全部 A/B 开关见
[docs/MUSE.zh-CN.md](docs/MUSE.zh-CN.md)。

### WeMM-Video-35BA3B 实测

以下是在 **M3 Max、128 GiB、`--backend metal`** 上测得的代表性全链路结果。
它们是逐次请求的实测值，不是目标速率，也不是广泛平均值：

| 场景 | 输入 | 完整请求 | prefill | decode | 备注 |
| --- | --- | --- | --- | --- | --- |
| 图像 Chat | 图像；prompt 1054 | 54.70 s | 35.25 s | 12.02 s | `/v1/chat/completions` |
| 图像 Responses | 图像 | 56.33 s | 33.01 s | 12.71 s | `/v1/responses` |
| 图像 System One | 图像 | — | 含媒体 21.30 tok/s | 无 | `person` p=0.999733 |
| 音频 Messages | 音频；prompt 4024 | 198.38 s | 27.72 s | 14.38 s | `/v1/messages` |
| 视频 Chat | 视频；prompt 3276 | 168.85 s | 29.32 s | 12.36 s | `/v1/chat/completions` |
| 混合 Chat | 图像+音频+视频；3 个附件 / 8270 个媒体 token | 374.27 s | 34.43 s | 13.45 s | 有序多模态轮次 |
| 分组 decode | 短探针，200 步 | — | — | **17.04 tok/s** | 200 个 token 与 top-10 ID 完全一致 |
| 固定 prefill | 4004-token 提示词 | — | **55.25 / 58.02 tok/s** | — | top-20 ID 与 logits 逐位一致 |

Qwen4 的 GPU 单步 decode（§194/§196）实测 800 token 上 34.34–34.97 tok/s、
8000 token 上 33.93 tok/s，838 token 的应用侧 prefill 为 105.4 tok/s；三条文本
接口逐字节一致。另一后端上 256-token prefill 分块虽达 46.43 tok/s，但因正确性
被否决，不是当前启用的路径。

六个非文本管线有自己的单位——一张图、一段 mp4、一首歌或一句话，不是 token 速率。都在同一台 M3 Max 上测得：

| 管线 | 阶段 | 耗时 | 备注 |
| --- | --- | --- | --- |
| MiniMax-H3-Image | 图像，2048² 画布，`--backend cpu` | 949.0 s | 文本编码 46.1 + DiT 874.3 + VAE 28.3；512² 开销相同 |
| MiniMax-H3-Image | 图像，2048² 画布，`--backend metal` | **535.6 s** | attention 64.5 → 9.0 s/步；投影仍在 BF16 GEMM 路径 |
| MiniMax-H3-Image | 编辑，1 参考，256²（调试下限） | 515.4 s | 2124 行；2048² 加 3 参考约 40.3 分钟 |
| MiniMax-H3 | 视频，256²，30 步，metal | ≈2126 s | 文本 84 + DiT 60–67 s/步 ×30 + VAE 64；102 帧 / 4.25 s |
| MiniMax-H3 | 视频，256²，4 步，metal | 597 s | DiT 441 s；`steps:2..4` 用于快速验证 |
| MiniMax-H3 | 视频，544×960，30 步，metal | ≈11678 s | DiT 363–409 s/步——行数随画布² 增长 |
| MiniMax-H3 + TaoMate-R1 | 视频，1024²，3 步，metal，`lora:true` | **4669.4 s** | DiT 3146.3 + 视频 VAE 1378.5 + 文本 103.6 + refenc/pack 71；bank=cold，corr 0.929，102 帧；该画布下 DiT 预算约为 30 步的 1/10 |
| MiniMax-H3 + Pika | 视频，1024²，4 步，metal，`lora:"Pika-H3-Flex-Turbo-LoRA"` | **5734.8 s** | DiT 4173.8 + 视频 VAE 1449.5 + 文本 97.7；corr 0.918，WeMM 回评 98/100（客观三问口径不变） |
| MiniMax-H3 + Pika | 视频，1024²，4 步，改进提示词，metal | **5955.6 s** | DiT 4361.3 + 视频 VAE 1481.7；同一口径回评 99/100，诊断为推近时发丝粘连、五官轻微错位 |
| MiniMax-H3 + Pika | 视频，1024²，2 步草稿，metal | **3282.2 s** | DiT 1811.3 + 视频 VAE 1358.8；`corr=0.197`、条纹噪声、回评 3/100——2 步档不满足 95 分门槛 |
| MiniMax-Music3 | 生成，1 s，2 步，metal | 28.60 s | load 4.45 + global LM 12.72 + depth 6.51 + flow 2.33 + vocoder 2.57 |
| MiniMax-Music3 | 生成，1 s，2 步，紧凑词表头 + QKV 合并 | **25.63 s** | load 4.18 + global LM 9.90 + depth 6.62 + flow 2.39 + vocoder 2.50；同 seed 的 WAV 与全词表头/独立 QKV 的 A/B 逐字节一致 |
| MiniMax-Music3 | `POST /v1/generate`，文本→音乐冷切换 | 54.60 s | 同一 1 s / 2 步冒烟任务走 HTTP；global LM 30.71 + depth 16.81 |
| MiniMax-Music3 | 翻唱，1 s，2 步，metal | 29.73 s | 增加 1.91 s 参考编码；源音频相关度 0.9858，无削波 |
| MiniMax-Music3 | 参考编码，6 s WAV | 11.74 s | 44.1 kHz 下 517 个 latent 帧 |
| YuE2-3B | `/v1/generate`，10 s 纯音乐，32 步，metal | **110.70 s** | load 3.54 + semantic 18.06 + NAR 90.47 + VAE 2.17；精确 480,000 采样；App5/WeMM **100 分** |
| YuE2-3B | `/v1/generate`，10 s 纯音乐，FP32 Accelerate attention | **57.56 s** | semantic 17.67 + NAR 37.95 + VAE 1.94；削波样本 0；WeMM **100 分** |
| YuE2-3B | `/v1/generate`，180 s 纯音乐，发布协议 chunk 公式 | **1479.73 s** | semantic 443.94 + NAR 1001.54 + VAE 34.23；精确 8,640,000 采样；WeMM **68 分**，因噪声/削波/低中频遮蔽未通过 |
| YuE2-3B | `/v1/generate`，180 s 纯音乐，干净低 crest 条件 | **1474.21 s** | semantic 429.99 + NAR 1010.79 + VAE 33.42；峰值 -0.575 dBFS、削波 0；WeMM **100 分** |
| YuE2-3B | `/v1/generate`，10 s 带人声，32 步，metal | **121.34 s** | load 3.47 + semantic 10.29 + NAR 108.94 + VAE 2.11；5 小节 ABC；WeMM **99 分**，人声存在 0.9994，PCM 满幅采样 0 |
| ACE-Music-V1-Flash | `/v1/generate`，请求 180 s 带人声（实际输出 164.8 s），50 步，seed 20260101 | **991.94 s** | 规划 15.18 + 全局 LM 204.98（4120/4500 token，提前 EOS）+ 编码 1.78 + DiT flow 611.09（6 窗口 × 50 步）+ 解码器 174.07 + WAV 0.02；48 kHz 立体声、削波 0；WeMM **99 分**（人声存在 0.9998） |
| Sophon-Realtime-32B-Tag | 耳，8.73 s 音频 | 0.17 s | ≈52× 实时，55 个音频 embedding |
| Sophon-Realtime-32B-Tag | 第 1 轮，冷 | 18.54 s | prefill 8.16 + decode 9.40，首音频 12.96 s，语音 4.08 s |
| Sophon-Realtime-32B-Tag | 第 2 轮，热 | **13.22 s** | prefill 2.83 s（复用静态提示），首音频 7.67 s |

Music3 的数字是 1 秒、2 步的全链路冒烟基准，用于阶段记账，不是质量设置；正式请求默认 20 秒、30 步。ACE 默认 50 步 flow，全链路数字经 App5 连同源音频描述与 WeMM 质量门禁一起测量。验收的 ACE 运行按回评建议修改描述后由 98 分升到 **99** 分，请求 180 s、实际输出 164.8 s（LM 在 4120/4500 token 提前 EOS；生成 991.94 s）；首版描述生成完整 180.000 s、耗时 1126.06 s、得分 98。语音数字是一句 8.73 s 音频的墙钟时间；decode 与 talker 合成重叠，扣掉 `talker_s` 后纯解码约 4 tok/s，prefill 约 22 tok/s。完整逐阶段表在 [docs/REALTIME.zh-CN.md](docs/REALTIME.zh-CN.md)、[docs/IMAGE.zh-CN.md](docs/IMAGE.zh-CN.md) 和 [docs/PERF.zh-CN.md](docs/PERF.zh-CN.md)（视频 Metal A/B）。

### 什么决定了 token 速率

这几个文本速率差得远，原因只有一个：每步要搬的字节数不同。测法与上表相同：

| 模型 | 最好 decode | 每步字节 | 天花板由什么决定 |
| --- | --- | --- | --- |
| GLM-5.3-flash | 3.63 tok/s | 每步约 8.06 GiB 专家 | 专家库装不进 RAM |
| DeepSeek-V4.1 | 2.78 tok/s | 约 18 GB，大多是 bf16 稠密 | 专家 fp4 GEMV 实测 58.5 GB/s |
| MiniMax-M3.1 | 1.48 tok/s | 约 5 GiB 未命中 | 同 shard 读天花板；缓存超过 30 GiB 会喂给压缩器 |
| Qwen3.5-9B | 20.0 tok/s | ~16.5 GB，全部常驻 | GPU 到内存的通路：实测 368 GB/s 中的 341（§61） |
| Inkling-2-Mini | 9.4 tok/s | 从 18.19 GiB 常驻 arena 读取选中的打包专家 | 专家带宽 + 逐层主机同步 |
| Qwen4-35B-A3B-FP8 | 16.55 tok/s | 40 层 × 8/256 FP8 专家 + HC/PLE 串行工作 | 批量 CPU GEMV；Metal 专家 GEMV 实测打平，不是收益（§151）；剩下的时间在一个线程上，不在传输上（§168）；routed GEMV 97.8% 在内核里、每个权重约 2 条指令，所以逐字节一致的路面约 59 ms/token（§171） |

限制是算术，不是少了一个优化：MoE 一步要搬 20–30 GB，CPU 集群最高读 123 GB/s，而引擎一次权重读取只产出一个 token（完整推导在 [docs/PERF.zh-CN.md](docs/PERF.zh-CN.md)）。稠密模型恰好是这套推理失效的地方——16.5 GB 走 GPU 的 368 GB/s 就是每步 45 ms，它现在跑的正是这个数。同一条闭环在别处已经拿到的是 prefill 这一侧——MiniMax 上 550 token 95.5 s（5.8 tok/s），一个三问决策共享前缀后 102 s 而不是 214 s。稠密模型剩下的只有一个杠杆：一次权重读取产出多个 token。

这个杠杆已经做出来并量过了，而且目前还不划算。`CWICK_Q35_VERIFY=k` 让 k 个连续位置走同一趟
权重 pass，`CWICK_Q35_GPU_CHECK=1` 发现它的每一行都与「同一条 GPU 路径逐行跑」逐位相同——递推
状态在 k+1 个槽里滚动，所以保留被接受的前缀只是一次 `memmove`。代价原本是 k = 8 时每多一行
6.4 ms，现在是 4.9（81.8 ms 对 47.4）：把这个内核逐项摘掉来量，才看出边际行是激活经 threadgroup
内存的流量而不是算术——65.8 ms 的一趟里全部乘法加在一起只占 1.8 ms——而让激活直接从 device
内存读，就去掉了暂存和它的两个 barrier。手上唯一不读权重的草稿器——拿末尾 2–6 个 token 去
上下文里找上一次出现并顺着抄——每趟只拿回 1.08 到 1.24 个 token，端到端比不投机还慢。盘上那个
学出来的头现在是真的绑上并量过了，不再只是定价：每个草稿 token 要 2.52 GB，因为它共用 2.03 GB
的词表投影（7.0 ms，换成候选切片约 1.7 ms），而它深度 1 的正确率是 35.6%、深度 2 是 12.5%、
深度 3 是 0%——所以 `CWICK_Q35_SPEC` 的每种形状都比一步一行慢（20.19 对 20.74 tok/s），默认关闭。
挡住 40 的已经不再是草稿的价钱，而是一趟权重 pass 能产出几个 token：40 需要 2.08 个，这个草稿器
的上限是 1.40，而这个上限是权重的属性。每一部分与推导都在
[docs/DECISIONS.zh-CN.md](docs/DECISIONS.zh-CN.md) §62 到 §65。

## 验证

Beta，且变化很快。每个改动都先在这台机器上量过才留下，输掉的那些写在 [docs/DECISIONS.zh-CN.md](docs/DECISIONS.zh-CN.md) 里——包括那些看起来显而易见的。

```sh
make test        # 回归套件：引擎、采样、前缀缓存、服务端、web UI、应用、媒体、语音
make bench       # 不加载 checkpoint 也能测内核
make h3vgpuprobe # Metal GEMM/attention 数值探针，无需 checkpoint
make h3vmuxprobe # mp4 容器检查：avcC、ctts、stss
make wemmprobe   # WeMM checkpoint 前向探针：top-20 logits 与可选 decode
make wemmmediaprobe # WeMM 视觉/音频 embedding，可导出参考对照数据
make musicprobe  # Music3 checkpoint/open/generate/encoder/vocoder 探针
```

正确性是锚定的，不靠肉眼：固定 prompt 必须产出固定的 top-1 token id 与 logit；内核改动与参考实现互检（fp8 分块 GEMM 实测 8.3e-6，FP4 分组核与单行核逐位相同）。Inkling 的固定算术请求返回 `4`，三种图像接口均返回 `Corn`，图像 System One 以 0.999928 返回 `corn`。

WeMM 的固定锚点包括：文本 top-1/top-10 token 与 PyTorch 对比、视觉 embedding
相关度 ≈0.9999、音频 embedding 相关度 ≈0.9994。bicubic resize 锚点要求像素
逐位一致。混合 System One 的音频选择锚点以 p=0.954579 返回 `no`；热切换检查
确认重载 WeMM 前已释放上一个常驻模型的内存。这些是回归锚点，不代表完整的
全模型等价性证明。

Qwen4 的贪心锚点保持发布原样的 FP8 权重：router 保持原始 BF16（§149），prefill GEMM
与 256-token 分块和批量 GEMV 路径逐字节一致（§158/§162），修好的 FP8 批量桥与
DeepSeek 的 `stride == k` 路径数值等价（§153）。四个接口各用同一组图像+视频附件跑过，
都返回连贯文本（§150）。

Music3 的 condition encoder、DiT 与 vocoder 均和独立 PyTorch/MPS 参考互检；修复后的 Flow-VAE encoder 最大绝对误差 `5.51e-5`、相关度 `0.9999999999945`，encoder→decoder 直连重建波形相关度 `0.9998`，参考 latent 翻唱冒烟测试与源音频相关度 `0.9858` 且无削波。`cwick doctor` 会读一遍每个常驻字节加一段专家库抽样，所以坏分片在请求之前就被发现；`/v1/metrics` 发布的就是日志里打的同一份状态。

## 详细文档

深度文档都在 `docs/` 下，每一篇的第一行都可以在
[English](docs/ARCHITECTURE.md) 与[简体中文](docs/ARCHITECTURE.zh-CN.md)之间切换：

- [运行时架构与组件地图](docs/ARCHITECTURE.zh-CN.md)
- [有界内存流式与存储分层](docs/STORAGE.zh-CN.md)
- [图像接口、画布规则与实测管线](docs/IMAGE.zh-CN.md)
- [Realtime 语音与全链路实测](docs/REALTIME.zh-CN.md)
- [逐相实测性能](docs/PERF.zh-CN.md)
- [决策记录：试过什么、否决了什么、为什么](docs/DECISIONS.zh-CN.md)
- [OpenAI 兼容服务端参考](docs/SERVER.zh-CN.md)——API、认证、应用、存储
- [DeepSeek 后端](docs/DEEPSEEK-PORT.zh-CN.md)
- [NemoChonk-Nano-95B-A7B 适配与实测](docs/NEMOCHONK.zh-CN.md)
- [Muse-Glimmer-1.5-30B 适配、流式规则与实测](docs/MUSE.zh-CN.md)
- [精度与各 checkpoint 的量化](docs/PRECISION.zh-CN.md)
- [验证套件](tests/test_cwick.c)

## FAQ

- **头几个 token 慢，日志里命中率很低。** 新进程的专家 arena 是空的；`--warmup 32` 可以在开端口前先把它付掉（本机构建上 1013 → 590 ms/step，17% → 68% 命中）。
- **每轮都在重新 prefill 同一段 prompt。** 说明没复用上：确认 `--prefix-cache-dir` 开着，并且 prompt 真的从同样的 token 开始（系统提示或时间戳变了，前缀就断了）。
- **`swap` 一直涨、机器发烫。** 有别的东西占了内存：把 `--mem-fraction` 调小，或设 `--max-memory`。不要在台 Mac 上跑两个 cwick 进程，即使 `CWICK_ALLOW_MULTI=1`——它们会互相把页挤出去，两边都慢 2–3 倍。
- **请求返回 503 带 `Retry-After`。** 正在换模型或正在关闭。按 header 里的时间重试；排队不是错误，最终会被服务。
- **Metal 打了一行警告，输出一样但更慢。** 没找到可用的 GPU，cwick 宁可回退到 CPU GEMV，也不让一次生成失败。`--backend cpu` 是同样的事，只是故意的。
- **`doctor` 要跑好几分钟。** 它会读完整段常驻 spine 并抽样专家库；`--deep` 则是全读而不是抽样。

## 目录结构

```text
cwick/
├── cwick              构建出的二进制
├── src/               引擎本体——C11，无第三方代码
│   ├── main.c         CLI：setup | run | serve | doctor，以及参数解析
│   ├── server.c       HTTP、SSE、队列、鉴权、指标、应用存储路由
│   ├── engine.c       请求 → 渲染 prompt → prefill/decode → 流式输出
│   ├── spine.c        常驻权重、内存计划、专家 pin 缓存
│   ├── stream.c       F_NOCACHE SSD 流式、淘汰、预取
│   ├── attention.c    MLA / GQA / DeltaNet 内核（NEON）
│   ├── moe.c          路由与专家 GEMV/GEMM
│   ├── ds_*.c         DeepSeek-V4.1 后端：FP4 专家、FP8 attention
│   ├── q35_*.c        Qwen3.5 后端：Gated DeltaNet + 门控 GQA，稠密 BF16
│   ├── mm_*.c         MiniMax-M3.1 后端：NVFP4 专家、bf16 GQA
│   ├── ik_*.c         Inkling-2-Mini 后端：循环 MoE、打包专家、视觉塔
│   ├── q4_*.c/.h      Qwen4-35B-A3B-FP8：GDN+全注意力、FP8 MoE、HC、PLE、layer-major prefill
│   ├── wemm_*.c/.h    WeMM-Video-35BA3B：Qwen3.5-MoE、prompt/媒体、ViT、Whisper+Q-Former
│   ├── wemm_decode.m  原生 ImageIO / AVFoundation / VideoToolbox / AudioToolbox 解码
│   ├── nc_*.c/.h      NemoChonk-Nano-95B-A7B：NEON 上的 MXFP4 专家、分块 prefill、视觉、Tekken
│   ├── mg_*.c/.h      Muse-Glimmer-1.5-30B：稠密 BF16 解码器、ViT-G/14、to=ROLE prompt、
│   │                  整步 Metal decode（kernel 在 q35_shader.c）
│   ├── h3*.c/.m       MiniMax-H3-Image：条件器、DiT、分块 VAE
│   ├── h3v*.c/.m      MiniMax-H3 视频：Ref2VA DiT、时间/空间分块 VAE、mp4
│   ├── music.c        MiniMax-Music3：global/depth LM、flow DiT、Flow-VAE
│   ├── yue2*.c/.m     YuE2-3B：tokenizer/sampler、MoT AR/NAR、flow matching、Oobleck VAE
│   ├── ace_lm.c       ACE-Music-V1-Flash：循环 Qwen3.5-2B prompt、plan/music 阶段与采样
│   ├── ace_dit.c      ACE-Music-V1-Flash：文本塔、音频/refiner 塔、flow 求解器
│   ├── ace_decoder.c  ACE-Music-V1-Flash：折叠卷积 decoder 与逆 STFT
│   ├── rt_*.c         语音：.pt 读取、音频塔、thinker、talker、flow、HiFT、VAD
│   ├── ws.c           /v1/realtime 的 WebSocket 传输
│   ├── metal*.c/.m    Metal 内核与零拷贝 arena
│   ├── pfx.c          磁盘上的前缀缓存快照
│   ├── jev.c          决策端点：逐模型 prompt 语法、字母读出、请求内共享前缀
│   ├── hub.c          模型库的下载任务与目录检索
│   ├── store.c        每个应用一个 sqlite
│   └── webui*.c       控制台，构建时嵌入
├── web/               控制台源码：index.html、app.js、app.css、login.html
├── apps/              五个 H5 应用与 manifest.json（井字棋、卡丁车、图像、TeachMe、音乐）
├── models/            在线下载的权重（.gitignore）
├── docs/              架构、存储、性能、决策、服务端、精度、图像、视频、语音、
│                      NemoChonk、Muse-Glimmer（中英各一份）
├── tests/             test_cwick.c——回归套件
├── tools/             独立的 C 探针：内核、分层测试、模型运行器
├── start.sh           推荐入口（前缀缓存 + web + 局域网 + 密码）
└── download_model.sh  可断点续传的 checkpoint 下载
```

## 许可证

MIT + NO CLAUDE（MITNC-1.0），见 [LICENSE](LICENSE)。对除 Anthropic, PBC 及其关联方以外的所有人给予 MIT 式宽松许可（SPDX：`LicenseRef-MITNC-1.0`）。
