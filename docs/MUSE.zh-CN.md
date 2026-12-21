# Muse-Glimmer-1.5-30B-Uncensored 适配状态

<p align="center"><a href="MUSE.md">English</a> · <a href="MUSE.zh-CN.md">简体中文</a></p>

> 本文记录当前实现的事实与实测数字，不把未验证的结论写成已完成。
> 模型目录：`models/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`。

## 模型结构

稠密 30B 多模态 checkpoint：52 层文本解码器（hidden 6656，32 个 query head、
2 个 KV head、head_dim 128）加 50 层 ViT-G/14 感知编码器（hidden 1536、16 个
head、14px patch、时间维成对 2 帧、2×2 pixel shuffle）。文本层每四层中三层使用
2048 token 滑动窗口，第四层为关闭旋转（NoPE）的全注意力层，1M 位置表由它承载。
Q/K 逐 head 做 RMSNorm，随后 Q 再乘 3.87；注意力输出由
`sigmoid(gate_proj(x))` 门控；解码器 norm 为中心化形式（`x * (1 + w)`）；最终
logits 在 20 处做 tanh softcap。

图像与视频最终变成 `to=ROLE` 记录模板中 `<|patch|>` / `<|video|>` 占位符位置的
行向量。图像展开为 `<|image_start|>` + 每个合并 patch 一个 `<|patch|>` +
`<|image_end|>`；视频展开为 `<|vid_start|>`，每个时间组 `Time: X.Xs` +
`<|video|>`×N + 分隔符，最后 `<|vid_end|>`。

## 实现

| 文件 | 职责 |
|---|---|
| `src/mg_model.c` | BF16 加载、从 `config.json` 读几何参数、稠密解码器 prefill（分块，CPU/GPU MMA）与单 token decode、整步 Metal decode（`mg_gdec`）、仅 KV 的前缀快照（kind 5） |
| `src/q35_shader.c` | 11 个 Muse Metal kernel：`mg_gemv`、`mg_norm`、`mg_cnorm_res`、`mg_qk`、`mg_kv_store`、`mg_scores`、`mg_softmax`、`mg_av`、`mg_combine_gate`、`mg_silu_mul`、`mg_softcap` |
| `src/q35_gpu.m` / `src/q35_gpu.h` | 共享 `q35m` 运行时上按需编译 Muse pipeline、`q35m_mg_*` encode 接口、buffer 借用与 residency |
| `src/mg_vision.c` | Lanczos 缩放、smart patch 网格、ViT（窗口/全注意力、轴向 RoPE、学习位置表、pixel shuffle）、6144→4096→6656 adapter |
| `src/mg_prompt.c` | 把 checkpoint 的 Jinja 模板移植为 C：system 块（身份、知识截止、推理强度、接收者）、`to=self` 推理记录、`to=NAME` 工具记录与 `<atem:function_calls>`、媒体提取 |
| `src/mg_engine.c` | 媒体计划（每个附件的 token 序列 + embedding 行映射）、prefill/decode 循环、写入训练格式 `to=user` 记录的思考预算、回合间清理过期计划 |

配套改动：tokenizer 增加 Llama-3 预分词（大小写感知的词块与缩写；`It's` 是一个
块而不是两个），`tools.c` 增加 `<atem:...>` 工具方言，server 增加 Muse 记录切分
器，使推理、正文与工具调用分开且不泄漏框架标记（见
[流式输出](#流式输出记录语法与增量边界)）。`cwick_f32_to_bf16` 修正为正确的
round-to-nearest-even（旧公式在 tie 以及刚超过 tie 的值上会差 1）；
`tests/test_cwick.c` 加入了精确边界检查。

### 整步 Metal decode

一个 decode token 通过上述 Muse kernel 编码进 `q35m` command buffer 完成全部步骤：
embedding 查表与 norm、所有投影、Q/K RMSNorm 与 RoPE、KV 写入、分块 scores →
softmax → AV 与输出门控、两次中心化 norm 残差、SwiGLU、final norm、LM head 与
tanh softcap。中间激活留在一块 shared arena（context 131072 时 18.0 MiB），只有
logits 向量回传主机。模型 norm 权重（加载时预计算 `1 + w`）与 RoPE 表放在另外
两块 shared buffer。

checkpoint 分片与 KV arena 通过 `q35m_resolve` 借用为零拷贝 Metal buffer；arena
用 `mmap` 分配，每个 K/V 层的起点都页对齐，因此其 buffer 不会与相邻层共享页面。
525 个 buffer 按 `split = 13` 层一个 command buffer 调度（52 层拆成 4 个异步提交
的 command buffer，结尾只等待一次），每个 command buffer 都在驱动资源预算内。
residency set 在引擎打开的 `mg_model_warm_device` 中一次性提交，首个请求的 decode
不再承担这次性的 page table attach 开销。

设备侧借用放在 `cwick_safetensors_make_resident` 完成权重 wire 之后的
`mg_model_open_device` 中：之前的顺序会在 `mlock` 之前逐页串行触碰所有权重页，
使启动等待 SSD 一页一页读入。调整顺序后，分片在 page cache 时实测服务启动到监听
13.6 s（引擎 ready 12.4 s，其中 residency attach 0.48 s）。

`CWICK_MG_GDEC=0` 保留 CPU 对照路径；`CWICK_MG_GDEC_SPLIT` 可调每组的层数（0 表示
单个 command buffer）。GPU 路径与 CPU 参考只在 f32 累加顺序上有差异：固定 158
token 提示词上 top-1 logit 为 19.383875 对 19.371864，top-3 token id 完全一致，
生成文本与修复后的 CPU 路径一致。

### Prefill 加速（GPU attention、半精度激活 GEMM、融合 MLP）

- **GPU prefill attention**（`kernel_cwick_mg_attn`，`metal_shader.c` +
  `cwick_metal_mg_attn` 桥）：flash-attention 风格的标量核，每个 threadgroup
  负责 8 个查询 token × 2 个 query head（同 KV head），128 线程 = 16 单元 × 8 lane，
  每 lane 16 维，8-lane butterfly 求点积，在线 softmax，因果与滑动窗口掩码逐 key
  判定；K/V 是层的 f32 缓存 `[kvh][cap][hd]`，通过 `kap_view_of` 按窗口建立零拷贝
  视图，槽位从 24 扩到 256 以容纳 52 层 × 2 KV head × K/V = 208 个视图。
  `CWICK_MG_ATTN_GPU=0` 回退 CPU 分块路径。数值对拍用 `make mgattnprobe`：
  5 组形状（含 GQA 32Q/2KV、滑动窗口、非零起始位置）与标量参考的
  max|d| = 6.0e-8–8.9e-8，mean|d| ≈ 7e-9，属于 f32 累加顺序差。
- **半精度激活 GEMM**（`kernel_cwick_bf16_gemm_mma_h64` / `_h128`）：激活由主机
  转成 half 再入卡（模型的线性输出均按 bf16 舍入，bf16 尾数是 half 的子集，
  在 half 指数范围内转换无损），激活 tile 用 16 字节向量加载，累加器直接
  `simdgroup_store` 写回输出（输出按 64 行补齐，故行数非 64 倍数也无需暂存）。
  形状选择：`n % 128 == 0 且 n >= 8192` 用 64×128（256 线程），否则 64×64
  （128 线程）。探针对拍与旧内核输出逐位相同（d = 0.0e+00），在 Muse 各投影形状上
  单 GEMM 快 8–25%。
- **精度审计（2026-12-21）**：没有降低精度。① 磁盘权重 12 个分片共 1436 个张量，
  dtype 全部是 `BF16`（55.46 GiB ≈ 59.55 GB，约 29.77B 参数），无 FP8/FP4/INT8 量化、
  无剪枝；`mg_spec_fill` 置 `CWICK_QUANT_BF16`，`mg_w` 直接映射原张量，不做任何
  加载期转换（仅把 centred norm 的 `1 + w` 与 RoPE 表预计算为 f32）。② 运行期语义与
  BF16 参考一致：权重 bf16、每个线性/归一化输出按 bf16 舍入、f32 累加（CPU
  `cblas_sgemm`、GPU 指针均 f32 累加）、attention/softmax/KV 缓存全 f32、logits
  f32 后做 softcap；decode 端 `mg_gemv` 把 bf16 权重解码为 f32 并以 f32 FMA 累加，
  出口按 bf16 舍入。③ 唯一涉及低指数的位置是 half 激活 GEMM：half 有 11 位有效数字
  （≥ bf16 的 8 位），但指数只有 5 位。对真实权重抽样核对（`lm_head` 4M、layer 0
  `mlp.down/gate` 各 2M 个值）：99.9927% / 99.926% / 99.933% 的值往返逐位无损，
  失配值全部落在 `|w| < 7.6e-6` 的 half 次正规区，最大绝对误差 2.98e-8，无 Inf/NaN；
  与 f32 累加顺序差同量级。`mgmmprobe3` 对拍 h64/h128 与旧内核输出 `d = 0.0e+00`
  （逐位相同），`mgattnprobe` 对拍 max|d| = 6.0e-8–8.9e-8。全模型 A/B（同输入
  关/开映射与 GPU 路径）生成文本一致（`SAME: True`）。
- **主机 scratch 零拷贝 + GPU 舍入**：`q / kg / vg / gate / mlp_g / mlp_u / mlp_d`
  改为 4096 字节对齐分配并一次性注册为 no-copy Metal buffer（`cwick_metal_mg_out_register`），
  GEMM 直接写入主机数组，省掉每条投影的 staging `memcpy`；BF16 舍入改为同一
  command buffer 里的 `kernel_cwick_mg_bfround` dispatch（与主机 `mg_round_bf`
  同公式）。`CWICK_MG_OUT_MAP=0` 关闭注册映射（回退 staging 拷贝）。
- **融合 MLP**（`cwick_metal_mg_mlp`）：一层 MLP 的 gate GEMM → up GEMM →
  SwiGLU（`kernel_cwick_mg_silumul`，输出直接是 half 激活）→ down GEMM → BF16
  舍入合并进一个 command buffer，中间结果不回主机。文本 ~180 token 请求的 MLP
  阶段因此从约 1.32 s 降到 1.12–1.18 s，SwiGLU 主机耗时（约 120 ms）消失。
  `CWICK_MG_GPU_GEMM=0` 关闭融合 MLP 与 q/k/v/gate、gate/up 的批处理。
- A/B 开关汇总：`CWICK_MG_ATTN_GPU=0`（CPU attention）、`CWICK_MG_OUT_MAP=0`
  （不映射主机输出）、`CWICK_MG_GPU_GEMM=0`（关闭融合/批处理 GEMM）、
  `CWICK_MG_GPU_MEDIA=0`（视觉块走 CPU）、`CWICK_MG_GPU=0`（全部投影 CPU）、
  `CWICK_MG_PROF=1`（`muse-prof` 阶段拆分）。

## 流式输出：记录语法与增量边界

checkpoint 自己写 `to=ROLE` 记录，所以 `muse_stream_segment`（`src/server.c`）按
记录头分类，而不是找固定的 `<think>` 标记：`to=self` 是 `reasoning_content`，
`to=user` 与 `to=commentary` 是 `content`，其他接收者交给工具解析器，
`<|eom|>` / `<|eot|>` / 下一个 `<|start|>` 只是框架、绝不上线。

有两条错了不报错的边界规则：

- **一个 delta 不会停在半个字符上。** 解码是逐 token 追加字节，而 byte-level BPE
  会把一个汉字拆进两个 token，于是 delta 可能只包含三字节字符的头一两个字节。
  每个 delta 都要序列化成 JSON，而写出器会把非法字节换成 U+FFFD，客户端把
  delta 拼起来时就会在原字符位置显示 `◆`（控制台里那条 P-256 回答正是如此：
  `标准的◆◆圆曲线`、`2¹⁹²` 变成 `2⒈00²`）。因此切分器把不完整的 UTF-8 尾巴
  （最多三字节）留到下一个 delta——通用切分器和 Inkling 切分器本来就是这条规则，
  Muse 之前漏了。`test_muse_stream_split` 以 0/1/2/3/7 字节步长驱动切分器，断言
  每一段自己都是合法 UTF-8；去掉这段扣留后，1/2/3/7 步长的用例全部失败。
- **前导的闭合记录是框架，不是正文。** 关闭思考（预算 0）时引擎会在答案前写入
  训练格式的闭合记录 `<|eom|><|start|>assistant to=user<|message|>`，于是回合从
  记录边界开始而不是从 header 开始。切分器若把这个 `<|eom|>` 当作不完整 header，
  就会把整段答案扣到 final：实测一个 56 token 的回答只发出**一个** delta，首字节
  出现在请求后 12.8 s（等于整段生成时间）。现在切分器在找 header 前先跳过前导
  `<|eom|>`（遇到前导 `<|eot|>` 则结束），首 token 降到 1.62 s，同一答案分成
  65 个 delta。`test_muse_stream_split` 同时钉住分类结果与"答案在 final 之前就已
  发出"。

### 流式验证（2026-12-21）

`--backend metal`、temperature 0、单实例常驻 Muse。"delta 数"统计 content（或
text）帧；每个载荷都用严格 UTF-8 解码器校验并扫描 U+FFFD。

| 场景 | delta 数 | 首 delta | 非法 / U+FFFD |
|---|---|---|---|
| chat，关闭思考，71 token 回答 | 65 | 1.62 s | 0 |
| chat，思考中档 | 每 token 一个 | 2.74 s | 0 |
| messages，`thinking.budget_tokens=128` | 30 个 text delta | — | 0 |
| messages，`input/sample_1024.png`（1296 个视觉行，编码 50.6 s） | 59 | 总耗时 71.6 s | 0 |

图像用例返回"一位长着棕色卷发的年轻女性微笑着看向镜头……主要颜色有米色、棕色和
银白色。"，没有替换字符，说明修复同时覆盖文本与图像链路（视觉行本身未改）。

## 内存

`mg_engine_open` 先算 KV 与 scratch，再由内存规划器判断 55.46 GiB 权重加状态是否
落在 80% 主机上限内。在 128 GiB 参考机上成立，因此把分片全部触入并 wire（不压缩、
不启用 swap）；context 131072 下 KV arena 是 13.0 GiB 的 f32 `mmap`。wire 之后
`mg_model_open_device` 借用权重与 KV 层，`mg_model_warm_device` 提交含 525 个
allocation、65.0 GiB 的 residency set。所有 prefill 块（文本或视觉）都走 GPU MMA
prefill 内核；视觉块在默认开启前用已知图片做过正确性验证（`CWICK_MG_GPU_MEDIA=0`
是 CPU 对照臂）。

## 实测（`--backend metal`，完整 API 请求，128 GiB 主机）

| 链路 | 数字 |
|---|---|
| 服务启动到监听 | ≈13.6 s（引擎 ready ≈12.4 s，residency set 0.48 s；page cache 已热） |
| 文本 chat prefill，177–187 token 提示词 | 1.70–1.77 s，101.9–109.8 tok/s（优化前 2.2–2.3 s，73–77 tok/s） |
| 文本 chat prefill，692 token 提示词 | 4.73 s，146.3 tok/s（优化前 734 token 8.78 s，83.6 tok/s） |
| 文本 decode 稳态 | 146.9 ms/token，6.81 tok/s（本次复测 6.66–6.85，未改动 decode 路径） |
| 文本 decode 完整 API 请求 | 24 token 5.88 tok/s；32 token 6.08；91 token 6.51（前 7 步约 0.5 s 预热爬升） |
| 图像编码（1024×1024 → 36×36 合并网格，1296 行） | ≈50.2–51.0 s，50 层 ViT |
| 图像提示词 prefill（1464 token，1024+440 分块） | 10.13 s，144.5 tok/s（优化前 20.5 s，≈70.8 tok/s） |
| 视频编码（10 s，18 帧，9 组，1296 行） | ≈37.7 s |
| 视频提示词 prefill（1539 token，1024+515 分块） | 11.00 s，139.9 tok/s（优化前 21.7 s，≈70.7 tok/s） |
| 图像请求端到端（chat，28 token 输出） | ≈67.5 s（优化前 74–77 s） |
| 视频请求端到端（chat，28 token 输出） | ≈55.0 s（优化前 61–63 s） |
| systemone 决策，文本（279 token） | 一次 prefill 2.49 s（≈111.8 tok/s），不 decode |
| 前缀缓存，重复同一提示词 | 169 token 中复用 168，prefill ≈0.2 s |

### 性能上限

一个文本 decode token 要读一遍 52 层文本权重（46.87 GiB）与 LM head
（2.50 GiB）：共 49.37 GiB = 53.0 GB；embedding 只查一行 13 KiB，视觉塔空闲。
M3 Max 内存带宽约 400 GB/s，因此这条读取路径的天花板约 7.5 tok/s。实测
6.81 tok/s 对应 ≈361 GB/s，为总线的 90%，已经是该尺寸 BF16 checkpoint 的
roofline 上限。BF16 下要 20 tok/s 需要 ≈1.06 TB/s（或约 14 GiB INT4 权重），
这与质量铁律冲突。旧版按子层提交实测 2.6–4.0 tok/s；整步调度在不改变精度的前提
下补上了这段差距。

prefill 是计算受限而非带宽受限：Muse 每个文本层 5 个 GEMM（q/k/v/gate、o、
gate/up、down），BF16 MMA 探针在 64×64 / 64×128 贴片上实测 8–10 TFLOPS。prefill
吞吐随块长度上升，因为每块权重只随 64 行 tile 重读一次：177–187 token 的 chat
提示词（3 个 M tile）实测 101.9–109.8 tok/s，692 token（11 个 tile）146.3 tok/s，
1464/1539 token 的媒体提示词（1024+尾块）139.9–144.5 tok/s。视觉塔编码（约
37.7 s 视频 / 50 s 图像）与 decode 仍是墙钟主项；decode 20 tok/s 在该 BF16
checkpoint 上物理不可达，已验证的 prefill 100 tok/s 目标已达成。

四个接口均支持文本、图像、视频：`/v1/chat/completions`、`/v1/responses`、
`/v1/messages`、`/v1/systemone`。同一服务上还验证了通过
`POST /v1/models/switch` 切入切出该模型。

## 四接口实测（2026-12-21）

完整 API 请求，`--backend metal`，temperature 0。媒体为
`input/sample_1024.png`（1024²）与 `input/pelican-cycling-10s.mp4`（10 秒）。
每条均 HTTP 200，媒体理解正确（短文本 chat 使用 `input/sample_pelican_biking.txt`
的提示词）。

| 接口 | 文本 | 图像 | 视频 |
|---|---|---|---|
| chat/completions | 169 token 提示词，prefill 72.6–76.8 tok/s，24 token decode 5.88 tok/s（稳态 6.81），输出"已在 `output` 目录下创建单文件 H5 页面" | 通过 `image_url` 传入 PNG，识别米色礼服女子 | "一只白鹳在骑自行车。"，1532 prompt / 15 output |
| messages | 正确续写，16 token | 1457 token，"图中是一个穿着米色露胸连衣裙、微笑看向镜头的长发女子。" | "一只白鹳在骑自行车。"，1532 / 15 |
| responses | 正确续写，16 token，161 prompt token | 1457 token，28 token，回答与 messages 一致 | "一只白鹳在骑自行车。"，1532 / 15 |
| systemone | 返回 noul 判断 | subject=woman，p=0.772 | noul=0.978（动物在骑自行车），1603 prompt token |

把文本提示连同图像与视频放进同一请求（2836 prompt token）产出了一份连贯的
鹈鹕骑车 H5 游戏说明。思考模式（`reasoning_effort=high`）在 `thinking` decode
阶段产出 399 个推理 token 后才写回答记录，阶段汇总与每步 tok/s 均有日志。
前缀缓存重放把重复媒体请求的墙钟从约 100 s 降到约 49 s。由于上述 roofline
限制，decode 20 tok/s 目标在该 checkpoint 上未达；prefill 目标在该 checkpoint
上从 50 tok/s 提到 100 tok/s 并已在下列复测中达成。

### 四接口复测（2026-12-21 晚，prefill 优化后）

清空前缀缓存目录后重跑（`--backend metal --jev`，temperature 0，
每条要求的文本带唯一编号以避开前缀命中；媒体同上）：

| 接口 | 文本 | 图像 | 视频 |
|---|---|---|---|
| chat/completions | 177 token 提示词，"已在 `output` 目录下创建单 H5 页面"（24 token decode，总墙钟 5.98 s） | 1464 token，67.5 s（含 28 token decode），"图中是一个穿着米色露胸连衣裙、微笑看向镜头的长发女子。" | 1539 token，55.0 s，"视频里是一只白鹳（鹳）骑着自行车在路上奔跑跳跃。" |
| messages | 166 token，"秋风起兮叶飘零，霜染枫林醉晚晴。" | 1464 token，回答与 chat 一致 | 1539 token，回答与 chat 一致 |
| responses | 166 token，诗与 messages 一致 | 1464 token，回答一致 | 1539 token，回答一致 |
| systemone | 279 token，subject/kind → `html`，p=0.730 | 1565 token，subject=woman，p=0.705（每问一次 prefill，不 decode） | 1610 token，noul=0.864（动物在骑自行车） |

systemone 端点需要 `--jev`（`start.sh` 默认带上）。所有改动后的路径均给出
HTTP 200 且媒体理解正确；`make mgattnprobe` 给出 GPU attention 与标量参考的
数值对拍（max|d| ≤ 8.9e-8），新的 MMA 内核与旧内核输出逐位一致。

## 日志

每行都带共享 logger 的系统时间与请求编号。prefill 每 64 token 打印
`x/y tokens (s, tok/s)`；decode 打印
`step=… phase=thinking|content|tools elapsed=… tok/s`，结束时按阶段汇总。视觉阶段
打印附件、帧/组数量与网格。`start.sh` 新增 `muse` / `muse-glimmer` /
`Muse-Glimmer-1.5-30B-Uncensored`。
