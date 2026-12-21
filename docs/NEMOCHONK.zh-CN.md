# NemoChonk-Nano-95B-A7B-Uncensored 适配状态

<p align="center"><a href="NEMOCHONK.md">English</a> · <a href="NEMOCHONK.zh-CN.md">简体中文</a></p>

> 本文记录当前实现的事实与实测数字，不把未验证的结论写成已完成。
> 模型目录：`models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`。

## 1. 架构事实

`params.json` 是扁平结构（无 `model_type`），由 `hybrid_layer_pattern` + `gdp` + `moe` +
`vision_encoder` 四个签名块识别为 `nemochonk_nano`。72 个 sublayer 解析成 40 个 decoder block：
32 个 GDP（Gated DeltaProduct）线性注意力 + 8 个 DSA 稀疏全注意力；FFN 分 dense（4 层）与
MoE（其余），另有 32 个 no-FFN sublayer。MoE 为 512 专家 / top-10 / latent 768 / expert
hidden 4096 / `routed_scale=3.16` / `router_bias_space=score`。三流 wide residual 与
Pixtral 风格图像塔（`patch_conv` + 30 层 transformer + 2x2 patch merger + language adapter）
都是模型的一部分。

权重 dtype：4 个 consolidated safetensors 分片共 60861 个张量。attention / GDP / dense /
shared / vision 主体是 BF16；512 路 routed experts 是 MXFP4（U8 packed E2M1 + U8 E8M0，
每 32 值一个 scale）。磁盘与内存保持量化存储，反量化在计算核内完成，不把 95B 全量展开成
BF16。

## 2. 已实现的链路

- `nc_tok.c` / `nc_unicode.h`：Tekken v15 tokenizer。普通 token id = `n_special(1000) + rank`，
  `[INST]`=3、`[/INST]`=4、`[IMG]`=10；`[SYSTEM_PROMPT]`=17。chat 渲染输出 Mistral 控制
  token。
- `nc_model.c`：4 分片加载、BF16 舍入口径 `nc_bf()`、反量化原语。带 `qscale_weight` 的
  投影直接读取 BF16 权重（精度严格高于 E4M3 网格），因此每个投影都是一次池化 BF16 GEMV。
- `nc_forward.c`：40 block 前向，GDP（3 个 Householder step、q/k L2 归一化、decay 只作用于
  第一个 step、最后一个 step 用 q 读出）、wide residual 三流读写、dense 平方-ReLU FFN、
  latent MoE、DSA 全注意力、final readout + norm + lm_head。routed experts 走融合 NEON
  MXFP4 GEMV（`mxfp4_gemv_rows`）：一次遍历解码 packed nibble、套用 E8M0 block scale 并
  累加 f32 激活。
- `nc_vision.c`：Pixtral 图像塔——像素归一化到 `[-1,1]`、按 `patch*merge` 倍数缩放、patch
  conv、30 层带 2D RoPE 的 transformer、2x2 patch merger、`w_in -> GELU(tanh) -> w_out`
  语言适配器。它返回合并后的 token 网格，供 prompt 渲染按行写出 `[IMG]` 与
  `[IMG_BREAK]`/`[IMG_END]` 标记。
- `nc_engine.c/h`：独立后端，具备 prefill/decode 分阶段 stdout 日志、每 16 token 一次
  prefill 心跳、采样器、循环守卫、中断/abort 回调与图像 embedding 注入；启动时按 80%
  主机内存上限规划并把整个 checkpoint fault-in + mlock（`fit.wire`）；超过上限时保持
  demand-paged 映射走 SSD。
- `engine.c` / `server.c`：模型注册、`params.json` 配置路径、四接口分派、`[IMG]` 占位
  展开、热切换 dry-run。
- `start.sh`：`./start.sh nc`（或 `nemochonk` / 完整目录名），上下文 8192。
- `jev.c`：`JEV_FAMILY_NC`，systemone 不再误用 GLM 家族；启动日志为
  `family=nemochonk_nano prompt=nemochonk-chat-closed letters=26/26`。

## 3. 实测

| 项目 | 数值 |
|---|---|
| 权重常驻 | 58.94 GiB（4 分片 mmap；80% 上限 102.40 GiB，全部 mlock，state 0.60 GiB） |
| 启动到 engine ready | 约 12 s（含 58.94 GiB fault-in + wire） |
| 模型识别 | `cwick doctor` 报 `nemochonk_nano`，3072 hidden / 72 sublayer / 512 experts / top-10 |
| decode 单步（热态，CPU，12 线程池） | 短上下文约 111 ms/token，1.5K 上下文约 152 ms/token（DSA 读取随位置增长）→ 约 7-9 tok/s |
| 纯文本 prefill（分块） | 193 token 的 prompt 约 28 tok/s |
| 图像+文本 prefill（1024x1024 → 1427 token） | 视觉塔 21.5 s；prefill 51.5 s（约 28 tok/s）——分块前为 195 s（3.8x） |
| 图像+文本 decode | 约 170 ms/token |
| `/v1/chat/completions` | 通过，纯文本与图像+文本均连贯 |
| `/v1/responses` | 通过，返回标准 response 对象 |
| `/v1/messages` | 通过，返回标准 message 对象 |
| `/v1/systemone` | 通过（含图像）；样例图 + pelican 文本 state 下读作 pelican 0.68 / building 0.20 / mountain 0.12 |

### 3.1 指标已修复

此前一次请求后 `cwick:decode_steps_total = 0`、`cwick:decode_step_seconds` 直方图为空：
NemoChonk 自管 decode 循环，从未上报共享计数器。现 `nc_engine.c` 每步调用
`cwick_metrics_observe_decode_step` / `add_decode_steps` / `add_generation_tokens`，prefill
期间调用 `cwick_metrics_set_prefill(done, total, layer, n)`，`/v1/metrics` 与 stdout 心跳
一致。40 token 回复实测 `decode_step_seconds_sum / count ≈ 0.15 s`。

### 3.2 时间花在哪

decode 单 token 读取约 9.3 GB 权重（BF16 投影 + 每 MoE 层 10 个 MXFP4 expert + 1.6 GB
lm_head）。在预热后 GEMV 约 110 GB/s 的带宽下即约 84 ms/token —— 纯 CPU 95B checkpoint
的硬性 decode 上限约 12 tok/s；实测 111-152 ms/token 已达该上限的 70-80%。要到 40 tok/s
需要约 370 GB/s（Metal 路径），不是 kernel 微调能解决的。

权重读取分摊到整个 chunk 之后，prefill 是算力受限而非带宽受限。`nc_forward_prefill` 以
`CWICK_NC_CHUNK`（默认 128）token 为块：每个投影与 dense/shared FFN 变成跨 chunk 的 BF16
GEMM（每 chunk 只读一次权重），而 GDP 递推、causal conv 与 DSA 注意力仍按 token 顺序（它们
带状态）。块内 DSA 注意力的每个 head 用两次 BLAS GEMM（`cwick_gemm_f32`/`cwick_gemm_f32_nn`）
取代标量 O(n²)，所以 1.4K token 图像 prefill 不再被二次方标量路径拖垮。`CWICK_NC_CHUNK=1`
退回逐 token 精确路径；`CWICK_NC_DEQTILE`（默认 256）设置使 f32 工作副本驻留缓存的
反量化 tile。

分块路径是另一种浮点求和（跨 chunk 的 GEMM vs 逐行 GEMV），并把每个线性输出舍入到 BF16
以贴合 checkpoint 网格。它与逐 token 路径的 top-1 next token 一致，但 logits 有数个单位的
漂移，因此接近平局的情形（如样例 systemone 选项分布）可能翻转；两者都是同一权重的有效读法，
参考实现在不同 kernel 之间也并非逐位一致。需要与逐 token 路径完全一致时用 `CWICK_NC_CHUNK=1`。

单 token 的主要成本是权重带宽：线程池每 token 读取约 7.7 GiB decoder 权重加 1.6 GiB
lm_head。NEON MXFP4 核与直接 BF16 投影读取把旧的「逐行反量化再点积」FFN 从约 1 s 降到
约 45 ms/token；GDP 输出投影也改成池化 GEMV 而非逐行标量点积。

**`dr` 退化的真正根因（已确认并修复）**：GDP mixer 中 `nc_forward.c:conv1d_step()` 的
depthwise causal conv 漏掉了 SiLU 激活。架构要求卷积后的 q/k/v 每一行先过 SiLU，再做
q/k L2 归一化和 delta 递推。漏掉后递推状态由未门控的卷积输出驱动，所有 prompt 的 logits
都塌到 `dr`/`Dr`。补上 `nc_silu(acc)` 后生成恢复正常：

| Prompt | 首 token（logit） | 生成（greedy） |
|---|---|---|
| `The capital of France is` | ` Paris`（17.25） | ` Paris. The capital of Germany is` |
| `The capital of Japan is` | ` Tokyo` | ` Tokyo. It is the largest city` |
| `2 + 2 =` | ` 4` | ` 4, so 4 -` |

k/v/beta 布局是 head-major：`(T, heads, num_householder, dim)`，beta 为
`(heads, num_householder)`，与 checkpoint 的 GDP mixer 一致。曾尝试改成 householder-major，
输出不连贯，已回退。

### 3.3 `--backend metal`：对齐重打包 + GPU prefill GEMM（实测）

通用 Metal MMA 拒绝行首非 8 字节对齐的权重张量，而四个 consolidated 分片以 2 字节粒度打包
BF16（`offset % 8` 分布 `0:267、2:317、4:210、6:231`，约 75% 非对齐）。因此在显式
`--backend metal` 下，引擎会在分片 fault-in 之后，把「GEMM 合格」的 BF16 decoder 权重
（`rows%64==0 && cols%128==0`，356 个张量，**6.29 GiB**）复制到页对齐常驻缓冲
（`nc_model_repack_aligned`，`nc_weight` 返回对齐副本，每个缓冲注册为零拷贝 GPU 视图）。
`ncb_gemm` 于是把分块 prefill 的 GEMM 交给 SIMD-matrix 核；无法服务的形状回退缓存分块的
CPU 路径。

490-token 文本 prompt 实测（`--backend metal`）：

| | CPU 分块 | 对齐重打包 + GPU GEMM |
|---|---|---|
| prefill | ~27.5 tok/s | **~32 tok/s**（490 tok / 15.4 s） |
| 图像+文本 chat（1024²，1427 tok） | 81 s | **70 s** |
| 启动 | ~16 s | ~18 s（+6.29 GiB 重打包） |

每 128-token 块剖析为 `gemm gpu≈0.7 s、cpu≈0.01 s | mixer≈1.6 s、FFN≈2.1 s`。
GPU GEMM 只占约 3.7 s 里的 ~0.7 s，其余是通用桥搬不动的 CPU 工作：

- **FFN 约 1.7 s/块是 CPU MXFP4 expert GEMV**：树里没有 MXFP4（E2M1+E8M0）GPU 核
  （只有 FP8/NVFP4/MXFP8），每 token 约 0.87 GB 的 expert 读取仍在 CPU 线程池（~110 GB/s）。
- **mixer 约 1 s/块**是 GDP delta 递推 + causal conv + wide-residual 归一化（非 GEMM），
  加上 BLAS 化的 DSA 注意力。

decode 没有变化：约 111-119 ms/token（约 8-9 tok/s）。把已验证的
`cwick_metal_bf16_batch_*` 接进 decode 投影组实测无变化（decode 受同步/带宽限制，单行
GPU GEMV 在此并不快于 CPU 线程池），故 decode 仍走 CPU。

要达到 prefill 80 tok/s / decode 40 tok/s，剩余工作为：GPU MXFP4 expert GEMV（即 FFN 的
1.7 s/块）、把一块内多个 GEMM 收进单命令缓冲的批量 MMA 桥（消掉逐次 commit+wait）、以及
GPU 化 GDP/DSA。decode 的 40 tok/s 还需 ~370 GB/s，即整份权重读取与递推状态都在 GPU 上。


### 3.4 GPU MXFP4 expert GEMV：已实现，但更慢

计划的第 1 步（把 FFN 的 MXFP4 experts 搬到 GPU）已实现：新增
`kernel_cwick_ik_mxfp4_gemv`（E2M1 nibble + 每 32 值一个 E8M0，**按字节载入**以适配
2 字节对齐的 expert 打包），并在 packed-expert 批量里加了 format 3。它能正确运行，但比
NEON CPU 核**更慢**：490-token prefill 由 15.4 s 变为 16.9 s。原因是 dispatch 粒度：每个
MoE 块有 P*topk 最多 1280 个「token×expert」小 GEMV，分两趟，而批量上限 128 项 → 每 chunk
约 560 个 commit+dispatch 组，主机侧逐项准备成为主成本，逐行字节载入核也不比 NEON 快。
因此它放在 `CWICK_NC_GPU_EXPERT`（默认关），默认仍走 NEON expert 路径。

真正的提速需要不同的核形态：一次 dispatch 覆盖多输出行的分块 MXFP4 GEMM（而非一行一个
threadgroup），或对同一 token 的 top-k experts 做共享 dispatch 的 token-batch GEMM。这比
逐项接线改动更大。

硬件背景：Apple Silicon 的 GPU 没有原生的 FP4 乘加单元。对 M4 Max 的逆向工程测量显示，
Metal 4.1 虽列出了 FP8/FP4/MXFP4 格式，矩阵乘仍执行在 GPU 着色器核心上，FP8（E4M3）的
吞吐只有 FP16 的 0.94×——是省占用的特性，不是提速特性；FP4 同理，只省内存。M5 的 GPU
「神经加速器」最快的矩阵通路是 INT8×INT8（TensorOps 的 int4/int8 张量支持面向量化模型），
FP4（E2M1）权重须先映射成 INT8 操作数，转换本身有开销；NVIDIA Blackwell 的 Tensor Core
才是硬件原生 FP4。因此在 Apple Silicon 上 MXFP4 专家不存在「一个原生 kernel 吃满」的
路径：实际计算落在 CPU NEON 池（每 token 约 9.3 GB，CPU 约 110 GB/s → ≈84 ms 硬下限）。


即便把一个 expert 趟压到单条命令缓冲（一个块 2 次 commit），实测仍为 **13.1 s vs 12.4 s**
（NEON）：对齐驱动的字节载入核 + 逐项 dispatch 打不过调优过的 NEON expert GEMV。该 GPU
expert 路径在本机不可行，保持关闭。

### 3.5 批量 BF16 MMA（第 2 步）：每个投影组一条命令缓冲

`cwick_metal_gemm_bf16_batch_{begin,add,end}` 把一个 sublayer 内相互独立的 BF16 GEMM
收进**一条命令缓冲**（一次 commit+wait），而非每个投影一次。已接入分块 prefill 的 GDP
（q/k/v + gate）与 DSA（q/k/v）投影组；任一项不合格即作废该批、该组回退 CPU。

490-token prompt 实测：prefill 15.3 s → **14.6 s（约 33 tok/s，+4.7%）**，文本仍连贯。
增益小是因为 GPU GEMM 只占每块约 3.7 s 中的 ~0.7 s；批量消掉的是 commit+wait，不是权重
读取或拷贝。MoE 组（gate+down+shared w1、up+shared w2）可同样批量再拿几个百分点，尚未接入。
剩余大头仍是 CPU MXFP4 experts（~1.7 s/块）和 CPU GDP delta/conv（~1 s/块）。


### 3.6 mixer 的 CPU 热点：修正 delta 竞态 + NEON 化 conv/delta（第 3 步）

剖析 mixer（每 128-token 块）：**causal conv ≈0.44 s、GDP delta 递推 ≈0.46 s**（DSA 注意力
仅 ~0.02 s）。

**正确性修复**：分块 delta 之前按 (token, head) 并行，而 SSM 状态是按 head 的——多个 token
并发写同一状态，存在竞态。分块与逐 token 的 logits 最大差 3.4，systemone 选项可能翻转。现在
按 (head, value-row) 并行：一个 job 独占一行状态、按序走完所有 token，无竞态。分块路径现与
逐 token 路径吻合到 **最大差 0.19**（浮点噪声），且更快（job 更少更长）：delta 460 → 214 ms。

**NEON**：`conv1d_step` 原为逐元素标量循环，改为 8 路 NEON（`vld4q_u16` 解交织 [dim][K] 的
BF16 tap，state 行连续，SiLU 标量收尾）：conv 442 → 137 ms。delta 内层同样 NEON 化。

490-token 文本 prompt 净效果：**15.3 s → 12.4 s，约 39.5 tok/s**（mixer 1.5→0.86 s/块），
文本连贯，分块==逐 token 达 0.19。FFN experts（~1.4 s CPU MXFP4）成为 prefill 剩余主成本。


### 3.7 decode（第 4 步）：lm_head 上 GPU，其余已在 CPU 上限

decode 单步约 100 ms：mixer ~50、FFN ~40、lm_head ~6（原 14）、other ~3。这是每 token
约 9.3 GB 的权重读取；CPU 线程池约 110 GB/s，即 ~84 ms 的硬下限，40 tok/s 需 ~372 GB/s
——整份读取连同递推状态都在 GPU 上。

GPU 批量真正帮上的是**单次最大读取**：1.6 GB 的 lm_head 走 packed BF16 批量（一次 commit）
约 6 ms，而非 14 ms。mixer/FFN 的投影**不受益**：每块 q/k/v（以及 FFN 线性）是分散在几十次
commit 里的中等矩阵，在这些形状上 12 线程 CPU 线程池与 GPU GEMV 相当，实测批量中性，已回退。
因此第 4 步（decode 40 tok/s）在不做完整 GPU 引擎（权重 + SSM/DSA 状态常驻显存）前不可达；
仅保留 lm_head 卸载。


### 3.8 wide-residual NEON

`nc_wide_read`/`nc_wide_write`（每块、每 token、跨 H，prefill 与 decode 都用）原为标量，
改为 4 路 NEON fma（精确搬移，不改求和顺序）。虽小但处处受益：prefill 490 token 约
12.8 → 12.6 s。这是最后一个便宜的 CPU 优化；decode 仍在 ~97-100 ms、prefill ~39 tok/s。

## 4. 已知未完成 / 未解决

1. **DSA 的 top-k 稀疏选择未实现**：`dsa.topk=2048` 的归并未做；<=2048 位置时稠密等价。
   prefill 注意力已用 BLAS 批处理；单 token decode 注意力仍是标量，成本随位置增长。
2. **前向仍受 CPU 侧带宽约束**：Metal 路径已存在（见 §6），但为 opt-in（`CWICK_NC_GPU_ENGINE`，
   见 §8）且生产关闭——其 logits 在长生成上会漂移；routed MXFP4 experts 仍留在 NEON CPU 池——试过的每种 GPU expert 形态都更慢。
   decode 受权重带宽限制（约 9.3 GB/token）；该 checkpoint 在本机上到不了 80 tok/s prefill
   与 40 tok/s decode（实测，见 §6.5–§6.7 与 §8）。
3. **覆盖面未评测**：短 greedy prompt 与图像+文本在四接口均连贯，但未跑系统性的质量评测、
   长 prompt 与工具调用套件。

## 5. 复现命令

```sh
cd cwick
make cwick
./cwick doctor --root models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored

# 纯 C 的前向数值冒烟测试
make ncforwardtest
./tools/ncforwardtest models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  "The capital of France is" 4

# 四接口
./start.sh nc
```

## 6. 完整 GPU 引擎——第 1 阶段（device 状态 + conv/delta 核）

构建完整 GPU 引擎（权重 + SSM/conv/DSA-KV 状态常驻显存、decode 全程在 GPU）是分阶段的
大工程；第一部分已落地：两个最难的 mixer 运算改为跑在 device 状态上的常驻 Metal 核，由
`CWICK_NC_GPU_ENGINE` 开关控制，并在**启动时自测**（非 `--backend metal` 或无开关时完全
不生效、不影响现有路径）：

- `kernel_cwick_nc_conv`——causal conv1d（K=4，device 上移位+追加，BF16 tap，SiLU）。对比
  `conv1d_step`：**cos 1.000000、maxabs 1.5e-8、state 完全一致**。
- `kernel_cwick_nc_delta`——单 token 的 GDP delta 递推（每个 (value-head,row) 一线程；HH 步
  Householder + 读出），跑在 device SSM 缓冲上。对比 CPU 递推：**cos 1.000000、
  acc_maxabs 3.6e-8、state_maxabs 1.5e-8**。

自测在开关下每次启动都跑并打印 `OK`/`FAIL`，不匹配的核会在被使用前被发现。后续阶段：
l2norm + 门控 RMSNorm 核 → 整块 GDP mixer 上 device → DSA（KV 常驻）→ FFN → 40 block
单 commit 的 decode step。全部完成后 decode 预期上限约为 CPU 路径的 ~2×（≈20 tok/s），
非 40——受每块 GPU↔host 同步与「大量中等矩阵」所限。


### 第 2 阶段——逐元素 mixer 核（已对拍）

新增并与 CPU 对拍通过：`kernel_cwick_nc_l2norm`（按头 L2，可选 q 缩放）、
`kernel_cwick_nc_gate`（SiLU 门控）、`kernel_cwick_nc_grmsnorm`（带 `o_norm` 的门控
RMSNorm）。`CWICK_NC_GPU_ENGINE` 下启动自测：conv cos=1.0/1.5e-8、delta cos=1.0/3.6e-8、
l2norm 3.0e-8、gate 7.5e-9、grmsnorm 1.8e-7，全部 OK。

GDP mixer 的完整 kernel 集现在都在 device 状态上运行并达浮点精度。下一阶段：在 device 上
编排整块 GDP mixer（BF16 投影经 `gemm_bf16` + 这 5 个核、device 权重/状态、少量命令缓冲），
整块对拍，再做 DSA / FFN / 40-block 的 decode step。


### 第 3 阶段——device BF16 GEMV 原语（已对拍）

`kernel_cwick_nc_gemv`（每输出行一线程，BF16 权重，BF16 舍入输出，等价 `nc_bf16_matvec`）
自测 **cos 0.999998 / maxabs 2.4e-4**。至此 GDP mixer 的完整原语集（gemv、conv、l2norm、
delta、gate、grmsnorm）都在 device 状态上运行并与 CPU 对拍通过。

下一阶段（第 4 阶段）：device 缓冲编排——为 x/q/k/v/acc/conv-state/ssm 建常驻 device 缓冲，
把各算子改成可编码进少量命令缓冲的组合版（当前 run 函数仍每次往返 host），随后整块 GDP mixer
对拍，再接入 decode 并测 tok/s。


### 第 4 阶段——整块 GDP mixer 上 GPU（已对拍）

`nc_gpu_mixer_gpu` 按 `gdp_mixer` 的确切顺序组合已验证的核（gemv 投影 → conv → l2norm →
delta → silu 门控 → 门控 rmsnorm → wo）。启动时对真实第 0 层块、匹配的零状态、同一 x 与
CPU `gdp_mixer` 整块对拍：`cos=0.999984 maxabs=9.16e-05 OK`。

整块测试立刻体现价值：它抓到一个真实的 l2norm bug——CPU `nc_l2norm_inplace` 是纯 L2
（`1/sqrt(sum+eps)`，不除 n），而 GPU 核做了 `/hd`（RMS 式），逐算子自测又照抄了同一错误
公式所以通过了。修正核后两者一致。

下一阶段（第 5 阶段）：把每块 conv/ssm 状态与全部 scratch 放进**常驻 device 缓冲**，把整块
算子编码进少数命令缓冲（当前链仍逐算子往返 host），再把 GPU GDP mixer 接入 decode，随后
DSA / FFN / 完整 40-block step。


### 第 5 阶段——单命令缓冲的 device GDP mixer（已对拍），以及实测到的墙

常驻 `nc_engine_ctx`（每块 conv/ssm 状态 + 单 token scratch，都在 device MTLBuffer）把一块
的整个 GDP mixer 编码进**一条命令缓冲**，权重零拷贝绑定（对已 adopt 的重打包/分片映射做
view_of），依赖 dispatch 间加内存屏障；每块一次 commit+wait。

- 对 CPU `gdp_mixer`：**cos 0.999984、maxabs 9.2e-5——OK**。
- 计时（30 次）：**CPU 1.32 ms/块 vs GPU-device 2.25 ms/块——GPU 更慢**。

瓶颈是投影 GEMV：`kernel_cwick_nc_gemv` 是「每输出行一线程 + 串行 k 循环」，在 GPU 上受延迟
限制（几千线程各做几千次串行 BF16 读取）。CPU 的 12 线程 NEON 池 + Accelerate 在这些中等矩阵
上已接近 110 GB/s 带宽上限。GPU 只在已用高效合并核处取胜（lm_head 用常驻 BF16 GEMV：14→6 ms）。

**实测结论**：复用这个朴素 GEMV 的完整 GPU 引擎打不过 CPU。要赢需要给 m=1 投影做高效合并/
分块的 GPU GEMV（仓库已有 m≥16 的 MMA 核与常驻 bf16 GEMV，但没有能编进单命令缓冲的 m=1 版），
即便如此每块上限约 2× CPU（矩阵中等、每块要一次 GPU 往返）。decode 现实约 **20 tok/s，非 40**。
引擎全部在 `CWICK_NC_GPU_ENGINE`（默认关）之后；生产路径保持 CPU prefill ~39 tok/s / decode ~10 tok/s。


### 6.1 借鉴 GPU GEMV 模式（来自参考 ML runtime 的 Qwen3.5 内核）

`backup/` 里有一个参考 ML runtime，包含**手写的 Qwen3.5 Gated DeltaNet Metal 内核**——与我们
GDP 同属线性注意力家族。借鉴（重新实现，不照搬标识符）的关键模式是 decode GEMV：**每个输出行
一个 32 路 SIMD group、合并读取权重/激活、`simd_shuffle_xor` 蝶形归约**（16,8,4,2,1），而非
每线程串行点积。用它替换 `kernel_cwick_nc_gemv`（dispatch：每行一个 32 线程的 threadgroup）：

`nc-gpu mixer timing: CPU 1.38 ms/块 vs GPU-dev 1.14 ms/块` —— device GDP mixer 现在**胜过
CPU**（朴素每行一线程时是 2.25 ms；此后 GPU 一直快于 CPU）。

还有可借鉴、尚未使用的模式（供后续阶段）：
- 分块三角 matmul，每块矩阵驻留寄存器（prefill GDN/delta）；递推状态用 16/32 路合并读写、
  以及多 token 每工作组摊薄（`TOKENS_PER_GROUP`）；
- flash-attention（`sdpa`）Metal 核，simdgroup-matrix 做 QK^T / PV，可用于 DSA prefill 注意力。


### 6.2 device GDP mixer 接入 decode（实测）

`CWICK_NC_GPU_ENGINE` 下，`nc_forward_step` 把 GDP 块走常驻 device mixer（每块 conv/ssm
状态在 device 缓冲、权重只解析一次、SIMD 归约 GEMV）；DSA 与 FFN 仍在 CPU。decode 单步实测：
**mixer 50 → 42 ms，总约 92 ms**（原 ~97-100）。每块约 1.2× 的收益被稀释，因为 FFN（~41 ms）
与 DSA 仍在 CPU，且每块仍有一次 GPU 往返。

输出保持连贯；greedy 在接近平局处可能与 CPU 路径不同，因为 GPU 求和顺序不同（整块 vs CPU
cos 0.999984）。引擎在 `CWICK_NC_GPU_ENGINE`（默认关）之后；生产路径不变（prefill ~39 tok/s、
decode ~10 tok/s）。

要更大 decode 收益，剩余工作：FFN 与 DSA 同命令缓冲上 device、wide-residual 读写与 norm 上
device、并把整个 40-block 步收进少数命令缓冲，消掉每块往返。


### 6.3 FFN 上 device（先 dense），实测

引擎开启时 `dense_ffn` 走 device：一条命令缓冲做 gemv(w1) → 平方-ReLU（tanh 钳位）→ gemv(w2)。
对 CPU `dense_ffn` 对拍 **cos 0.999991**。接入后 decode 单步：mixer ~38.7、FFN ~37.8、head ~5，
总 **~85 ms**（GDP mixer 后是 ~92；dense FFN 只占 4/40 块）。routed MoE FFN（28 块，~38 ms 的
主体）是下一步：其 bf16 GEMV 上 device，但 MXFP4 experts 留 CPU（实测 GPU 更慢），所以 MoE 需要
down→experts→up 在两条 GPU 阶段之间插一次 CPU 同步，而非单命令缓冲。


### 6.5 prefill matmul 的上限（实测）：瓶颈是 experts 而非 matmul

当前 prefill 每 128-token 块：`mix ~0.95 s、FFN ~2.05 s`，其中 `投影 gemm ~0.32 s`；
而那 2.05 s 里 **约 1.4 s 是 CPU MXFP4 expert GEMV**（占块 ~47%）。把修复 bf16 GEMV 用的
「32 路合并归约」模式同样用到 MXFP4 experts 上，核正确（对 CPU cos 1.000000），但
**单 expert 矩阵 [4096x768]：CPU 0.181 ms vs GPU 0.459 ms——CPU 更快**：一个 expert 矩阵只有
1.57 MB，GPU 启动/派发开销占主导，而 NEON 核单线程已 ~17 GMAC/s。

所以两条路都到不了本机 80 tok/s prefill：
- 投影 matmul 只占块的 ~10%（张量核工作已应用，块内 gemm 已批量化）；
- 真正成本是 CPU MXFP4 experts，而 GPU 在其小矩阵上更慢（朴素逐项路径与合并-SIMD 路径实测都更慢）。

本机 prefill 现实上限即当前 ~39-45 tok/s（CPU experts + 已优化/GPU 投影）。要到 80 需要一个在
1.5 MB 矩阵上比 NEON 池更快的 expert GEMV——试过的 GPU 形态都不是。


### 6.7 Qwen4 借鉴的结论（实测）：experts 格式是墙

router 借用已落地（GPU top-k 与 CPU 一致：ids MATCH、weights cos 1.0）。但 expert GEMV 做了
极致优化——32 路合并归约、每 lane 每步读 4 字节解 8 个 nibble——实测仍是
**单 expert 矩阵 [4096x768]：CPU 0.180 ms vs GPU 0.431 ms**，即 GPU 约慢 2×（含一次 commit；
纯核仍 ~2×）。试过的所有 GPU expert 形态（逐项、每趟一条 cb、合并 32 路、优化 8 值载入）在小矩阵
上都不如 NEON。

所以 Qwen4 的 ~2× GPU/CPU **不会**迁移到 NemoChonk：Qwen4 靠 **FP8** experts（1 字节/值、
`uint4` 一次 16 值、checkpoint 把整层 experts 打包成一个窗口），且 ~3B active。NemoChonk 是
**MXFP4**（2 值/字节、2 字节对齐张量、~6.7B active），在这些 1.5 MB 矩阵上 GPU 无论派发结构如何
都比 12 线程 NEON 池慢。

实测结论：
- **decode** 保持 experts 在 CPU 是现实最优；整 GPU 步只能加速非 expert 的一半，本机仍到不了
  ~20 tok/s（那是假设 FP8-like experts 才成立），40 更不可能。
- **prefill** 保持 ~39–45 tok/s：experts（~47%）CPU 受限、GPU 更慢。

此处构建的 GPU 核（conv/delta/l2norm/gate/grmsnorm/gemv/dense-FFN/MoE-FFN 阶段/device GDP
mixer/router/MXFP4）全部正确（cos≈1）且在 `CWICK_NC_GPU_ENGINE` 之后；生产路径是 CPU 路径
（prefill ~39–45 tok/s、decode ~10 tok/s、四接口正常）。这就是该 checkpoint 在本机的实测上限。



### 6.8 Qwen4 为何快，以及 NemoChonk 不换权重为何跟不上

experts 是**原生计算**：`mxfp4_gemv_rows`（NEON）与 `kernel_cwick_nc_mxfp4`（Metal）直接读
打包的 E2M1 nibble + E8M0 scale，**在核内解码**（权重保持 MXFP4、激活 f32、累加 f32），
**不展开 BF16**。GPU 对 CPU 的校验是 cos 1.000000（仅求和顺序差异），所以 MXFP4 是**无损原生
计算**，不是 BF16 往返。

Qwen4-35B-A3B-FP8 在同机达 34 tok/s decode / 105 prefill，但**不是因为 Apple 加速了 FP8 算力**
（并非如此：FP8 实测≈FP16 吞吐、MXFP4 更慢，都是模拟；真正的低精度快道是 INT8≈1.9×，但 INT8
是 1 字节/值）。decode 是**带宽受限**，关键是**每 token 字节数**，Qwen4 在这点上赢：

| | decode 每 token 字节 | active | dense 精度 |
|---|---|---|---|
| NemoChonk 95B-A7B | ~9.3 GB | ~6.7B | BF16（2 字节） |
| Qwen4 35B-A3B FP8 | ~3–4 GB | ~3B | FP8（1 字节） |

Qwen4 = 更小 active（~2.2×）+ FP8 让 dense 字节减半（**内存足迹特性**）。在同样 ~110 GB/s 下
就是 ~2.5–3× 更少字节 → ~34 vs ~12 tok/s。FP8 作为**足迹**特性对带宽受限的 decode 有效，尽管
FP8 的**算力**是模拟的。

NemoChonk 不换权重就跟不上：它的 experts 已经是 MXFP4（0.5 字节，比 FP8 还小），但 dense/attention
是 BF16（2 字节，占 9.3 GB/token 里的 ~6.7 GB）。要减半就得把 BF16 dense 重量化成 FP8（或加载
原生 8-bit checkpoint）——这是 goal.md 禁止的降精度。所以在不换更小/原生量化 checkpoint、也没有
原生 FP4 硬件（Blackwell / MI350 / MAIA）的前提下，prefill ~39–45、decode ~10–12 tok/s 就是本机
的诚实上限；50/20 需要换 checkpoint 或硬件。

## 7. 结论与复现

**NemoChonk 在本机（128 GiB Apple 芯片，`--backend metal` 生产 CPU 前向；routed MXFP4 experts 仍在 CPU NEON 池）的实测：**

| | 数值 |
|---|---|
| prefill | ~39–45 tok/s（490-token 文本 ~12.5 s；图像 1427 tok + 视觉 21.5 s ≈ 端到端 70 s） |
| decode | ~10 tok/s（~100 ms/步） |
| 常驻 | 58.94 GiB（wired，无 swap），未触及 80% 上限 |
| 四接口 | chat / responses / messages / systemone 全部通过，文本/图像连贯 |
| 正确性 | 分块 prefill == 逐 token，cos 0.9999 / maxabs ~0.19 |

**GPU 引擎（opt-in，`CWICK_NC_GPU_ENGINE`，生产关闭；§8）：** conv、delta、l2norm、gate、门控 rmsnorm、
SIMD 归约 GEMV、dense FFN、MoE FFN 两阶段、常驻 device GDP mixer、GPU MoE router（均自测
对比 CPU cos≈1）以及 MXFP4 expert GEMV。GDP mixer + dense + MoE FFN 上 device 后 decode 单步
从 ~100ms 降到 ~81ms；仍约 12 tok/s。

**为什么本机到不了 prefill 80 / decode 40（实测而非假设）：**
- decode 每 token 读 ~9.3 GB；40 tok/s 需 ~370 GB/s，CPU 池 ~110 GB/s（~12 tok/s 上限），
  完整 GPU 引擎约 2×（Qwen4-35B-A3B-FP8 为 34.5 vs 16.5 CPU）落到 ~20，非 40。
- FFN experts 是墙（prefill 块 ~47%）：MXFP4、1.5 MB 小矩阵上 GPU 无论派发结构（逐项 /
  单命令缓冲 / 合并 32 路 / 优化 8 值载入）都比 12 线程 NEON 慢约 2×。Qwen4 的 2× 依赖
  FP8 experts 与 ~3B active，不迁移到 95B/A7B MXFP4。

**复现：**
```sh
make cwick
./cwick doctor --root models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored
./start.sh nc            # --backend metal 生产 CPU 前向：prefill ~24-34 tok/s、decode ~10-12 tok/s
./cwick serve --root models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
    --host 127.0.0.1 --port 8001 --jev --backend metal --context 8192 --models-dir ./models/
CWICK_NC_NO_GPU=1 NCFT_CMP=1 ./tools/ncforwardtest \
    models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored "The capital of France is" 4
```
所有 GPU 核与引擎在被启用时自测；引擎为 opt-in（`CWICK_NC_GPU_ENGINE`，见 §8），生产关闭。
`CWICK_NC_NO_GPU=1` 可强制回到 CPU 路径做 A/B。两种模式下 routed MXFP4 experts 都留在 CPU NEON 池。


## 8. device 路径改为 opt-in；四接口实测与生产默认

早前的构建在显式 `--backend metal` 下**默认开启**了 device 路径（device GDP mixer、BF16
shard adopt 以及 GPU prefill GEMM）。现已**改回 opt-in**，原因是 device GDP mixer 自持
一套 conv/ssm 状态，而分块 prefill（更新的是 `f->bs`）并不会播种它：单纯 `--backend metal`
下 decode 从零递推状态起步、丢掉 prompt。128 GiB M3 Max 上出现过两个具体症状：

- 图像描述退化成噪声——注入的视觉 embedding 被 device 路径带偏（正确时读回的是如
  "building's facade with numerous windows, yellow frames"）；
- 长的「思考」跑退化。对极简 prompt（"你好"）配 高/极致 预算，推理块被编号标题
  （`# 1.1.1.1.1.2 …`、`## 1.1.1.1.1.2 …`）填满，随后是一篇无关的波斯语再生水论文，
  共 4149 字，答案因预算耗尽而为空。

所以生产 `--backend metal` 走 **CPU 前向**（`nc_forward` + CPU `gdp_mixer`）。device 引擎
（`CWICK_NC_GPU_ENGINE`）与 GPU prefill GEMM 及其 BF16 repack（`CWICK_NC_GPU_GEMM`，
~6.3 GiB）保持 opt-in；`CWICK_NC_NO_GPU=1` 仍可强制回 CPU 路径做 A/B。**`start.sh nc`
绝不能导出 `CWICK_NC_GPU_ENGINE`**——它以前这么做，正是上面那段退化思考的来源。强行开启时
device 引擎在 FFN 步约为 2× 快，但其 logits 在长生成上与 CPU 路径漂移，所以不作为生产选择。

prefill 的 lm_head matvec 与分块 prefill 不变：Metal 开启时都走单 commit 的
`cwick_metal_bf16_batch`，否则回退 CPU matvec。

用 `input/sample_pelican_biking.txt`（纯文本，21 prompt token，新增 31–32 token，
`temperature=0`，`--backend metal`，无其他环境变量）在生产 CPU 前向上实测。数字取自引擎
stdout 阶段计时：

| 接口 | prefill | decode | 输出 |
|---|---|---|---|
| `/v1/chat/completions` | 24.6 tok/s | 2939 ms / 31 = **10.6 tok/s** | tool call `bash ls -la output/`（对该 prompt 正确） |
| `/v1/messages` | 30.8 tok/s | 2670 ms / 31 = **11.6 tok/s** | 同一 tool call，`stop_reason=end_turn` |
| `/v1/responses` | 23.2 tok/s | 3269 ms / 31 = **9.5 tok/s** | 同一输出，`status=completed` |
| `/v1/systemone` | 34.1 tok/s（136 tok） | — | choice `A` p=0.997（鹈鹕） |

device 引擎的内核级效果（独立探针，强行开启时）：phase-A/B 投影与 GDP mixer 上 device 后，
MoE FFN 单步从 ~680 ms 降到 ~47 ms；routed MXFP4 experts 仍在 CPU（GPU expert kernel
实测 0.325 ms 对 CPU 0.188 ms，见 §3.4/§6.5/§6.7）。端到端 decode 两种情况都在 ~10–12 tok/s
档——CPU experts 与剩余每块工作限制了该步——这也是更快但会漂移的 device 路径不作为生产默认
的原因。

**目标核对（诚实）。** prefill 80 tok/s：本机最高 34 tok/s，差约 2.3×；分块路径已把投影
并行化，残差墙是 CPU MXFP4 experts（§6.5）。decode 40 tok/s：最高
11.6 tok/s，差约 3.4×；需要 ~370 GB/s 持续权重读取，而 CPU 池约 110 GB/s、整机完整
device step 上限约 20 tok/s（§6.7）。在 goal.md 约束下这两个目标对该 checkpoint 仍不可达，
此处不声称任何数字达标。

## 9. DFlash2 草稿器 + 投机解码（已实现，opt-in，实测更慢）

专用 DFlash2 block-diffusion 草稿器（`models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`）
已接到 `--drafter <dir>` / `CWICK_DRAFTER` 与 `CWICK_NC_SPEC=k`（两者默认关）。`src/nc_drafter.c`
解析 `config.json` 与 81 个 BF16 张量并 fail-closed（5 层、H=3072、FFN=12288、block=16、
mask=999、conv 4/16、selector 256/32、taps=[0,10,19,29,39]、第 4 层无 RoPE、滑窗 4096 /
全窗 16384），并跑 CPU 版 block-diffusion 前向：token embedding + `layers.0.input_layernorm`、
`attention_conv`/`mlp_conv`（base + 动态 `kernel_projection`，16 行块内因果）、融合 qkv +
per-head q/k norm + rotate-half RoPE（0–3 层）、非因果 GQA(24/8, 1/sqrt(128))、SiLU 门控
MLP、复用 target 的 `lm_head`、低秩 `predecessor/successor` 候选链。target 侧新增：每块
readout taps（`nc_forward_step`/`nc_forward_prefill`）、状态快照/回滚
（`nc_forward_state_{bytes,save,restore}`，覆盖 GDP ssm+conv 与 DSA kv_len）、批量 verify
入口 `nc_forward_verify`（复用分块 prefill 机器，输出每行 logits 与 taps）。
`nc_engine_generate` 负责起草、verify、提交接受前缀+1 个修正 token，并只对已提交 token
重新前向。

`input/sample_pelican_biking.txt`（21 token prompt、120 新 token、greedy `temperature=0`、
`--backend metal`、drafter 空闲 vs `CWICK_NC_SPEC=8`）实测：

| 配置 | prefill | decode | 输出 |
|---|---|---|---|
| spec 关（`CWICK_NC_SPEC=0`） | 968.7 ms / 21 tok | 13.17 s / 120 = **9.1 tok/s** | 基线 |
| spec 开（`CWICK_NC_SPEC=8`） | 991.7 ms / 21 tok | 84.91 s / 120 = **1.4 tok/s** | **不同** |

这条路线**既更慢（约 6.4×）又非无损**，因此默认关并打印醒目告警。两个根因（如实）：

1. **非逐位一致。** verify 走的是分块 prefill 算术，与逐 token decode 是 `cos 0.9999 /
   maxabs ~0.19`（§7），非同一位。接近平局时 verify 的 argmax 会翻转，提交的 token 与真实
   greedy 选择不同。无损 verify 需要**与 decode 同算术的批量 GEMV**：每个权重行只读一次，
   每行做 k 次 f32 归约点积，使每行累加与单独 GEMV 完全一致；当前 prefill 的 GEMM 做不到。
2. **慢。** 草稿器的 `lm_head` 是 15 行 × 262144 × 3072（CPU），且一轮要一次完整 verify
   加一次前缀重前向。要摸到 20 tok/s 的 decode，需要 shortlist/GPU 头、用 per-row `keep(j)`
   取代重前向、以及草稿器 Metal 化——这些都未做。

状态：loader、前向、taps、快照、verify 入口均可编译并用 `--drafter` 跑通；`start.sh` 中
`CWICK_NC_SPEC` 保持 0。由于批量 verify 非逐位一致，单独设 `CWICK_NC_SPEC>0` 会被
**忽略**，必须同时 `CWICK_NC_SPEC_EXPERIMENTAL=1` 才会真正投机，以免误开改变输出。§7 的 decode 目标不变——本章给出的是一个**实测的负结果**，不是提速。

第 5–7 阶段同样落在同一实验闸门之后。`CWICK_NC_TREE=1` 走 best-first 候选树（根 8 / 深 4
分支、top-32、最多 15 节点），并把最深的较优路径作为线性链返回，交给同一线性 verify 接受。
采样解码也在实验模式下可运行（草稿对比 target 的逐行 argmax，同样非无损）。草稿器的
`lm_head` GEMV 在 `--backend metal` 下走 Metal BF16 批量桥。tree + Metal 实测 48–49 个新
token 仍需约 30 s（~1.6 tok/s），对比基线 9.1 tok/s 更慢；§9 结论不变。真正无损且更快的
路线需要上文所述的"与 decode 同算术的批量 GEMV"，而本机 `cwick_gemv_bf16` 的归约顺序使
其成为一个独立的核工程。

### 9.1 逐位精确的 k 行 GEMV，以及它为何不提速

`nc_bf16_matvec_k`（src/nc_model.c）按与 `nc_bf16_dot` 相同的标量 f32 归约顺序计算
y[j][r]，`tools/nckgemv` 证明它与 k 次标量 matvec **逐位一致**。但计时给出了结论：

```
rows=2048 cols=3072 k=8
k-row GEMV == k x scalar matvec (bit-exact): YES
time: neon(k x)=1.71 ms  scalar(k x)=153.15 ms  krow(scalar)=101.28 ms
```

标量顺序比 decode 用的 NEON `cwick_gemv_bf16` 慢约 100×，k 行只比标量逐行快约 1.5×。所以
**标量精确**的 verify 虽然正确但太慢。要既无损又快，需要复刻 `cwick_gemv_bf16` 精确归约
顺序的 NEON k 行 GEMV——那是一个独立的核工程。`CWICK_NC_GEMV_SCALAR=1` 仅用于锁定标量
顺序做此类对比，非生产设置。
