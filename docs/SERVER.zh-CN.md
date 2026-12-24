# OpenAI 兼容服务端参考

<p align="center"><a href="SERVER.md">English</a> · <a href="SERVER.zh-CN.md">简体中文</a></p>

`cwick serve` 实现的是 OpenAI API 中一个刻意做小、严格校验的子集。

## Endpoint

- `GET /v1/models`（以及 `/models`）—— 本实例知道的每一个本地模型，常驻的排在前面。每个条目带有 `cwick.root`、`cwick.loaded` 和 `cwick.supported`（为 false 时还有 `cwick.unsupported_reason`），因此客户端可以区分*正在应答的是什么*、*可能应答的是什么*，以及*这个构建根本无法装载的是什么*。配置了图像目录时，还会多出一条带 `cwick.kind:"image"` 的 `MiniMax-H3-Image`。
- `GET /v1/models/<id>`（以及 `/models/<id>`）—— 该形状的单个条目，否则 404 `code:"model_not_found"`。这是 OpenAI 的 retrieve-model 调用；agent 框架会用自己配置里的名字探测它一次，所以应答它可以避免一个 `/v1/chat/completions` 本来不会抛出的 "model not found"。id 会被百分号解码，因此带空格的 checkpoint 目录也能用。
- `POST /v1/completions`（以及 `/completions`）—— 原始文本续写。
- `POST /v1/chat/completions`（以及 `/chat/completions`）—— 对话，使用 CWICK chat 模板（`<|begin|><|system|>…<|end|><|user|>…<|end|><|assistant|>`）。
- `POST /v1/responses`（以及 `/responses`）—— Responses 方言：输入 `input` items，输出 `response` 对象（或 `response.*` 事件）。prompt、队列、前缀缓存与 chat 完全同一套；见下面 **Responses API**。
- `POST /v1/messages`（以及 `/messages`）—— Anthropic 方言：输入 `system` 与 content blocks，输出 `message` 对象（或 `message_start … message_stop` 事件）。同一个引擎、同一条适配器规则；见下面 **Messages API**。
  路径是在剥掉查询串之后才比较的，所以 Anthropic 客户端给每个请求都加的 `?beta=true` 无害；重复的 `/v1/v1/` 前缀也会被折叠 —— base URL 本身已经以 `/v1` 结尾时照常服务，而不是回 `404 unknown endpoint`。访问日志和 `--trace` 行仍然原样打印收到的路径。
- `POST /v1/images/generations`（以及 `/images/generations`）—— JSON 请求，返回 `b64_json` 图像。
- `POST /v1/images/edits`（以及 `/images/edits`）—— `multipart/form-data`，`image` 字段可重复；返回同一个响应形态。两者都要求已配置图像模型（`--img DIR`、`CWICK_IMAGE_MODEL`，或按需切换）；见 `docs/IMAGE.zh-CN.md`。
- `GET /v1/images/progress`（以及 `/images/progress`）—— 当前图像渲染的实时阶段；在准入之前应答，因此轮询不会排在被观察的任务后面。见 `docs/IMAGE.zh-CN.md`。
- `POST /v1/videos`（以及 `/videos`）—— 异步视频生成，需要 `--videos DIR`。JSON 传 `prompt`、`size`、`seconds`、可选的 `image`（base64 或 data URL，参考图条件）以及可选的 `variant`（仅 `"Ref2VA"`，大小写不敏感；别名 `model_variant`）。画布每轴 256–2560、按 32 对齐（2K 如 2560×1440 可用，4K 会被拒绝）；DiT 行数随画布近似平方增长，2K 全 30 步要数小时。可选的 `steps`（整数 1–30，默认 0 = 30 步完整调度）为本次任务设置流匹配采样步数；较小的值（2–4）以更低细节换取数分钟即可出片的验证片段。视频接口只使用全模态参考 transformer：首帧/尾帧分区不探测、不加载、也不接受，指定该名字会以 HTTP 400 拒绝并返回可用变体。VAE 与文本编码器保持常驻映射。返回带 `id` 的任务（任务对象也含请求的 `steps`）。`GET /v1/videos/{id}` 轮询（`status`、`progress`、规范化的 `variant`、`reference_image`，完成后带 `cwick` 计时对象），`GET /v1/videos/{id}/content` 流式返回 mp4。完成任务的 `cwick` 对象含 `spatial_corr`、`snr_db`、`suspect_noise`：`spatial_corr` 过低表示生成的帧仍是白噪声，即便已经封装出合法的 mp4。对应计数器 `cwick:video_suspect_noise_jobs_total` 在 `/v1/metrics` 上暴露。视频权重阶段在装得下内存上限（`--mem-fraction`，默认 RAM 的 80%）且禁 swap 生效时 wire 常驻；超预算阶段保留为惰性 SSD 映射。`CWICK_H3V_WIRE=0/1` 可覆盖，`cwick:model_resident_bytes` / `cwick:model_wired` 回报决策。参考图默认同时进入文本呈现；`CWICK_H3V_REF_PRESENT=0` 回到裸 prompt，`CWICK_H3V_REF_EDGE=N` 让参考图按自身短边而非生成画布编码。见 `docs/DECISIONS.zh-CN.md` §94、§97、§101–§103。
- `POST|GET /v1/generate`（以及 `/generate`）、`GET /v1/generate/{id}`、
  `GET /v1/generate/{id}/content`、`GET /v1/generate/record-generation?id=…`、
  `POST /v1/generate/upload-cover` —— MiniMax-Music3 生成与翻唱、YuE2-3B 或
  ACE-Music-V1-Flash 纯音乐/带人声任务；需要最多三个 `--music DIR` 或 `CWICK_MUSIC_MODEL`。
  见下文 **音乐生成**。
- `GET /v1/realtime?model=Sophon-Realtime-32B-Tag` —— WebSocket 升级，用于全双工语音；需要 `--rt DIR` 且已切换到该模型 id。音频以 base64 PCM16 的 `input_audio_buffer.append` 事件进入，以 `response.audio.delta` 返回；`GET /v1/realtime/stats` 给出聚合后的全链路计数。事件列表、耗时字段与 H5 TeachMe 应用见 `docs/REALTIME.zh-CN.md`。
- `GET /v1/metrics`（以及 `/metrics`）—— Prometheus 文本，采用 vLLM 的命名。`cwick:model_loaded`（1/0）是实时的常驻状态位；`cwick:model_info` 保留上一次成功装载的 checkpoint 标签。
- `POST /v1/auth/login`、`GET /v1/auth/status`、`POST /v1/auth/logout` —— 单用户登录 endpoint。登录接受 `{"password":"..."}`，设置 HttpOnly 的 `cwick_session` cookie 并返回一个 Bearer token。配置了密码之后，其他每一个 API/metrics/logs endpoint 在没有它时都返回 401；`/`、应用 HTML 和管理页面则重定向到 `/login`。
- `GET /v1/config`（以及 `/config`）—— 本进程正在运行的选项，包括 `image_model.dir` 与 `image_model.loaded`。只读：其中一切都是装载期选择或状态报告（见下文）。
- `POST /v1/models/switch` —— 把常驻模型换成目录中的另一个条目，无需重启。启动之后才下载完的 checkpoint 会在这里按需发现，不需要额外的刷新调用。本构建没有对应内核的架构、或契约校验不通过的 config，会在**释放任何东西之前**以 400 拒绝（见下文 **切换常驻模型**）。
- `GET /v1/hub/models`、`GET /v1/hub/downloads`、`GET /v1/hub/search?q=…`、
  `POST /v1/hub/download`、`POST /v1/hub/download/<id>/<pause|resume|retry|cancel>`
  —— 本地模型库与下载队列（见下文 **模型库**）。
- `POST /v1/systemone`（也可以是 `/inference/v1/systemone`）—— 一次 prefill 读出类型化决策（需要 `--jev`）；两条路径的 `GET` 都报告当前常驻 checkpoint 正在使用的适配器（见下文 **决策**）。
- `POST|GET|DELETE /v1/auth/keys` —— 供非浏览器客户端使用的 API key；需要登录会话（见下文 **鉴权**）。
- `GET /v1/logs`（以及 `/logs`）—— 本进程自己的 stdout/stderr，来自捕获环形缓冲。`?since=<seq>&limit=<n>`。
- `GET /v1/logs/stream` —— 同一个环形缓冲的实时 SSE 跟随输出。
- `GET /`、`/web/app.css`、`/web/app.js` —— 内置控制台（chat、apps、models、logs、settings；指标与趋势图在 settings 里），以及 `GET /apps/manifest.json` + `/apps/<id>/...` 提供应用包，这两者仅在 `serve` 以 `--web` 启动时才有。它们被编译进二进制；应答时不占用生成槽位。控制台带**中 / EN**切换：文本、placeholder 与 title 原地重绘，不刷新页面；内容区淡入，焦点移到视图标题。卡片入场、缓慢流动的背景渐变、当前语言按钮的呼吸光晕都是 CSS 动画；交互元素有悬停/聚焦反馈，`prefers-reduced-motion` 会关闭动画。其他所有路径都返回 404。
- `GET /v1/share` —— 局域网 URL，以及手机可以打开的 tictactoe 入口 URL；`GET /v1/share/qr?text=<url>` —— 同一地址，以原生 CoreImage PNG 返回。在默认的 loopback 绑定下 `shareable` 为 false；`--lan` 绑定 `0.0.0.0`，用于可信的同一 Wi-Fi 网络（单用户密码登录；无 TLS）。
- `GET /v1/store`、`/v1/apps/<id>/{state,events,games}` —— 应用自己的数据，存放在**每个应用一个** sqlite 数据库里（`--store DIR`、`$CWICK_STORE`，否则 `~/.cwick/apps`，每个应用拥有 `<id>.db`，而服务端的 key 放在它们旁边的 `auth.db` 里）。`--store FILE` —— 一个本身就是文件的路径，或带 `.db`/`.sqlite` 后缀的路径 —— 保留旧的单一共享数据库。`state` 是 key → JSON，`games` 是每场比赛一行，`events` 是逐手回放日志。值与 payload 都按到达时的确切 JSON 文本存储（进来时解析只是为了证明它*确实*是 JSON），每个上限 1 MiB；`<id>` 为 `[A-Za-z0-9_-]{1,64}`，不合规时是被拒绝而不是被转义。与模型处于同一登录之后，且在生成槽位之前应答。

上述所有只读 endpoint 都在生成槽位**之前**应答，原因与 `/metrics` 相同：观察一次运行绝不能排在它后面。`POST /v1/models/switch` 也在那里应答，但有东西正在生成时会拒绝（409）。

## 请求可以包含什么

- 每个请求一个生成的答案（`n` 和 `best_of` 若出现，必须为 `1`）。
- `max_tokens` 或 `max_completion_tokens` 用于给答案设上限。
- 请求不带 `reasoning_effort` / `thinking` / `reasoning` / `enable_thinking`
  中任何一个字段时，默认档位是 **关**，与显式传 `reasoning_effort:"none"`
  完全等价。过去「字段缺失」等于「极致」（32768 token 思考预算），见
  DECISIONS §55。任何显式字段仍然优先。
- 通过 server-sent events 流式返回，包括 `stream_options.include_usage`。
- `model` —— 若出现，必须是本服务端对外宣称的模型（配置里的 `model_type`）。
- `tools`（`{"type":"function","function":{name, description, parameters}}` 的数组，最多 64 个）和 `tool_choice`（`"auto"`、`"none"`，或 `{"type":"function","function":{"name":…}}` 指名一个已声明的函数）。
- `temperature` / `top_p` / `top_k` 与 `presence_penalty` / `frequency_penalty` 都真的生效（先做范围检查，再交给 sampler）。请求没给的字段保留 checkpoint 自己 `generation_config.json` 里的值，所以"只发 top_p"不会悄悄等于温度 0。
- `developer` 消息就是指令轮，与 `system` 等价（checkpoint 的模板只有一个指令角色；把它当 user 轮渲染，等于把指令变成了请求）。
- 无害的默认值（`store: false`、`response_format: {"type":"text"}`、空的 `stop`）被接受，因为它们什么都不改变。

## 多模态输入

WeMM-Video-35BA3B 通过四个接口接受文本、图像、音频与视频。三个对话方言保持 content
part/block 的顺序，因此文本与多个附件可以交错排列。WeMM 接受的形状如下：

| 接口 | 媒体形状 |
|---|---|
| Chat Completions | `messages[].content[]`：`{"type":"image_url","image_url":{"url":PAYLOAD}}`、`{"type":"input_audio","input_audio":{"data":PAYLOAD,"format":"wav"}}`、`{"type":"input_video","video_url":PAYLOAD}`（也接受带 `.url` 的对象） |
| Responses | `input[].content[]`：`{"type":"input_image","image_url":PAYLOAD}`、`{"type":"input_audio","input_audio":{"data":PAYLOAD,"format":"wav"}}`、`{"type":"input_video","video_url":PAYLOAD}` |
| Messages | `messages[].content[]`：`{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":PAYLOAD}}`；`audio` 与 `video` 使用同样的 `source` block，并填写匹配的 MIME 类型 |
| System One | 顶层 `images`、`audios`、`videos` 数组，元素为内联 payload 字符串 |

`PAYLOAD` 可以是裸 base64 或 base64 data URL。远端 HTTP(S) URL、非 base64 data URL 与
文件输入都会被拒绝，服务端从不抓取媒体。`system`/`developer` 轮中的媒体会被拒绝。
纯文本模型拒绝媒体，音频/视频要求 WeMM；Inkling-2-Mini 也接受图像。内置 Web 编辑器
支持添加多个本地图像、音频、视频，发送前可预览、移除，历史回放会保持附件顺序。
System One 按类型分组附件，并在每个数组内保持选择顺序；媒体在每个请求内只解码和
embedding 一次，随后每个问题各做一次完整的媒体感知 prefill，不 decode。

## 会被拒绝的内容（fail-closed）

以下 OpenAI 特性没有实现，会在进入模型之前返回 OpenAI 形状的 HTTP 400：非默认的 `stop`、logit bias、logprobs、seed、suffix/echo、结构化的 `response_format`、不支持的媒体形状或远端媒体 URL、`/v1/completions` 上的 tools、没有 `tools` 的 `tool_choice`、`tool_choice:"required"`（没有任何东西强制模型去调用函数）、指名未声明函数的 `tool_choice`、非 `function` 的 tool 类型，以及任何未知字段。

决策端点同样按名拒绝：`stream`、非 `"none"` 的 `reasoning_effort`、未关闭的 `thinking`
块，一律返回点名该字段的 400——决策就是一个不生成的 JSON 对象。Inkling 与 WeMM 接受
`images`，WeMM 还接受 `audios` 与 `videos`；其他常驻家族按名拒绝媒体。超过请求体积
上限的 body 在所有端点上都是 **413**；body 根本不是该端点要的文档（JSON 损坏、缺必填
字段、问题非法）则为 **422** 而不是 400，详见下文 **决策**。

服务端一次只生成一个答案，但并发的生成请求不会被拒绝：它领一个号，按到达顺序排队，每个排队的请求都会跑到完成。等待期间 `/v1/models`、`/v1/metrics` 等轻量端点照常应答；排队中断连的客户端会在烧掉一次 prefill 之前被移出队列。503 + `Retry-After` 表示正在换模型或关闭服务；429 只在关闭时仍有永远轮不到的积压时才可能出现。

超过 KV 窗口的 prompt 会被拒绝，而不是被静默截断：引擎返回它被给定的容量，请求以 400 失败，且同时点出这两个数字。在启动时用 `--context N` 设定窗口大小
（`serve` 默认 131072，即 >100K；`run` 默认 4096，或在 FP8 checkpoint 上是 DSA indexer 的 top-k）。窗口在装载时即固定 —— KV cache 只分配一次 —— 因此无法按请求更改。

`--password P`/`CWICK_PASSWORD` 启用单用户登录；`--lan` 总是启用它（若未给出密码则生成并打印一个）。会话保存在内存中，12 h TTL，`HttpOnly; SameSite=Strict`；API 客户端使用登录 endpoint 返回的 Bearer token。没有用户数据库，也没有多租户模型。HTTP 没有 TLS。

## 响应形状

非流式 chat：

```json
{"id":"chatcmpl-…","object":"chat.completion","created":…,"model":"…",
 "choices":[{"index":0,"message":{"role":"assistant","content":"…",
 "reasoning_content":null},"finish_reason":"stop"|"length"|"tool_calls"}],
 "usage":{"prompt_tokens":…,"completion_tokens":…,"total_tokens":…,
          "completion_tokens_details":{"reasoning_tokens":…}}}
```

`reasoning_content` 是本服务端自己的字段（checkpoint 的思考块）；
`completion_tokens_details.reasoning_tokens` 说明答案里有多少是思考，与 Responses 的
`output_tokens_details` 是同一个数。`service_tier` 与 `system_fingerprint` 不发——两者在
schema 里都是可选的，而这里只有一个档位、一个进程一个模型。

流式 chat（`text/event-stream`）：起始 chunk（`delta.role=assistant`）、content delta（`delta.content`）、结束帧（`finish_reason`）、可选的 usage 帧，然后是 `data: [DONE]`。原始 completions 使用带 `delta.text` 的 `text_completion` chunk。

## Responses API

`POST /v1/responses` 是同一个引擎上的第二种方言，不是第二个引擎。请求会被翻译成服务端其余部分早就
在校验的对话，所以 prompt 渲染、单槽队列、前缀缓存和思考预算的行为与 `/v1/chat/completions` 完全一致。

**请求字段**（其余字段返回 400 并点名）：

| 字段 | 行为 |
|---|---|
| `input` | 字符串，或 item 数组：`message`（角色 `user`/`assistant`/`system`/`developer`，内容为字符串或有序文本/媒体 part）、`function_call`、`function_call_output`、`reasoning`（丢弃——隐藏思维链不是可回放的输入） |
| `instructions` | 作为 system 轮插到 `input` 之前 |
| `tools` | Responses 的扁平声明（`{type:"function",name,description,parameters}`），翻译成 chat 的嵌套形状；这里只有 `function` 工具 |
| `tool_choice` | `auto`、`none`，或 `{"type":"function","name":…}`；`required` 需要约束解码，直接拒绝 |
| `max_output_tokens` | 输出预算（也接受 `max_tokens` 别名） |
| `temperature`、`top_p`、`stream` | 同 chat |
| `reasoning` | `.effort` 映射到五档思考强度（`minimal`/`low`/`medium`/`high`/`xhigh`/`none`）；`.summary` 把思考块作为 summary 发布 |

接受但无作用：`metadata`、`user`、`include`、`service_tier`、`prompt_cache_key`、
`safety_identifier`。按名字拒绝：`previous_response_id` / `conversation`（没有持久 response
store——请回放完整 `input` items）、`store:true`、`background:true`、`truncation:"auto"`、
`top_logprobs`、`max_tool_calls`，以及文件内容。内联 `input_image`、`input_audio` 与
`input_video` part 遵循上文 **多模态输入**。`parallel_tool_calls` 与 `text` 会回显
进 response 对象：前者不强制，后者只有纯文本。

**响应**（非流式）：

```json
{"id":"resp-…","object":"response","created_at":…,"status":"completed","model":"…",
 "output":[{"id":"resp-…-rs","type":"reasoning","status":"completed","summary":[]},
           {"id":"resp-…-msg","type":"message","status":"completed","role":"assistant",
            "content":[{"type":"output_text","text":"…","annotations":[]}]},
           {"id":"resp-…-fc0","type":"function_call","status":"completed","call_id":"…",
            "name":"…","arguments":"{…}"}],
 "usage":{"input_tokens":…,"input_tokens_details":{"cached_tokens":…},
          "output_tokens":…,"output_tokens_details":{"reasoning_tokens":…},
          "total_tokens":…},
 "error":null,"incomplete_details":null,
 "parallel_tool_calls":true,"tool_choice":"auto","tools":[],"instructions":null,
 "max_output_tokens":…,"temperature":null,"top_p":null,"truncation":"disabled",
 "text":{"format":{"type":"text"}},"reasoning":null,"metadata":null,
 "store":false,"background":false,"previous_response_id":null}
```

后半段是请求的回显。`tools`、`tool_choice`、`parallel_tool_calls` 在 schema 里不是可选项，
其余字段是客户端拿来对照自己发了什么的；同一段同时拼进 `response.created`，所以流式信封与
最终 body 说的是同一件事。

item id 由 response id 派生（`…-rs`、`…-msg`、`…-fc<i>`）：`output_item.added` 公布的 item
与终止帧里的 item 是同一个 item，客户端靠 id 对应。

回合产生过思考就一定有 reasoning item（流式在第一个思考 token 到达时就公布了它），但 `summary`
只在请求了 `reasoning.summary` 时填充，否则是 `[]` —— 既不泄露思维链，也不改变 output 列表的
形状。没有工具调用的回合一定带 message item，即使模型把预算都花在思考上、正文为空。

预算用尽时 `status` 是 `incomplete`，`incomplete_details.reason` 为 `"max_output_tokens"`；
这是这个方言唯一能表达"被截断"的地方（Anthropic 那边是 `stop_reason:"max_tokens"`）。

**流式**使用具名 SSE 事件，没有 `data: [DONE]`。每个事件都带单调递增的 `sequence_number`，
终止事件是 `response.completed`、`response.incomplete`（预算）或 `response.failed`（响应已
建立但没能完成，此时 response 对象是 `status:"failed"` 且 `error` 有值）：

```
response.created → response.in_progress
→ response.output_item.added → response.content_part.added
→ response.output_text.delta …→ response.output_text.done
→ response.content_part.done → response.output_item.done
→（每个 function_call 依次为 added → arguments.delta → arguments.done → done）
→ response.completed | response.incomplete | response.failed
```

思考在请求了 summary 时走 `response.reasoning_summary_text.delta`，否则走
`response.reasoning_text.delta`。`response.output_text.delta` 与 `.done` 都带 `logprobs: []`
——schema 里这个字段没有默认值，而本服务端不算对数概率，所以永远是空数组。

工具调用先由 `output_item.added` 公布（`arguments` 为空），然后一个
`response.function_call_arguments.delta` 带上完整参数字符串，接着
`response.function_call_arguments.done`，最后 `output_item.done`。调用是从模型自己的协议里
解析出来的，只有写完才存在，所以参数没法逐 token 挤出来——这些事件存在是因为客户端就在那里
找载荷，而"一个 delta 装完整串"是诚实的形状。

**与参考文档的偏差。** 需要持久化能力的部分一律不实现，且按名拒绝而不是半服务：
`previous_response_id`、`conversation`、`store:true`、`background:true`、
`truncation:"auto"`、`top_logprobs`、`max_tool_calls`、非 `function` 工具、文件输入。
上文所述支持媒体的模型可以接收内联图像/音频/视频。`parallel_tool_calls` 会回显但不强制（发几次调用由 checkpoint 决定），
`text.format` 只有纯文本，`instructions` 只接受字符串（schema 也允许 item 数组）。
`metadata`、`user`、`include`、`service_tier`、`prompt_cache_key`、`safety_identifier`
接受但无作用。create 请求的其余字段都已实现。

## Messages API

`POST /v1/messages` 是 Anthropic 的方言 —— Claude Code 与 Anthropic 的 SDK 发的就是它。
和 Responses 一样是适配器：`anthropic_parse` 把 blocks 折成服务端早就在校验的 chat 会话，
`messages_body` / `msg_stream_*` 只写回复。prompt 渲染、单槽队列、前缀缓存与思考预算
都是同一份代码。

**请求字段**（其余字段一律 400 并点名）：

| 字段 | 行为 |
|---|---|
| `messages` | `{role: user\|assistant, content}`；content 是字符串或有序 block 数组：`text`、`image`/`audio`/`video`（WeMM；图像也支持 Inkling）、`thinking` / `redacted_thinking`（丢弃——隐藏思维链不是可回放的输入）、`tool_use`（assistant）、`tool_result`（user） |
| `system` | 字符串或 `text` blocks；成为 system 轮，且排在 `messages` 之前 |
| `max_tokens` | **必填**，这里没有默认值 |
| `tools` | 扁平的客户端工具：`{name, description, input_schema}`。`type` 可缺省或为 `"custom"`；服务端工具（`web_search` 等）按名拒绝 |
| `tool_choice` | `{"type":"auto"}`、`{"type":"none"}`、`{"type":"tool","name":…}`。`{"type":"any"}` 需要约束解码，拒绝 |
| `temperature`、`top_p`、`top_k` | 与 chat 相同 |
| `stream` | 具名事件的 SSE |
| `thinking` | `.type:"disabled"` 不思考直接答；`"enabled"` 把 `.budget_tokens` 映射到五档思考强度（≤512 低、≤2048 中、≤8192 高、≤16384 超高、以上极致）；`"adaptive"` 映射到高 |

接受但无作用：`metadata`、`service_tier`。按名拒绝：非空的 `stop_sequences`（引擎在
自己的分隔符上停）、`document` block、纯文本模型上的媒体，以及 assistant 轮里的
`tool_result` 或 user 轮里的 `tool_use`（配对错了，猜一个就会送出错的 prompt）。

**内容映射。** 一个 assistant 轮变成一条 chat 消息：`content` 加 `tool_calls`（`tool_use`
的 `input` 对象重新序列化成 chat 层要的 arguments 字符串）。user 轮里的 `tool_result`
block 变成 `tool` 消息——同一轮里的多个结果保持顺序——剩下的文本与媒体成为它们之后的
user 消息。媒体 block 使用 `source:{"type":"base64","media_type":"…","data":"…"}`；
WeMM 保持文本与媒体 block 的原始顺序。

**响应**（缓冲）：

```json
{"id":"msg-…","type":"message","role":"assistant","model":"…",
 "content":[{"type":"thinking","thinking":"…","signature":""},
            {"type":"text","text":"…"},
            {"type":"tool_use","id":"…","name":"…","input":{"path":"a.c"}}],
 "stop_reason":"end_turn","stop_sequence":null,
 "usage":{"input_tokens":…,"output_tokens":…}}
```

`signature` 是空的：这个引擎没有签名密钥，也从不校验回放的思维链——这也是请求里的
`thinking` block 被丢弃的原因。模型调了工具时 `stop_reason` 是 `tool_use`，输出预算用尽
是 `max_tokens`，其余是 `end_turn`。前缀缓存覆盖了部分 prompt 时，
`usage.cache_read_input_tokens` 报告覆盖了多少。

**流式**用具名事件，以 `message_stop` 结束：

```
message_start → (content_block_start → content_block_delta* → content_block_stop)*
→ message_delta → message_stop
```

`content_block_delta` 按当前打开的 block 携带 `text_delta`、`thinking_delta` 或
`input_json_delta`。`tool_use` block 以空 input 打开，参数以 `input_json_delta` 分片到达，
所以客户端能看到调用正在成形——这个方言**确实**流式发参数，与 Responses 不同。
`message_delta` 是流式回合报告 `stop_reason` 的唯一位置，它同时重复 `output_tokens` **和**
`input_tokens`（前缀命中时还有 `cache_read_input_tokens`），所以只读收尾事件的客户端也能拿到
完整的 usage。响应头发出后的失败是具名 `error` 事件，载荷为
`{"type":"error","error":{"type":"api_error","message":…}}`——与缓冲失败返回的形状相同。

**与参考文档的偏差。** 没有 `POST /v1/messages/count_tokens`（引擎没有"只数 token、不渲染
prompt"的入口）。按名拒绝、绝不静默降级：非空的 `stop_sequences`、`document` block、
不接受媒体的模型上的媒体、`{"type":"any"}`。`thinking.budget_tokens` 允许低于文档写的 1024
下限（映射成低），`enabled` 不带预算时映射成中；不发 `ping` 事件；`thinking.signature` 为空，
因为这里既不签名也不校验。`metadata` 与 `service_tier` 接受但无作用，
`tool_result.is_error` 被当作普通结果文本透传。

**鉴权。** Anthropic 客户端用 `x-api-key` 而不是 `Authorization: Bearer` 送 key；本服务端
两者都收（头部解析本来就是如此，对所有 endpoint 有效）。`anthropic-version` 读了就忽略：
这里只有一份实现，且不按协议版本分叉。

## 音乐生成

`POST /v1/generate`（也包括 `/generate`）接收 MiniMax-Music3、YuE2-3B 或 ACE-Music-V1-Flash
任务并立即返回。用可重复的 `--music DIR`（或 `CWICK_MUSIC_MODEL`）配置最多三个目标；第一个
有效请求会释放之前的常驻管线并装载所选后端。并发的第二次提交会被拒绝，不会装载另一个模型。
任务 id 同时出现在 `data.taskId` 与 `data.id`，同一响应也带本地任务字段。

`GET /v1/config` 通过 `music_models[]` 报告每个目标的 `id`、`dir`、`vae_dir`、`backend`、
`loaded` 与 `complete`，并通过 `music_model` 报告当前目标。`POST /v1/models/switch`
接受每个已服务的音乐 id；切换前先校验完整 checkpoint，再释放旧管线。

| 字段 | 行为 / 默认值 |
|---|---|
| `model` | 可选；默认值取决于已配置目标；可为 `MiniMax-Music3`、`YuE2-3B` 或 `ACE-Music-V1-Flash` |
| `prompt` / `gpt_description_prompt` | 音乐描述；别名必须一致；`prompt` 或 `style` 必填 |
| `style` | 英文 Structured Caption，最多 4000 字节；`customMode:true` 时优先于 `prompt` |
| `lyrics` | 带段落标签的演唱文本。带人声生成必须有实际唱词；纯音乐只接受段落标签 |
| `customMode` | 布尔值，默认 `false` |
| `instrumental` | 布尔值，默认 `false`；`true` 禁止唱词。省略时，仅含 `[Instrumental]` 的歌词会推断为纯音乐 |
| `title` | 可选，最多 80 字节 |
| `task` | `generate`（默认）或 `cover` |
| `duration` / `seconds` | 整数 1–360，默认 15；别名必须一致 |
| `steps` | 整数 1–100，默认 30 |
| `seed` | 整数 0–9007199254740991，默认 0 |
| `cfg_scale` | flow transformer 引导，>0 且 ≤10，默认 1.7 |
| `ar_cfg` | semantic/depth 自回归引导，>0 且 ≤10，默认 **1.5** |
| `temperature` | 0–5，默认 1.0 |
| `top_k` | 整数 0–10000，默认 50 |
| `ar_top_k` | semantic 自回归候选掩码，整数 0–50，默认 **50** |
| `audioWeight` / `audio_weight` | cover 参考 latent 混合比例，0–1，默认 0.85；别名必须一致 |

cover 模式通过 `audio`、`reference_audio`、`audio_url` 或兼容名称 `uploadUrl` 接收内联
base64/data-URL WAV，也可用 `taskId` + `audioId`（都是本地任务 id）复用已完成的本地
输出。两种参考形式互斥。`POST /v1/generate/upload-cover` 是强制 `task:"cover"` 的别名。
远端 `uploadUrl`、回调与列出的 Suno 专有控件会被拒绝。Music3 不是人声分离模型：cover
用 Flow-VAE 编码参考音频，生成新 latent，再按 `audioWeight` 混合参考 latent。

`GET /v1/generate/{id}` 返回详细本地任务（`status`、`phase`、`progress`、请求字段、
`stage_history`、`timing`、输出元数据与 `content_url`）。
`GET /v1/generate/record-generation?id=…` 把同一对象包进 Suno 风格信封。
`GET /v1/generate/{id}/content` 返回完成的 16-bit 立体声 WAV——Music3 为 32 kHz，YuE2 与 ACE 为 48 kHz；未完成时返回 409。
stdout 记录 load、tokenize、reference encode、global LM、depth、condition、flow、
vocoder 与 WAV 各阶段。

### YuE2-3B 生成

YuE2 使用 `model:"YuE2-3B"`。配套 FP32 decoder 依次从 `CWICK_YUE2_VAE`、同级
`../YuE2-Vae` 解析；父模型与 decoder 都完整后才允许切换。通用字段 `style`/`prompt`、
`lyrics`、`title`、`duration`/`seconds`、`steps`、`seed`、`instrumental` 与
`cfg_scale` 均受支持，后端规则如下：

| 字段 | 行为 / 默认值 |
|---|---|
| `model` | `YuE2-3B` |
| `style` / `prompt` | 音乐标签或 caption；`style` 最多 4000 字节，`prompt` 最多 65536 字节；至少一个必填 |
| `lyrics` | 唱词；不含唱词的请求自动按纯音乐处理 |
| `instrumental` | boolean，默认 `false`；歌词无唱词时推断为 `true` |
| `duration` / `seconds` | 整数 0–360；正值固定语义帧预算与最终裁剪，0 保留原生 token 预算 |
| `steps` | 整数 1–100，默认 32 步 midpoint ODE |
| `seed` | 整数 0–9007199254740991，默认 0 |
| `cfg_scale` | 0–20；省略或为 0 时，`cot:"off"` 用 1.01，其余用 1.0 |
| `cot` | `full`（默认）、`melody` 或 `off` |
| `abc` | 可选显式 ABC；未提供时按 CoT 模式规划 |
| `abc_sampling` | 可选对象：`temperature` 0–5（0.7）、`top_p` 0–1（0.9）、`top_k` 0–10000（30）、`repetition_penalty` 0–5（1.005）、`penalty_window` 1–32768（100）、`min_tokens`/`max_tokens` 0–32768（32/4096） |
| `semantic_sampling` | 同样的键；默认 1.0、0.95、100、1.2、50、200/9000。正时长会覆盖 min/max token 预算 |

sampling 对象出现未知键会直接报错。Music3 专属的 cover 参考、`ar_cfg`、`ar_top_k`、
`audioWeight`、`temperature` 与 `top_k` 在 YuE2 请求中被拒绝。产物为 48 kHz、16-bit、
立体声 WAV。任务详情包含 `abc_ms`、`semantic_ms`、`nar_ms`、`vae_ms`、token/帧/采样数
以及截断/裁剪标志；stdout 报告 load、tokenize、ABC、semantic、NAR、VAE、WAV；指标使用
`cwick:music_model_jobs_total{model="YuE2-3B",...}` 及对应阶段计数。

### ACE-Music-V1-Flash 生成

ACE 使用 `model:"ACE-Music-V1-Flash"`，只支持文生音乐：cover 任务与参考音频字段会被拒绝。
它用 C 运行循环 Qwen3.5-2B 语言模型、两个 24 层 Qwen3.5 文本编码器、24 层 DiT flow 与折叠
2-D 解码器。权重保持 BF16，不剪枝、无运行时转换；DiT（5.47 GiB）wired 常驻，其余管线随它
一起装载后再切换。通用字段 `style`/`prompt`、`lyrics`、`title`、`duration`/`seconds`、
`steps`、`seed`、`customMode` 与 `instrumental` 适用，规则如下：

| 字段 | 行为 / 默认值 |
|---|---|
| `model` | `ACE-Music-V1-Flash` |
| `prompt` / `style` | caption/描述；至少一个必填。`customMode:true` 时 `style` 优先 |
| `lyrics` | 唱词；带人声请求必须有实际唱词，`instrumental:true` 提交纯音乐 |
| `duration` / `seconds` | 整数 1–360，默认 15 |
| `steps` | 整数 1–100，默认 **50** 步 Euler flow |
| `seed` | 整数 0–9007199254740991，默认 0 |
| `title` | 可选，最多 80 字节 |
| `customMode`、`instrumental` | 布尔值，默认 `false` |

产物为 48 kHz、16-bit 立体声 WAV。任务详情实时报告 `load`、`plan`、`global_lm`
（`steps_done`/`steps_total`）、`tokenize`、`flow`、`vocoder` 与 `wav` 阶段以及 token/窗口
计数和完整 `timing` 对象。stdout 记录同样阶段与逐请求 ACE 摘要（plan+music ms 与 tok/s、
编码器、flow 窗口 × 步数、decoder、WAV、总计与输出秒数）。

### App5 / 音乐行为

内置 App5 区分**带人声**与**纯音乐**模式，并提供 ACE-Music-V1-Flash / MiniMax-Music3 /
YuE2-3B 选择器。ACE 存在时默认选中并提交 50 步。
主题可展开成按时长设计的英文 Structured Caption；带人声模式还会写、校验歌词，纯音乐
模式要求 `Vocals: None` 并只提交段落标签。YuE2 带人声任务会附带从开头就有人声音符的
显式 ABC，纯音乐任务使用 `cot:"off"`。
上传的参考音频由 WeMM 分析成新的 caption（带人声模式还会生成原创歌词），保留 mood、
timbre 与 rhythm，而不是声称转写或分离源音频。分析步骤不提交音乐任务，用户确认后手动
开始生成。

生成完成后，App5 切回文本/多模态模型自动回评。System One 通过 `audios` 接收生成的
WAV，返回 clean、coherent、pleasant 三个 `noul` 概率，其均值显示为 0–100 分，并以 **99** 分
为达标门槛。带人声任务还要求 vocal-presence 概率至少 0.5，避免总分很高却接受了纯音乐
产物。另一次 WeMM chat 请求提供 issues、summary 与可执行 suggestion。回评失败
不会影响成品的播放与下载。有参考音频且分数低于门槛时，修正操作会结合回评建议重写
caption，但不会自动提交下一次生成。

## Tool 调用

`tools` 以 checkpoint 自己的协议告知模型，直接取自 `zai-org/GLM-5.3-Flash/chat_template.jinja` 而不是自己发明：

```
<tools>
{"name": "get_weather", "description": "...", "parameters": {...}}
</tools>

For each function call, output the function name and arguments within the
following XML format:
<tool_call>{function-name}<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>
```

另一套模板在同一个 wrapper 里嵌套 `<function=NAME>` / `<parameter=KEY>VALUE</parameter>`；`src/tools.c` 把它改写成上面的扁平文法，所以所有 checkpoint 共用一个解析器。包含格式良好的 `<tool_call>` 块的答案会以 `message.tool_calls[]` 返回，并带 `finish_reason: "tool_calls"`；第一个块之前的文字仍留在 `content` 里。

**流式工具调用（DECISIONS §58）。** 流式请求在工具调用生成期间不再一片沉默。模型一写出函数名，三个方言就各自用一个空的 `arguments` 开启调用，随后每完成一个参数追加一片增量；把增量拼起来恰好是最终对象。

| 方言 | 起始帧 | 参数增量 |
|---|---|---|
| chat | 带 `id` / `type` / `function.name` 的 `delta.tool_calls[0]` | `delta.tool_calls[0].function.arguments` |
| responses | `response.output_item.added`（`function_call`） | `response.function_call_arguments.delta` |
| messages | `content_block_start`（`tool_use`） | `content_block_delta`（`input_json_delta`） |

私有字段 `delta.cwick_tool` 仍发给内置控制台。分片由「把在途块的闭合前缀交给同一个 `cwick_tools_extract()`」生成，因此线上字节与最终对象不会互相矛盾，轮末再做一次结算对齐。只有第一个调用走流式（其余调用轮末整体给出），其它方言的块原样回退到轮末全量。

分片也会落在**参数值内部**（DECISIONS §59）：agent 的工具调用通常是一个很长的参数（一段 shell 脚本、一个文件正文），只在 `</parameter>` 处分片会让整个值堆在最后一帧到达。一旦确定这个值只可能是 JSON 字符串（不以 `{ [ " -` 或数字开头，且不再是 `true`/`false`/`null` 的前缀）就开始流式，每 12 字节一帧；尾部空白、未完成的 `</parameter>`、半个 UTF-8 字符一律扣留。数字、布尔与对象值因此仍整体到达，且每个中间前缀都是最终 `arguments` 的字节前缀，拼接的客户端与读最终对象的客户端不可能不一致。

没有任何东西约束 decode，所以失败模式是被处理掉的，而不是靠祈祷它不出现：

- 格式错误或未闭合的 `<tool_call>` → HTTP 500，绝不会把一个只解析了一半的调用交给客户端；
- `tool_choice` 指名了一个模型并未调用的函数 → HTTP 500，并给出指名该函数的消息。

## stdout 上的日志

每一条诊断都写到 **stdout**（`src/log.c`），按行原子、带时间戳：

| 级别 | 开关 | 内容 |
| --- | --- | --- |
| info | （总是） | 启动、内存预算、每个请求一行、每次生成一行、关闭 |
| verbose | `--verbose` | 每请求细节、带 RSS 的 prefill/decode 进度、完整的预算表、cache 与 SSD 计数器 |
| trace | `--trace` | 模型看到和产出的内容：system/user 消息、声明的 tools、渲染后的 prompt、输出，以及每一次 tool 调用 |

```
cwick: [info   +1.34s] [init] OpenAI-compatible server listening on http://127.0.0.1:8000/v1 (model glm-5.3-flash)
cwick: [info  +29.99s] [req 1] POST /v1/chat/completions (249 bytes body)
cwick: [info  +80.23s] [gen] prefill 8/147 — rss 53.75 GiB of 102.40 GiB ceiling, expert cache 36.27 GiB pinned
cwick: [info +366.28s] [req 1] POST /v1/chat/completions -> 503 in 336470.8ms interrupted: shutdown
```

`CWICK_SERVER_LOG=0` 让请求/生成那几行安静下来，`CWICK_SERVER_LOG=verbose` 在不用 `--verbose` 的情况下提高细节级别。

那份 stdout 也可以通过 HTTP 读到。`src/logcap.c` 把 fd 1 和 fd 2 tee 进两个管道；一个 pump 线程把每个字节回显给保存下来的描述符，并把每个完成的行推入一个有界环形缓冲（2000 行 / 4 MiB）。因为 tee 坐在描述符层面而不是 `log.c` 内部，Metal 诊断、Objective-C 的 `NSLog` 输出和零散的 `fprintf(stderr, …)` 也会落进去 —— 而 GUI 最需要的那几行，恰恰正是 `log.c` 从没见过的。

```
GET /v1/logs?since=0&limit=3
{"capture":true,"seq":18,"oldest":1,"dropped":0,"retained":17,
 "lines":[{"n":1,"src":"out","t":1792299405400,"msg":"cwick: … [init] log capture on: …"},
          {"n":2,"src":"out","t":1792299405401,"msg":"cwick: …"},
          {"n":3,"src":"out","t":1792299405402,"msg":"cwick: …"}]}
```

`src` 是 `out` 或 `err`；`t` 是捕获时的墙上时钟，自 epoch 起的毫秒数；`n` 是要续读的游标（`since=last_n+1`）。已经被淘汰的游标会被夹到 `oldest`，而不是返回一个空尾巴；`dropped` 说明有多少行先于其时地消失了，这样客户端在历史不完整时可以如实相告，而不是默默展示一份。

`/v1/logs/stream` 发送 `{"type":"hello","seq":…,"capture":…,"dropped":…}`，然后每行一个 `{"type":"line",…}` 帧，由环形缓冲的条件变量唤醒而不是靠轮询。它在客户端挂断或进程停止时关闭（停止标志在每次等待之间检查，所以即便开着一个 tail，Ctrl+C 也会在 400 ms 内被响应 —— 实测约 230 ms），并且每 15 s 发一个 `: idle` 注释，好让它前面的任何环节都不要把这个连接回收掉。

带上 `--trace`，prompt 和输出就在那个环形缓冲里，因此也就在这些 endpoint 上。这个开关就是为此而设；除非 `CWICK_ALLOW_PUBLIC=1`，监听器只在 loopback 上。

## 鉴权

两种凭据，因为「谁在调用」有两个非常不同的答案：

| | 会话 | API key |
| --- | --- | --- |
| 用于 | 浏览器控制台 | 第三方 agent / 脚本 |
| 获取方式 | 用密码调用 `POST /v1/auth/login` | `POST /v1/auth/keys`（需要会话），或 `--api-key` / `CWICK_API_KEY` |
| 发送方式 | `cwick_session` cookie，或 `Authorization: Bearer` | `Authorization: Bearer <key>` 或 `X-API-Key: <key>` |
| 生命周期 | 12 h，仅内存，重启即消失 | 直到被吊销，以哈希形式持久化 |
| 能否管理 key | 能 | **不能**（401） |

`--password P` / `CWICK_PASSWORD` 启用校验；`--lan` 强制启用；`--api-key` 也强制启用，因为一个不做校验的 key 什么也保护不了。没有给密码时，服务端会生成一个，并在 `auth:` 启动行上打印出来。密码以 PBKDF2-HMAC-SHA256（120k 次迭代、随机盐）持有，从不写入磁盘；五次错误尝试会把该 endpoint 锁定 60 s（`Retry-After`）。

### API key

```bash
# 从控制台会话铸造一个
curl -s -b cookies.txt -X POST localhost:8000/v1/auth/keys \
  -H 'Content-Type: application/json' -d '{"name":"cursor"}'
{"id":"mUDhRy6Ywlyu","name":"cursor","prefix":"cwick_6My8BTo2",
 "created_at":1792342101,"secret":"cwick_6My8BTo2Tso5J5vCmV91cMqlGaluDx6s",
 "note":"shown once; the server keeps only its hash"}

# 列出 / 吊销
curl -s -b cookies.txt localhost:8000/v1/auth/keys
{"keys":[{"id":"mUDhRy6Ywlyu","name":"cursor","prefix":"cwick_6My8BTo2",
          "created_at":1792342101,"last_used_at":1792342104,"enabled":true}]}
curl -s -b cookies.txt -X DELETE 'localhost:8000/v1/auth/keys?id=mUDhRy6Ywlyu'
{"status":"revoked"}
```

这些性质是刻意选定的：

- **160 个随机比特**（`cwick_` + 32 个 base62 字符），以*单个 SHA-256* 存储。PBKDF2 是给低熵的人类密码用的；拉伸一个 160 位的随机秘密什么也换不来，还会给每个请求加税。
- **明文从不持久化**，`auth_keys` 表里只有 `id`、`name`、`prefix` 和哈希。`prefix` 是展示形式（`cwick_6My8BTo2`），这样列表可读，访问日志也可以写 `auth=key:cwick_6My8BTo2` 而从不携带密钥本身。
- **key 能活过重启**；会话不能。agent 只配置一次。
- **key 不能铸造 key。** `POST /v1/auth/keys` 需要会话，对 key 返回 401，所以一个泄漏进日志或备份的秘密无法被用来种下更多。
- key 在会话查找之后才检查，而*会话 token 不是有效的 key*（反之亦然）：两者是分开的，这样泄漏了哪一个可以分辨。
- 畸形的哈希在装载时被拒绝，而不是被静默忽略；一个持久化失败的 key 会从内存里回滚掉，所以内存与磁盘对「什么被接受」永远不会各说各话。

## 切换常驻模型

`--models-dir DIR`（可重复，最多 8 个）让其他本地 checkpoint *可被列出*；在切换请求它之前什么都不会装载。一个目录合格的条件是它含有 `config.json` 以及 `resident/tensors`、`model.safetensors.index.json`、`model.safetensors` 之一；对外宣称的 id 是 `model_type`，其次 `architectures[0]`，再次目录名，重复的以 `@2`、`@3`、… 去重。常驻条目从不改名，所以 `data[0]` 保持稳定。

**「下载好了」不等于「能装载」。** `/v1/models` 与 `/v1/hub/models` 的每个条目都带 `supported`，为 false 时还带 `unsupported_reason`。模型库会下载任意仓库，但只有本构建实现了内核的架构才能变成常驻模型。判定读的是 `config.json` 的 `model_type`（有 `text_config` 时取内层，与装载器读法一致），并且在目录被发现时就算好缓存下来 —— 所以被轮询的模型列表不会在持有生成锁的时候解析配置文件。Web 控制台会禁用不支持条目的切换按钮。本构建实现了 GLM-5.3、DeepSeek-V4.1、MiniMax-M3.1、Qwen3.5、Inkling-2-Mini 与
WeMM-Video-35BA3B 的内核，以及 `cwick setup` 生成的小 checkpoint。WeMM 的外层
`model_type` 是 `wemm_qwen3_5_moe`，服务别名是 **`WeMM-Video-35BA3B`**。

发布版 checkpoint 还会额外宣称一个由目录 basename 导出的*服务名*，因为 `model_type` 是训练运行的产物，没有客户端会猜到（`glm5_next`、`deepseek_v41_text`）：`zai-org/GLM-5.3-Flash` 以 **`glm-5.3-flash`** 提供服务，`deepseek-ai/DeepSeek-V4.1-Flash-1017` 以 **`deepSeek-v4.1-flash-1017`** 提供服务。`/v1/models` 列出的就是这个名，completions 在 `model` 里回显的也是这个名，`/v1/models/switch` 接受的还是这个名 —— checkpoint 自己的 `model_type` 在各处也照旧可用，所以学过旧拼写的东西都不会坏掉。其他 checkpoint 不受影响，保留它们 config.json 里的名字。

WeMM 与其他模型使用同一条校验切换路径和单一常驻槽位：

```bash
curl -s localhost:8000/v1/models/switch \
  -H 'Content-Type: application/json' -d '{"model":"WeMM-Video-35BA3B"}'
```

新进程可运行 `sh ./start.sh wemm`：选择
`./models/tencent/WeMM-Video-35BA3B`、`--context 131072` 与 `--backend metal`，并配置
Web、System One 及其他管线目录。等价的直接命令是：

```bash
./cwick serve --root ./models/tencent/WeMM-Video-35BA3B \
  --backend metal --context 131072 --port 8001 --web --jev
```

`start.sh` 把 stdout/stderr tee 到 `${CWICK_LOG:-./logs/cwick-serve.log}`；可用 `CWICK_LOG`
指定其他文件。服务运行时，同样的日志仍可通过 `GET /v1/logs` 与 `GET /v1/logs/stream` 读取。

```bash
curl -s localhost:8000/v1/models/switch \
  -H 'Content-Type: application/json' -d '{"model":"glm-5.3-flash"}'
```

| 状态 | 响应体 `status` | 何时 |
| --- | --- | --- |
| 200 | `switched` | 新模型已常驻并在服务 |
| 200 | `already_resident` | 空操作：那个 root 已装载 |
| 404 | — | 没有该 id 的目录条目 |
| 400 | `error` | 目标架构在本构建里没有内核，或它的 config 未通过模型契约校验；**常驻模型完全不动** |
| 409 | `error` | 某个槽位忙、有请求在排队、tokenizer 被占用，或正在换模型 |
| 500 | `error` | 旧模型已释放之后，替换引擎或其 tokenizer 装载失败 |

### 切换到图像模型

`MiniMax-H3-Image` 也可以传给 `/v1/models/switch`，但它是一条独立的图像管线，不是另一个文本 checkpoint。用 `cwick serve --img DIR` 配置它的目录（或用 `CWICK_IMAGE_MODEL`；`--img` 优先）。只要配置了目录，它就会以 `cwick.kind:"image"` 出现在 `/v1/models` 中；`/v1/config` 报告 `image_model.dir` 与 `image_model.loaded`。

同一时刻只驻留一个模型。切换到 `MiniMax-H3-Image` 会先释放文本引擎，再打开图像管线，返回 `switched`，已经打开时返回 `already_resident`。启动时带 `--img` 时，文本引擎会在初始化完成后释放，因此只加载图像模型。切回任意文本 id 时会先释放图像管线。没有配置目录时图像切换返回 400；文本生成或图像渲染进行中时切换返回 409，切换期间图像请求返回 503。内置控制台的**设置**标签页走同一个接口，用 `GET /v1/config` 驱动状态标记与按钮。图像请求契约与实测耗时见 `docs/IMAGE.zh-CN.md`。

**校验在拆解之前。** 切换会先重读目标的 `config.json` 并跑一遍完整的模型契约检查（dry-run），只有通过了才释放旧引擎、tokenizer、Metal arena 和前缀缓存。未知的 `model_type` 会被 400 点名拒绝，而不会再掉进默认几何解析器、最后报一个无关的字段缺失（嵌套 config 里 `text_config.pad_token_id` 为 null 时，明明外层有值却报「missing pad_token_id」就是这么来的）。这两种 400 都不释放任何东西：常驻模型继续服务，`cwick:model_loaded` 保持 1，日志里也不会出现 `switching to` / `released`。

换模型进行中时，生成请求会被应答 503 `code:"model_switch"` 而不是排队：它们被校验时所依据的那个模型正在被拆掉。如果**拆解之后**替换才失败（权重损坏、缺张量、tokenizer 装载不了），服务端会带着「没有模型」继续运行，并应答 503 `code:"no_model"`，直到另一次切换成功 —— 它绝不会退回一个半初始化的引擎。此时 `cwick:model_loaded` 为 `0`。`cwick:model_info` 有意保留上一次的标签（指标名和标签在一个进程生命周期里必须稳定），所以监控面板要用这个 gauge 来区分「在服务」与「没有模型」。

`GET /v1/config` 报告本进程正在以什么运行：

```json
{"model":"…","model_root":"…","host":"127.0.0.1","port":8000,"slots":1,
 "max_tokens":1000000,
 "max_request_bytes":8388608,"context_window":512,"catalog_size":2,
 "web":true,"verbose":true,"trace":false,
 "prefix_cache":{"enabled":false,"block_tokens":4096},
 "image_model":{"dir":"./models/MiniMaxAI/MiniMax-H3-Image","loaded":true},
 "log_capture":true,"log_retained":300,"models_dirs":["/models"]}
```

这里刻意没有写 endpoint：上下文窗口、内存比例、槽位数量和字节上限都在装载期决定，所以通过 HTTP「更改」它们会是一句谎话。`0` 表示没有限制。

## 决策

`--jev`（或 `CWICK_JEV=1`）开启决策端点。它用**已经常驻**的模型作答：不加载第二个
checkpoint、不做微调、不起第二个进程。对外发布的路径是 `/inference/v1/systemone`，所以
把客户端指向 `http://host:port/inference` 就能打到它；`/v1/systemone` 与 `/systemone`
是短写法。三条路径的 `GET` 与 `POST` 行为一致。

`POST /v1/systemone`

```json
{"model": "glm-5.3-flash",
 "state": {"board": ["X", null, "O"], "turn": "O"},
 "questions": {
   "move": {"type": "choice", "instructions": "哪一格让 O 的胜率最高？",
            "criteria": {"c0": "左上", "c4": "正中"}},
   "risk": {"type": "score", "instructions": "O 离输有多近？",
            "criteria": ["稳", "吃紧", "已输"]},
   "accept": {"type": "noul", "instructions": "O 是否已经三连？",
              "criteria": {"true": "O 已三连", "false": "还没有"}}
 }}
```

- `state` 必填且非空。字符串原样使用；其它 JSON 值（对象或数组）会被序列化后放进
  `<state>`，所以把状态存成 JSON 的调用方，看到的就是自己的字段。
- `questions` 是「调用方自己的 id → 问题」的映射，这些 id 会作为 `answers` 的键回来。
  每个问题都要有 `type`（`choice` / `score` / `noul`）与 `instructions`（用自然语言写的
  问题本身）。这里没有兜底文案：用一个错问题去决策，比拒绝更糟。
- `choice` 的 `criteria` 是对象（key → 描述）或名字数组；返回 `choice`、`probabilities`
  与 `confidence`。
- `score` 的 `criteria` 必须是 2 到 10 个档位描述、从低到高排列；返回概率加权索引、
  `legend` 与 `probabilities`。
- `noul` 的 `criteria` 描述陈述的两侧——`{"true": …, "false": …}` 或二元数组（真在前），
  返回 `noul` = P(陈述成立)。两侧在内部是固定顺序的，所以即使 body 先写 `false`，
  报出来的仍是 P(true)；不写 criteria 就是 yes/no。
- 一次请求最多十个问题、每个问题最多 26 个选项；每个问题一次 prefill，同一问题的所有
  选项共用那一次前向，不 decode 任何 token。WeMM 每个请求只解码、嵌入媒体一次，然后
  每个问题各做一次完整的媒体感知 prefill。
- `model` 可选；写了就必须是常驻 checkpoint（服务别名或 `model_type`，大小写不敏感）
  ——其它一律 400 并点名常驻模型，因为一个挂在过期 id 下的决策，与一个正确的决策在
  调用方看来无法区分。
- `temperature` 只缩放读数分布（默认 1.0）；这里不采样，所以同一个请求在同一个
  checkpoint 上是确定性的。
- `stream`、非 `"none"` 的 `reasoning_effort`、未关闭的 `thinking` 块一律点名拒绝：
  决策是一个 JSON 对象，不生成 token、不做推理轮。WeMM 接受有序的顶层 `images`、
  `audios`、`videos` 数组，元素是内联 base64/data-URL 字符串；Inkling 接受
  `images`/`image`；其他家族拒绝媒体。

响应：

```json
{"object": "systemone.decision", "model": "glm-5.3-flash",
 "adapter": {"family": "glm", "prompt": "glm-chat-closed", "readout": "letter",
             "letters": 26, "letters_total": 26, "first_missing": null,
             "space_lead": true},
 "answers": {"move": {"type": "choice", "choice": "c4",
                      "probabilities": {"c0": 0.12, "c4": 0.88},
                      "confidence": 0.76},
             "risk": {"type": "score", "score": 1.7,
                      "legend": {"0": "稳", "1": "吃紧", "2": "已输"},
                      "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6},
                      "confidence": 0.4},
             "accept": {"type": "noul", "noul": 0.02}},
 "usage": {"input_tokens": 118, "cached_input_tokens": 0, "output_tokens": 0,
           "prefilled_tokens": 118, "reused_tokens": 0}}
```

`answers` 里每种题型只给该题型承诺的东西：`noul` 是一个概率，`choice` 是最可能的 key
加整体分布，`score` 是期望档位加逐档分布与把下标映射回描述的 `legend`。

`confidence` 是 `(K·Σp² − 1)/(K − 1)`：均匀分布为 0，点质量为 1。它说的是模型有多集中，
不是它有多可能答对。

`usage.cached_input_tokens` 是参考协议里「从缓存提供的 state token 数」这一字段；
`prefilled_tokens` 与 `reused_tokens` 并列给出，因为日志行报的就是这两个数，调用方
能直接看到节省，而不用推算。

`GET /v1/systemone` 返回同样的 `model` 与 `adapter`，外加各项上限（`questions_max`、
`options_max`、`state_max_bytes`、`instructions_max_bytes`、`levels_min`、
`levels_max`）。适配器由常驻 checkpoint 解析而来：GLM 与 DeepSeek
用"思考块已关闭"的对话轮，MiniMax 用普通对话轮，Qwen3.5 用不思考轮，Inkling 用支持
图像的对话轮，WeMM 用 `wemm-chat-closed`；选项字母则对已加载的 tokenizer 探测。
每次 `POST /v1/models/switch` 之后都会重新解析，所以切换同时换掉权重和接口。
`make jevprobe` 只读 tokenizer、不加载权重，打印字母表。

错误码沿用参考协议的分类，因为调用方对此能作出反应：body 根本不是决策请求（JSON 损坏、
缺必填字段、问题不合法）→ **422**；请求本身合法但本服务不提供（模型名过期、超上限、
不支持的字段、分词器无法把某个选项拼成单 token）→ **400**；body 超过请求体积上限 →
**413**；没有模型或队列已满 → **503**（该端点占用生成槽位，所以决策与对话轮不能重叠）。

**与参考文档的差异（有意为之，写在这里免得调用方自己踩）。**

| 参考协议 | 本实现 |
|---|---|
| 一次最多 256 个问题 | 10 个（一个 state 配一小把问题） |
| `choice` 最多 208 个选项 | 26 个——读数就是每个选项一个字母 token |
| `model` 是 `accounts/x/models/y` 这样的路径 | 常驻模型的服务别名或 `model_type` |
| 没有 `temperature` | 有，只缩放读数（扩展） |
| 响应只有 `model`/`answers`/`usage` | 另加 `object` 与 `adapter`（扩展） |
| 另有 OpenAI 形状的 `/v1/decisions` | 未实现 |

`state`（4 MiB）、题面（64 KiB）、`score` 档位（2 到 10）与请求体积上限都与参考一致。


**日志。** 所有行都写到 stdout，带系统时间与请求编号 `[req N]`。一次
`POST /v1/systemone` 依次打印：请求（`decision: N question(s) ... stream=false
thinking=off`）、每个 prefill 一行 `question i/N`、引擎的
`prefill ... decision readout` 开始行、逐 token / 逐层进度心跳、
`prefill done: N tokens in X ms (Y tok/s)`、每个问题的读数
（`-> key p=... (runner-up ...), confidence=...`），以及
`decision done: N question(s), T input tokens, P prefilled (R reused), W ms wall,
R tok/s prefill`。
被拒时打印 `systemone: decision refused — <原因>` 和原有的 4xx 访问日志。
`--trace` 额外打印每个问题渲染后的 prompt（system + user）与完整决策对象。
决策运行期间 `cwick:prefill_*` 指标同步变化，所以 `/v1/metrics` 与控制台也能
看到这次 prefill。进度行只对在线 HTTP 请求输出：CLI 数值校验工具调用
`cwick_engine_prefill_logits` 时没有绑定请求标签，保持静默，机器可读输出不变。

**共享前缀。** 一个请求里的每个问题都以同一段 `system + <state>` 开头，所以端点先编码全部
问题、取最长的公共 **token** 前缀、只 prefill 它一次，之后每个问题只付自己的尾巴
（`question i/N: prefill S tokens, P reused from the shared prefix`）。`usage` 里同时给出
`input_tokens`、`cached_input_tokens`、`prefilled_tokens` 与 `reused_tokens`，节省是
看得见的，不用推算。

这条路径只在「跨 token 状态按位置寻址、且能被精确续写」的后端上启用。MiniMax（GQA + KV）
与不中断的 prefill 逐位相同——实测三问请求 `|dp| = 0.0`、选择完全一致。DeepSeek（压缩 KV +
indexer pool）与 GLM（DeltaNet/DSA pools）的状态是累积的，在任意位置重写并不能撤销：同一个
请求在它们上面会改变答案（`|dp|` 0.56 与 0.41），因此两者保留 N 次完整 prefill。
WeMM 与其他带媒体请求也会重置状态，每个问题付一次完整 prefill；WeMM 只复用已算好的
媒体 embedding，不复用部分 prefill 的文本状态。`CWICK_JEV_NO_PREFIX_REUSE=1` 可强制关闭，
`CWICK_JEV_REUSE_ALL=1` 可在其它后端上开启用于测量。完整推理与全部实测数据见
`docs/DECISIONS.md` §44。

## 应用存储

`--store FILE`（或 `$CWICK_STORE`，否则 `~/.cwick/apps.db`）指定那个 sqlite 文件，它保存内置应用自己的数据。它以 WAL 和 `synchronous=NORMAL` 打开，包在一个 mutex 里（每个连接有自己的线程，而一步棋不能排在一次 decode 后面），并用 `IF NOT EXISTS` 创建：

```sql
app_kv     (app_id, k, v, updated_at)                PRIMARY KEY (app_id, k)
app_games  (app_id, game_id, started_at, ended_at, outcome, moves)
app_events (id INTEGER PK, app_id, game_id, seq, ts, kind, payload)
```

```bash
curl -s localhost:8000/v1/store
{"enabled":true,"mode":"per-app","dir":"/Users/me/.cwick/apps",
 "primary":{"path":"/Users/me/.cwick/apps/auth.db"},
 "apps":[{"app":"tictactoe","path":"/Users/me/.cwick/apps/tictactoe.db",
          "games":1,"events":6,"kv_rows":1}],
 "path":"/Users/me/.cwick/apps/auth.db","games":0,"events":0,"kv_rows":0,
 "bytes":4096}

curl -s 'localhost:8000/v1/store?app=tictactoe'   # 单个应用自己的数字
{"enabled":true,"mode":"per-app","app":"tictactoe",
 "path":"/Users/me/.cwick/apps/tictactoe.db",
 "games":1,"events":6,"kv_rows":1,"bytes":20480}

curl -s -X PUT localhost:8000/v1/apps/tictactoe/state \
  -H 'Content-Type: application/json' \
  -d '{"key":"score","value":{"wins":2,"losses":1,"draws":0,"games":3}}'
{"status":"ok","written":1}

curl -s -X POST localhost:8000/v1/apps/tictactoe/events \
  -H 'Content-Type: application/json' \
  -d '{"game_id":"g1","seq":0,"kind":"human","payload":{"cell":4,"board":["","","","","X","","","",""]}}'
{"status":"ok"}

curl -s 'localhost:8000/v1/apps/tictactoe/events?game_id=g1'
{"app":"tictactoe","events":[{"id":1,"seq":0,"ts":1792337681,"game_id":"g1",
  "kind":"human","payload":{"cell":4,"board":["","","","","X","","","",""]}}]}
```

要紧的规则：

- 每个值和 payload 都必须是 JSON；它们**按到达时的确切文本存储**并原样返回，所以应用的字段能活过一次往返（包括数字格式 —— `0.42` 仍是 `0.42`）；
- 每个值/payload 1 MiB，每次读取 5000 行，`id` 为 `[A-Za-z0-9_-]{1,64}`；
- 坏的应用 id（`../etc`、引号、空格）是 400，绝不是被转义后的查询；
- `DELETE /v1/apps/<id>/games?game_id=G` 在一个事务里删掉比赛**及其**事件，因为一个被删了一半的比赛会留下孤立的步骤，而回放视图会把这些步骤显示成没有父级；
- 打不开的 store 会在启动时记录日志并应答 503；服务端继续服务模型，而井字棋应用退回到 `localStorage`（它本来就一直往那里镜像）；
- 每个应用的数据库是一个在首次使用时打开的独立 sqlite 句柄，并在一个 mutex 下缓存，所以一个浏览器标签页和局域网里的一部手机看到的是同一个文件，而无需每个请求都重跑一遍 schema。在代码检出目录里用 `--store ./apps` 会把它们放在应用源码旁边；`tools/embed_web.c` 在嵌入 `apps/` 时会跳过每一个数据库后缀，因此运行时数据从不进入二进制。

这些 endpoint 与模型处在同一个单用户登录之后：`/v1/store` 不在公共 API 允许列表里，所以未鉴权的请求是 401，而应用页面的导航是 302 到 `/login?next=…`。

## 停止

`Ctrl+C`（SIGINT/SIGTERM）会停掉服务端。空闲时到达的信号通过一个 self-pipe 打断 `poll()` 循环（macOS 在 handler 返回后会重启 `accept()`，这就是为什么旧的循环要等到下一个请求到来才注意到 Ctrl+C）。在 decode 中途到达的信号会在下一个 token 边界中止生成 —— 在途请求收到 OpenAI 形状的 503 `server is shutting down (interrupted)` —— 然后监听器关闭，进程退出。第二次按 Ctrl+C 会立即退出（状态码 130）。

## 用法

```bash
./cwick serve --root <model-root> --host 127.0.0.1 --port 8000 --verbose
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm_5_3_flash_synthetic","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
```

除非你自己加上鉴权和网络边界，否则把服务端留在 loopback 上。

## 模型库

五个 endpoint，都在生成槽位**之前**应答：目录检索慢、或者正在下载几百 GiB 权重，都不能把
一次对话排在后面。它们由同一个进程、同一个登录会话提供；浏览器不直连远端，因此也不存在
CORS 问题。

| 方法 | 路径 | 应答 |
|---|---|---|
| GET | `/v1/hub/search?q=<text>&limit=<n>` | `{"models":[…],"count":N,"endpoint":…,"error":…}` —— 远端目录的精简投影：id、下载量、点赞、tags、pipeline tag、是否 gated/private。`limit` 为 1–50（默认 12）。 |
| GET | `/v1/hub/models` | `{"root":"./models","models":[…]}` —— 库根下的每个模型目录，含字节数、文件数、未完成字节、`complete`、`resumable`、`supported`、`kind`（`text` 或 `image`）、图像模型专有的 `served_id`，以及不支持时的 `unsupported_reason`。 |
| DELETE | `/v1/hub/models/<name>` | 删除已下载的 checkpoint。200 `{"deleted":true,"path":…,"bytes":N,"files":N}`；名字未知或不安全 404；常驻模型、或有下载线程正在写入该目录 409。 |
| GET | `/v1/hub/downloads` | `{"jobs":[…]}` —— 实时任务表：状态、进度、字节、分片、当前文件、速率、ETA、错误，以及重试状态（`attempts`、`max_attempts`、`retry_in_seconds`）。 |
| POST | `/v1/hub/download` | body `{"repo":"owner/name"}` → 一个任务对象。对已在下载的仓库是幂等的。 |
| POST | `/v1/hub/download/<id>/<动作>` | `pause` / `resume` / `retry` / `cancel` → 更新后的任务对象。 |

状态流转：`queued` → `listing` → `running` → `done`，出口为 `paused`、`error`、
`canceled`。页面轮询 `/v1/hub/downloads`，没有推送流，任务表是唯一共享状态。

**文件落在哪。** `./models/owner/name/<path>`，并写一个 `.cwick-repo` 标记保存完整仓库 id。
启动扫描同时识别扁平的 `./models/<name>` 与 `owner/name` 两层布局并把它们登记进模型目录，
所以上一轮下载的 checkpoint 开机即可切换；本轮进程内下载完的，则由
`POST /v1/models/switch` 按需发现。文本 checkpoint 只有存在 `config.json`
且没有任何 `.incomplete` 残留才算「完整」。图像管线用 `model_index.json`
代替 `config.json`：清单声明它是图像管线，且 transformer、VAE、文本编码器、
tokenizer 与融合头分片都在，同样没有 `.incomplete` 残留时，才算完整。它以
`kind:"image"` 与 `served_id:"MiniMax-H3-Image"` 列出；模型 tab 用这个 id
热切换，即使服务启动时没有 `--img`，也会从模型库里找到该目录。

**删除。** `DELETE /v1/hub/models/<name>` 接受 `owner/name`、裸目录名，或扁平的
`./models/<name>` 条目。名字会先做百分号解码；含 `..`、反斜杠、绝对路径、空分量或 `.`
分量的名字直接拒绝；解析出的目录在 realpath 之后必须严格位于库根之内，库根本身永远不可删。
删除是递归的，且不跟随符号链接。常驻模型返回 409（先切走）——删掉正在运行引擎已映射的权重会
把它弄坏；仍有下载线程在写入的目录也返回 409（先取消任务），否则一次可续传的传输会变成损坏的
一份。删除成功后，同一请求内会把 catalog 条目一并移除，所以 `/v1/models` 与磁盘保持一致；
指向该目录的已结束任务会被标为 `canceled`，不再继续宣称 `done`。

**断点续传。** 传输中的文件写入 `<目标>.incomplete`，大小与目录清单一致时才 rename。暂停、
出错、进程被杀、重启，留下的是同一种状态；下一次发 `Range: bytes=<size>-` 接着追加。所有
尺寸都是 64 位（`curl_off_t`），单个文件超过 100 GiB、整个仓库几百 GiB 都不会撞上 2 GiB /
4 GiB 的假设。若远端忽略 `Range` 而返回 `200`，会先截断部分文件再写，不会把两份拼在一起。
`LOW_SPEED_TIME` 会把卡死的传输变成一次可重试的失败，而不是一根永远停在 93% 的进度条。

**自动重试。** 目录清单或分片传输失败后，worker 原地按指数退避重试（1 秒、2 秒、4 秒……
封顶 30 秒）。每次尝试都从 `.incomplete` 大小用 `Range` 续传，绝不重下已在盘上的字节；某一步
成功就把计数归零 —— 预算是按「卡住的那一步」算，不是按整个任务算。退避期间任务保持
`running`，并给出 `attempts`、`max_attempts` 和实时倒数 `retry_in_seconds`，页面显示
`自动重试 N/M · X s 后` 徽标。只有预算耗尽（默认 5 次）才以 `error` 结束，并保留最后一次
真实原因加 `gave up after N attempts` 后缀。等待每 100 ms 检查一次，所以 `pause` / `cancel`
/ 退出都能立刻生效。`CWICK_HUB_RETRIES` 可覆盖预算（0 关闭重试、回到快速失败）。

**目录服务地址。** 默认 `https://hf-mirror.com`；`CWICK_HUB_ENDPOINT` 优先，其次
`HF_ENDPOINT`（与 `download_model.sh` 读的是同一个变量）。`GET /v1/config` 里的
`model_library` 是库根、`model_catalog` 是目录服务地址。

这些 endpoint 刻意**不做**的事：加载权重、更换常驻模型、剪枝或量化 checkpoint。允许下载一个
引擎尚未实现其架构的仓库——它会在清单里标为 `supported:false`，对它的切换请求会在**常驻
checkpoint 被卸载之前**以 400 点名架构拒绝。
