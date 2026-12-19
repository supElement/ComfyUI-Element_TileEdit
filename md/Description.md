# Element_TileEdit 参数手册

---

## TiledUpscale（一体化节点）

一次性完成：放大 → 分块 → 逐块重画 → 羽化合并。

### 输入端口

| 端口 | 类型 | 必接 | 说明 |
|---|---|---|---|
| `model` | MODEL | 是 | 采样模型。可先接补丁节点。 |
| `vae` | VAE | 是 | 编解码用。 |
| `image` | IMAGE | 是 | 源图像。 |
| `clip` | CLIP | 是 | 正/负条件都从这里编码。不接会直接报错。 |

### 输出端口

| 端口 | 类型 | 说明 |
|---|---|---|
| `image` | IMAGE | 最终合并图。 |
| `split_images` | IMAGE 列表 | 每块的源 crop（重采样前）。用于调试或对比。 |
| `resampler_images` | IMAGE 列表 | 每块重画后的结果。 |
| `grid` | GRID | 结构化 JSON。一体化内部已用完，一般不需要接。 |

### 参数

| 参数 | 类型 | 默认 | 说明 | 注意事项 |
|---|---|---|---|---|
| `upscale_by` | FLOAT 1.0–16.0 | 1.0 | 先放大几倍再分块。 | `1.0` 不放大，但依然会分块重画。>1 会先用 lanczos 放大。 |
| `tile_mode` | BOOLEAN | True | ON = 按行列切（用 `columns/rows`）；OFF = 按尺寸切（用 `tile_size`）。 | 切换会**隐藏/显示**对应控件，但隐藏的数值不会丢失（`converted-widget` 保留原值）。 |
| `columns` | INT 1–16 | 2 | 横向列数。 | 只在 `tile_mode = ON` 时生效。 |
| `rows` | INT 1–16 | 2 | 纵向行数。 | 只在 `tile_mode = ON` 时生效。 |
| `tile_size` | INT 0–4096 (step 16) | 0 | 每块的生成分辨率。 | 只在 `tile_mode = OFF` 时生效。`0` = 自动（长边约 4 块，落在 1024–1536）。**identity-edit LoRA 建议每块 ≤ 2MP**。 |
| `overlap` | INT 0–2048 (step 16) | 0 | 相邻块重叠像素。 | `0` = 自动（15% tile 尺寸，上限 256px）。**非 0 值原样使用，不设上限**。接缝明显就加大。 |
| `feather` | FLOAT 0–1 | 1.0 | 合并时的羽化强度。 | 越小接缝越硬。用 smoothstep 曲线过渡，不是线性。**一体化按分块边缘起算过渡带**，与拆分版 Merge 的"两块锁定带之间"语义不同。 |
| `seed` | INT | 0 | 采样种子。 | 每块的种子会基于此做确定性偏移，改它会影响所有块。 |
| `steps` | INT 1–10000 | 8 | 每块采样步数。 | `reference_strength` 列表与它**严格一一对应**。 |
| `cfg` | FLOAT | 1.0 | CFG。 | **> 1 才会在 in-context / grounded 分支额外编码负条件**。用 Krea 2 in-context 时通常保持 1.0。 |
| `sampler_name` | SAMPLERS | euler | 采样器。 | — |
| `scheduler` | SCHEDULERS | simple | 调度器。 | — |
| `denoise` | FLOAT 0–1 | 1.0 | 重画强度。 | 对内部调度透明：denoise 只改 sigma 范围，不改前向次数，所以不影响 `reference_strength` 的逐步对应关系。 |
| `reference_mode` | BOOLEAN | False | ON = Krea 2 identity-edit（`[text | source | target]` in-context 布局）；OFF = 通用 conditioning 路径。 | **只对 Krea 2 有效**。非 Krea 2 模型打开会**自动回落**到 conditioning 并打 warning。打开时 `clip` 必须接。 |
| `redo_first_tile` | BOOLEAN | True | 所有块跑完后，重画第一块一次，让它参考已完成邻块。 | 只有块数 > 1 时生效。会多一次采样开销。 |
| `grounding_px` | INT 0–4096 (step 32) | 768 | 文本编码器视觉槽尺寸。 | Qwen Edit 2509/2511：面积桶，`0` 或 `≥384` = 官方 384×384；Qwen Image 2.1：**忽略**；Krea 2：限制 vision 输入最长边，`0` = 用 tile 尺寸；MiniMax-H3-Image：vision 短边，`0` = 官方 1024。 |
| `reference_strength` | STRING | `"1.0,1.0,0.95,0.9,0.8"` | 逐 step 参考强度列表。 | 数量少则重复末值，多则只用前段。分隔符：`, ， 、 : ： ; ； 空格`。`1.0` = 原行为；`0.0` = 该步完全无参考；`0/1` 走 binary 单前向；`0~1` 之间走 guidance **双前向**（≈cfg=2 算力）。全 1 列表零开销。 |
| `prompt` | STRING 多行 | `"enhance quality preserving all the details"` | 正条件。 | **不能为空**（正条件端口已移除，这是唯一来源）。 |
| `negative_prompt` | STRING 多行 | `""` | 负条件。 | 留空 = 编码空字符串。 |

### 分支行为（自动，无需手动选）

| 模型条件 | 走哪条 | 备注 |
|---|---|---|
| `reference_mode=True` 且是 Krea 2 | in_context | `[text | source | target]` 布局。 |
| MiniMax-H3-Image（自动识别） | grounded 子分支：vision 图 + `minimax_refs` 参考，每步原样重注入 | 仅图像模型；H3 视频模型只在拆分版工作流里支持。 |
| prompt 非空 且 tokenizer 处理图像 且 **非** FLUX.2 系 | grounded_conditioning | 每块原始像素进 vision 槽，不挂 `reference_latents`。 |
| 其余 | 通用 reference-latents | 每块挂本块 latent。 |

> **FLUX.2 / klein 永远走 reference-latent 路径**，强行 grounded 会破坏条件分布。

---

## ElementTileSplit（拆分版第一步）

纯几何分块 + 图像源接入，无模型依赖。后端执行时会**全量重算几何**，前端 UI 只做预览。

<img width="1005" height="1145" alt="image" src="https://github.com/user-attachments/assets/9785fe15-b11a-4789-a05e-f09e48b97855" />

---
### 输入端口

| 端口 | 类型 | 必接 | 说明 |
|---|---|---|---|
| `image` | IMAGE | 否 | **优先于 UI 上传图**。不接时用 UI 拖拽/粘贴的图。 |
| `layout_data` | STRING | — | 内部隐藏 widget，承载 UI 状态 JSON。**不要手动编辑**。 |

### 输出端口

| 端口 | 类型 | 说明 |
|---|---|---|
| `tile_info` | TILEINFO | 打包对象，含分块图 / 源图 / 提示词 / mask / grid。接 **Element Tile Info** 展开成具体端口。 |

> 节点内预览（`ui`）照旧显示，不需要连线。

### 三种模式

| 模式 | 行为 | 备注 |
|---|---|---|
| `by Manual` | 手画框。每层可调 upscale / cols / rows / prompt。 | 支持 `fill gaps` 自动补框外区域；支持 YOLO / SAM3.1 自动检测生成框图层（见下方"自动检测 bbox"）。 |
| `by count` | 按 `unified.columns × unified.rows` 均匀切。 | **忽略所有手画框**。 |
| `by size` | 按 `unified.tile_size` 摊分块。 | **忽略所有手画框**。 |

### UI 顶部控件

| 控件 | 默认 | 说明 | 注意事项 |
|---|---|---|---|
| `▶` | — | 仅运行到此节点（isolated prompt）。 | 不跑下游，只为看预览。 |
| `📂` | — | 选本地图上传。 | — |
| `by Manual / by count / by size` | Manual | 切模式。 | 切换不会丢手画框数据，但切到 count/size 时**不生效**。 |
| `Div` | 16 | 对齐基数（2–256，step 2）。 | 一般不动。所有坐标/尺寸都吸附到它；**输入图像本身无需被 `div` 整除**。 |
| `U-upscale` | 2.0 | 统一放大倍数（0.1–16）。 | 输出尺寸 = `round(源 × 它)`，与 `div` 无关；分块画布只在内部按 `div` 上取整，生成分辨率则按 `div` 取整。 |
| `Cols / Rows` | 2 / 2 | count 模式的行列。 | 只在 count 模式生效。 |
| `tile` | 1024 | size 模式的目标尺寸。 | 只在 size 模式生效。 |
| `overlap px / %` | 64px | 重叠。点 `px` / `%` 按钮切换单位。 | 两种都改，只有当前激活的生效。**不设上限**，填多少用多少。 |
| `edge mask` | 关 | 把 overlap 外圈用 mask 锁住：采样时该带不重绘，只作参考；Merge 端自动剔除。 | 必须把 Element Tile Info 的 `tile_masks` 接到 Encode（该端口已设为必填，未连会直接报错）。详见下方"锁边"。 |
| `lock` | 90% | 锁边带宽 = `overlap/2 × lock%`（0–100%）。 | 默认 90。100 = 半边 overlap 全部锁住，Merge 剔除会饱和在 `overlap/2`，重叠区几乎没有参与合成的重绘内容，一般不建议常用。 |
| `feather` | 50% | 锁定带**内部**的羽化比例（0–100%，相对锁定带宽度）。 | 外沿恒为 mask=0，向块内渐变到 1，不侵占带外的可重绘区；100% = 渐变正好覆盖整条锁定带。Merge 只剔除锁定带本身。 |
| `fill gaps` | 开 | 自动补框外未覆盖区域。 | 只对 manual 模式有效。 |
| `max side` | 1536 | 补块的最大边长。 | 只对 fill gaps 补块有效。 |

### 锁边（edge mask）

开启后，只对**有邻居的边**锁住外圈一段（画布外沿不锁）：

- **锁定带** = `overlap/2 × lock%`，比例折算到生成分辨率后写入采样 `noise_mask`：这一段不重绘，只作为参考。大幅改风格时能防止内容漂移。
- **`feather`** 是锁定带**内部**的羽化比例（0–100%，相对该边的锁定带宽度）。羽化只向 `mask=0` 一侧腐蚀：外沿始终为 0，越往块内越接近 1，到锁定带内沿正好到 1；**不会侵占锁定带以外的可重绘区**。`0%` = 硬边；`50%` = 外半段实锁、内半段渐变；`100%` = 整条锁定带都是渐变。
- **Merge 只剔除锁定带本身**（`≤ overlap/2`），不再额外加 `feather`，因为羽化已经完全落在带内。剔除是硬切，过渡交给 Merge 自己的 `feather`。
- 每边最多剔到 `overlap/2 − 1px`。`lock=100%` 时正好顶到中线并触发限幅 + warning，留给 Merge 羽化的中段几乎没有，一般不建议。
- **手绘块的倒角同步锁定**：锁定带会沿圆角绕过去。采样轮廓 = 外扩轮廓按锁定带宽整体内缩（圆角**同心**内缩：圆心不变，半径从 `r + overlap/2` 减到 `r + overlap/2 − 锁定带`），所以倒角处的 `mask=0` 是一条与直边等宽的带，而不是把整个倒角切成一大片黑角。没有倒角（半径 0）的框完全走原来的四边带逻辑。与直边带一致：轮廓内侧恒为 1（可重绘），羽化落在轮廓**外侧**的锁定区，从轮廓向外按 `feather` 宽度渐变到 0（不是硬切）。一个角涉及两条边时按较大的锁定带内缩；贴画布边（无邻居）的一侧带宽为 0。
- 例：`overlap=100px, lock=50%` → 锁定带 25px；`feather=100%` → 这 25px 全部是渐变（外沿 0 → 内沿 1）；`feather=50%` → 外 12.5px 实锁、内 12.5px 渐变。
- 链路：Element Tile Info 的 `tile_masks` → Encode 的 `tile_masks`，**必接**。Encode 已把该端口设为必填，未连接时 ComfyUI 在排队阶段就会报错，不会跑完采样才发现锁边没生效。

---

下面图示以 Tile01 为例，Tile02 镜像，feather 示意只适用于 split 节点；merge 节点的 feather 在同层两块手绘块之间取锁定带之间的可重绘区；对背景一侧则以手绘框边为 50% 点、向外只到本块剔除边界；倒角按以手绘圆弧为 50% 的径向斜坡过渡。  

<img width="2168" height="1133" alt="image" src="https://github.com/user-attachments/assets/3bf328fb-66ef-48bc-ac77-df8c6cdedacb" />

---
### 锁边的模型适用性

锁边不绑定 Qwen Image 2.1，**所有走 ComfyUI 标准采样器的模型都能用**（Qwen Image 2.1、Qwen Edit 2509/2511、Krea 2、FLUX.1、FLUX.2/klein、SD3.5、SDXL 等）：

- 采样端：Split/Encode 只是把锁定带写进 latent 的 `noise_mask`，ComfyUI 会让每个采样步在该带内保留输入 latent，因此与模型结构无关。只有绕过 `noise_mask` 的第三方自定义采样器不生效。
- Merge 端：剔除锁定带、两块锁定带之间的过渡都是纯几何运算，与模型无关。
- **分辨率差异**：锁定带的量化精度 = 模型 latent 的降采样倍数。8× 模型（Qwen Edit 2509/2511、Krea 2、FLUX.1、SD3/SDXL）约 8px 一格，16× 模型（Qwen Image 2.1、FLUX.2/klein）约 16px 一格。同样的 `lock`，16× 模型上锁定带更"软"，建议锁定带至少覆盖 2 个 latent 格（8× 模型 ≥16px，16× 模型 ≥32px）。
- **边界残留宽度因模型而异**：即使做了羽化，mask 边界附近仍可能残留一小条没完全重绘的区域。identity-edit / in-context 类（Krea 2）和大 denoise 配置残留更宽，inpaint 训练过的模型更服帖。所以 Split 的 `feather` 和 Merge 的 `feather` 都做成了可调项。
- 没做过 inpaint/mask 训练的模型（FLUX.1 dev、SD3.5、SDXL base 等）也能工作，只是边界风格过渡可能更生硬，建议加大 `overlap`（并适当降低 `lock`，给 Merge 羽化留出中段）。

### UI 右侧 Layers 面板

| 控件 | 说明 | 注意事项 |
|---|---|---|
| `alone` | 允许每层使用独立 upscale。 | 不勾 = 所有层统一用 `unified.upscale`。勾了才能改每行的 `upscale`。 |
| 每行 `upscale` | 该层独立放大倍数。 | 只有 `alone` 勾了才生效。 |
| 每行 `cols / rows` | 该层内部再切几列几行。 | 1×1 = 不切。切出来的每块都有 fade。 |
| `✕` | 删除该层。 | — |
| 拖拽行 | 调整图层顺序。 | 影响最终 tile 顺序，不影响几何。 |
| `G` 行 | 显示补块数量与 max side。 | 只读。 |
| `U` 行 | count / size 模式下的只读摘要。 | 显示 tile 数，不显示具体位置。 |

### UI 底部提示词面板

| 控件 | 说明 |
|---|---|
| `layer prompt` | 编辑**当前选中框**的提示词。 |
| `global prompt` | 编辑**所有块共用**的提示词。 |
| `add` | 勾选 = 全局词追加到局部词后（`局部, 全局`）；不勾 = 有局部词用局部词，没局部词才用全局词。 |
| `positive prompt` | 当前编辑目标的正条件。 |
| `negative prompt` | 当前编辑目标的负条件。 |

### 自动检测 bbox（YOLO / SAM3.1，仅 `by Manual` 模式）

<img width="926" height="1053" alt="image" src="https://github.com/user-attachments/assets/496971fb-fc51-4add-b3aa-3ba8c626d964" />

<img width="924" height="1053" alt="image" src="https://github.com/user-attachments/assets/33fbcb66-6886-428c-b3ad-de93d47dab43" />

`by Manual` 模式下，除了 `Ctrl + 拖拽` 手动画框，还可以用检测模型自动找出画面中的目标（人脸、手、人物、物体等）并生成框图层。检测控件组独占一行，位于 `layer prompt / global prompt` 行**上方**，切到 `by count / by size` 时整组隐藏；不选模型时该行不参与任何计算。

```
[sam3.1 ⇄] [模型下拉 ▾] [提示词 / 过滤框] classes: face  conf 0.5  max 8    force ☑ [detect]
[layer prompt] [global prompt]  add ☑                                applies to every tile
```

| 控件 | 说明 |
|---|---|
| 双态按钮 `yolo` / `sam3.1` | 显示当前检测后端，点击在两种状态间切换。两种状态各自保存「模型 / 提示词（过滤）/ conf」，互不影响；切到 `sam3.1` 时提示词输入框自动加宽一倍（86px → 172px）。 |
| 模型下拉 | 一个下拉按状态复用选项：`— off —` = 关闭自动检测；YOLO 状态按目录分组列出 `models/yolo`、`models/ultralytics/bbox`、`models/ultralytics/segm` 下全部 `.pt` / `.safetensors`（同一模型两种格式并存时只列 `.safetensors`）；SAM3.1 状态列出 `models/checkpoints`（文件名含 `sam3` 且为 ComfyUI 原生可加载格式）与 `models/SAM3`。 |
| 过滤 / 提示词输入框 | YOLO 状态 = `class filter`（可选，留空 = 全部类别；占位符会变成 `filter: 模型第一个类别名`）；SAM3.1 状态 = 文本提示（必填）。 |
| `classes: …` | 仅 YOLO 状态显示：选中模型后自动读取该模型的类别表（如 `classes: face`），类别多时省略号截断，鼠标悬停可看完整 `id:name` 列表；读取失败显示 `classes: ?`。 |
| `conf` | 置信度阈值 0–1。YOLO 默认 `0.25`；SAM3.1 默认 `0.5`（框得分 sigmoid 后的阈值）。 |
| `max` | 仅 SAM3.1 状态显示：每个类别最多保留的框数（1–100，默认 8）。 |
| `force` | 位于 `detect` 左侧的复选框，默认勾选。**开**：每次运行工作流都强制用所选模型重新检测一遍，并用新结果替换自动检测层（手绘层仍保留）。**关**：运行工作流时不再强制检测，直接使用画布上现有的图层——手动删除 / 调整后的框会被保留；`detect` 按钮仍可随时手动触发检测。 |
| `detect` | 固定在该行最右侧。立即对当前图像检测一次并生成框图层；没有加载图像时为禁用。 |

#### 两种检测后端

| 后端 | 特点 | 输入 | 适用 |
|---|---|---|---|
| **YOLO** | 速度快（典型 0.02–0.2s），只能检出模型训练过的固定类别 | `class filter`（可选） | `face_yolov8n.pt`、`hand_yolov8n.pt` 等专用 bbox 模型，或 COCO 通用模型 |
| **SAM3.1** | 文本提示的开放词汇检测，更精确、更慢（首次加载模型约 10s+，之后约 0.3s） | 文本提示（必填） | 任意类别描述，如 `face`、`person, hand`、`red car` |

**YOLO 模式**

- 模型只输出它训练时定义的类别（`face_yolov8n.pt` 只有 `0: face`）。`class filter` 是对这些类别的**后置过滤**：逗号分隔，可以写类别名或数字 ID（如 `face`、`0`、`person, car`），匹配规则为「类别名完全相同 / ID 相同 / 名称包含」，多个词之间是「或」的关系。
- `bbox`、`yolo` 这类是模型目录名，不是任何模型的类别名，填进去会过滤掉全部结果——以过滤框右侧的 `classes: …` 显示为准。

**SAM3.1 模式**

- 模型默认放在 `ComfyUI/models/checkpoints`（ComfyUI 原生给 SAM3.1 的默认位置，如 `sam3.1_multiplex_fp16.safetensors`）；必须是 ComfyUI 原生可加载的 checkpoint 格式，HF diffusers 格式的 `model.safetensors` 不会被列出，非原生格式的 `models/SAM3/sam3/sam3.pt` 加载会报错。
- 提示词逗号分隔多个目标，可写 `名称:数量` 限定该类别的检测上限，例如 `face:5, hand`；不写数量时按 `max` 值。提示词为空时点 `detect` 会在状态栏提示必填。

#### 检测结果 → 图层

- 两种触发方式，都会把检测框画到预览窗口并生成图层：
  1. 点 `detect`：立即检测当前图像。`image` 输入口接了 `LoadImage` 等带图像文件 widget 的节点时直接取该文件；未接输入口时用 UI 上传的图；若上游是采样器 / `VAEDecode` 等生成结果（还没有对应文件），点 `detect` 会先自动隔离运行到本节点拿到图像并显示，再自动继续检测，无需手动先跑一遍。**上游提示词 / seed / 参数 / 上游图片改动后**，再次点 `detect` 会自动重跑上游拿到新图再检测，不会拿旧预览图去检测；上游未改动时直接复用当前预览，不会重复排队。
  2. 运行工作流：后端在 `mode = manual`、选了模型且 `force` 勾选时自动检测，结果随 `ui.detections` 回传，前端自动替换自动层并绘制框。
- **`force` 取消勾选时，运行工作流不会重新检测**：后端直接按 `layout_data` 中现有的图层分块，你删除、移动、缩小过的自动检测框保持原样（适合「先 `detect` 再挑拣/改框，然后出图」的流程）；此时代码不会返回 `ui.detections`，前端图层也不受影响。
- 每个检测框转为一个图层：坐标按 `Div` 吸附、最小尺寸 `Div × 2`（与手绘框同一套约束），颜色自动分配。自动层与手绘层完全同构——可以直接写图层提示词、设独立 upscale / cols / rows / 圆角、拖动、删除，同样参与分块、放大、合并与提示词合成。
- 自动层带 `auto: true`、`label`（类别名）、`score`（置信度）字段，随图层写入 `layout_data`。
- **再次检测只替换自动层**：每次检测先移除全部 `auto` 层再加入新结果，手绘层一律保留。
- **自动层被手动改过就固定为手绘层**：拖动 / 缩放自动框，或修改该层的正 / 负提示词后，`auto` 标记清除，之后重新检测不再替换它。
- 上游图像变化（`image` 输入换图或换连接来源）时，旧的预览图与自动检测层会被清空；若新上游是采样器 / `VAEDecode` 等尚未出图的节点，画布先显示占位提示，点 `detect` 或 ▶ 后重新出图再处理。
- 检测失败（模型文件缺失、损坏、SAM3.1 提示词为空等）：状态栏显示 `auto detect failed: …`，分块继续执行，已有手绘层不受影响。
- 模型缓存：YOLO 最多保留 3 个模型、SAM3.1 保留 1 个；切换模型后首次检测会重新加载（YOLO 约 1s，SAM3.1 约 10s+）。

#### 状态栏提示（0 结果排错）

| 提示 | 含义 |
|---|---|
| `YOLO: 2 box(es) · 0.21s` / `SAM3.1: 1 box(es) · 0.32s` | `detect` 成功及耗时；运行工作流时是 `YOLO: 2 box(es) detected · 0.2s` |
| `filter "bbox" matched no class — model classes: face` | 过滤词和该模型的类别完全不匹配（`bbox`、`yolo` 等目录名常触发） |
| `filter "face": 0 matched — model classes: face` | 过滤词有命中，但没有框留下来（换类别或清空过滤） |
| `YOLO: 0 box(es) — try lower conf · model classes: face` | 没加过滤（或过滤有命中）但没检出框，可降低 `conf` |

#### 模型放置与运行环境

| 检测后端 | 扫描目录 | 说明 |
|---|---|---|
| YOLO | `ComfyUI/models/yolo/`、`ComfyUI/models/ultralytics/bbox/`、`ComfyUI/models/ultralytics/segm/` | ultralytics `.pt`，或本扩展转换的 `.safetensors`（见下）；需要 `ultralytics` 包（ComfyUI 环境通常已含） |
| SAM3.1 | `ComfyUI/models/checkpoints/`（默认）、`ComfyUI/models/SAM3/` | 文件名需含 `sam3`，且为 ComfyUI 原生可加载格式；需要 ComfyUI 原生支持 SAM3/SAM3.1 checkpoint |

**YOLO `.safetensors` 格式（可选）**

- `.pt` checkpoint 是 pickle 对象，加载时会执行其中的任意代码；`.safetensors` 只保存纯张量。扩展自带转换脚本 `tools/convert_yolo_to_safetensors.py`，把 YOLO `.pt` 转成 `ets_yolo_safetensors_v1` 格式（state_dict + 原始网络 YAML / names / task / dtype 等元数据，不 pickle 模型对象）。
- 转换（在 ComfyUI 目录下用其内嵌 Python 运行）：

  ```bash
  python custom_nodes/ComfyUI-Element_TileEdit/tools/convert_yolo_to_safetensors.py
  # 默认转换 models/yolo 与 models/ultralytics 下的全部 .pt；也可指定文件或目录：
  python custom_nodes/ComfyUI-Element_TileEdit/tools/convert_yolo_to_safetensors.py path/to/model.pt path/to/folder --overwrite --delete-pt
  ```

- 输出的 `.safetensors` 与源 `.pt` 同目录同文件名，默认保留 `.pt`（确认可用后可自行删除或加 `--delete-pt`）。脚本保存前会自检：用元数据 + 当前 `ultralytics` 重建网络并严格加载全部权重；加载时按元数据重建网络再灌入权重，并补回旧版 checkpoint 与新版 ultralytics 的结构差异（如旧 YOLOv8 `SPPF.cv1` 的 SiLU 激活、pose 模型的 `kpt_shape`），检测结果与 `.pt` 一致。极少数远古 YOLOv8 checkpoint（如早期带 DWConv 分类头的 Detect head）当前 `ultralytics` 已无法重建其结构，脚本会提示 `legacy architecture, keep the .pt` 并跳过，该模型继续以 `.pt` 形式列出和使用。
- 下拉里同一模型同时存在 `.pt` 与 `.safetensors` 时只显示 `.safetensors`；旧工作流里保存的 `.pt` 路径会自动切换到同名 `.safetensors`（若 `.safetensors` 不存在则仍可用 `.pt`）。仅支持本脚本生成的 safetensors（缺少 `ets_yolo_safetensors_v1` 元数据的 safetensors 文件会被跳过）。

#### 状态字段与后端接口（进阶）

`layout_data` 中与自动检测相关的字段：

| 字段 | 默认 | 说明 |
|---|---|---|
| `detect_mode` | `"yolo"` | 当前后端：`"yolo"` / `"sam3"` |
| `detect_yolo_model` / `detect_sam_model` | `""` | 选中的模型（相对 `models` 目录，如 `yolo/face_yolov8n.safetensors` 或 `yolo/face_yolov8n.pt`、`checkpoints/sam3.1_multiplex_fp16.safetensors`）；空 = 关闭 |
| `detect_filter` | `""` | YOLO class filter |
| `detect_prompt` | `""` | SAM3.1 文本提示 |
| `detect_yolo_conf` / `detect_sam_conf` | `0.25` / `0.5` | 置信度阈值 |
| `detect_max` | `8` | SAM3.1 每类最多检测数 |
| `detect_lock` | `true` | 即界面上的 `force` 复选框（保留旧字段名以兼容已有工作流）：运行工作流时是否强制重新检测，`true` = 强制检测并替换自动层；`false` = 使用画布上现有的框，不再检测 |
| 图层字段 `auto` / `label` / `score` | — | 自动检测层标记、类别名、置信度 |

- `GET /element_tile_edit/models` → `{ "yolo": [{value,label,group}], "sam3": [{value,label,group}] }`
- `GET /element_tile_edit/yolo_classes?model=<value>` → `{ "model": "...", "classes": [{id,name}] }`
- `POST /element_tile_edit/detect`，body `{ "mode": "yolo"|"sam3", "model": "...", "prompt": "...", "conf": 0.25, "max_det": 8, "image": {"filename","subfolder","type"} }` → `{ boxes:[{x,y,w,h,score,label}], image_size:[w,h], elapsed, mode, detector, classes:[{id,name}], raw_count, filter_applied }`；失败返回 500 `{ "error": "..." }`。`boxes` 为源图像素坐标（`x,y` 左上角，`w,h` 宽高）。
- 运行工作流时回传的 `ui.detections`：成功 `{ok:true, mode, model, prompt, classes, layers, count, raw_count, elapsed, image_size}`，失败 `{ok:false, mode, model, error}`；其中 `raw_count` 为过滤前检出数。

### UI 画布交互

| 操作 | 效果 |
|---|---|
| `Ctrl + 拖拽` | 新建图层框（吸附 div） |
| 拖框内部 | 移动。 |
| 拖框的 8 个控制点 | 缩放（8px 命中容差） |
| 拖动框内四角的控制点 | 改变/调整圆形倒角大小，四角独立控制。不影响输出的分块图像列表，倒角只在Element Tile Merge 节点处理 |
| 点击空白 | 取消选中。 |
| `Delete / Backspace` | 删除当前选中图层 |
| 拖图 / Ctrl+V | 上传并替换源图。 |

### UI 状态持久化

- 状态同时写入 `layout_data` widget 和 `localStorage`（带**工作流指纹**）。
- 同一个工作流重开会自动恢复。不同工作流之间不会串。
- 执行时后端**全量重算**，前端状态陈旧不会污染结果。
- 自动检测的开关状态、所选模型、过滤词 / 提示词、`conf` / `max` 及自动检测层的 `auto / label / score` 也一并保存在 `layout_data` 与 `localStorage` 中。

### 提示词合成规则

- `global_append = True`（`add` 勾上）：`layer, global`
- `global_append = False`（`add` 不勾）：`layer if layer.strip() else global`
- **无框层（gap / fallback）** 只输出 global。

### 输出注意事项

以下端口都通过 **Element Tile Info** 拆出：

- `split_images` 已经按 `gen_w × gen_h` 扩展了边缘。
- `tile_masks` 与分块一一对应；未开启 `edge mask` 时全是全白 mask。
- **输入图尺寸无需被 `div` 整除**：分块画布向上对齐 `div`，多出的边缘由贴边块整体向内平移吸收（crop 全部来自真实像素）；只有贴着画布边、无法再内移的整幅单块，才用边缘像素复制补齐到画布尺寸，Merge 仍裁回真实尺寸。
- **Merge 输出尺寸恒等于 `round(源尺寸 × U-upscale)`**：`U-upscale = 1.0` 时与原图尺寸完全一致，不再因 `div` 取整而多出几像素。
- **`div` 只约束每块的生成分辨率**：分块按 `round_div(crop × upscale)` 取整；整幅单块按画布尺寸生成（1924 → 1936），输出仍裁回 1924。生成分辨率始终是 `div` 的整数倍，但不会改变输出尺寸。
- 分块总数上限 `MAX_TILES = 256`，超过直接抛错。
- 后端发现 tiles 为空时会退化为"整幅单块"，并打 warning。

---

## Element Tile Info（拆分版中转节点）

把 Split 的单个 `tile_info` 端口展开成六个输出，无参数。

### 输入端口

| 端口 | 类型 | 必接 | 说明 |
|---|---|---|---|
| `tile_info` | TILEINFO | 是 | 来自 Split 的 `tile_info`。 |

### 输出端口

| 端口 | 类型 | 说明 |
|---|---|---|
| `split_images` | IMAGE 列表 | **已重采样到 `gen_w × gen_h`** 的每块图（不是原始 crop）。接 Encode 的 `tile_images`。 |
| `tile_masks` | MASK 列表 | 每块的采样 mask。开启 `edge mask` 时非全白；接 Encode 的 `tile_masks`（必填）。 |
| `prompt` | STRING 列表 | 每块正条件（layer + global 合成后）。接 Encode 的 `tile_prompts`。 |
| `negative_prompt` | STRING 列表 | 每块负条件。接 Encode 的 `tile_negatives`。 |
| `grid` | GRID | 结构化 JSON。接 Merge 的 `grid`。 |
| `original_image` | IMAGE | 源图。接 Merge 的 `original_image`。 |

> 端口顺序与旧版 Split 不同（`tile_masks` 在第二位、`original_image` 在最后），旧工作流需要重连。

---

## ElementTileEncode（拆分版第二步）

把每块图像 / 提示词编码成 per-tile 的 LATENT + CONDITIONING，并同时输出可直接采样的 MODEL（Krea 2 in-context 分支会自动补补丁）。

### 输入端口

| 端口 | 类型 | 必接 | 说明 |
|---|---|---|---|
| `model` | MODEL | 是 | 用于取 alignment、判断是否 Krea 2、判断是否 grounded。 |
| `vae` | VAE | 是 | 编码每块图像。 |
| `clip` | CLIP | 是 | 编码正/负条件。 |
| `tile_images` | IMAGE 列表 | 是 | 来自 Element Tile Info 的 `split_images`。 |
| `tile_masks` | MASK 列表 | **是** | 来自 Element Tile Info 的 `tile_masks`。白色 = 重绘，黑色 = 保留作参考。未开 `edge mask` 时是整列全白，接了也无害；**不接则 ComfyUI 直接拒绝执行**，避免开了锁边却白跑采样。 |
| `tile_prompts` | STRING 列表 | 是 | 来自 Element Tile Info 的 `prompt`。 |
| `tile_negatives` | STRING 列表 | 是 | 来自 Element Tile Info 的 `negative_prompt`。 |

### 输出端口

| 端口 | 类型 | 说明 |
|---|---|---|
| `model` | MODEL | 采样模型，接 KSampler 的 model。走 Krea 2 in-context 且上游未挂 in-context 补丁时，本节点已自动补上；其余情况原样返回。 |
| `tile_positives` | CONDITIONING 列表 | 与 tile 一一对应。接 KSampler 的 positive。 |
| `tile_negatives` | CONDITIONING 列表 | 与 tile 一一对应。接 KSampler 的 negative。 |
| `tile_latents` | LATENT 列表 | 与 tile 一一对应。接 KSampler 的 latent_image。 |

### 参数

| 参数 | 类型 | 默认 | 说明 | 注意事项 |
|---|---|---|---|---|
| `reference_mode` | BOOLEAN | False | ON = Krea 2 identity-edit（in-context 布局）；OFF = conditioning（视 tokenizer 能力自动 grounded）。 | **只对 Krea 2 有效**。ON 时非 Krea 2 会 fallback 到 conditioning 并打 warning。ON 时直接把本节点的 `model` 输出接 KSampler 即可（in-context 补丁已自动补）；只有坚持用原始 MODEL 时，才需要在 KSampler 前手动接 `Krea2 In-Context Patch`。 |
| `grounding_px` | INT 0–4096 (step 32) | 768 | 视觉槽尺寸。 | Qwen Edit 2509/2511：面积桶（`0` 或 `≥384` = 官方 384×384）；Qwen Image 2.1：忽略；Krea 2：限制 vision 最长边；MiniMax-H3-Image：vision 短边，`0` = 官方 1024；MiniMax-H3-Video：vision 短边，`0` = p-h3 图像规则的 1MP 面积（VAE 参考与块同面积）。 |

### 分支行为（自动）

| 条件 | 分支 |
|---|---|
| `reference_mode=True` 且是 Krea 2 | in_context（挂 `reference_latents + index_timestep_zero`） |
| MiniMax-H3-Image / H3-Video（自动识别） | grounded 子分支：vision 图 + conditioning 的 `minimax_refs` 参考，每步原样重注入 |
| `reference_mode=False` 且 prompt 非空 且 tokenizer 处理图像 且 **非** FLUX.2 | grounded |
| 其余 | 通用 reference-latents |

### MiniMax-H3-Video（仅拆分版）

把 H3-Image 工作流里的模型换成 H3 视频模型即可，Encode 自动识别，其它连线不变：

- 每块 latent 打包成 `(video, 全零 audio)` 两条流交给视频模型采样，音频流只为满足 AV 打包；
- KSampler 输出是嵌套 latent，VAEDecode 自动只解视频流，音频流丢弃；
- 参考标签使用视频模型的 `<Picture 1>: `；
- shift 由模型管道上的 `ModelSamplingMiniMaxH3` 决定（视频模型默认 12/3）。Encode 不写任何 shift 值，该节点接在 Encode 前或后都能覆盖模型内置默认值。

### 配套补丁

**本节点输出 `model`**。Krea 2 in-context 分支且上游还没挂 in-context 补丁时，本节点会自动补上（等同 `ElementKrea2InContextPatch`）；其它分支原样返回，不会重复打补丁。

| 走哪条分支 | 需要哪个补丁 |
|---|---|
| 通用 reference-latents / grounded | `ElementStrengthSchedule`：接在本节点 `model` 输出与 KSampler 之间，逐 step 削弱参考 |
| Krea 2 in-context | in-context 补丁已由本节点自动补；如需再控参考强度，在 `model` 输出后串 `ElementStrengthSchedule`（可选） |

---

## ElementTileMerge（拆分版最后一步）

按 `grid` 把每块生成结果贴回画布。

### 输入端口

| 端口 | 类型 | 必接 | 说明 |
|---|---|---|---|
| `tile_images` | IMAGE 列表 | 是 | 每块生成结果（KSampler → VAE Decode 后的）。 |
| `grid` | GRID | 是 | 来自 Element Tile Info 的 `grid`。 |
| `feather` | FLOAT 0–1 | 是 | 羽化强度（同层手绘块之间在可重绘中段内取值；对背景一侧按整个重叠区居中）。默认 1.0。 |
| `tile_sources` | IMAGE 列表 | 否 | 每块原图。颜色匹配的参考。 |
| `original_image` | IMAGE | 否（**建议接**） | 底图。不接时边缘 alpha < 1 可能发黑。 |
| `color_match_strength` | FLOAT 0–1 | 否 | 颜色匹配强度。`0` = 关。 |

### 输出端口

| 端口 | 类型 | 说明 |
|---|---|---|
| `IMAGE` | IMAGE | 合并结果。尺寸 = `round(源尺寸 × Split 的 U-upscale)`；`U-upscale = 1.0` 时与原图尺寸完全一致。 |

### 参数

| 参数 | 类型 | 默认 | 说明 | 注意事项 |
|---|---|---|---|---|
| `feather` | FLOAT 0–1 | 1.0 | 羽化强度。 | **同一层**的两块手绘块之间：过渡带落在两块剔除带之间的可重绘区，宽度 = 该区 × feather。手绘块对着背景（`gap / fallback / unified`）的一侧：向外止于本块的剔除边界（权重在那里正好归零，锁定带里未重绘的参考像素不会被半透明地带进合成），向内到重叠区中线，50% 始终落在手绘框边上。**倒角**走同样的规则，只是换成径向斜坡：圆心 = 手绘圆弧圆心，50% 落在半径 `r` 的圆弧上，向外到 `r + 可重绘宽度` 归零——倒角由本节点的 `feather` 控制，Split 的倒角羽化只管采样锁边。背景块不剔除锁定带，过渡按整个重叠区铺满。`0` = 在过渡带中线硬切（同一层两块之间是锁定带之间的中线，对背景一侧正好是手绘框边），`0.5` = 只混合中间一半，`1` = 整段可重绘区参与混合。权重互补，不会与底图混合发糊。用 smoothstep 曲线，不是线性。 |
| `color_match_strength` | FLOAT 0–1 | 0.0 | 颜色匹配强度。 | **只在 > 0 时**触发，且**必须同时接 `tile_sources`** 才真正生效。统计用**边缘低权重像素**（< 0.8），避免中心内容被洗色。 |
| `color_protection` | BOOLEAN | False | 色相保护 | 开启：将每个图块与其源内容进行比对，仅在像素被刻意重新着色的区域进行色彩匹配调整；这样既保留了人工绘制的色调/色彩修改，又能确保曝光修正依然生效。关闭：照常对每个图块进行色彩匹配。 |
| `high_low_freq` | BOOLEAN | False | 高低频融合（只作用于羽化区） | 在低频部分采用“羽化”权重以平滑过渡，在高频部分则采用“竞争性”权重以保留细节——从而避免重叠区域内的细节因平均化处理而被抹平。 |

### 合并算法

1. 底图：`original_image` 缩放到 `work_w × work_h`。
2. 手绘块按 `grid` 里的 `edit_mask` 剔除 Split 锁定的区域（只剔除锁定带本身，`≤ overlap/2`）。背景块（`gap / fallback / unified`）不剔除：它们的锁定带里只是同一底图的另一个增强版本，剔除反而会让权重和 < 1、透出底图。
3. 手绘块的羽化过渡带：**同一层**的相邻手绘块之间限制在**两块锁定带之间**（`grid` 里每块的 `edit_bands` + 对侧邻块的 `edit_bands`），过渡宽度 = `overlap` 减去两侧锁定带（`grid["overlap"]` 是唯一的重叠来源：手动模式下每个子块都只外扩 `overlap/2`，同层子块不再另叠一份重叠），50% 落在两块重叠区的正中；对背景的一侧同样从本块剔除边界起算，向外不进入锁定带，50% 落在手绘框边上。锁定带边缘的权重恒为 0，剔除是硬切也不会留下接缝。
4. 倒角按径向斜坡处理：与直边同一条规则，50% 落在手绘圆弧上，向外到 `r + 可重绘宽度` 收敛到 0、向内升到 1，宽度再乘 `feather`；`feather = 0` 就是沿手绘圆弧硬切。外扩轮廓（`r + overlap/2`）不再参与切边，所以倒角不会按外扩圆角或方块边界被切掉。
5. 手绘框离画布边还有外扩留白时（`layer_region` 比 tile 边内缩），该边即使贴着画布也补回过渡：宽度 = 2 × 留白，50% 落在手绘框边上；不留白（框本身就贴边）则不补。
6. 前景层（`kind = layer`）累加到 fg 画布；背景层（`gap / fallback / unified`）累加到 bg 画布。
7. 归一化后合成：`base = bg * bg_alpha + original * (1 - bg_alpha)` → `merged = fg * fg_alpha + base * (1 - fg_alpha)`。
8. 裁到 `img_h × img_w`（超采样区域裁掉）。

### 注意事项

- **`tile_sources` 不接时 `color_match_strength` 完全无效**。
- **`original_image` 当split节点选择了手动分割模式，fill gaps 未激活时，不接这个端口，缺失分块的未覆盖区会透出黑底。
- `feather = 0` 等于在可重绘区中线硬切（不是贴分块边缘硬切）。
- 开启 Split 的 `edge mask` 时，只有**同一层的相邻手绘块之间**会把过渡带收缩到两块锁定带之间；手绘块对着背景的一侧从本块剔除边界起算、以手绘框边为 50% 点，所以 `lock` 再大也不会吃掉手绘框的边和倒角，也不会在剔除边界拉出硬切。同一层内锁定带越宽，中段越窄（单侧过渡宽度 = `overlap/2 − 本块锁定带`，`lock` 太大时同一层的两块之间会只剩一条硬接线），要宽过渡就把 `lock` 放小。背景块不受影响，始终按整个重叠区过渡。
- **倒角只看本节点的 `feather`**：Split 的 `corner feather` 只用于采样锁边（往里渐变），Merge 端不再拿外扩轮廓或方块边界切倒角。

可以使用另一个扩展中的 [Smart merge images节点](https://github.com/supElement/ComfyUI_Element_easy) 替代，Smart merge images 对色彩和畸变校正的处理结果更好。接 Element Tile Info 的 `grid` 时它直接沿用本节点的 alpha / feather 几何（居中斜坡、同层锁定带之间的过渡、手绘圆弧倒角），手绘块的锁定带一样会被剔除，背景块不剔除。

---

## ElementKrea2InContextPatch（模型补丁）

**只对 Krea 2 生效**。非 Krea 2 模型 pass-through（原样返回）并打 info 日志。

### 输入 / 输出

| 方向 | 端口 | 说明 |
|---|---|---|
| in | `MODEL` | 采样模型。 |
| out | `MODEL` | 已打 patch。接 KSampler 的 model。 |

### 作用

1. `extra_conds` override：把 conditioning 里的 `reference_latents` 转成 `ref_latents` 前向 kwarg。不处理核心会丢弃这个键，参考到不了 DiT。
2. `DIFFUSION_MODEL` wrapper：用 `[text | source(frame=1) | target(frame=0)]` in-context 布局重建序列。

### 使用场景

| 场景 | 是否需要 |
|---|---|
| 一体化 + Krea 2 + `reference_mode = ON` | **不需要**（内部已处理） |
| 拆分版 + Krea 2 + Encode 的 `reference_mode = ON` | **不需要**（用 Encode 的 `model` 输出，已自动补）；只有坚持用原始 MODEL 接 KSampler 时才手动接 |
| 非 Krea 2 模型 | 接了也无害（pass-through） |

---

## ElementStrengthSchedule（模型补丁）

给模型挂逐 step 的 `reference_strength` 调度。

### 输入 / 输出

| 方向 | 端口 | 说明 |
|---|---|---|
| in | `model` | 采样模型。 |
| in | `reference_strength` | STRING，逐 step 强度列表。 |
| out | `MODEL` | 已打 patch。接 **KSampler 的 model 输入**。 |

### 参数

| 参数 | 类型 | 默认 | 说明 | 注意事项 |
|---|---|---|---|---|
| `reference_strength` | STRING | `"1.0,1.0,1.0,0.8,0.5"` | 逐 step 参考强度列表。 | 语义同 TiledUpscale。见下方详解。 |
| `model_type` | COMBO | `auto` | 模型家族。auto = 按已加载模型识别。 | 手动指定后同时决定本节点的参考通道和下游 `ElementTileEncode` 的 conditioning 分支（经 MODEL 传递），只需在这里选一次。`minimax` 一项同时适用于 H3-Image 与 H3 视频模型。 |
| `channel_override` | COMBO | `auto` | 参考通道覆盖（调试用）。 | 仅在自定义节点改写了参考传入方式时使用；只影响本节点，不改变下游 Encode 的家族判断。 |

### `reference_strength` 详解

- 与 `steps` **严格一一对应**：第 `i` 步（0 起）取第 `i` 个值。
- 数量不足 → 重复末值；数量超出 → 只用前段。
- 分隔符：英文/中文逗号 `,，`、顿号 `、`、冒号 `:：`、分号 `;；`、空格都行。
- 单值 = 全部相同。

### 三种工作模式（自动判定）

| 列表内容 | 模式 | 算力 |
|---|---|---|
| 全部 `>= 0.999` | 原样返回（不挂 patch） | 零开销 |
| 全部 `0` 或 `1` | binary：该步 `s=0` 直接摘参考 | 单倍 |
| 含小数 | guidance：`pred = pred_无 + s * (pred_有 - pred_无)` | **双倍**（≈cfg=2） |

### 注意事项

- **必须接在 KSampler 的 model 输入上**。Split 不输出 MODEL，接在 Split 后面完全无效；拆分版请接在 Encode 的 `model` 输出与 KSampler 之间。
- **不要和 TiledUpscale 一起用**：一体化内部已挂同名 patch，重复接会被 `_strip_owned_patches` 摘掉再重挂，属于多余操作。
- 分隔符里"小数请用英文句点 `0.8`"，用中文句点会解析失败。
- 可接收 [Element_listGraph_Curve](https://github.com/supElement/ComfyUI_Element_easy) 的 strength_string 输出。
- 参数设置越低，越会出现漂移，为保证一致性，前几步数值设置要高，建议前几步设置为1，后面几步可根据所使用的模型适当降低，这种设置对修复瑕疵更有利。denoise 不影响本参数；Qwen 类的 vision/grounding 参考（写在文本条件里）不受本参数影响，MiniMax 的 `minimax_refs` 参考受本参数控制（取 0 的那一步会把 refs 整个摘掉）。MiniMax-H3-Video 这类 AV 模型同样支持：两条流各自做差值引导。对非图像编辑模型，如sdxl、Qwen image 2512等模型无效。
