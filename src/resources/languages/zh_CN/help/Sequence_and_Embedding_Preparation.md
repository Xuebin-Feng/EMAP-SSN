<!-- Translation of Sequence_and_Embedding_Preparation.md, sha256 32536eb31bafa4ba8fcb9fd94c173ce027bde78387778e224a74be994a6c8f90 -->
# 清理序列 (`Sanitize_Sequences.py`)

该脚本清理（sanitize）原始 FASTA 序列数据库，为语言模型生成 embedding 做好准备。它会过滤掉长度超出目标范围的序列，排除序列标题（FASTA header）中含有特定关键词（例如片段或不完整序列）的序列，替换不安全的非标准字符，并报告序列长度分布。

### 输入

#### 原始序列 FASTA 文件 `INPUT_FASTA`
*   **格式**：从设置的序列集目录中选择的标准蛋白质 FASTA（`.fasta`）。
*   **创建者**：用户提供的原始蛋白质序列数据库。
*   **结构**：
    ```text
    >Sequence_Header_1 [Optional Description]
    MNSGVSRRQ...
    >Sequence_Header_2
    MKVLLVSDA...
    ```

### 参数

| 参数 | 说明 |
| :--- | :--- |
| 覆盖 **`OVER_WRITE`** | 切换后将以原子方式用清理后的序列替换输入的 FASTA。禁用时，会在同一目录保存一个带 `_sanitized.fasta` 后缀的文件。覆盖模式下拒绝写入空结果。 |
| 启用长度过滤 **`ENABLE_LENGTH_FILTER`** | 切换是否过滤掉不满足最小或最大长度限制的序列。 |
| 最小序列长度 **`MIN_SEQ_LENGTH`** | 保留一条序列所需的最小序列长度（以氨基酸计）。设为 `0`（默认值）可停用下限过滤。 |
| 最大序列长度 **`MAX_SEQ_LENGTH`** | 允许的最大序列长度。设为 `0`（默认值）可停用上限过滤。 |
| 按序列标题字符串删除 **`REMOVE_BY_HEADER_STRING`** | 排除序列标题中含有这一子串（区分大小写、精确匹配）的序列，例如 `partial`、`fragment` 或 `low quality`。留空即停用；`None` 会被当作字面意义上的搜索词。 |
| 显示长度直方图 **`SHOW_LENGTH_HISTOGRAM`** | 运行结束时显示清理后序列的长度直方图。通过设置文件运行（命令行或 MCP）时，改为以表格打印相同的直方图区间。关闭则两者都不输出。 |

### 输出

#### 清理后的 FASTA 文件
*   **格式**：标准 FASTA（`.fasta`）。
*   **说明**：包含按规范清理并去重的序列。序列标题被处理为安全且全局唯一；序列首尾的杂质被修剪，保留的序列区间内的非残基（residue）字符被替换为 `X`。

<details markdown="1">
<summary><b>算法详情</b></summary>

1. **序列标题清理**：
     把方括号和花括号转换为圆括号，把 `? * " # % @ $ / \` 替换为下划线，去除首尾空白并合并连续空白字符，将空格替换为下划线（`_`），再合并连续的下划线：
     $$h_{\text{clean}} = \text{replace\_unsafe}(h_{\text{raw}})$$

2. **序列清理**：
     将序列转换为大写。可接受的残基字母表为 `ACDEFGHIKLMNPQRSTVWYBZJXUO`。第一个与最后一个可接受残基之外的杂质会被修剪；该区间内的无效字符逐个替换为 `X`，保留残基坐标不变。

     随后按清理后的序列去重。相同的序列保留最长的序列标题（选择确定）；清理后序列标题冲突的不同序列会获得避免冲突的数字后缀。

3. **长度与子串过滤**：
     若启用过滤，仅对大于零（`> 0`）的界限生效（将任一界限设为默认值 `0` 即停用该界限）；满足以下条件的序列会被丢弃：
     $$\text{Length}(s_{\text{clean}}) < \text{MIN\_SEQ\_LENGTH} \quad \text{or} \quad \text{Length}(s_{\text{clean}}) > \text{MAX\_SEQ\_LENGTH}$$
     
     区分大小写的序列标题子串过滤作用于规范清理之前的每个原始序列标题：
     $$\text{Substring} \subseteq h_{\text{raw}}$$

4. **写入与诊断**：
     将清理后的序列写入目标 FASTA 文件，然后打印序列数量，以及序列长度的最小值、中位数、平均值、标准差和最大值；除非关闭**显示长度直方图**，还会显示长度直方图。

</details>

---

# 生成 embedding (`Generate_Embeddings.py`)

该脚本使用预训练的蛋白质语言模型（例如 ESM-2、ESM-C、Ankh、Ankh3、ProtBERT、ProtT5 和 ProstT5）提取（extraction）序列 embedding。它把残基映射为高维表示向量，并按所选的 `float16` 或 `float32` 精度存入元数据优先的 HDF5 数据库。

### 输入

#### FASTA 文件 `INPUT_FASTA`
*   **格式**：标准 FASTA（`.fasta`），原始的或已清理过的均可。
*   **创建者**：用户提供的序列集或 `Sanitize_Sequences.py`。
*   **说明**：记录在生成 embedding 之前会在内存中自动清理。这种简化的清理不按序列标题文本或序列长度过滤，只有记录发生变化时才打印结果。

### 参数

| 参数 | 说明 |
| :--- | :--- |
| 模型名称 **`MODEL_NAME`** | 要使用的蛋白质语言模型（pLM）架构。下拉列表给出每个模型的名称，例如 ESM-2 650M 或 ESM C 6B；设置中保存的是它的标识符，标识符也是写入输出文件名的标签。标识符始终为小写（例如 `esmc_600m`、`esmc_6b`、`esm2_t33_650m`、`esm2_t30_150m`、`ankh_base`、`ankh3_large`、`ankh3_large_s2s`、`ankh3_xl`、`ankh3_xl_s2s`、`prot_bert`、`prot_t5`、`prost_t5`，其中 Ankh3 的 `_s2s` 变体使用 `[S2S]` 任务前缀，标准版本使用 `[NLU]`）。 |
| 保存精度 **`SAVING_MODE`** | 在 HDF5 中存储向量所用的数值精度格式（默认的 `Float16 (Half Size)` 即“Float16（体积减半）”，或 `Float32 (Full Precision)` 即“Float32（全精度）”）。`Float16 (Half Size)` 所占的 embedding 存储空间约为 `Float32 (Full Precision)` 的一半。本地模型始终以 float32 计算，而远程 `esmc_6b` 在 Biohub 服务器端以 bfloat16 运行，返回后先升精度为 float32 再转换为所选的存储数据类型；存储时的舍入只会使比对分数产生很小的变化，在 BAliBASE 和 HomFam 基准数据集上没有改变 MSA 准确度。若需不经 float16 舍入直接保存数值，请使用 `Float32 (Full Precision)`。 |
| 计算设备 **`DEVICE_SELECTION`** | `auto` 会在具有代表性的序列长度上对可用、且经安装程序验证的 CPU/加速器候选设备进行基准测试，使用最快的成功设备；若运行时出错，可回退到排名中的下一个设备。本地模型在保持严格 FP32 计算精度的同时，会将按长度排序的序列打包为动态微批次（受激活/注意力内存和不超过 15% 的填充开销限制，遇显存不足自动减半批大小回退）。指定某个 CPU、CUDA、XPU 或 MPS 设备时，生成过程固定在该设备上，出错时报告错误，而不会悄悄切换设备。 |
| 并行请求数 **`API_PARALLEL_REQUESTS`** | 设置文件/MCP 参数，控制远程 API 模型（`esmc_6b`）同时保持在途的请求数（1–64，默认 `8`；`1` 表示逐条发送序列）。遇到服务器速率限制时会自动降低并发数并逐步回升；结果按输入顺序写入。本地模型忽略此项。 |

> **共享 Biohub API 访问：** 选择 ESM C 6B（`esmc_6b`）；插件会把这个便于用作文件名的标识符映射为 Biohub 的 `esmc-6b-2024-12` API 标识符。首次使用时，`Generate_Embeddings.py` 的终端会提示输入一个隐藏的令牌，并将其存入被 Git 忽略的 `src/resources/Biohub_API.json`。同一个令牌和可选的 `ESM_API_URL` 也供 `esmfold large` 使用；当共享文件和 `ESM_API_KEY` 环境变量都不存在时，其工作进程终端会使用同样的隐藏提示。

> **模型条款：** 模型权重单独下载，并保留其发布者的许可证。特别是，Ankh Base、Ankh Large、Ankh3 Large 和 Ankh3 XL 的权重采用 CC-BY-NC-SA-4.0 许可，程序在访问前要求用户确认。模型清单见 `THIRD_PARTY_LICENSES.md`。这些模型条款不会改变 Apache-2.0 程序源代码的许可。

### 输出

#### HDF5 embedding 数据库
*   **格式**：HDF5（`.h5`）。
*   **结构**：
    - `/headers`：UTF-8 编码的已清理序列标题。
    - `/sequences`：UTF-8 编码的已清理序列，与 `/headers` 一一对应、顺序一致。
    - `/embeddings/{sanitized_header}`：形状为 $L \times D$ 的数据集。
    - 属性 `model_name`、`saving_mode`、`num_sequences` 和 `generation_complete`。

<details markdown="1">
<summary><b>算法详情</b></summary>

1. **在内存中清理 FASTA**：
     清理序列标题和序列，删除空记录或重复记录，相同的序列保留最长的序列标题，并分配避免冲突的唯一序列标题。不应用序列标题子串过滤和序列长度过滤。

2. **模型加载与权重缓存**：
     从 Hugging Face 下载并缓存模型权重。加载 Transformer 模型，并对输入进行分词。

3. **硬件目标选择**：
     发现经安装程序验证的 CPU、CUDA、Intel XPU 和 Apple MPS 设备。在 `auto` 模式下，它会在每个可用的候选设备上对具有代表性的已清理序列做基准测试，并对成功的设备排名；若生成 embedding 失败，可退回到排名中的下一个设备。手动选择的设备会被独占使用。

4. **残基 embedding 生成**：
     本地模型将按长度排序的已清理序列打包为动态微批次，同时受线性激活内存、二次注意力内存和 15% 填充上限约束（按最长序列优先运行，遇显存不足自动减半批大小回退），同时保持严格的 FP32 计算精度并在设备端转换为存储数据类型。远程 API 模型（`esmc_6b`）最多同时发送 `API_PARALLEL_REQUESTS` 个并发请求（默认 `8`），带自适应速率限制回退，并按输入顺序写出结果。对每条已清理的序列 $s$，所选的模型适配器会按该模型的要求格式化残基并分词，在不计算梯度的情况下执行推理，并去除该模型特有的特殊标记。ESM 和 Rostlab 系列适配器去除边界标记；Ankh 使用自己的分词器布局并去除末尾的特殊标记，而 Ankh3 会在序列前添加 `[NLU]` 或 `[S2S]` 并在末尾附加 `</s>`，随后切掉两端的边界标记（`1:-1`）。每个适配器都会校验最终的残基矩阵每个残基恰好对应一行：
     $$E_{\text{residue}} \in \mathbb{R}^{L \times D}$$

5. **HDF5 数据库编制**：
     在生成任何 embedding 之前，先写入并刷新已清理的 `/headers` 和 `/sequences`。随后，每个通过校验的残基矩阵都存放在其已清理的序列标题下，并逐个刷新。只有整个数据库通过校验后，`generation_complete` 才会变为 true。

</details>

---

# Embedding 裁剪 (`Embedding_Cropping.py`)

该脚本通过直接从已有的全长序列 embedding 数据库中切出对应区间，为结构域（domain）或部分序列片段生成保留完整上下文的 embedding，而不是单独为裁剪出的片段生成 embedding。蛋白质语言模型用完整的自注意力上下文计算每个残基的表示，因此直接为短片段生成 embedding，得到的向量会与这些残基在其原生全长序列中得到的向量不同（缺少上下文）。

对于多结构域蛋白质数据集，只需使用 `Generate_Embeddings.py` 生成一次全长序列的 embedding，然后针对每个目标结构域各运行一次 `Embedding_Cropping.py`，即可实现结构域到结构域（domain-to-domain）的比较，而无需重复运行全长序列的 pLM 推理。

支持两种裁剪模式：

*   **裁剪 FASTA（`cropped_fasta`，默认）**：按用户提供的裁剪 FASTA 文件（例如来自 Pfam、InterPro、HMMER 或基于结构的切分）中的精确连续子串进行切片。不运行语言模型。
*   **参考结构域模板（`domain_template`）**：使用源数据库对应的 pLM 为用户提供的单条参考结构域序列生成 embedding，在经硬件基准测试选定的设备上与 `INPUT_EMBED` 中的每条全长序列执行一对多局部 Smith–Waterman embedding 比对，按可选的最小参考覆盖率进行过滤，并从每条全长上下文 embedding 中切出匹配的目标区间。

### 输入

#### 全长 embedding 数据库 `INPUT_EMBED`
*   **格式**：HDF5 embedding 数据库（`.h5`）。
*   **创建者**：`Generate_Embeddings.py`（在 `cropped_fasta` 模式下也支持 `Embedding_Import.py`）。所需的已清理全长序列存放在 `/sequences` 中，无需另外提供全长 FASTA。

#### 裁剪序列集 `CROPPED_FASTA`（`cropped_fasta` 模式）
*   **格式**：标准 FASTA（`.fasta`）。
*   **说明**：需要生成上下文 embedding 的部分序列。记录的清理方式与生成 embedding 时相同。每个已清理的序列标题都必须出现在 `INPUT_EMBED` 中，每条已清理的序列都必须是所存全长序列的一个精确的连续子串。

### 参数

| 参数 | 说明 |
| :--- | :--- |
| 裁剪模式 **`CROP_MODE`** | `cropped_fasta`（根据 `CROPPED_FASTA` 查找精确连续子串，不运行 pLM）或 `domain_template`（与 `DOMAIN_REFERENCE_SEQ` 执行局部 embedding 比对；需要有与 `INPUT_EMBED` 模型匹配的内置 pLM 插件）。 |
| 参考结构域序列 **`DOMAIN_REFERENCE_SEQ`** | 参考结构域模板的原始氨基酸序列（或单条 FASTA 记录文本，仅 `domain_template` 模式）。在比对前会使用 `INPUT_EMBED` 对应的模型实时生成 embedding。 |
| 输出 FASTA 名称 **`OUTPUT_NAME`** | 裁剪后的 FASTA、裁剪 HDF5 以及可选报告的基础文件名（仅 `domain_template` 模式）。留空则默认为 `<source_set>_cropped`。 |
| 空位罚分 **`LOCAL_GAP_P`** | Smith–Waterman 局部结构域比对使用的线性空位罚分（$\le 0$，默认 `-2.0`，仅 `domain_template` 模式；使用 EMAP-SSN 标准的局部得分偏移量 `2.0`）。 |
| 最小参考覆盖率（%） **`MIN_REF_COVERAGE`** | 局部比对跨越参考结构域长度的可选最小百分比（`0`–`100`，默认留空/`None`，计算公式为 `(Ref_End - Ref_Start + 1) / Ref_Len * 100`）。低于此阈值或没有正局部比对命中的序列会从裁剪后的 embedding 和 FASTA 中排除。 |
| CPU 工作进程数 **`WORKERS`** | 分配给结构域模板比对动态规划的并行 CPU 工作进程/线程数（默认 `8`）。 |
| 计算设备 **`DEVICE_SELECTION`** | 用于参考结构域 embedding 生成和局部比对的硬件（仅 `domain_template` 模式）。`auto` 会在部分目标样本上对 CPU 和可用本地加速器进行基准测试并选用最快的执行方案（分块 GPU 方案及融合 GPU 内核仅限 CUDA/ROCm，XPU 和 MPS 使用标量 GPU 方案，与 CPU 进程池一同参与测试）。 |
| 加速器精度 **`ACCELERATOR_PRECISION`** | 局部比对矩阵乘法的计算精度（`automatic_32bit`、`float32`、`tf32`、`bf16`；参考结构域的 pLM 推理始终以 FP32 计算）。`automatic_32bit` 在少于 4,096 条目标序列时保持 IEEE FP32，仅在目标数达到 `>= 4,096`（`TF32_CROP_MIN_TARGETS = 4096`）时才考虑经验证的 NVIDIA TF32。明确选择 `bf16` 会打印低精度警告，并在最多 2,048 条按长度分层的目标样本上输出仅供参考的相对 FP32 报告（有限的数值差异不会拒绝 BF16）。 |
| 生成报告 **`GENERATE_REPORT`** | 开关（仅 `domain_template` 模式，默认关闭），用于将可读文本 `.txt` 和兼容 Viewer 的 `.xlsx` 裁剪报告写入 `EMBED_DIR` 下的 `Cropping_Report` 子文件夹。 |

### 输出

#### HDF5 embedding 数据库
*   **格式**：HDF5（`.h5`），在 `cropped_fasta` 模式下命名为 `{CROPPED_FASTA}_[{model_name}]_embeddings.h5`，在 `domain_template` 模式下命名为 `{OUTPUT_NAME or source_set_cropped}_[{model_name}]_embeddings.h5`——可直接作为下游工具（`Align_Similarity_Matrix.py`、`Embedding_MSA.py`、`Embedding_PWA.py`、`Embedding_SSEARCH.py` 等）的输入。
*   **结构**：
    - `/embeddings/{sanitized_header}`：形状为 $L_{\text{crop}} \times D$ 的数据集，从全长 embedding 中切出。
    - `/headers`：保留的裁剪序列标题数组。
    - `/sequences`：与之一一对应的保留的已清理裁剪序列数组。
    - 属性 `model_name`、`saving_mode`、`num_sequences` 和 `generation_complete`（在 `domain_template` 模式下还包含 `crop_*` 来源属性）。

#### 裁剪序列 FASTA（`domain_template` 模式）
*   **格式**：标准 FASTA（`.fasta`），写入 `FASTA_DIR/{OUTPUT_NAME or source_set_cropped}.fasta`。保存之前，裁剪 FASTA 和裁剪 HDF5 数据库都会按裁剪序列进行清理和去重（对相同的裁剪序列保留首选的最长序列标题），并在终端打印清理报告。

#### 裁剪报告（`domain_template` 模式，可选）
*   **位置**：`EMBED_DIR/Cropping_Report/Cropping_Report_{output_stem}_[{model_name}].txt` 和 `.xlsx`（在开启 `GENERATE_REPORT` 时写出）。
*   **说明**：列出每条源序列的状态（`kept`、`duplicate_removed`、`below_coverage`、`no_alignment`，以及当裁剪片段在清理后为空时的极端状态 `sanitized_empty`）、全长、原始及按参考长度归一化的局部得分、比对长度、1-based 切取坐标以及参考覆盖率（%），并附带完整的输出清理报告（含合并的重复组）。只有 `.xlsx` 中的 `Cropping Results` 工作表同时包含 1-based 参考坐标（`Ref_Start`/`Ref_End`）和目标坐标（`Cut_Start`/`Cut_End`）（遵循 EMAP-SSN 的双表头元数据格式，可直接导入 Viewer，同时附带 `Cropping Parameters` 和 `Sanitization Report` 工作表），而 `.txt` 摘要表报告目标区间 `CUT-RANGE` 与参考覆盖率 `COV%`。

<details markdown="1">
<summary><b>算法详情</b></summary>

1. **裁剪 FASTA 模式（`cropped_fasta`）**：
     对每条序列标题为 $h$ 的已清理裁剪序列 $s_{\text{crop}}$，在 `INPUT_EMBED` 中定位对应的全长序列 $s_{\text{full}}$ 和 embedding 矩阵 $E_{\text{full}} \in \mathbb{R}^{L_{\text{full}} \times D}$，校验 $L_{\text{full}} = \text{Length}(s_{\text{full}})$，找到首次精确子串偏移量：
     $$\text{offset} = \arg\min \{ i : s_{\text{full}}[i : i+L_{\text{crop}}] = s_{\text{crop}} \}$$
     并切出 $E_{\text{crop}} = E_{\text{full}}[\text{offset} : \text{offset} + L_{\text{crop}}]$。缺失的序列标题和找不到的子串会被报告并跳过。

2. **参考结构域模板模式（`domain_template`）**：
     - **参考序列 Embedding**：清理 `DOMAIN_REFERENCE_SEQ` 并使用 `INPUT_EMBED` 的 `model_name` 与 `saving_mode` 生成一次 embedding，随后立即释放语言模型和加速器缓存。
     - **打分矩阵与局部比对**：对每条目标 embedding $E_{\text{tgt}}$，计算 L2 归一化的余弦指数相似度矩阵 $S = \exp(-(1 - C))$，取行、列总体 Z-score 均值并减去标准局部偏移量 `2.0`，随后使用线性空位罚分 `LOCAL_GAP_P` 在 $O(M)$ 空间内执行 Smith–Waterman 局部比对（前向传递路径起始坐标，使返回的区间 `[cut_start, cut_end)` 与完整回溯结果完全一致）。
     - **硬件基准测试**：使用与 `Embedding_SSEARCH.py` 相同的自适应 `SearchSelector`，对串行 CPU、CPU 进程池、标量 GPU 和分块 CUDA/ROCm 方案（在满足条件时使用融合 GPU 内核）进行基准测试，并复用基准测试期间已评估的目标结果。
     - **覆盖率过滤、输出清理与保留上下文的切片**：计算参考覆盖率 $100 \times (\text{ref\_end} - \text{ref\_start}) / L_{\text{ref}}$，排除无正比对或低于 `MIN_REF_COVERAGE` 的目标，对剩余裁剪序列执行规范清理与去重（对每条唯一的裁剪序列保留首选的最长序列标题），并为每条保留记录直接从 `INPUT_EMBED` 切出 $E_{\text{crop}} = E_{\text{full}}[\text{cut\_start} : \text{cut\_end}]$。

3. **HDF5 数据库编制**：
     先写入并刷新保留的已清理序列标题和序列，再把每个校验通过的切片流式写入其序列标题键下，只有通过全部校验后才把输出标记为完成。

</details>

---

# Embedding 导入 (`Embedding_Import.py`)

该工具把在 EMAP-SSN 之外计算的逐残基 embedding（例如 UniProt 的 ProtT5 逐残基文件、ProtTrans 脚本的输出或你自己的模型）转换为 EMAP-SSN 的 embedding 数据库，供比对、MSA 和网络工具使用。它不运行任何模型。数据库包含哪些序列由 FASTA 决定：FASTA 会按 `Sanitize_Sequences.py` 的方式清理，每条已清理的记录都必须在源中找到一个“残基 × 特征”的数组。

### 输入

#### 序列集 `INPUT_FASTA`
*   **格式**：标准 FASTA（`.fasta`），原始的或已清理过的均可：即计算这些 embedding 所用的序列。
*   **说明**：记录会在内存中清理（转为大写、屏蔽无效残基、合并相同序列）。每个数组的行数都必须等于其已清理序列的残基数。

#### Embedding 源 `SOURCE_PATH`
*   **格式**：以下之一：
    - 一个 HDF5 文件（`.h5`），其顶层为每个蛋白质存放一个以其 ID 命名的数据集，例如以 accession 命名的 UniProt 逐残基文件。数据集的 `original_id` 属性也算作其 ID，因此也能读取 bio_embeddings 的文件；
    - 一个 `.npz` 文件，每个 ID 一个数组；
    - 一个由 `.npy` 文件组成的文件夹，每个蛋白质一个文件，以其 ID 命名（`P12345.npy`）。
*   **说明**：用 **文件…** 或 **文件夹…** 从这台计算机上的任意位置选择。它不会被保存：下次打开窗口时该字段为空。相对路径在 FASTA 目录中查找。

#### ID 映射 `ID_MAP_FILE`（可选）
*   **格式**：一个两列的 `.tsv`、`.csv` 或 `.txt` 文件。第一列是序列集中的一个 FASTA 序列标题（原样写法、其第一个词或已清理的标题）；第二列是该蛋白质在源中的 ID。`.csv` 文件以逗号分隔，含逗号的值要放在双引号中；其他文件以制表符分隔。第二列之后的列会被忽略。
*   **行**：空行以及第一列以 `#` 开头的行会被跳过。列名行不会被识别，会被当作一对映射读取，因此请以 `#` 开头。少于两列的行或第二列为空的行，以及给同一个序列标题两个不同 ID 的情况，都会使运行停止，并给出指明文件和行号的错误。文件开头的字节顺序标记（Excel 会给 CSV 文件加上）会被忽略。
*   **说明**：先于自动规则尝试。文件未列出的记录由自动规则匹配；所列的 ID 若不在源中，会被报告为 `unmapped`，不会再尝试其他规则。与源一样不会被保存。

### 参数

| 参数 | 说明 |
| :--- | :--- |
| 模型标签 **`MODEL_LABEL`** | 在数据库以及由它生成的文件的名称中标识模型。只能使用小写字母、数字、`_` 和 `-`，最多 64 个字符。它不能是 EMAP-SSN 自己计算的模型的标识符（例如 `prot_t5`）：否则该文件会被当成在本机计算的文件，而 Embedding 注入会用本机计算的 embedding 扩展它。请使用你自己的标签，例如 `uniprot_prot_t5`。 |
| 保存精度 **`SAVING_MODE`** | 与生成 embedding 中相同：`Float32 (Full Precision)` 或 `Float16 (Half Size)`。每个数组都会转换为该精度；数值超出 float16 范围的数组会被拒绝。 |

### 输出

#### HDF5 embedding 数据库
*   **格式**：HDF5（`.h5`），命名为 `{INPUT_FASTA}_[{MODEL_LABEL}]_embeddings.h5`，格式见下文的“Embedding 文件格式”。
*   **完成**：只有当每条已清理的记录都有其数组时，数据库才会被标记为完成。否则它保持未完成状态，所有读取工具都会拒绝它；再次运行该工具会接着完成它：已导入的记录会保留，其余记录会重新匹配（例如借助映射文件）。
*   **已有文件**：模型标签、保存精度和序列都相同的文件会被保留或接着完成；模型标签或保存精度不同、或序列已改变的文件会被拒绝。
*   **来源记录**：属性 `import_source`（源的文件名或文件夹名）、`import_reader`（`hdf5`、`npz` 或 `npy_folder`）、`import_source_dtype` 和 `import_matched_by`（按匹配规则统计的记录数）。

#### 导入报告
*   **格式**：制表符分隔（`.tsv`），命名为 `{INPUT_FASTA}_[{MODEL_LABEL}]_import_report.tsv`，位于数据库旁边，仅在有记录未导入时写入：`header`、`status`（`missing`、`ambiguous`、`unmapped` 或 `invalid`）、`source_id` 和 `reason`。之后某次运行导入了全部记录时会删除它。
*   **终端**：显示已导入、文件中已有、缺失、有歧义、映射到不存在的 ID 以及被拒绝的记录数，以及未使用的源 ID 数。

<details markdown="1">
<summary><b>算法详情</b></summary>

1. **ID 匹配**：
     对每条已清理的记录，使用第一条能在源中找到 ID 的规则：映射文件；原始序列标题；其第一个词；已清理的序列标题；UniProt accession（`sp|P12345|NAME ...` 和 `tr|...` 形式的标题给出 `P12345`）。因序列相同而在清理时被合并的记录会尝试每一个原始序列标题。可能被多条记录使用的 ID 不会被使用：这些记录会被报告为有歧义，可用映射文件解决。

2. **数组检查**：
     数组必须是二维的：每个蛋白质只有一个向量（即逐蛋白质 embedding）会被拒绝，因为比对需要每个残基一个向量。行数必须等于已清理序列的残基数：行数 = 长度 + 2 说明模型的起始和结束 token 被保留了，行数 = 长度 + 1 说明保留了其中一个。数值必须是浮点数，整个数据库的特征宽度一致，并且在所选保存精度下为有限值。

3. **HDF5 数据库编制**：
     与 `Generate_Embeddings.py` 一样，先写入并刷新已清理的序列标题和序列，再为每条记录写入一个数组，只有通过校验后才把数据库标记为完成。

</details>

---

# Embedding 文件格式

EMAP-SSN 的所有工具和 Viewer 都以同一种 HDF5 布局读取 embedding。其他布局的文件会被拒绝，错误信息会指向可以转换它的 Embedding 导入工具。

| 对象 | 内容 |
| :--- | :--- |
| 属性 `model_name` | 模型标签，小写；也出现在文件名 `{set}_[{model_name}]_embeddings.h5` 中。 |
| 属性 `saving_mode` | `float16` 或 `float32`：每个 embedding 数组的类型。 |
| 属性 `num_sequences` | 记录数。 |
| 属性 `generation_complete` | 布尔值。读取工具会拒绝该值为 false 的文件。 |
| 数据集 `/headers` | UTF-8 字符串：已清理的 FASTA 序列标题，各不相同。 |
| 数据集 `/sequences` | UTF-8 字符串：已清理的序列，顺序与 `/headers` 相同。 |
| 组 `/embeddings` | 每个序列标题一个数据集，即 `/embeddings/{sanitized header}`：一个保存精度类型的 $L \times D$ 数组，其中 $L$ 是其序列的长度，$D$ 对所有数组都相同。 |

“已清理”指按 `Sanitize_Sequences.py` 的方式写出：读取工具按已清理的序列标题和完全相同的序列匹配节点。其他属性（例如 Embedding 导入写入的 `import_*`）是允许的，并会被忽略。

你自己的脚本可以用 `src/utilities/HDF5_Storage.py` 中的 `EmbeddingWriter` 写出这样的数据库（需将 `src` 加入 Python 路径）。它会清理 FASTA，像 Embedding 导入一样检查每个数组，接着完成未完成的数据库，并在每条序列都有数组时把它标记为完成：

```python
from utilities.HDF5_Storage import EmbeddingWriter

with EmbeddingWriter("Embeddings/my_set_[my_model]_embeddings.h5", "my_set.fasta", "my_model", "float16") as writer:
    for header, sequence in writer.pending:      # 仍缺数组的已清理序列标题和序列
        writer.add(header, my_model(sequence))   # 残基 × 特征
```
