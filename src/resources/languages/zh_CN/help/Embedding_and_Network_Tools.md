<!-- Translation of Embedding_and_Network_Tools.md, sha256 da555e7054eb8d146789ac734873cabe41e936aa6106c8158d3057b059caf63c -->
# Embedding 注入 (`Embedding_Injection.py`)

该脚本把新序列的 embedding 注入（injection）到已有的 HDF5 embedding 数据库中。它扫描传入的 FASTA 序列列表，对已有的匹配项直接从数据库中取出预先计算的 embedding，只为新增的序列计算 embedding，以节省计算时间。

### 输入

#### 目标 embedding 数据库 `INPUT_EMBED`
*   **格式**：完整的元数据优先 HDF5 数据库（`.h5`），包含 `/headers`、`/sequences`、`/embeddings`、`model_name`、`saving_mode`、`num_sequences` 和 `generation_complete`。
*   **创建者**：`Generate_Embeddings.py`（embedding 生成工具）。

#### 传入的序列集 `INPUT_FASTA`
*   **格式**：FASTA 文件（`.fasta`），包含原有序列以及新追加的目标序列（target sequence）。
*   **创建者**：用户整理的更新后序列集。
*   **清理**：记录会在内存中自动清理（sanitize），不做序列标题（FASTA header）子串过滤或序列长度过滤。只有记录发生变化时才会打印清理结果。

### 参数

此脚本不需要额外的配置参数。

### 输出

#### 更新后的 HDF5 embedding 数据库
*   **格式**：HDF5（`.h5`）。
*   **说明**：重新编制索引的元数据优先数据库，包含已清理的序列标题和序列，以及新 FASTA 中每条记录的 embedding。只有清理后的序列标题和序列都一致时，才会复用已有的 embedding。

<details markdown="1">
<summary><b>算法详情</b></summary>

1. **序列标题清点与差异解析**：
     读取并清理新的输入 FASTA 文件，然后收集所有目标序列标题：
     $$H_{\text{fasta}} = \{h_1, h_2, \dots, h_M\}$$
     
     打开已有的 HDF5 embedding 文件，读取预先计算的序列标题：
     $$H_{\text{exist}} = \{e_1, e_2, \dots, e_N\}$$
     
     用集合差确定需要计算 embedding 的新序列子集：
     $$H_{\text{new}} = H_{\text{fasta}} \setminus H_{\text{exist}}$$
     每个已有的序列标题都必须保留，且清理后的序列完全相同；否则注入会在创建输出之前停止。

2. **模型识别与设置**：
     读取已有 HDF5 文件的元数据，识别所用的模型架构和精度（`float16` 或 `float32`）。它加载完全相同的模型（例如 ESM-C），以确保向量一致。

3. **增量 embedding 计算**：
     将属于 **H<sub>new</sub>** 的序列片段送入语言模型，计算其残基级 embedding。

4. **两阶段合并与 HDF5 序列化**：
     先写入并刷新已清理的 `/headers` 和 `/sequences`，随后分两个阶段填充 `/embeddings`，使 $H_{\text{fasta}}$ 中的每个序列标题对应为：
     $$v_{\text{final}}(i) = \begin{cases} v_{\text{exist}}(i) & \text{if } h_i \in H_{\text{exist}} \\ v_{\text{new}}(i) & \text{otherwise} \end{cases}$$
     
     第一阶段通过零反序列化的原始 HDF5 数据集复制（`hf_in.copy()`），将所有属于 $H_{\text{exist}}$ 的未更改条目直接从旧文件批量复制到新文件，并在不将数组加载进内存的情况下校验形状、数据类型和特征维度。第二阶段计算并写入所有属于 $H_{\text{new}}$ 的新增序列：当新增多于 1 条本地序列且模型插件支持批处理时，使用按长度排序的动态微批处理（`run_batched_embeddings`），否则逐条推理并写入。最后仅在校验完成后设置 `generation_complete=true`。

</details>

---

# Embedding 提取 (`Embedding_Extraction.py`)

该脚本从主 HDF5 数据库中提取（extraction）部分序列 embedding。提供目标序列标题列表（FASTA 或文本文件）后，它会生成一个更小、经过过滤的 HDF5 embedding 存档，无需运行任何模型计算。

### 输入

#### 源 embedding 数据库 `INPUT_EMBED`
*   **格式**：完整的元数据优先 HDF5 embedding 数据库（`.h5`）。
*   **创建者**：`Generate_Embeddings.py`（embedding 生成工具）。

#### 目标白名单集 `INPUT_FASTA`
*   **格式**：目标白名单 FASTA 文件（`.fasta`），或包含所选序列标题的纯文本文件。Tools 界面的下拉列表仅列出 `.fasta` 文件；纯文本序列标题列表以及 `.fa`/`.fna` FASTA 文件可通过命令行或 MCP 使用。
*   **创建者**：用户定义的子集白名单。
*   **校验**：FASTA 记录的清理方式与生成 embedding 时完全相同，其序列必须与源元数据一致。文本列表会清理序列标题，并从源数据库取得序列。

### 参数

此脚本不需要额外的配置参数。

### 输出

#### 提取出的 HDF5 embedding 存档
*   **格式**：HDF5（`.h5`）。
*   **说明**：包含白名单中的 embedding，以及与之一一对应、已清理的 `/headers` 和 `/sequences` 元数据。

<details markdown="1">
<summary><b>算法详情</b></summary>

1. **收集目标列表**：
     解析目标序列白名单（来自 FASTA 文件或文本列表），汇总目标序列标题：
     $$H_{\text{target}} = \{t_1, t_2, \dots, t_K\}$$

2. **索引对齐与取交集**：
     遍历主 HDF5 文件的序列标题数据集，过滤掉不在 $H_{\text{target}}$ 中的序列数据集：
     $$H_{\text{extract}} = H_{\text{target}} \cap H_{\text{master}}$$

3. **经校验的数据集提取**：
     读取每个选中的残基级 embedding 数组，校验其数据类型、形状、序列长度和共享的特征维度，然后原样写入新数据库，不做模型推理。

4. **元数据序列化**：
     在复制 embedding 之前，先写入并刷新所选的序列标题和存储的序列。只有通过数据类型、形状、序列长度和特征维度校验后，输出才会标记为完成。

</details>

---

# 网络注入 (`Network_Injection.py`)

该脚本执行增量式相似性网络计算。向项目中加入新序列时，它直接从旧的网络缓存中复制所有已有的序列间比对得分，只比对新网络需要而旧网络没有的序列对，以节省时间和计算资源。

**哪些序列对会被比对。** 两条序列仍都在新序列集中的旧边始终保留，并沿用其旧得分。输入网络为完整网络时，涉及新序列的每个序列对都会被比对。输入网络为稀疏网络（由边预过滤生成）时，工具用与边预过滤相同的相似度（最大池化的 embedding，余弦相似度乘以较短与较长序列长度之比的平方）衡量新序列集中的每个序列对，并比对相似度达到某个截断值的所有序列对，包括没有边的旧–旧序列对。截断值取以下两者中较低的一个：

1. 输入网络中仍留在新序列集内的边的最低相似度（已记录的校准序列对不计）；
2. 使新序列集保留的序列对比例与输入网络保留的比例相同的相似度（输入网络的边数除以其序列的全部序列对数，已记录的校准序列对不计）。

如果最低的旧边低于第二个值，则高于该旧边的所有序列对都会被比对，即使这样保留的序列对比输入网络更多。反之，保留比例与输入网络保持一致。完全没有边的稀疏输入网络没有可比较的对象，因此涉及新序列的每个序列对都会被比对（与完整网络一样，旧–旧序列对不比对）。工具会打印该比例、两个值、截断值及由哪一个决定，以及排入队列的序列对数（旧–旧、旧–新、新–新）。

### 输入

#### 目标网络文件 `OLD_NETWORK`
*   **格式**：已有的 HDF5 网络数据库文件（`.h5`）。
*   **创建者**：`Align_Similarity_Matrix.py`（embedding 比对工具）。

#### 更新后的 embedding 数据库 `NEW_EMBEDDINGS`
*   **格式**：包含全部 embedding 的目标 HDF5 embedding 数据库（`.h5`）。
*   **创建者**：`Embedding_Injection.py`（embedding 注入工具）。

### 参数

| 参数 | 说明 |
| :--- | :--- |
| 空位罚分 | 直接从输入网络（`OLD_NETWORK`）自动继承。 |
| CPU 工作进程数 **`WORKERS`** | CPU 处理方案使用的工作进程数，也是调优加速器方案时的并发参数。该工具会在具有代表性的待计算序列对上对可用的 CPU/加速器方案做基准测试，必要时依次回退到其他成功的方案。 |
| 处理批大小 **`BATCH_SIZE`** | 每个写入块计算的序列比对数量，可降低内存占用并优化文件写入性能。 |
| 设备 **`DEVICE_SELECTION`** | 选择自动硬件基准测试，或指定一个具体设备来计算新的残基（residue）比对。在 CUDA/ROCm 上，分块运行会在 GPU 上融合执行 z-score 归一化与动态规划（设为 `SSN_ALIGN_GPU_KERNELS=0` 可禁用）；XPU、MPS、标量与 CPU 运行则回退到 CPU 动态规划。 |
| 执行模式 **`EXECUTION_MODE`** | `Auto`（自动）在支持时比较标量方案与分块（tile）方案。`Scalar`（标量）将调优和正式计算限制为一次处理一个矩阵的方案。`Tiled`（分块）使用内存受限的 embedding 分块，在 CUDA/ROCm 上使用融合 GPU 比对内核（在 XPU 上或设为 `SSN_ALIGN_GPU_KERNELS=0` 时使用填充后的 PyTorch 微批次（microbatch））；若没有兼容的加速器，会提前失败。 |
| 主机缓存 **`HOST_CACHE_GB`** | 跨批次（batch）保留 embedding 所用的最大主机内存（GiB）。数据库未超限时整库预加载，超限时在分块（tiled）运行下自动切换为受限滑动内存窗口与异步分片预取；`auto` 按安全预算（遵循 Linux cgroup 与 SLURM 内存配额，上限 128 GiB）分配，`0` 则停用持久化内存缓存。 |
| 矩阵乘法精度 | 继承自 `OLD_NETWORK`。旧版网络为 IEEE FP32；TF32 网络需要 NVIDIA CUDA，以免复制的边（edge）与新计算的边混用精度。BF16 网络需要具备相应能力的加速器。计算新边之前，网络注入会打印低精度警告，并在最多 2,048 个具有代表性的序列对上报告相对于 FP32 的比对长度和原始得分统计；只要数值差异是有限值，就不会拒绝 BF16。 |
| 内存 | 完整的输入网络不需要计算相似度。稀疏网络仅在小规模数据集（不超过 256 MiB，约 4,700 条序列）上构建稠密相似度矩阵，超过该规模会自动切换为按行分块流式计算上三角相似度，使内存保持受控（即使在 100,000 条序列时也仅需不到约 1 GiB 及保留的 `int64` 边键）。选定所需序列对后相似度状态即被释放。 |

### 输出

#### 更新后的 HDF5 比对网络
*   **格式**：HDF5（`.h5`）。
*   **说明**：重新编制索引的比对网络，包含 `/headers`、`/seq_lens`、`/i`、`/j`、`/g_score`、`/g_len`、`/l_score` 和 `/l_len`，以及 `model_name`、`saving_mode`、`gap_penalties`、`embedding_checksum` 和 `matmul_precision` 属性。已有的空位罚分（gap penalty）和运算精度均继承自 `OLD_NETWORK`。

<details markdown="1">
<summary><b>算法详情</b></summary>

1. **映射设置**：
     设旧网络的序列标题为 $H_{\text{old}} = \{h_1, \dots, h_N\}$，新 embedding 的序列标题为 $H_{\text{new}} = \{h'_1, \dots, h'_M\}$。只有当两个端点的序列标题都仍在 $H_{\text{new}}$ 中时，缓存的边才可复用。
     脚本创建一个索引映射字典，把旧索引解析为新索引：
     $$\text{Map}_{\text{old} \to \text{new}}(i) = j \quad \text{such that} \quad h_i = h'_j$$

2. **边的分类**：
     对新网络中所有两两组合 (u, v)（其中 0 ≤ u < v < M）：
     - **情形 1（缓存的序列对）**：若旧网络包含完全相同的序列标题对，则复制其全局/局部得分和长度。
     - **情形 2（新序列对，旧网络完整）**：若任一端点是新的，该序列对会进入动态规划（dynamic programming）比对。
     - **情形 3（旧网络稀疏）**：设 $s(u, v)$ 为边预过滤使用的最大池化、经长度调整的余弦相似度，$K$ 为旧网络保留的全部旧序列对的比例（已记录的校准序列对不计），$s_{\min}$ 为仍留在新序列集内的旧边中最低的 $s$（校准序列对不计），$t'$ 为新序列集的序列对上 $s$ 的第 $100\,(1-K)$ 百分位数。截断值为 $\min(s_{\min}, t')$。每个 $s \ge$ 截断值且不是旧边的序列对都会被安排比对，包括旧–旧序列对；所有旧边都保留。当 $s_{\min} < t'$ 时，保留比例会高于 $K$；否则保持为 $K$。新序列集中没有旧边时，截断值取 $t'$；完全没有旧边时，涉及新序列的每个序列对都会被比对，旧–旧序列对不比对。

3. **增量比对**：
     对可用的 CPU/加速器处理方案进行基准测试，并把安排好的新序列对交给成功方案中最优的一个处理。在 CUDA/ROCm 上（除非设为 `SSN_ALIGN_GPU_KERNELS=0`），分块运行使用运行时编译的融合 GPU 内核（`Align_GPU_Kernels.py`），在 GPU 上端到端完成相似度打分、精确的两遍 z-score 归一化以及全局和局部动态规划，无需将得分矩阵传回主机内存。在 XPU、MPS、标量 GPU、CPU 或禁用融合内核时，分块/标量方案计算得分矩阵（在支持分块的加速器上共享持久的归一化（normalization）embedding 分块、按长度分桶且填充量有界的目标序列以及执行前的设备内存预检），并由 CPU 工作进程求解动态规划。每个序列对都会：
     - 从 HDF5 数据库中取出残基 embedding。
     - 计算归一化得分矩阵：
       $$\text{Score}(a, b) = \frac{Z_{\text{row}}(a, b) + Z_{\text{col}}(a, b)}{2}$$
     - 求解全局与局部动态规划比对：
       $$\text{Global Pass} \to \text{NW}(\text{Score}, \text{gap}_g)$$
       $$\text{Local Pass} \to \text{SW}(\text{Score} - 2.0, \text{gap}_l)$$

4. **整合**：
     将复制的得分与新计算的得分合并，并把更新后、重新编制索引的网络数据集（`i`、`j`、`g_score`、`g_len`、`l_score`、`l_len`）写入新的输出文件。

</details>

---

# 网络提取 (`Network_Extraction.py`)

该脚本根据白名单 FASTA 文件从主 HDF5 网络中提取子网络。它只保留两端序列节点（node）都在白名单中的比对连接，并为剩余的边重新编制索引，生成一个干净、自包含的过滤后子网络。

### 输入

#### 源网络文件 `INPUT_NET`
*   **格式**：主 HDF5 网络数据库文件（`.h5`）。
*   **创建者**：`Align_Similarity_Matrix.py`（embedding 比对工具）或 `Align_Substitution_Matrix.py` / `Parse_BLAST_Output.py`。

#### 目标白名单集 `INPUT_FASTA`
*   **格式**：白名单序列 FASTA 文件（`.fasta`），包含要保留的节点。
*   **创建者**：用户定义的子集白名单。

### 参数

此脚本不需要额外的配置参数。

### 输出

#### 提取出的 HDF5 子网络存档
*   **格式**：HDF5（`.h5`）。
*   **Embedding 网络结构**：复制源属性，并写入重新编制索引的 `/headers`、`/seq_lens`、`/i`、`/j`、`/g_score`、`/g_len`、`/l_score` 和 `/l_len`。
*   **BLAST 网络结构**（期望值或 EFI 比对得分）：复制源属性（EFI 比对得分网络还包括 `score_kind`），并写入重新编制索引的 `/headers`、`/i`、`/j` 和 `/score`。文件命名为 `<whitelist stem>_[BLAST]_EValue.h5`；EFI 比对得分网络用 `[BLAST-EFI]`（导入的 DIAMOND 网络用 `[DIAMOND]` 或 `[DIAMOND-EFI]`）。

<details markdown="1">
<summary><b>算法详情</b></summary>

1. **白名单索引**：
     从 FASTA 文件加载目标序列标题白名单 $H_{\text{whitelist}}$。把每个白名单序列标题映射到它在主网络文件中对应的索引：
     $$\text{Map}_{\text{header} \to \text{master\_idx}}(h) = x$$

     然后为子集建立新的索引映射：
     $$\text{Map}_{\text{master\_idx} \to \text{subset\_idx}}(x) = y$$

2. **边过滤**：
     扫描主网络的边 $(i_k, j_k)$。当且仅当两个索引都在白名单中时，才保留这条边：
     $$i_k \in \text{Map}_{\text{master\_idx} \to \text{subset\_idx}} \quad \text{and} \quad j_k \in \text{Map}_{\text{master\_idx} \to \text{subset\_idx}}$$

3. **重新编制索引**：
     对所有保留的边，脚本重新编制源节点和目标节点的索引，使其适应更小的子集矩阵坐标空间：
     $$i'_k = \text{Map}_{\text{master\_idx} \to \text{subset\_idx}}(i_k)$$
     $$j'_k = \text{Map}_{\text{master\_idx} \to \text{subset\_idx}}(j_k)$$

4. **组装输出**：
     保留检测到的源数据结构：比对网络使用 embedding 得分/长度数据集，BLAST 网络（期望值或 EFI 比对得分）使用单个 `score` 数据集。输出文件名取自白名单 FASTA 的基本名称和源网络的 `model_name` 元数据。

</details>
