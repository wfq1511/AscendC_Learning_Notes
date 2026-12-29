---
日期: 2026-12-29
tags:
  - 昇腾
  - 硬件架构
  - MindIE-Agent
来源: MindIE-Agent 知识库（kb_query / kb_explain），快照 sha256:341a8680…
---

# 昇腾 A2 与 A3 硬件架构（MindIE 知识库检索）

> 检索日期 2026-12-29。来源为知识库中的 L1 公理单元（evidence_strength = hardware_spec），非实测数据；标注"实测"的除外。

## 1. 产品与封装

| 项目 | Atlas A2（Ascend 910B） | Atlas A3（Ascend 910_93） |
| --- | --- | --- |
| SoC | `Ascend910B1`…`B4`，单 die | `Ascend910_9392`/`93xx`（9391/9381/9382/9372/9362），**一个封装内两个 910B die** |
| 微架构 | `dav-c220` / `DAV_2201` / `arch22`，`__CCE_AICORE__ == 220` | 相同（`dav-c220`），与 A2 同架构 |
| 编译族 | `ascend910b_list`，`BUILD_MODE=c220`，arch 目录 `arch22` | 同 A2 |
| HBM | 910B2：64 GB HBM2e；910B3/B4：64 GB 或 32 GB HBM3e | 128 GB（两 die 合计），聚合带宽约 1.6 TB/s，每 die 约 64 MB L2 |
| 精度 | FP16、BF16、INT8、INT4（W4A8/W4A16 反量化）；**不支持**原生 FP8 / MXFP8 / MXFP4 | 与 A2 相同（FP16/BF16/INT8/INT4/C8） |
| 结构化稀疏 | 4:2 支持（`sparsity = 1`） | 同 A2 |

## 2. AI Core 拓扑（AIC : AIV = 1 : 2）

每个 AI Core = 1 个 Cube 单元（AIC）+ 2 个 Vector 单元（AIV）。

| SKU | AIC | AIV |
| --- | --- | --- |
| 910B2 | 24 | 48 |
| 910B3 / B4 | 20 | 40 |
| 910_93（A3，两 die 合计） | 40–48 | 80–96 |

注意：核心数是**平台事实，不是编译期常量**。用 `PlatformAscendC::GetCoreNumAic()` / `GetCoreNumAiv()` 查询；`GetBlockNum()` 是启动的 block 数，不等于物理核数。vllm-ascend 的 `hardware_profile.py` 给出的 AIV 数为：910B1/B2/93 为 48，910B3 为 40，910B4 为 32——B4 的值与上表"20/40"不一致，以真机查询为准。

## 3. 片上存储层级

| 资源 | 容量 | 对齐 |
| --- | --- | --- |
| UB（每 AIV） | 192 KB（1,572,864 bit） | 32 B |
| L1 / cbuf（每 AIC） | 512 KB | Cube tile 基址与描述符步长 512 B |
| L0A / L0B（每 AIC） | 各 64 KB | 512 B |
| L0C（每 AIC） | 128 KB | 512 B |
| BT Buffer | 1 KB | 64 B |
| FP Buffer | 7 KB | 128 B |
| Workspace | — | 32 B |

- Triton-Ascend 在 A2/A3 默认 `multibuffer=True`，单缓冲可用 UB 减半为 96 KB。
- UB 1/3 规则：同时持有 A、B、C tile 时，`BLOCK_SIZE * dtype_bytes <= UB_limit / 3`（192 KB = 98,304 个 fp16/bf16，49,152 个 fp32，196,608 个 int8/fp8）。
- Cube 行宽约束：`BLOCK_N * dtype_bytes` 必须是 512 B 的整数倍（fp16/bf16 的 BLOCK_N 为 256 的倍数，fp32 为 128，int8/fp8 为 512）。

## 4. 数据通路：Cube 与 Vector 严格分离

- Cube 路径：`GM → L1 → L0A/L0B → L0C → FIX → GM`
- Vector 路径：`GM → UB → V → UB → GM`
- **A2/A3 没有 `L0C → UB` 的 Fixpipe 通路，也没有 `UB → L1` 的 MTE3 通路**（这两条是 A5 才有的）。所有 CV 融合算子的中间结果必须绕 GM：`L0C → GM → UB` 和 `UB → GM → L1`，用 FFTS 跨核 flag 同步。
- 跨核同步：A2/A3 只支持 Mix mode 2（两个 AIV 都要上报，AIC 的 wait 才完成）；A5 另有 mode 4。
- 流水线：MTE2（GM→L1/UB）、MTE1（L1→L0）、Cube（MMAD）、Vector、MTE3（→GM）各自异步队列，用硬件 event flag 同步；`T_tiled ≥ max(ΣT_MTE2, ΣT_MTE1, ΣT_Cube, ΣT_Vector, ΣT_MTE3)`。

## 5. 编程模型

- **SIMD-only**：A2/A3 无 SIMT 硬件路径。`threadIdx`、`Simt::WarpShflSync`、`Simt::WarpReduceAddSync`、`ThreadBarrier()`、`ThreadFence()`、`LAUNCH_BOUND` 都不存在；A5 的 SIMT 内核必须改写成 `TPipe`/`TQue``/`DataCopy` 流水。
- 编译器差异（相对 A5 `dav-c310`）：所有 pipe 都生成 `PipeBarrier`；`i64` 规约和整数 `argmax/argmin` 退化为标量；`vcmp(NE)` 被规范化为 `vnot(vcmp(EQ))`。
- Grid 约束：`grid` 为 1D/2D/3D 元组，`x*y*z <= 65535`；grid 直接绑定物理 AI Core，推荐 1D persistent grid + grid-stride loop。
- fp16/bf16 的规约与 matmul 用 fp32 累加，store 前只转换一次。
- 禁止 `tl.swizzle2d`（行为未定义），用 `grouped_launch_diagonal` 代替。

## 6. 互联与集群拓扑

| 项目 | A2 | A3 |
| --- | --- | --- |
| 节点内逻辑设备 | 8（每卡 1 die） | **16**（8 张双 die 卡，`Phy-ID 0..15`） |
| 节点内默认互联 | HCCS | HCCS / SuperPod 高基数 fabric；封装内 die-to-die 高带宽互联 |
| 节点间 | RoCE v2 | RoCE v2 |
| EP / 通信 | — | 支持 MC2 / SHMEM 低时延 all-to-all |

- A3 的 16 个 die 是 16 个**独立的 RoCE 端点**，rank table 必须列 16 条，不能只列 8 条；`device_ip` 用 `hccn_tool -i <device_id> -ip -g` 读取。
- `HCCL_BUFFSIZE` 默认 200 MB，每个 communicator 约占 2×该值；MC2 的需求估算：`(maxBs × bytesPerTokenDispatch × epWorldSize × localExpertNum + maxBs × bytesPerTokenCombine × (topK + sharedExpertNum)) × 2`。
- `HCCL_INTRA_ROCE_ENABLE` 只改节点内传输，不能把 HCCS 域扩展到跨节点。

## 7. 软件栈能力（A2/A3 共同）

- AscendC：Eager、ACLGraph（`npugraph_ex`）、TorchAir GE Graph（需 `--op_relocatable_kernel_binary=true`）全部支持。
- TileLang-Ascend：仅 Eager 与 ACLGraph。
- PyPTO：仅 TorchAir GE Graph。
- vllm-ascend：支持 fp16/bf16、HCCL、ACLGraph PIECEWISE 与 FULL_DECODE_ONLY、Triton-Ascend 向量核。
- `TilingData` 结构是 host 与 kernel 共享的 ABI：固定宽度字段、新字段追加在末尾、禁止 `size_t` 和裸指针。

## 8. 与 A5（Ascend 950 / `dav-c310`）的关键差异

| 资源 | A2 | A3 | A5 |
| --- | --- | --- | --- |
| 封装 | 每 NPU 1 die | 每封装 2 个 910B die | 每 NPU 1 个逻辑芯片 |
| AIC/AIV | 20–24 / 40–48 | 40–48 / 80–96 | 32/64（全 die）；28/56（PG bin） |
| UB | 192 KB | 192 KB | 256 KB 物理 / 248 KB 可见 |
| L0C | 128 KB | 128 KB | 256 KB |
| BT | 1 KB | 1 KB | 4 KB |
| CV 中间结果 | 绕 GM | 绕 GM | 有 L0C→UB、UB→L1 快速通路 |
| 跨核 mode | 2 | 2 | 2 + 4 |
| 编程模型 | SIMD | 仅 SIMD | SIMD + SIMT + 混合 |
| FP8 / MXFP8 | 不支持 | 不支持 | 硬件支持 |

## 来源单元（kb_explain 可按 ref 复查）

- `unit-ascend910b-910c-and-310p-memory-model-and-target-axioms@1`
- `unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms@1`
- `unit-ascend-910b-a3-memory-alignment-and-tiling-axioms@3`
- `unit-ascend-platform-alignment-pipeline-and-execution-constraints-axioms@1`
- `unit-infer-core-atlas-a3-ascend950-and-kernel-dsl-platform-axioms@1`
- `unit-ascend-hccl-roce-hccs-topology-and-ranktable-axioms@1`
- `unit-vllm-ascend-soc-generation-feature-matrix-and-abi-axioms@2`
- `unit-mskpp-910b-mov-mmad-vec-interpolation-and-pipe-bottleneck-axioms@1`（910B 性能建模，msKPP）
- `unit-msprof-op-pmu-metrics-and-a5-vector-roofline-axioms@1`（msprof PMU 指标组）
---

## 9. 追问问答汇总（2026-12-29，学习前的提问）

按提问顺序整理。每条只留结论和关键数字，详细展开见上文对应章节。

### Q1 单 die 是什么意思

- die（裸片）是从晶圆切下、能独立工作的一颗芯片本体；封装是包在外面的壳。
- A2：一张卡 = 一个封装 = **一颗裸片**，系统里是 1 个逻辑设备。
- A3：一个封装 = **两颗 910B 裸片**，每颗有自己的 AI Core、L2、内存，系统里是 2 个逻辑设备，8 张卡共 16 个（Phy-ID 0..15）。
- A3 的 40–48 AIC / 80–96 AIV、128 GB HBM 都是两颗裸片的合计值；规格是“合计”，单颗与 910B 同量级。
- 跨裸片不共享 L2，要走 die-to-die 链路，切分时尽量让数据留在本裸片。

### Q2 HBM 是什么

- HBM = High Bandwidth Memory，高带宽显存，是 NPU 自带的主内存；在算子代码里叫 GM（Global Memory）。
- 和 DDR 相比：带宽高得多、容量单价更贵；比片上缓存（L2、UB、L1、L0）慢。
- 存储层级（快→慢）：L0A/B/C、UB（每核 64/64/128 KB、192 KB）→ L1（512 KB/核）→ L2（A3 每裸片约 64 MB）→ HBM（A2 32/64 GB，A3 合计 128 GB）。
- HBM 不跨裸片、不跨卡共享；权重、KV cache、`HCCL_BUFFSIZE` 都占它。

### Q3 W4A8 / W4A16 是什么精度

- 是**量化**记法：W = 权重位宽，A = 激活值位宽。属于 INT4 档；A2/A3 不支持原生 FP8。
- **W4A16**：INT4 分组量化权重 + 16 位浮点激活，只压权重，精度损失最小。用 `npu_weight_quant_batchmatmul`（`npu_weight_quant_batchmatmul` 对应 `aclnnWeightQuantBatchMatmulV2`）。
- **W4A8**：INT4 权重两个一组打包进 INT8/INT32 + 每 token 动态 INT8 激活，用 `npu_grouped_matmul` 融合内核，vLLM-Ascend 的 MoE 常用。
- 验收：贪心解码 logit 余弦相似度 > 0.99（相对 BF16 基线），达标再测吞吐。
- 来源：知识库单元 `unit-vllm-ascend-modelslim-w8a8-w4a16-w4a8-c8-and-quarot-sop@1`。

### Q4 结构化稀疏是什么意思

- 把一部分权重固定置零，且零的位置遵守硬件认识的固定规律，让矩阵乘跳过它们。是**剪枝 + 硬件加速**。
- 非结构化：零在任意位置，难加速；结构化：固定模式。昇腾支持 **4:2**（每 4 个权重恰好 2 个为 0），乘加次数减半、理论上算力翻倍。
- 代价：精度更伤（需稀疏训练恢复）；需要专门训练的权重；**零仍占位置，不省显存**，只省计算量。
- 知识库仅一句结论：A2/A3（`DAV_2201`）支持，`sparsity = 1`；Ascend 310（`DAV_3510`）不支持。机制部分为通用知识。

### Q5 `npu_weight_quant_batchmatmul` 内核核心部分

- 源码：`gitcode.com/cann/ops-transformer`（HEAD `d003e09`），路径 `mc2/3rd/weight_quant_batch_matmul_v2/op_kernel/`；已克隆到 `D:\Workspaces\.tmp\ops-transformer`。gitee 镜像 404，独立 `ops-batch_matmul` 仓库 403，mindie CLI 无已登记主机。
- 核心文件：`weight_quant_batch_matmul_v2_custom.h`（入口，339 行）、`weight_quant_batch_matmul_v2_common.h`（主流程，932 行）、`anti_quant.h`（反量化，466 行）；`arch35/` 目录是 A5 的。
- **一句话**：Vector 核把 INT4 权重还原成 16 位写到 workspace；Cube 核从 workspace 读出来做矩阵乘（CV 中间结果绕 GM 的真实样子）。
- 流程（每个 N 块 × K 块）：`CopyInAntiquantParams` → `WeightCopyInAndCast`（INT4→half，BF16 再转 fp32）→ `AntiQuantCompute`（(w + offset) × scale）→ `NotifyCube` / `WaitForCube` → `WeightCopyOut`（`DataCopyPad` 到 `weightCache_`，即 GM workspace）。
- 反量化 scale 广播靠 `BinaryRepeatParams` 的 stride（`src1BlkStride = 0`），一条向量指令把同一 scale 用到一组权重。
- Cube 侧：`WaitForVector` → `SetTensorA(x)` / `SetTensorB(weightCache_[...])` → `mmObj.IterateAll` / `End`（用 CANN 的 `MatmulImpl`，未手写）。
- 衔接：跨核 flag `SYNC_MODE2`（AIV 用 `PIPE_MTE3`、AIC 用 `PIPE_FIX`）；workspace 分 3 块轮转（`WEIGHT_CACHE_COUNT = 3`），Vector 领先 Cube 一拍。
- 代价：反量化权重每个 batch 都要写 HBM 再读回，所以 W4 省显存和带宽、不省算力。
- 旁证：仓库 tiling 配置文件名 `Ascend910B4_20_AiCore`、`Ascend910_9391_24_AiCore` 等，印证 B3/B4 为 20 核、A3 每裸片 24 核。

### Q6 INT4 长度“除以 2”是因为剪枝吗

- **不是**。原因是 INT4 两个 4 位值打包进 1 字节，而 `DataCopy` 参数按**字节**填，先按每值 1 字节算，实际只占一半，所以 `blockLen / srcStride / dstStride` 和缓冲区大小都 `>> 1`。
- 连带：INT4 内轴按 64 个元素对齐（2 值/字节，凑 32 字节要 64 个）。
- 剪枝（稀疏）不改变这段代码：零照样占位置、照样被搬运和反量化。

### Q7 192 KB = 98,304 个 fp16 怎么算

- 192 KB = 192 × 1024 = 196,608 字节，再除以每元素字节数：INT8/FP8 → 196,608；FP16/BF16 → 98,304；FP32 → 49,152；INT4（0.5 字节）→ 393,216。
- 知识库报错里的 1,572,864 bits = 196,608 × 8。
- 示例：`[128,128]` BF16 tile = 16,384 元素 × 2 = 32 KB；UB 1/3 规则下 BF16 每块上限 32,768 元素；双缓冲后上限减半。
- 内核示例：49,152 个 INT4 权重占 24,576 字节（UB 的 1/8），反量化成 FP16 后 98,304 字节 = 96 KB，占 UB 一半。

### Q8 字节怎么变成 KB

- 1 KB = 1024 字节；KB = 字节数 ÷ 1024。往上每级 ×1024（MB、GB）。
- 用 1024 而不是 1000：内存/缓存容量是 2 的整数次方。硬盘厂商常按 1000 算，所以显示偏小；UB、HBM 一律按 1024。

### Q9 `originWeightSize >> 1` 是什么意思

- `>>` 是 C++ 右移运算符，二进制位整体右移；`x >> 1` = 除以 2 并丢掉余数，`x >> n` = 除以 2ⁿ。`<<` 则是乘 2。
- 与 `originWeightSize / 2` 等价；用 `>>` 是表达“减半”意图（对应 INT4 打包），整数场景下略快。
- 49,152 × 1 字节 → `>> 1` → 24,576 字节。

### Q10 右移遇到奇数怎么办

- 正数：直接丢余数，向下取整（`7 >> 1 = 3`，`9 >> 1 = 4`），无四舍五入、不报错。向上取整要写 `(x + 1) >> 1` 或用内核的 `CeilDiv`：`(a + b - 1) / b`。
- 负数：右移向下取整（`-7 >> 1 = -4`），整数除法向零取整（`-7 / 2 = -3`），两者不同；该内核长度、步长均非负，不涉及。
- 该内核不会出现奇数：`weightShape = 行数 × CeilDiv(内轴, 64) × 64`，末尾 × 64 保证是 64 的倍数，`>> 1` 后是 32 的倍数，无损失。

### Q11 两条通路上标 MTE

- MTE = Memory Transfer Engine，搬运引擎，不做计算。

> [!tip] 怎么看图
> 方框是数据停留的地方；**箭头上的字就是谁在干活**：`MTE1/2/3`、`Fixpipe` 是搬运引擎，`Cube`、`Vector` 是计算单元。

**Cube 路径（算矩阵乘）**

```mermaid
---
config:
  theme: base
  themeVariables:
    primaryColor: "#ffffff"
    primaryTextColor: "#000000"
    primaryBorderColor: "#5aa9ff"
    lineColor: "#5aa9ff"
    edgeLabelBackground: "#ffffff"
    fontSize: "16px"
---
flowchart LR
    G1[/"GM（HBM 里的输入）"/] -- "MTE2<br/>读入" --> L1[["L1"]]
    L1 -- "MTE1<br/>搬到 L0" --> L0[["L0A / L0B"]]
    L0 -- "Cube 单元<br/>MMAD 计算" --> L0C[["L0C"]]
    L0C -- "Fixpipe<br/>写回" --> G2[\"GM（结果）"/]
    classDef mem fill:#dbe9ff,stroke:#1f6fd0,stroke-width:2px,color:#000000,font-weight:bold
    classDef calc fill:#e3f6ec,stroke:#1f9d6b,stroke-width:2px,color:#000000,font-weight:bold
    class G1,G2 mem
    class L1,L0,L0C calc
```

**Vector 路径（做逐元素的运算）**

```mermaid
---
config:
  theme: base
  themeVariables:
    primaryColor: "#ffffff"
    primaryTextColor: "#000000"
    primaryBorderColor: "#5aa9ff"
    lineColor: "#5aa9ff"
    edgeLabelBackground: "#ffffff"
    fontSize: "16px"
---
flowchart LR
    G1[/"GM（HBM 里的输入）"/] -- "MTE2<br/>读入" --> UB1[["UB"]]
    UB1 -- "Vector 单元<br/>计算" --> UB2[["UB"]]
    UB2 -- "MTE3<br/>写回" --> G2[\"GM（结果）"/]
    classDef mem fill:#dbe9ff,stroke:#1f6fd0,stroke-width:2px,color:#000000,font-weight:bold
    classDef calc fill:#e3f6ec,stroke:#1f9d6b,stroke-width:2px,color:#000000,font-weight:bold
    class G1,G2 mem
    class UB1,UB2 calc
```

**回到那个算子：一份 INT4 权重走的完整回路**

A2/A3 上 Vector 核算完的数据不能直接喂给 Cube 核，必须先写回 GM（workspace），Cube 再从 GM 读。所以一份权重要被搬两遍：

```mermaid
---
config:
  theme: base
  themeVariables:
    primaryColor: "#ffffff"
    primaryTextColor: "#000000"
    primaryBorderColor: "#5aa9ff"
    lineColor: "#5aa9ff"
    edgeLabelBackground: "#ffffff"
    fontSize: "16px"
---
flowchart LR
    W[/"HBM 里的 INT4 权重"/] -- "MTE2" --> UB1[["UB"]]
    UB1 -- "Vector<br/>反量化成 16 位" --> UB2[["UB"]]
    UB2 -- "MTE3" --> WS[/"workspace（GM）"/]
    WS -- "MTE2" --> L1[["L1"]]
    X[/"激活 x（GM）"/] -- "MTE2" --> L1
    L1 -- "MTE1" --> L0[["L0B"]]
    L0 -- "Cube<br/>与 x 相乘" --> L0C[["L0C"]]
    L0C -- "Fixpipe" --> Y[/"GM 里的 y"/]
    classDef mem fill:#dbe9ff,stroke:#1f6fd0,stroke-width:2px,color:#000000,font-weight:bold
    classDef calc fill:#e3f6ec,stroke:#1f9d6b,stroke-width:2px,color:#000000,font-weight:bold
    class W,WS,X,Y mem
    class UB1,UB2,L1,L0,L0C calc
```

一句话记法：**MTE2 负责“进片内”，MTE1 只在 Cube 内部往 L0 搬，MTE3 负责“从 UB 出去”，Fixpipe 负责“从 L0C 出去”。**

- 对应到内核：`DataCopyPad(originWeight, wGlobal_…)` = MTE2；`DataCopyPad(scaleInput, scaleGlobal_…)` = MTE2；`Cast/Add/Mul` = Vector；`DataCopyPad(weightCache_[…], weightOutput, …)` = MTE3；`mmObj.IterateAll/End` 内部 = MTE2 → MTE1 → MMAD → Fixpipe。
- MTE2/MTE1/Cube/Vector/MTE3/Fixpipe 是独立硬件队列，可并行；`总耗时 ≥ max(各流水线总时间)`，靠跨核 flag 同步。flag 标流水线（`CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>` / `PIPE_FIX`）表示“该队列前面的指令都完成后 flag 才发出”。

### Q12 存储金字塔：L0、UB、L1、L2、HBM 各在哪、多大

> [!tip] 怎么记
> 自上而下依次是 L0 / UB → L1 → L2 → HBM：越靠上容量越小、速度越快、越靠近计算单元；越靠下容量越大、速度越慢。下表就按这个顺序排列。

<div style="text-align:center;padding:8px 0;color:var(--text-muted);font-size:14px">↑ 越靠上：容量越小、速度越快、越靠近计算单元</div>
<div style="display:flex;justify-content:center;gap:2%;margin:6px 0">
  <div style="flex:0 0 34%;background:#7ee0b8;border:2px solid #3fb08a;border-radius:10px;padding:10px 8px;text-align:center;color:#06101f">
    <b style="font-size:17px">L0A / L0B · L0C</b><br>
    <span style="font-size:13px">各 64 KB · 128 KB</span><br>
    <span style="font-size:12px;color:#1a2a44">每个 Cube 核私有</span>
  </div>
  <div style="flex:0 0 34%;background:#8fd3ff;border:2px solid #4a9fd8;border-radius:10px;padding:10px 8px;text-align:center;color:#06101f">
    <b style="font-size:17px">UB</b><br>
    <span style="font-size:13px">192 KB</span><br>
    <span style="font-size:12px;color:#1a2a44">每个 Vector 核私有</span>
  </div>
</div>
<div style="display:flex;justify-content:center;margin:6px 0">
  <div style="flex:0 0 50%;background:#5aa9ff;border:2px solid #2f7fd0;border-radius:10px;padding:10px 8px;text-align:center;color:#06101f">
    <b style="font-size:17px">L1（cbuf）</b><br>
    <span style="font-size:13px">512 KB</span><br>
    <span style="font-size:12px;color:#1a2a44">每个 Cube 核私有 · 矩阵乘的输入缓冲</span>
  </div>
</div>
<div style="display:flex;justify-content:center;margin:6px 0">
  <div style="flex:0 0 70%;background:#f0c060;border:2px solid #c8963a;border-radius:10px;padding:10px 8px;text-align:center;color:#06101f">
    <b style="font-size:17px">L2</b><br>
    <span style="font-size:13px">A3 每颗裸片约 64 MB</span><br>
    <span style="font-size:12px;color:#1a2a44">整颗裸片的核共用</span>
  </div>
</div>
<div style="display:flex;justify-content:center;margin:6px 0">
  <div style="flex:0 0 92%;background:#f09060;border:2px solid #c8703a;border-radius:10px;padding:10px 8px;text-align:center;color:#06101f">
    <b style="font-size:17px">HBM = GM</b><br>
    <span style="font-size:13px">A2 32 / 64 GB · A3 两颗裸片合计 128 GB</span><br>
    <span style="font-size:12px;color:#1a2a44">整颗裸片共用，不跨裸片 · 代码里的 GlobalTensor 指向这里</span>
  </div>
</div>
<div style="text-align:center;padding:8px 0;color:var(--text-muted);font-size:14px">↓ 越靠下：容量越大、速度越慢、离计算越远</div>

> [!info]- 每一层的说明（点开看）
> - **L0A / L0B**：各 64 KB，矩阵乘的两个输入；**L0C**：128 KB，矩阵乘的累加结果。AI Core 内，每个 Cube 核私有。
> - **UB**：192 KB，逐元素运算的工作区，反量化就在这里做。AI Core 内，每个 Vector 核私有。
> - **L1（cbuf）**：512 KB，从 HBM 搬来的矩阵块先放这里，再一小块一小块送进 L0。AI Core 内，每个 Cube 核私有。
> - **L2**：整颗裸片共用的高速缓存，A3 每颗裸片约 64 MB，不跨裸片。
> - **HBM = GM**：显存，A2 32 或 64 GB，A3 两颗裸片合计 128 GB。权重、输入输出、workspace 都在它里面，代码里的 `GlobalTensor` 指向这里。

**每层的容量与归属**

| 层 | 位置 | 容量（A2 / A3） | 归谁用 | 对齐要求 |
| --- | --- | --- | --- | --- |
| L0A / L0B | AI Core 内 | 各 64 KB，每个 Cube 核 | 矩阵乘的两个输入 | 512 B |
| L0C | AI Core 内 | 128 KB，每个 Cube 核 | 矩阵乘的累加结果 | 512 B |
| UB | AI Core 内 | 192 KB，每个 Vector 核 | 逐元素运算的工作区 | 32 B |
| L1（cbuf） | AI Core 内 | 512 KB，每个 Cube 核 | Cube 的输入缓冲 | Cube tile 基址与描述符步长 512 B |
| L2 | 整颗裸片 | A3 每颗裸片约 64 MB | 整颗裸片的核共用 | — |
| HBM（GM） | 芯片旁 | A2 32/64 GB，A3 合计 128 GB | 整颗裸片共用，不跨裸片 | 32 B |

**三句话记住它**

- **L0、UB、L1 是每个核私有的小仓库**，别的核看不到；**L2 和 HBM 是整颗裸片共用的**，也不跨裸片（所以数据要尽量留在本裸片）。
- 代码里的名字：`GM` = HBM，`GlobalTensor` 指向它；`LocalTensor` 是片上数据，在 Vector 核里就是 UB；L1、L0 被矩阵乘接口封装在内部，普通算子代码不直接出现。
- 优化原则：**能留在上层，就不往下搬**。每往下走一层都更慢，搬一次数据走过的层数越少越快；反量化算子里权重被搬了两遍（HBM→UB→HBM→L1），是它慢的主要原因。

**算一算放不放得下**（UB = 192 KB = 196,608 字节）

| 数据块 | 类型 | 字节数 | 占 UB | 放得下吗 |
| --- | --- | --- | --- | --- |
| [128, 128] | BF16 | 32,768 | 16.7% | 能，还剩 163,840 字节 |
| [128, 128] | FP32 | 65,536 | 33.3% | 能 |
| [512, 512] | BF16 | 524,288 | 266.7% | 不能，是 UB 的 2.7 倍，必须切块 |
| [1024, 1024] | BF16 | 2,097,152 | 1066.7% | 不能，是 UB 的 10.7 倍，必须切块 |

放不下的块只能分块搬运，这就是算子里到处在“分块”的原因。

### Q13 数据类型与每元素字节数（附：十课课件）

#### 每个元素占几个字节

算容量、对齐、搬运长度之前，先确认这一列。本课程里三次算错都是出在这一步。

| 类型 | 位宽 | 每元素字节 | 192 KB 的 UB 能装 | 凑够 512 B 需要 | 说明 |
| --- | --- | --- | --- | --- | --- |
| INT4 | 4 位 | **0.5** | 393,216 个 | 1024 个 | 两个打包进 1 字节；W4 权重用它 |
| INT8 | 8 位 | **1** | 196,608 个 | 512 个 | 范围 −128 到 127 |
| FP8 | 8 位 | **1** | 196,608 个 | 512 个 | A2/A3 **不支持**，A5 才有 |
| FP16（half） | 16 位 | **2** | 98,304 个 | 256 个 | 能表示小数；INT4 反量化先转成它 |
| BF16（bfloat16） | 16 位 | **2** | 98,304 个 | 256 个 | 和 FP16 同为 2 字节，范围与精度的分配不同；计算时会先转成 FP32 |
| FP32（float） | 32 位 | **4** | 49,152 个 | 128 个 | 精度最高，累加、RMSNorm/LayerNorm/Softmax 的中间结果都用它 |

**三个换算公式**

- 元素个数 = 总字节数 ÷ 每元素字节（例：192 KB = 196,608 字节，用 BF16 装 196,608 ÷ 2 = 98,304 个）
- 字节数 = 元素个数 × 每元素字节（例：[256, 128] 的 BF16 = 32,768 × 2 = 65,536 字节 = 64 KB）
- 凑够 N 字节需要的元素个数 = N ÷ 每元素字节（例：FP32 凑 512 B = 512 ÷ 4 = 128 个）

**容易混的两处**

- BF16 和 FP16 都是 **2 字节**，不是 4；FP32 才是 4。
- INT4 是 **0.5 字节**，所以代码里搬运长度要 `>> 1`，内轴按 64 个元素对齐才够 32 字节。

#### 附：十课课件（在 lessons 文件夹，点击打开）

课件是自包含的网页，放在本仓库的 `lessons` 文件夹，并通过 GitHub Pages 发布；下面的链接可以直接在浏览器里打开翻页。里面的“提交作答”在学习会话之外不起作用，只当练习用。

1. [01 数据在芯片里怎么量](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/01%20%E6%95%B0%E6%8D%AE%E5%9C%A8%E8%8A%AF%E7%89%87%E9%87%8C%E6%80%8E%E4%B9%88%E9%87%8F.html)
2. [02 二进制与右移：为什么 INT4 的长度要除以 2](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/02%20%E4%BA%8C%E8%BF%9B%E5%88%B6%E4%B8%8E%E5%8F%B3%E7%A7%BB.html)
3. [03 芯片与封装：die、单 die 的 A2 与双 die 的 A3](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/03%20%E8%8A%AF%E7%89%87%E4%B8%8E%E5%B0%81%E8%A3%85.html)
4. [04 AI Core：Cube 核与 Vector 核](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/04%20AI%20Core.html)
5. [05 HBM 与片上存储：GM、L2、L1、L0、UB](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/05%20HBM%20%E4%B8%8E%E7%89%87%E4%B8%8A%E5%AD%98%E5%82%A8.html)
6. [06 对齐与容量约束：32B、512B 和 UB 的 1/3 规则](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/06%20%E5%AF%B9%E9%BD%90%E4%B8%8E%E5%AE%B9%E9%87%8F%E7%BA%A6%E6%9D%9F.html)
7. [07 Cube 路径与 Vector 路径](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/07%20Cube%20%E8%B7%AF%E5%BE%84%E4%B8%8E%20Vector%20%E8%B7%AF%E5%BE%84.html)
8. [08 MTE 搬运引擎与流水线同步](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/08%20MTE%20%E6%90%AC%E8%BF%90%E5%BC%95%E6%93%8E%E4%B8%8E%E6%B5%81%E6%B0%B4%E7%BA%BF%E5%90%8C%E6%AD%A5.html)
9. [09 算子实战：Vector 核的反量化](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/09%20Vector%20%E6%A0%B8%E7%9A%84%E5%8F%8D%E9%87%8F%E5%8C%96.html)
10. [10 算子实战：Cube 核矩阵乘与两侧衔接](https://wfq1511.github.io/AscendC_Learning_Notes/lessons/10%20Cube%20%E6%A0%B8%E7%9F%A9%E9%98%B5%E4%B9%98%E4%B8%8E%E4%B8%A4%E4%BE%A7%E8%A1%94%E6%8E%A5.html)
