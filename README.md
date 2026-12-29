# AscendC_Learning_Notes

昇腾 A2/A3 硬件架构学习笔记（2026-12-29）。

## 内容

- `昇腾 A2 与 A3 硬件架构（MindIE 知识库检索）.md`：总结笔记，Q1–Q13。前 12 条来自 MindIE-Agent 知识库检索与当天的追问，Q13 是各数据类型的每元素字节数。
- `images/storage-pyramid.svg`：存储金字塔示意图（总结 Q12 引用）。
- `lessons/01–10 *.html`：十课课件（自包含网页）。在线阅读：https://wfq1511.github.io/AscendC_Learning_Notes/ ，课程顺序：
  1. 数据在芯片里怎么量
  2. 二进制与右移
  3. 芯片与封装：die、单 die 的 A2 与双 die 的 A3
  4. AI Core：Cube 核与 Vector 核
  5. HBM 与片上存储
  6. 对齐与容量约束
  7. Cube 路径与 Vector 路径
  8. MTE 搬运引擎与流水线同步
  9. 算子实战：Vector 核的反量化
  10. 算子实战：Cube 核矩阵乘与两侧衔接

课件里的“提交作答”按钮只在原学习环境中有效，离线打开时仅作阅读和练习。

## 来源

- 知识库：MindIE-Agent（kb_query / kb_explain）
- 算子源码：gitcode.com/cann/ops-transformer（WeightQuantBatchMatmulV2）
