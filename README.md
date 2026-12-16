# AIHT2027 课题 2.5 · 面向 RL 后训练的高性能“训推零误差”（0 Mismatch）推理优化与验证框架

魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）参赛仓库，官网：https://modelscope.cn/active/AIHT2027

- 方向：方向二 · Post-training
- 课题代码：2.5
- Mentor：Ao Shen（Inferact / vLLM 核心开发者）

## 当前状态（2026-12-15 立项）

- [x] 本仓已按课题建立，官网课题信息已核对（见文末来源）。
- [x] 本地标准库环境探针和单元测试可跑，只报告缺件，不冒充完成。
- [ ] 核心原型、真实数据、真实硬件验证均未开始，具体阻塞见下方和 `RESEARCH.md`。

## 快速开始

只依赖 Python 标准库，不需要虚拟环境。先跑探针看本机缺什么：

```bash
# 单元测试（预期输出: Ran 3 tests ... OK）
python3 -m unittest discover -s tests -v

# 环境探针：逐项报告包、命令、数据路径和 GPU 工具的缺件情况
python3 src/env_probe.py

# 把探针报告存盘
python3 src/env_probe.py --output results/env_probe.json

# CPU 小算子数值对齐用例集（标准库+numpy，无 torch 时只报差量级、不判通过）
python3 scripts/run_demo.py   # 结果写 results/demo.json
```

## 课题要点（官网摘要）

在 vLLM 与 verl 之间对齐训练和推理的数值结果，测量确定性算子的吞吐开销，并探索 Lean 4 验证或异构硬件适配。

## 计划方法

要回答的问题：

- 哪些算子是训推不一致的主要来源？
- 对齐到零误差的吞吐开销是多少？
- Lean 4 验证或异构适配哪条路更可落地？

第一步（不依赖大算力也能先做的）：

- 先建确定性小算子数值对齐用例集
- 逐算子定位不一致来源并记录数值差
- 再测修复方案的吞吐开销，不先上形式化验证

## 验收判据

- [x] `python3 -m unittest discover -s tests -v` 输出 `OK`。
- [x] `python3 src/env_probe.py --output results/env_probe.json` 能生成报告（缺件如实列出）。
- [x] CPU 小算子对齐用例集可跑：`python3 scripts/run_demo.py` 写 `results/demo.json`（numpy 双实现演示；容差未预注册，只报差量级不判通过，实测见 `RESEARCH.md` 本轮实测节）。
- [ ] 核心原型在真实数据或真实硬件上跑通，并有同口径对照数字。
- [ ] 全部结论能由仓库里的命令和原始结果复跑得到。

## 阻塞与所需资源

- GPU 环境；Lean 4 工具链本机待装验

探针会按 `topic_config.json` 逐项检查所需 Python 包、系统命令和本地数据路径，缺什么看探针输出，不凭印象判断。

## 赛程时间（官网公布）

- 报名截止：2027 年 1 月 10 日 18:00（北京时间），滚动初筛。
- 立项实战：初筛通过后至 2027 年 3 月上旬，期间与 Mentor 推进，并在魔搭社区与 GitHub 提交最终代码、模型/数据集、demo、复现说明、实验结果。
- 格造社合作专区课题因算力支持安排不同而单设专区，仍按赛事统一标准参评（见官网说明）。

## 来源说明

- 课题、Mentor、赛程来自赛事主页 https://modelscope.cn/active/AIHT2027（2026-12-14 读取）。
- 本仓为原创标准库探针实现，没有复制外部代码；后续引用上游实现会在此登记并固定版本。

## 许可证

MIT，见 `LICENSE`。
