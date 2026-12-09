# 第二阶段：Bandit 环境、NeuralBandit1 与基线

本阶段已经完成可运行的最小实验系统、数学题训练/验证和 Forest Cover Type 的有限初步实验。当前结果尚未证明上下文路由优于简单固定混合策略；NeuralBandit2/3、成本感知探索和完整论文复现留到下一阶段。

先打开 `NeuralBandit_Stage2_Report.html` 阅读结果。报告是本次运行快照；完整数字在 `results/`，预先确定的实验设置在 `experiment_plan.json`。

## 快速运行

已在 Python 3.12.14 上验证。解压并进入本目录：

```bash
python -m pip install -r requirements.txt
python scripts/demo.py
python scripts/verify_run.py
```

`demo.py` 默认展示第一道按 ID 排序的验证题；它可能答对或答错，题目没有按结果挑选。脚本输出路由模型及该动作的缓存反馈，不调用任何 LLM API。对新题只能演示路由选择，没有对应缓存答案：

```bash
python scripts/demo.py --question "Sam has 12 apples and buys 8 more. How many apples does he have?"
```

重新运行当前实验和生成报告：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_router.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_forest.py
python scripts/verify_run.py
python scripts/make_report.py
```

本次环境中 Router 实验约 30 秒、Forest 初步实验约 70 秒，不含依赖安装与数据准备；其他电脑耗时不同。不需要 GPU、API key 或付费模型调用。训练只循环一次；多随机种子不增加独立题目数量。完整数据和特征已包含，可离线运行。

## 已完成的内容

- `neuralbandit/environment.py`：严格交替 context/action，只返回一次所选动作的反馈。
- `neuralbandit/agents.py`：NeuralBandit1、LinUCB、固定模型、均匀随机及固定概率混合。
- `neuralbandit/features.py`：仅以题目为输入，训练集拟合 TF-IDF/SVD 和统计特征。
- `neuralbandit/experiment.py`：单遍在线训练、冻结策略验证、轨迹和模型保存。
- `scripts/run_router.py`：2,417 训练题 / 798 验证题、4 个成本权重、5 个随机种子、共 120 次训练；验证选择各方法配置。
- `scripts/run_forest.py`：50,000 次训练交互 / 20,000 验证行、3 个随机种子，共 9 次训练。
- `scripts/demo.py`：恢复 checkpoint 并查看一次路由。
- `tests/`：16 项有意义的算法和隔离检查；没有使用项目测试集调试。

神经网络使用 NumPy 实现，包括独立的动作网络、sigmoid、平方损失、原始均匀探索及 inverse-propensity SGD。数学题特征为 64 个 SVD 分量 + 6 个题面统计量 + 1 个截距特征，共 71 维。小模型可在 CPU 运行。Forest 使用 94 维二元输入。详细实现约定见 `algorithm_notes.md`。

## 反馈、评估与可解释性

每一步 policy 只得到题目特征；它输出动作和当时的选择概率。环境根据所选动作返回标量 reward，policy 的 update 不接触其他动作的结果。缓存由 evaluator 持有；Python 私有属性不是恶意代码隔离沙箱。

奖励沿用阶段一：`(numeric_match + lambda*(1-min(cost/0.013768,1)))/(1+lambda)`。成本归一化上限来自阶段一的训练集统计，并作为所有方法共同的固定实验常量。成本进入已选动作的反馈，不进入题目特征。此阶段仅加入成本奖励，尚未实现成本感知探索。

验证集不更新参数。主表关闭 NB1 随机探索、移除 LinUCB UCB bonus，评估已学到的冻结贪心策略；CSV 也保留原探索策略的验证结果。固定混合策略仍按其概率分布计分。Evaluator 在冻结策略之后用完整缓存计算精确条件期望，避免验证随机抽样噪声；这些完整结果不传给 learner。验证前后校验模型及 RNG 状态哈希相同。

本阶段将数学题测试行从工作数据中排除。阶段一的 813 道内部测试题仍供最终评估。Forest NPZ 保存全部划分供未来使用，但当前 runner 只读取 train/validation 数组。所有模型选择均使用验证集，因此当前最优配置的验证结果带有选择偏差，不能当作最终测试结论。阶段一曾做全来源聚合检查，整个项目也不应称为完全盲测的外部基准。

## 数据与结果限制

- 数学题全部来自原 GSM8K **训练集**，内部划分不是官方 GSM8K test。
- 阶段一固定的格式筛选保留 4,028 / 7,450 道题（54.1%）；这里仅使用其中 train/validation。该筛选依赖四个缓存输出的可解析性，可能产生选择偏差，不是上线时可提前判断的条件。
- 数值最终答案匹配不检查推理过程，可能受单位和表达形式影响。阶段一的 32 条抽查不是充分的人类标注验证，正式结论前仍要扩大评分审计。
- 成本为历史估计，不是当前 API 报价、物理计算成本或本次支出。
- 随机种子的标准差只反映初始化、训练顺序和探索变化，不是题目泛化置信区间。
- 在相近成本下与 Instant/V2 连续混合线比较，是事后诊断，不是额外训练成果或检验显著性的实验。
- Forest 使用完整原始数据构建特征，但当前只跑 50k 单遍 stationary pilot。不能称为已经复现论文的长流、循环、十次运行和漂移结论，也不使用论文的 93% 参考准确率冒充自己的 regret oracle。

## 数据重建

从阶段一完整包重新生成本阶段数学题数据及特征：

```bash
python scripts/prepare_router.py --stage1 /absolute/path/NeuralBandit_Stage1
```

从 UCI 重建 Forest 数据（下载约 11 MB，核验 SHA-256）：

```bash
python scripts/prepare_forest.py --help
python scripts/prepare_forest.py
```

实际来源、分箱边界与数据哈希位于 `data/*provenance.json`、`data/router_preparation.json`。`package_manifest.json` 记录这次交付文件的校验值；重新运行后结果和时间字段会变化，需重建清单。checkpoint NPZ 和特征 NPZ 均关闭 pickle 加载。

## 下一阶段

1. 实现 NeuralBandit2/3 的 EXP3 配置选择，并明确共享所选反馈时的行为概率。
2. 扩展 Forest 的训练长度和多配置比较；解释短训练中低探索率的不稳定，随后再做漂移实验。
3. 在相同 reward、特征、种子和训练预算下加入成本感知探索，与原探索及固定混合策略公平比较；保留非零探索下限。
4. 扩大训练/验证评分审计，完善消融。参数和协议冻结后再运行最终测试一次。

本阶段不需要更改项目选题；abstract 中仍应使用“检验是否改善”，不应改写为已经改善。

## 来源和许可

- Allesiardo, Féraud & Bouneffouf (2014): https://arxiv.org/abs/1409.8191
- Li et al., LinUCB: https://arxiv.org/abs/1003.0146
- RouterBench: https://huggingface.co/datasets/withmartian/routerbench ; https://arxiv.org/abs/2403.12031
- GSM8K: https://github.com/openai/grade-school-math
- Blackard, J. (1998), Covertype, UCI: https://doi.org/10.24432/C50K5N ; CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . 此包对数据做了分箱及划分，保留来源归属。

RouterBench 代码与 GSM8K 来源为 MIT；RouterBench 数据卡没有单独的数据许可声明。本包延续已有缓存数据的课程研究使用，不代表取得公开发布原始模型输出的授权；包内只包含上下文和精简的训练/验证分数、成本，没有原始模型回答。
