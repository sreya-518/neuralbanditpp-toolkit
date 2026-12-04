"""突变非平稳实验配置。导入本文件不会下载数据或启动实验。

从项目根目录可使用：from configs.abrupt_drift import CONFIG
"""

from copy import deepcopy

from configs.stationary import CONFIG as STATIONARY_CONFIG


# 复制包括嵌套字典和列表在内的全部配置，避免修改平稳实验的参数。
# 共同使用相同算法、超参数、seed 和数据流规则，保证两种环境可比较。
CONFIG = deepcopy(STATIONARY_CONFIG)

CONFIG["experiment"]["name"] = "abrupt_drift"
CONFIG["experiment"]["output_dir"] = "results/abrupt_drift"

CONFIG["environment"]["mode"] = "abrupt_drift"

# 论文第 5 节：每完成 500,000 轮，标签整体循环前移一个类别。
CONFIG["environment"]["drift_interval"] = 500_000
CONFIG["environment"]["drift_step"] = 1

# 以下是未来环境模块必须实现的语义，配置本身不会变换标签：
# 对从 1 开始计数的轮次 t，已完成的切换次数为
#     shift = (t - 1) // drift_interval
# 原始类别 y 属于 1..7，内部动作对应的当前类别为
#     current_label = (y - label_offset + shift * drift_step) % n_actions
# 因而第 500,000 轮仍使用原映射，第 500,001 轮首次使用新映射。
# 每次切换：原始类别 1→2、2→3、……、7→1；特征和记录顺序不变。
# With the current 1,000,000-round limit, the only switch is at round 500,001.
# The next switch at round 1,000,001 is outside this run.

# 保留与平稳配置一致的便捷导入接口。
rounds = CONFIG["experiment"]["rounds"]
seeds = CONFIG["experiment"]["seeds"]
