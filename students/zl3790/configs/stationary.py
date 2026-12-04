"""平稳实验配置。导入本文件只定义参数，不下载数据或运行实验。"""

# Figure 1 spans approximately 2.5 million rounds.
# Current experiment scope: 1,000,000 rounds with seed 0, per user instruction.
# The paper averaged 10 runs; our current runs do not reproduce that averaging.
# The seed value and standalone NB1 configuration are project choices.
rounds = 1_000_000
seeds = [0]

# 后续运行入口从 CONFIG 读取全部配置。
CONFIG = {
    "experiment": {
        "name": "stationary",
        "rounds": rounds,
        "seeds": seeds,
        "algorithms": ["nb1", "nb2", "nb3", "linucb"],
        "output_dir": "results/stationary",
    },
    "data": {
        # 路径相对于项目根目录；此预处理结果尚未生成。
        "prepared_path": "data/processed/covertype.npz",
        "expected_rows": 581_012,
        "raw_features": 54,
        "context_dim": 94,
        "n_actions": 7,
        "preprocessing": {
            "numeric_features": 10,
            "bins_per_feature": 5,
            # 下列细节为本项目约定，不使用标签拟合分位点。
            "quantile_fit_scope": "full_dataset_features_only",
            "quantile_method": "linear",
            # 保留重复边界及全部五列，允许空箱，每行仍只激活一列。
            "bin_boundary_side": "right",
        },
    },
    "environment": {
        "mode": "stationary",
        "shuffle": True,
        "random_start": True,
        "loop": True,
        "drift_interval": None,
        # 原始类别 1..7 转成内部动作索引 0..6。
        "label_offset": 1,
    },
    "randomness": {
        # 本项目约定：SeedSequence([run_seed, stream_id])。
        # 同一 seed 的全部算法使用相同数据流、各自独立的算法随机数。
        "stream_id": 0,
        "algorithm_stream_ids": {"nb1": 1, "nb2": 2, "nb3": 3, "linucb": 4},
    },
    "neural": {
        # 论文：独立动作网络、sigmoid、在线 SGD、平方误差。
        "activation": "sigmoid",
        "optimizer": "sgd",
        "initialization": {
            "distribution": "uniform",
            "low": -0.5,
            "high": 0.5,
        },
        # 按论文连接数 N = input_dim * hidden_width + hidden_width 采用无 bias。
        "bias": False,
        # 本项目损失约定：0.5 * (prediction - reward)**2。
        "loss": "half_squared_error",
        "action_exploration": 0.005,
        # 本项目约定：并列时取最小动作索引。
        "tie_break": "first",
        # 共享反馈时采用本轮已抽配置条件下实际策略的 P(a)。
        "importance_denominator": "executed_policy_action_probability",
    },
    "nb1": {
        # 本项目固定配置，不代表论文报告的最佳配置。
        "hidden_width": 25,
        "learning_rate": 0.1,
    },
    "committee": {
        # 论文：以下宽度与学习率的笛卡尔积，共 15 套独立配置。
        "hidden_widths": [1, 5, 25, 50, 100],
        "learning_rates": [0.01, 0.1, 1.0],
        "model_exploration": 0.1,
        "initial_weight": 1.0,
    },
    "nb3": {
        # 本项目对 Algorithm 3 的默认解释，在查看结果前固定。
        # 另一个选项为 "played_action_only"。
        "selector_reward_rule": "team_reward",
    },
    "linucb": {
        # Disjoint LinUCB；以下数值和并列规则均为本项目选择。
        "alpha": 1.0,
        "regularization": 1.0,
        "tie_break": "first",
    },
    "evaluation": {
        # 每轮仍更新模型；此间隔仅控制指标汇总。
        "log_interval": 1_000,
        # 论文统计最后 10 万次预测；短跑必须注明实际可用窗口。
        "tail_window": 100_000,
        # rounds - cumulative_reward，与论文离线分类器参照的纵轴不同。
        "regret_reference": "oracle",
        "save_per_seed": True,
        "save_mean_curve": True,
        "save_config_snapshot": True,
    },
}
