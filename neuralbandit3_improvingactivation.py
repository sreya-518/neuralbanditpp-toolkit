from neuralbandit3_original import *
from datasets import load_dataset, DATASETS
from collections import deque


def drifted_label(label, step, drift_every, num_actions):
    # Cyclic class rotation for any number of actions (the original hard-coded 7).
    # Every drift_every steps all labels shift forward by one, wrapping after num_actions.
    if drift_every <= 0:
        return int(label)
    shifts = step // drift_every
    return int((label + shifts) % num_actions)


def load_data(name, seed):
    # covertype keeps the original loader so earlier results stay reproducible.
    if name == "covertype":
        X, y = load_forest_cover(seed)
        return X, y, 7
    return load_dataset(name, seed)

def create_network(input_size, hidden_size, activation):
    # feed-forward neural network with one layer
    # input -> hidden layer -> one reward prediction

    # changeable activation function, relu, tanh, leaky_relu. still needs to accept sigmoid (uses sigmoid as default)

    if activation == "relu":
        net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )
    elif activation == "tanh":
        net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )
    elif activation == "leaky_relu":
        net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )
    else:
        net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Sigmoid(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

    # initalizes every weight and bias to a random value between -0.5 and 0.5
    for parameter in net.parameters():
        nn.init.uniform_(parameter, -0.5,0.5) # fills with values drawn from a continuous uniform distribution
    return net

def initialize_networks(input_size, num_actions, configs, activation):
    # will create a network for every action being considered
    # configs is determined by grid, is a list of dictionaries

    networks = []
    optimizers = []

    # config specifies the hidden-layer size and learning rate
    for config in configs:
        # both of these are list of lists
        networks_for_config = []
        optimizers_for_config = []

        for i in range(num_actions):
            # create neural network
            net = create_network(input_size, config["hidden"],activation)

            # create SGD optimizer 
            optimizer = torch.optim.SGD(
                net.parameters(), lr=config["lr"]
            )

            # append to config networks and optimizers
            networks_for_config.append(net)
            optimizers_for_config.append(optimizer)

        # append to overall networks and optimizers
        networks.append(networks_for_config)
        optimizers.append(optimizers_for_config)

    return networks, optimizers

def discount_exp3_weights(exp3_weights, forgetting_rate):
    # Move EXP3 weights toward their neutral value of 1.
    # A larger forgetting_rate removes more historical preference.
    exp3_weights[:] = (
        1.0
        + (1.0 - forgetting_rate) * (exp3_weights - 1.0)
    )

def retrain_action_networks(action, buffer, networks, optimizers, configs, input_size,
                            activation, max_importance_weight, blend, epochs, rng):
    # Network-side forgetting for one action.
    #
    # Step 1: move every network of this action toward a freshly initialized one.
    #   blend = 1.0 rebuilds the networks from scratch (all old knowledge is dropped);
    #   blend = 0.5 keeps half of the old weights (a soft reset).
    #   The weights are changed in place, so the existing SGD optimizers stay valid.
    # Step 2: train the networks on the recent interactions in the buffer
    #   (importance-weighted exactly like the online updates).
    for m, config in enumerate(configs):
        fresh = create_network(input_size, config["hidden"], activation)
        net = networks[m][action]
        with torch.no_grad():
            for param, fresh_param in zip(net.parameters(), fresh.parameters()):
                param.mul_(1.0 - blend).add_(fresh_param, alpha=blend)

    samples = list(buffer)
    for _ in range(epochs):
        for index in rng.permutation(len(samples)):
            _, context, reward, probability = samples[index]
            update_selected_action_networks(
                networks=networks,
                optimizers=optimizers,
                action=action,
                context=context,
                reward=reward,
                action_probability=probability,
                max_importance_weight=max_importance_weight
            )

def run(args):
    # Main experiment procedure: prepare data, initialize the algorithm,
    # then repeat the contextual-bandit decision/update cycle.
    set_seeds(args.seed)

    print(f"Loading dataset: {args.dataset}...")
    X, y, K = load_data(args.dataset, args.seed)
    n_rows, n_features = X.shape
    configs = get_model_configs(args.models)
    M = len(configs)

    print(f"Rows: {n_rows:,} | Features: {n_features} | Actions: {K}")
    print(f"Model configurations: {M}")

    # Set up the K * M neural networks and their optimizers.
    networks, optimizers = initialize_networks(
        n_features, K, configs, args.activation
    )

    # Set up K separate EXP3 selectors: one model selector for each action.
    exp3_weights = initialize_exp3(K, M)
    # Network forgetting (optional): one buffer per action with the interactions of the
    # last --network-window STEPS (a time window, like the sliding-window baselines).
    network_buffers = [deque() for _ in range(K)]
    rng_retrain = np.random.default_rng(args.seed + 2)

    rng = np.random.default_rng(args.seed)
    # Order in which rows are replayed. By default the same shuffled order repeats when the
    # run is longer than the dataset; --reshuffle draws a new order for every pass.
    rng_data = np.random.default_rng(args.seed + 1)
    order = np.arange(n_rows)

    cumulative_reward = 0.0
    cumulative_mistakes = 0.0
    reward_history = []
    start_time = time.time()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "step",
        "reward",
        "rolling_reward",
        "cumulative_reward",
        "cumulative_regret",
        "selected_action",
        "true_action",
        "greedy_action",
        "drift_event",
        "drift_number",
        "steps_since_drift",
        "elapsed_seconds"
    ]

    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()

        for step in range(args.steps):
            # The dataset is treated as a stream and replayed from the start
            # when we reach its final row. This lets experiments run for more
            # iterations than there are distinct observations.
            
            # Convert zero-based step into human-readable iteration
            iteration = step + 1
            epoch, pos = divmod(step, n_rows)
            if args.reshuffle and pos == 0 and epoch > 0:
                order = rng_data.permutation(n_rows)
            i = order[pos]
            context = X[i]
            
            # Apply concept drift
            true_action = drifted_label(
                y[i],
                iteration,
                args.drift_every,
                K
            )

            # Track concept drift information
            if args.drift_every > 0:
        
                drift_event = (
                    iteration % args.drift_every == 0
                )
        
                drift_number = iteration // args.drift_every
        
                if iteration < args.drift_every:
                    steps_since_drift = None
                else:
                    steps_since_drift = iteration % args.drift_every
        
            else:
                drift_event = False
                drift_number = 0
                steps_since_drift = None

            # For every possible action, use that action's EXP3 selector to
            # sample a neural-network configuration. NeuralBandit3 therefore
            # allows different actions to use different configurations.
            model_for_action = []
            model_probability_for_action = []
            for k in range(K):
                m, p_m = choose_model(
                    exp3_weights[k], args.gamma_model, rng
                )
                model_for_action.append(m)
                model_probability_for_action.append(p_m)

            # Score all actions with their selected networks, then sample
            # the action using the paper's action-exploration distribution.
            action, greedy_action, action_probs = choose_action(
                networks, model_for_action, context, args.gamma, rng
            )
            action_probability = float(action_probs[action])

            # Bandit feedback: the learner observes only the reward for the
            # action it selected. Here the experiment can calculate that reward
            # because the dataset's true label is available to the simulator.
            # Correct action -> reward 1; incorrect action -> reward 0.
            reward = 1.0 if action == true_action else 0.0

            # Train every candidate network associated with the selected action.
            update_selected_action_networks(
                networks=networks,
                optimizers=optimizers,
                action=action,
                context=context,
                reward=reward,
                action_probability=action_probability,
                max_importance_weight=args.max_importance_weight
            )
            
            # Network forgetting (if enabled): remember the interaction of the played action,
            # and every --network-retrain-every steps rebuild each action's networks from the
            # interactions inside the window.
            if args.network_window > 0:
                network_buffers[action].append((
                    iteration,
                    context.copy(),
                    reward,
                    action_probability
                ))

                if iteration % args.network_retrain_every == 0:
                    for k in range(K):
                        buffer = network_buffers[k]
                        # drop interactions that left the window
                        while buffer and buffer[0][0] <= iteration - args.network_window:
                            buffer.popleft()
                        # actions with too little recent data keep their current networks
                        if len(buffer) >= args.network_min_samples:
                            retrain_action_networks(
                                action=k,
                                buffer=buffer,
                                networks=networks,
                                optimizers=optimizers,
                                configs=configs,
                                input_size=n_features,
                                activation=args.activation,
                                max_importance_weight=args.max_importance_weight,
                                blend=args.network_blend,
                                epochs=args.network_retrain_epochs,
                                rng=rng_retrain
                            )

            # Only the selected action's EXP3 selector receives feedback,
            # because rewards for all other actions remain unknown.
            # The chosen model is the configuration that supplied the score
            # for the action that was actually selected.
            chosen_model = model_for_action[action]
            update_exp3(
                exp3_weights[action],
                chosen_model,
                model_probability_for_action[action],
                reward,
                args.gamma_model,
            )
            if (
                args.exp3_forgetting > 0
                and iteration % args.exp3_forget_every == 0
            ):
                discount_exp3_weights(
                    exp3_weights,
                    args.exp3_forgetting
                )

            # Track total reward and total mistakes. Since reward is binary,
            # each incorrect choice adds one to cumulative_mistakes.
            cumulative_reward += reward
            cumulative_mistakes += 1.0 - reward
            reward_history.append(reward)
            if len(reward_history) > args.rolling_window:
                reward_history.pop(0)

            if (
                iteration % args.log_every == 0
                or iteration == 1
                or iteration == args.steps
                or drift_event
            ):
                rolling = float(np.mean(reward_history))
                elapsed = time.time() - start_time
                print(
                    f"Step {step + 1:,}/{args.steps:,} | "
                    f"rolling reward={rolling:.4f} | "
                    f"total reward={cumulative_reward:.1f} | "
                    f"mistakes={cumulative_mistakes:.1f} | "
                    f"elapsed={elapsed:.1f}s"
                )
                writer.writerow({
                    "step": iteration,
                    "reward": reward,
                    "rolling_reward": rolling,
                    "cumulative_reward": cumulative_reward,
                    "cumulative_regret": cumulative_mistakes,
                    "selected_action": action,
                    "true_action": true_action,
                    "greedy_action": greedy_action,
                    "drift_event": drift_event,
                    "drift_number": drift_number,
                    "steps_since_drift": steps_since_drift,
                    "elapsed_seconds": elapsed
                })
                csv_file.flush()

    print(f"\nMetrics saved to: {output.resolve()}")
    print(f"Activation function: {args.activation}")
    print(f"Total reward: {cumulative_reward:.1f}")
    print(f"Total mistakes: {cumulative_mistakes:.1f}")
    print(f"Final rolling reward: {np.mean(reward_history):.4f}")


def parse_args():
    # Read settings supplied when the script is launched from a terminal.
    # For example, "--models full" makes args.models equal "full".
    parser = argparse.ArgumentParser(
        description="NeuralBandit3 without user-defined classes"
    )
    parser.add_argument("--steps", type=int, default=2000)
    # Choose the hyperparameter grid: "small" for quick tests or "full"
    # for all 15 configurations described in the paper.
    parser.add_argument("--models", choices=["small", "full"], default="small")
    # gamma controls exploration over the seven actions.
    # gamma-model controls exploration over neural-network configurations
    # within each action's EXP3 selector.
    parser.add_argument("--gamma", type=float, default=0.005)
    parser.add_argument("--gamma-model", type=float, default=0.1)
    # Set to 0 for stationary labels. A positive value rotates class labels
    # after every specified number of iterations.
    parser.add_argument("--drift-every", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--rolling-window", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=123)
    # "auto" uses a CUDA-capable GPU if available; otherwise it uses the CPU.
    # Upper limit on the inverse-probability training weight. This prevents
    # rare action selections from producing excessively large gradient steps.
    parser.add_argument("--max-importance-weight", type=float, default=100.0)
    parser.add_argument(
        "--output", type=str,
        default="neuralbandit3_improving_metrics.csv"
    )
    parser.add_argument(
        "--activation",
        choices=["sigmoid", "relu", "tanh", "leaky_relu"],
        default="sigmoid"
    )
    parser.add_argument(
        "--dataset",
        choices=["covertype"] + list(DATASETS),
        default="covertype"
    )
    parser.add_argument(
        "--exp3-forgetting",
        type=float,
        default=0.0,
        help="EXP3 forgetting rate; 0 disables forgetting"
    )
    parser.add_argument(
        "--exp3-forget-every",
        type=int,
        default=1000,
        help="Apply EXP3 forgetting every this many steps"
    )
    parser.add_argument(
        "--network-window",
        type=int,
        default=0,
        help="Window length in STEPS for network forgetting; 0 disables network forgetting"
    )
    parser.add_argument(
        "--network-retrain-every",
        type=int,
        default=1000,
        help="Rebuild the networks every this many steps (only with --network-window)"
    )
    parser.add_argument(
        "--network-blend",
        type=float,
        default=1.0,
        help="1.0 rebuilds the networks from scratch, smaller values keep part of the old weights"
    )
    parser.add_argument(
        "--network-retrain-epochs",
        type=int,
        default=3,
        help="Passes over the window when the networks are rebuilt"
    )
    parser.add_argument(
        "--network-min-samples",
        type=int,
        default=30,
        help="An action is only rebuilt if it has at least this many interactions in the window"
    )
    # Reshuffle the rows on every pass through the data (useful when --steps exceeds the
    # number of rows, e.g. letter has 20,000 rows).
    parser.add_argument("--reshuffle", action="store_true")
    args = parser.parse_args()

    if args.steps <= 0 or args.log_every <= 0 or args.rolling_window <= 0:
        parser.error("--steps, --log-every, and --rolling-window must be positive")
    if not 0 <= args.gamma <= 0.5:
        parser.error("--gamma must be between 0 and 0.5")
    if not 0 <= args.gamma_model <= 0.5:
        parser.error("--gamma-model must be between 0 and 0.5")
    if args.drift_every < 0 or args.max_importance_weight <= 0:
        parser.error("--drift-every must be nonnegative and importance cap positive")
    if not 0 <= args.exp3_forgetting <= 1:
        parser.error("--exp3-forgetting must be between 0 and 1")
    if args.exp3_forget_every <= 0:
        parser.error("--exp3-forget-every must be positive")
    if args.network_window < 0:
        parser.error("--network-window must be nonnegative")
    if args.network_retrain_every <= 0:
        parser.error("--network-retrain-every must be positive")
    if not 0 < args.network_blend <= 1:
        parser.error("--network-blend must be in (0, 1]")
    if args.network_retrain_epochs <= 0 or args.network_min_samples <= 0:
        parser.error("--network-retrain-epochs and --network-min-samples must be positive")
    return args


if __name__ == "__main__":
    # This block runs only when this file is executed directly.
    # First parse the user's command-line settings, then start the experiment.
    run(parse_args())
    