# NeuralBandit2 extensions on UCI Covertype

This project adapts the supplied Covertype reproduction of *A Neural Networks
Committee for the Contextual Bandit Problem* by Allesiardo, Féraud, and
Bouneffouf. The data preparer checks the original gzip's SHA-256, reads its
581,012 rows, maps each row to the reproduction's 94 binary features, and
shuffles once with seed 20261126.

## Run in VS Code

Unzip the project, open the `covertype_nb2` folder in VS Code, and run these
commands in its integrated terminal. Use Python 3.11 or 3.12 and a C++17
compiler such as Apple Clang or GCC. Set `CXX` to your compiler executable
if it is unavailable as `c++`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

curl -fL https://archive.ics.uci.edu/static/public/31/covertype.zip -o covertype.zip
unzip -n covertype.zip covtype.data.gz
python prepare.py covtype.data.gz pilot.bin --rows 1000
python run.py pilot.bin --rounds 1000 --seeds 101 --baselines-only --output pilot_baselines
```

On Windows use `.venv\Scripts\Activate.ps1` in PowerShell and put a
GCC or Clang executable on PATH. If the Mac compiler reports missing
standard C++ headers, the SDK path workaround used by the reproduction is:

```bash
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CPLUS_INCLUDE_PATH="$SDKROOT/usr/include/c++/v1"
```

Install the inference dependencies and build the cache:

```bash
python -m pip install -r requirements-llm.txt
python score.py pilot.bin pilot_qwen.sqlite
python run.py pilot.bin --cache pilot_qwen.sqlite --rounds 1000 --output pilot_results
```

Qwen weights download on first use. Inference uses CUDA, Apple MPS, or CPU
in that order by default. If MPS reports an unsupported operation, rerun
with `--device cpu`. Use `--batch-size 1` if memory is limited. The cache
commits each completed batch and resumes when you repeat the command.
The cached-score comparison requires NumPy and a compiler. It can run on
CPU without loading Qwen.

## Scale the experiment

Omit `--rows` to keep all 581,012 rows. Use fresh binary/cache names for a
different subset. Full-dataset scoring requires seven prompts per unique row,
over four million prompts. Measure pilot runtime before starting. The
commands below score the entire prepared pool once and can then reuse the
same scores across runs, including when the stream wraps.

```bash
python prepare.py covtype.data.gz full.bin
python score.py full.bin full_qwen.sqlite
python run.py full.bin --cache full_qwen.sqlite --rounds 2500000 \
  --seeds 1 2 3 4 5 6 7 8 9 10 --output full_results
```

The default evaluation uses seeds 101–105, a stationary reward mapping,
and a seeded rotation of the same shuffled pool for each run. All policies
share the rotation and horizon for each seed. A subset run and a full run
address different horizons and pool sizes. The baseline reuses the
reproduction's NB2 algorithm, but this runner uses NumPy for the starting
offset and evaluates the stationary extension protocol.

## Methods

| Output label | Reward prediction | Committee member | Category choice |
|---|---|---|---|
| NB2 | Sigmoid MLP | EXP3 | Original epsilon-greedy |
| LLM-NB2 | Qwen score plus neural residual | EXP3 | Original epsilon-greedy |
| NB2-UCB | Sigmoid MLP | EXP3 | Highest prediction plus UCB bonus |
| LLM-NB2-UCB | Qwen score plus neural residual | EXP3 | Highest prediction plus UCB bonus |
| LLM-only | Frozen Qwen score | — | Highest Qwen score |

The Qwen prompt describes the same encoded inputs available to the MLP
using quantile-bin numbers, the wilderness area, and the soil type code.
It asks a separate Yes/No question for each UCI cover type, using the
published class order. The actual label and reward are excluded from
the prompt. Token scores are normalized over the eligible Yes/No variants
and are used as ranking signals.

The hybrid uses a zero-initialized output layer and a tanh output for the
signed correction. After observing the chosen category's binary reward,
each committee member's network for that category learns the residual
`reward - Qwen score`. All four NB2 variants feed the same binary reward
to the selected EXP3 member's update. The neural update uses the conditional
action probability for its own policy. For deterministic UCB that
probability is one, conditional on the selected member. The UCB bonus is
`c * sqrt(log(2 + t) / (1 + count[action]))` for zero-based round `t`,
with counts shared across committee members. The initial coefficient is
`c=0.25` and can be set with `--ucb-c`. This is a count-based exploration
heuristic with context-dependent reward predictions.

The output directory contains per-round CSVs, a per-seed table in
`runs.csv`, and the mean/range across seeds in `summary.csv`. When there
are fewer than 1,000 rounds, the first/last columns each cover all rounds.
For a follow-up accuracy claim, tune the UCB coefficient on development
rows and report results on a disjoint evaluation pool.
