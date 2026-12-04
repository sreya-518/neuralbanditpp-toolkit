"""Numbers quoted in the paper's text and the README, read from the generated tables -> paper/tables/numbers.tex.

    python scripts/paper_numbers.py

Each macro \\num<Name> comes from a cell of a table in paper/tables/ (written from results/ by make_tables.py,
compare_c1.py, ablations.py, and scenarios.py), so the text always matches the tables.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper" / "tables"
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?")


def split(line):
    return [c.strip().strip("*") for c in line.strip().strip("|").split("|")]


def get(name, row, column, offset=0):
    """The cell of paper/tables/<name>.md in the row whose first cell is `row`, `offset` columns right of the
    first column headed `column` (a p-value is the cell right of its metric)."""
    lines = (TABLES / f"{name}.md").read_text().splitlines()
    header = split(lines[0])
    cells = next(c for c in map(split, lines[2:]) if c[0] == row)
    return cells[header.index(column) + offset]


def value(text):
    return float(NUMBER.search(text).group().replace(",", ""))


def plain(text):
    """The first number of a cell as printed, without its sign."""
    return NUMBER.search(text).group().lstrip("+-")


def signed(text):
    s = NUMBER.search(text).group()
    return "\\ensuremath{-}" + s[1:] if s.startswith("-") else "\\ensuremath{+}" + s.lstrip("+")


def favor(text):
    """The "(k/n)" of a paired-difference cell, as "k of n"."""
    return "{} of {}".format(*re.search(r"\((\d+)/(\d+)\)", text).groups())


def p(text):
    if "e" not in text:
        return text
    mantissa, exponent = text.split("e")
    return f"\\ensuremath{{{mantissa} \\times 10^{{{int(exponent)}}}}}"


def evidence(name, row, pattern):
    """A number matched by `pattern` in the Evidence cell of a criteria table, without its sign."""
    return plain(re.search(pattern, get(name, row, "Evidence")).group(1))


def paired(n, key, name, row, column, with_p=True):
    """\\num<key> (the mean, unsigned), <key>Signed, <key>Favor, and <key>P for a paired-difference cell."""
    c = get(name, row, column)
    n[key], n[key + "Signed"], n[key + "Favor"] = plain(c), signed(c), favor(c)
    if with_p:
        n[key + "P"] = p(get(name, row, column, 1))


def selected(name):
    """The rows of a tuning table that are in bold: the selected configuration of each algorithm."""
    lines = (TABLES / f"{name}.md").read_text().splitlines()
    return [split(line) for line in lines[2:] if "**" in line]


def row_by(name, first, second):
    """The cells of the row of paper/tables/<name>.md whose first two cells are `first` and `second`."""
    lines = (TABLES / f"{name}.md").read_text().splitlines()
    return next(c for c in map(split, lines[2:]) if c[0] == first and c[1] == second)


def numbers():
    n = {}
    for algo, _, chosen, _ in selected("tuning_baselines"):
        n[f"Tune{algo}"] = chosen
    clip = selected("tuning_nb3clip")[0]
    fs = selected("tuning_nb3clip_exp3fs")[0]
    n["TuneClipC"], n["TuneClipGamma"] = clip[:2]
    n["TuneEta"], n["TuneAlpha"] = selected("tuning_nb3clip_c1")[0][:2]
    n["TuneFSGamma"], n["TuneFSAlpha"] = fs[:2]
    # Matched-γ post hoc on tuning seeds: EXP3-FS at NB3-clip's γ_model with EXP3-FS's selected α.
    match = row_by("tuning_nb3clip_exp3fs", n["TuneClipGamma"], n["TuneFSAlpha"])
    n["TuneMatchFSAccGain"] = f"{value(match[2]) - value(clip[2]):.1f}"
    n["TuneSelFSAccGain"] = f"{value(fs[2]) - value(clip[2]):.1f}"
    n["TuneMatchFSRegretGain"] = f"{value(clip[3]) - value(match[3]):,.0f}"
    n["TuneSelFSRegretGain"] = f"{value(clip[3]) - value(fs[3]):,.0f}"

    original, ours, gap = "Original, Sec. 5 (%)", "Ours, last 100k (%)", "Ours − original (pp)"
    n["PaperNBTwo"] = get("reproduction_main", "NB2", original)
    n["OursNBTwo"] = plain(get("reproduction_main", "NB2", ours))
    raw = "NB3-raw"
    n["PaperNBThree"] = get("reproduction_main", raw, original)
    n["OursNBThreeRaw"] = plain(get("reproduction_main", raw, ours))
    n["CollapsedNBThreeRaw"] = get("reproduction_main", raw, "Collapsed runs of 5")
    n["BaselineGap"] = f"{max(abs(value(get('reproduction_main', m, gap))) for m in ('Banditron', 'LinUCB', 'CTS')):.1f}"

    def saturated(methods, lr):
        """Both settings' saturation percentages ("stationary / drift") of `methods` at learning step `lr`."""
        column = f"λ = {lr}, stationary / drift (%)"
        return [float(v) for m in methods for v in NUMBER.findall(get("saturation_main", m, column))]

    for lr, key in (("0.01", "LrSmall"), ("1", "LrOne")):
        values = saturated(("NB1", "NB2", "NB3-raw"), lr)
        n[f"Sat{key}Min"], n[f"Sat{key}Max"] = f"{min(values):.0f}", f"{max(values):.0f}"
    n["SatClipLrOne"] = f"{max(saturated(['NB3-clip'], '1')):.1f}"

    for name, key in (("NB3-clip+C1", "COne"), ("NB3-clip", "Clip"), ("LinUCB", "LinUCB"), ("CTS", "CTS")):
        n[f"Seconds{key}"] = get("results_main", name, "Seconds per 100k rounds")
        n[f"Acc{key}"] = plain(get("results_main", name, "Accuracy, stationary, last 100k (%)"))

    pr = "NB3-clip+C1 − NB3-clip"
    paired(n, "AccDiff", "c1_main_paired", pr, "Accuracy, stationary (pp)")
    paired(n, "RegretDiff", "c1_main_paired", pr, "Oracle regret, 500k–750k")
    clip_regret = value(get("results_main", "NB3-clip", "Oracle regret, 500k–750k"))
    n["RegretPct"] = f"{100 * value(n['RegretDiff']) / clip_regret:.0f}"
    n["RecoveryFavor"] = get("c1_main_paired", pr, "Recovery: A better / tie / B better").split(" / ")[0]
    n["RecoveryMean"] = evidence("c1_main_criteria", "Recovery criterion: recovery at 500k", r"mean \(([-+][\d,]+) rounds\)")

    diff = "Difference, C1 − NB3-clip"
    paired(n, "SecondRegretDiff", "c1_main_secondary", "Oracle regret, 1000k–1250k", diff)
    paired(n, "TotalRegretDiff", "c1_main_secondary", "Total oracle regret, drift", diff)
    n["SecondRecoveryFavor"] = re.search(r"C1 better on (\d+)", get(
        "c1_main_secondary", "Recovery at 1000k: recovered / not recovered / not learned", diff)).group(1)

    excess = "Excess drift regret, 500k–750k"
    for key, column in (("Excess", excess), ("ExcessSecond", "Excess drift regret, 1000k–1250k")):
        n[f"{key}Clip"] = plain(get("c1_main_excess", "NB3-clip", column))
        n[f"{key}COne"] = plain(get("c1_main_excess", "NB3-clip+C1", column))
        paired(n, f"{key}Diff", "c1_main_excess", pr, column)
    n["ExcessPct"] = f"{100 * (1 - value(n['ExcessCOne']) / value(n['ExcessClip'])):.0f}"

    n["DevRegretDiff"] = evidence("c1_dev_criteria", "Regret criterion: oracle regret, 500k–750k",
                                  r"difference ([-+][\d,]+)")
    n["DevAccDiff"] = evidence("c1_dev_criteria", "Stationary guard: last-100k accuracy", r"difference ([-+][\d.]+) pp")

    n["TenAccDiff"] = plain(get("c1_main10_agreement", "Accuracy, stationary, last 100k (pp)", "Seeds 0–9"))
    n["TenRecoveryMean"] = plain(get("c1_main10_agreement", "Recovery time at 500k if every run recovered, rounds "
                                     "(not part of the check)", "Seeds 0–9"))
    paired(n, "TenRegretDiff", "c1_main10_paired", pr, "Oracle regret, 500k–750k")

    c1 = "C1: NB3-clip+C1 − NB3-clip"
    scenarios = (("fast", "Fast", "250k–500k"), ("gradual", "Gradual", "500k–750k"),
                 ("permutation", "Permutation", "500k–750k"))
    for scenario, key, window in scenarios:
        paired(n, f"Scenario{key}", f"scenario_{scenario}_contrasts", c1, f"Oracle regret, {window}")
        paired(n, f"ScenarioExcess{key}", f"scenario_{scenario}_contrasts", c1, f"Excess drift regret, {window}")
    favors = {n[f"Scenario{key}Favor"] for _, key, _ in scenarios}
    n["ScenarioFavor"] = favors.pop() if len(favors) == 1 else "MIXED"
    favors = {n[f"ScenarioExcess{key}Favor"] for _, key, _ in scenarios}
    lower = all(value(get(f"scenario_{scenario}_contrasts", c1, f"Excess drift regret, {window}")) < 0
                for scenario, _, window in scenarios)
    n["ScenarioExcessFavor"] = favors.pop() if len(favors) == 1 and lower else "MIXED"
    forgetting = "Forgetting under C1 weighting: NB3-clip+C1 − NB3-clip+C1-alpha0"
    paired(n, "GradualForgetting", "scenario_gradual_contrasts", forgetting, "Oracle regret, 500k–750k")
    n["FastAlphaZeroAcc"] = plain(get("scenario_fast_methods", "NB3-clip+C1-alpha0", "Accuracy, last 100k (%)"))
    n["FastAlphaZeroCollapsed"] = get("scenario_fast_methods", "NB3-clip+C1-alpha0", "Collapsed runs of 5")

    contrasts = {"ForgetEXP": "Forgetting under EXP3: NB3-clip+EXP3-FS − NB3-clip",
                 "ForgetCOne": forgetting,
                 "WeightNoForget": "Weighting without forgetting: NB3-clip+C1-alpha0 − NB3-clip",
                 "WeightShare": "Weighting with fixed share: NB3-clip+C1 − NB3-clip+EXP3-FS"}
    for key, row in contrasts.items():
        paired(n, f"Abl{key}", "ablation_2x2_main_contrasts", row, "Oracle regret, 500k–750k")
        paired(n, f"Abl{key}Acc", "ablation_2x2_main_contrasts", row, "Accuracy, stationary (pp)")
        paired(n, f"AblExcess{key}", "ablation_2x2_main_excess", row, excess)
    paired(n, "AblWeightNoForgetTen", "ablation_2x2_main10_contrasts", contrasts["WeightNoForget"],
           "Oracle regret, 500k–750k")

    lines = (TABLES / "ablation_c1_grid_dev.md").read_text().splitlines()
    column = split(lines[0]).index("Oracle regret − NB3-clip")
    cells = [split(line)[column] for line in lines[2:]]
    grid = [abs(value(c)) for c in cells]
    n["GridMin"], n["GridMax"] = f"{min(grid):,.0f}", f"{max(grid):,.0f}"
    favors = {favor(c) for c in cells}
    n["GridFavor"] = favors.pop() if len(favors) == 1 and all(value(c) < 0 for c in cells) else "MIXED"

    n["RawCOneAcc"] = plain(get("ablation_raw_c1_dev_methods", "NB3-raw+C1", "Accuracy, stationary, last 100k (%)"))
    n["RawCOneSat"] = plain(get("ablation_raw_c1_dev_methods", "NB3-raw+C1", "Saturation, λ = 1, stationary / drift (%)"))
    paired(n, "RawCOneGain", "ablation_raw_c1_dev_contrasts", "C1 without clipping: NB3-raw+C1 − NB3-raw",
           "Accuracy, stationary (pp)")
    paired(n, "ClipUnderCOne", "ablation_raw_c1_dev_contrasts", "Clipping under C1: NB3-clip+C1 − NB3-raw+C1",
           "Accuracy, stationary (pp)")

    best = "NB3-clip+C1 − best"
    paired(n, "ClipRefAcc", "reference_nb1_clip_dev", "Accuracy, stationary, last 100k (%)", best)
    paired(n, "ClipRefRegret", "reference_nb1_clip_dev", "Oracle regret, 500k–750k", best)
    n["NBOneBest"] = plain(get("reference_nb1_main", "Accuracy, stationary, last 100k (%)", "Best in hindsight"))
    paired(n, "NBOneGain", "reference_nb1_main", "Accuracy, stationary, last 100k (%)", best)

    n["MainHours"] = f"{value(get('runtimes', 'Total for the `main` profile', 'Compute / 8 workers (minutes)')) / 60:.1f}"
    return n


if __name__ == "__main__":
    macros = numbers()
    text = "".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    (TABLES / "numbers.tex").write_text(text)
    print(f"wrote paper/tables/numbers.tex ({len(macros)} macros)")
