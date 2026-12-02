"""scripts/make_paper.py (plan phase-6f.md §4): break-even rules, rounding, the 6e verdict rule, tables vs source CSVs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_paper as mp  # noqa: E402


def v(lost, total, length=1_000_000):
    return {"lost": np.array(lost, float), "total": np.array(total, float), "length": length}


def test_break_even_cases():
    nb1 = v([[100, 100, 100]] * 2, [1000, 1000])
    assert mp.break_even(nb1, v([[50, 50, 50]] * 2, [990, 990])) == (50, 10, "0.20")  # 10 lost / 50 saved per change
    assert mp.break_even(nb1, v([[150, 150, 150]] * 2, [990, 990]))[2] == "never"
    assert mp.break_even(nb1, v([[50, 50, 50]] * 2, [1001, 1001]))[2] == "better on both"


def test_num_rounds_halves_up():
    assert mp.num(3442.5) == "3,443" and mp.num(38_250, 1e3) == "38.3" and mp.num(2.4) == "2"


@pytest.mark.skipif(not (ROOT / "paper/tables/table3_improved_llm.csv").exists(), reason="run make_paper.py first")
def test_table3_bold_matches_logged_clear():  # RESEARCH_LOG §8, Phase 6g MIND RESULTS: same clear cells as the 6e verdicts
    t = pd.read_csv(ROOT / "paper/tables/table3_improved_llm.csv").set_index(["Version", "Against"])
    bold = (t.apply(lambda c: c.str.startswith("**"))).to_numpy().astype(int)
    assert bold.tolist() == [[0, 1, 0, 1], [0, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 1, 1]]
    assert t.loc[("Full model (repeat of §6)", "Wait-and-recheck rule"), "Lost, shift 3"].startswith("**-334")


def test_final_look_pairs_recheck_without_alarm_at():
    """llm_report.final_look: a recheck's look 2 is the next entry, whatever step it logs (runs before 6g log the decision step,
    3k after look 1). Bug fixed Nov 30: matching by alarm step made the final answer equal the first for those runs."""
    import llm_report as lr
    look = np.array([1, 2, 1, 1, 2])  # recheck, no recheck, recheck at the end
    assert [lr.final_look(look, i) for i in (0, 2, 3)] == [1, 2, 4]
    assert lr.final_look(np.array([1]), 0) == 0
