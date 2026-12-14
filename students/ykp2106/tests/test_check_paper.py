"""Static paper checks: citations, references, inputs, figures, empty sections."""
from pathlib import Path

from experiments import check_paper as cp

REPO = Path(__file__).resolve().parents[1]


def _paper(tmp_path: Path, body: str, bib: str = "@article{good, title={T}}\n") -> Path:
    (tmp_path / "paper" / "sections").mkdir(parents=True)
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "fig.pdf").write_bytes(b"%PDF")
    (tmp_path / "paper" / "refs.bib").write_text(bib)
    (tmp_path / "paper" / "sections" / "a.tex").write_text(body)
    main = tmp_path / "paper" / "main.tex"
    main.write_text("\\graphicspath{{figures/}{../figures/}}\n\\begin{document}\n"
                    "\\input{sections/a}\n\\bibliography{refs}\n\\end{document}\n")
    return main


def test_clean_paper_has_no_errors(tmp_path):
    main = _paper(tmp_path, "\\section{A}\\label{sec:a} See \\cref{sec:a}, Eq.~\\eqref{sec:a} "
                            "and \\cite[p.~2]{good}. \\includegraphics[width=1cm]{fig.pdf}\n"
                            "\\includegraphics{fig}\n")
    assert cp.check(main) == []


def test_reports_each_problem(tmp_path):
    main = _paper(tmp_path, "\\section{A} \\cite{good,missing} \\ref{nolabel} \\Cref{alsonone}\n"
                            "\\includegraphics{nofig.pdf} \\input{tables/none}\n"
                            "% \\cite{commented} \\ref{commented}\n")
    errs = "\n".join(cp.check(main))
    assert "missing" in errs and "nolabel" in errs and "alsonone" in errs
    assert "nofig.pdf" in errs and "tables/none" in errs
    assert "commented" not in errs and "good" not in errs


def test_flags_empty_section(tmp_path):
    main = _paper(tmp_path, "% only a comment\n\n")
    assert any("empty" in e for e in cp.check(main))


def test_zip_check_does_not_fall_back_to_repo_figures(tmp_path):
    import zipfile
    main = _paper(tmp_path, "\\section{A} \\includegraphics{fig.pdf}\n")
    paper = main.parent
    good, bad = tmp_path / "good.zip", tmp_path / "bad.zip"
    for z, with_fig in ((good, True), (bad, False)):
        with zipfile.ZipFile(z, "w") as zf:
            for f in ("main.tex", "refs.bib", "sections/a.tex"):
                zf.write(paper / f, f)
            if with_fig:
                zf.write(tmp_path / "figures" / "fig.pdf", "figures/fig.pdf")
    assert cp.check_zip(good) == []
    assert any("fig.pdf" in e for e in cp.check_zip(bad))


def test_real_paper_passes():
    main = REPO / "paper" / "main.tex"
    assert cp.check(main) == []
