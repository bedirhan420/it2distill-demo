"""Rule-base report writers (Markdown / LaTeX table) for the report's qualitative section."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .rule_extractor import ExtractedRule


def _md_rule(r: ExtractedRule) -> str:
    cond = " **AND** ".join(r.antecedent) if r.antecedent else "*(always applicable)*"
    return (f"{r.index + 1}. **IF** {cond} **THEN** {r.consequent}  \n"
            f"   _support {r.support:.2f}, dominant in {100 * r.dominant_rate:.0f}% of states_")


def write_markdown(rules: Sequence[ExtractedRule], path: Path, title: str = "Extracted rule base",
                   note: str = "") -> None:
    lines = [f"# {title}", ""]
    if note:
        lines += [note, ""]
    lines += [_md_rule(r) for r in rules]
    Path(path).write_text("\n".join(lines) + "\n")


def _tex(s: str) -> str:
    return s.replace("\\", "").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def to_latex(rules: Sequence[ExtractedRule], caption: str = "Extracted fuzzy rules",
             label: str = "tab:rules") -> str:
    rows = []
    for r in rules:
        cond = r" \textbf{and} ".join(_tex(a) for a in r.antecedent) or "(always)"
        rows.append(rf"{r.index + 1} & {cond} & {_tex(r.consequent)} & {r.support:.2f} \\")
    body = "\n".join(rows)
    return (r"\begin{table}[h]\centering\small" "\n"
            r"\begin{tabular}{r p{7.5cm} p{3.2cm} r}\toprule" "\n"
            r"\# & IF & THEN & support \\\midrule" f"\n{body}\n"
            r"\bottomrule\end{tabular}" "\n"
            rf"\caption{{{_tex(caption)}}}\label{{{label}}}\end{{table}}" "\n")
