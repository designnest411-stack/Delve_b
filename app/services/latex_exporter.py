"""Render the same structured manuscript used by the PDF exporter."""
import re
from pathlib import Path

from app.services.citation_engine import TEX_PUNCTUATION, generate_bibtex_database
from app.services.format_profiles import FormatProfile, get_profile
from app.services.manuscript_schema import ManuscriptDocument

_ESCAPE = {c: "\\" + c for c in "&%$#_{}"}
_ESCAPE.update({"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                **TEX_PUNCTUATION, "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$"})
_INLINE = re.compile(r"\[@([\w-]+)\]|\$([^$\n]+)\$|\*\*([^*\n]+)\*\*")
_MATH_COMMANDS = set("""
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi
pi rho sigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
frac dfrac tfrac sqrt text mathrm mathbf mathbb mathcal mathsf mathit operatorname left right
sum prod int iint oint limits lim log exp ln sin cos tan min max arg det mod bmod equiv approx sim
propto pm mp times div cdot circ otimes oplus partial nabla infty le leq ge geq ne neq ll gg
in notin mid subset subseteq supset supseteq cap cup emptyset forall exists neg land lor
langle rangle lvert rvert lVert rVert vert Vert dots ldots cdots vdots ddots top bot perp
hat bar widehat tilde widetilde overline underline dot ddot vec boldsymbol binom
to gets mapsto rightarrow leftarrow Rightarrow Leftarrow Leftrightarrow iff quad qquad
""".split())


def _escape_latex(text: str) -> str:
    return "".join(_ESCAPE.get(c, c) for c in text)


def _math(value: str) -> str:
    # Generated equations are data. Do not pass arbitrary TeX instructions through.
    commands = re.findall(r"\\([A-Za-z]+)", value)
    if (set(commands) - _MATH_COMMANDS or re.search(r"[#%&$]|\\\\|\^\^", value)
            or value.count("{") != value.count("}")):
        return r"\text{" + _escape_latex(value) + "}"
    return value


def _tex_key(key: str) -> str:
    # Some ACM styles print the key verbatim for undated, anonymous sources.
    # Reserve the encoding prefix so an existing key cannot alias an encoded one.
    if re.fullmatch(r"[A-Za-z0-9-]+", key) and not key.lower().startswith("delvekey"):
        return key
    return "delvekey" + key.encode("utf-8").hex()


def _inline(text: str) -> str:
    parts = []
    end = 0
    for match in _INLINE.finditer(text):
        parts.append(_escape_latex(text[end:match.start()]))
        key, equation, bold = match.groups()
        if key:
            parts.append(r"\cite{" + _tex_key(key) + "}")
        elif equation:
            parts.append("$" + _math(equation) + "$")
        else:
            parts.append(r"\textbf{" + _inline(bold) + "}")
        end = match.end()
    return "".join(parts) + _escape_latex(text[end:])


def generate_latex_source(doc: ManuscriptDocument, profile: FormatProfile) -> str:
    style = profile.name
    preambles = {
        "ieee": r"\documentclass[conference]{IEEEtran}",
        "acm": r"\documentclass[sigconf,nonacm]{acmart}",
        "apa": r"\documentclass[man]{apa7}",
        "mla": r"\documentclass[12pt]{article}" + "\n" + r"\usepackage[margin=1in]{geometry}\usepackage{setspace}\doublespacing",
    }
    # acmart supplies its own mathematical symbols.
    packages = (r"\usepackage{amsmath,graphicx,booktabs}" if style == "acm"
                else r"\usepackage{amsmath,amssymb,graphicx,booktabs}")
    lines = [preambles[style], packages,
             r"\title{" + _escape_latex(doc.title) + "}", r"\author{Delve research draft}", r"\date{}"]
    if style == "apa":
        lines += [r"\shorttitle{" + _escape_latex(doc.running_title) + "}", r"\affiliation{}",
                  r"\abstract{" + _inline(doc.abstract) + "}"]
    lines.append(r"\begin{document}")
    if style == "acm":
        lines += [r"\begin{abstract}", _inline(doc.abstract), r"\end{abstract}"]
    lines.append(r"\maketitle")
    if style == "ieee":
        lines += [r"\begin{abstract}", _inline(doc.abstract), r"\end{abstract}"]
    for section in doc.sections:
        command = {1: "section", 2: "subsection"}.get(section.level, "subsubsection")
        title = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", section.title)
        lines.append("\\" + command + "{" + _escape_latex(title) + "}")
        for block in section.blocks:
            if block.equation:
                lines += [r"\begin{equation}", _math(block.equation.latex), r"\end{equation}"]
            elif block.table:
                table = block.table
                n = len(table.headers)
                lines += [r"\begin{table*}\centering", r"\caption{" + _inline(table.caption) + "}",
                          r"\resizebox{\linewidth}{!}{\begin{tabular}{" + "l" * n + "}", r"\toprule"]
                for i, row in enumerate([table.headers, *table.rows]):
                    lines.append(" & ".join(_inline(cell) for cell in (row + [""] * n)[:n]) + r" \\")
                    if i == 0:
                        lines.append(r"\midrule")
                lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
            elif block.figure:
                name = Path(block.figure.image_path).name
                if not re.fullmatch(r"[a-zA-Z0-9_-]+\.(png|jpg|pdf)", name):
                    raise ValueError("Invalid figure filename")
                lines += [r"\begin{figure}", r"\includegraphics[width=\linewidth]{" + name + "}",
                          r"\caption{" + _inline(block.figure.caption) + "}", r"\end{figure}"]
            elif block.items:
                env = "enumerate" if block.type == "list_numbered" else "itemize"
                lines.append(r"\begin{" + env + "}")
                lines.extend(r"\item " + _inline(item) for item in block.items)
                lines.append(r"\end{" + env + "}")
            elif block.content:
                lines.extend([_inline(block.content), ""])
    if doc.references:
        bst = {"ieee": "IEEEtran", "acm": "ACM-Reference-Format"}.get(style, "plain")
        lines.extend([r"\nocite{*}", r"\bibliographystyle{" + bst + "}", r"\bibliography{refs}"])
    return "\n".join([*lines, r"\end{document}"])


def export_latex_bundle(
    doc: ManuscriptDocument,
    out_dir: Path,
) -> Path:
    """Exports compile-ready .tex and refs.bib to the specified directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = get_profile(doc.publication_style)

    # 1. Write refs.bib
    bib_content = generate_bibtex_database([
        source.model_copy(update={"citation_key": _tex_key(source.citation_key)})
        for source in doc.references
    ])
    (out_dir / "refs.bib").write_text(bib_content, encoding="utf-8")

    # 2. Write main.tex
    tex_content = generate_latex_source(doc, profile)
    tex_path = out_dir / "main.tex"
    tex_path.write_text(tex_content, encoding="utf-8")

    return tex_path
