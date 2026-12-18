"""Build the final report twice from one source: the PDF and the web page.

    python report/figures.py      # when the data or a figure changes
    python report/build.py        # PDF (needs pdflatex) + docs/report/index.html
    python report/build.py --html # web page only

report/main.tex is the only place the text lives. The PDF is compiled from it and copied to
docs/report/WaveSense_report.pdf; the web page is converted from it, so the two always say the
same thing. The converter knows only the LaTeX this report uses and stops with an error on
anything else, so nothing is dropped from the web page without notice:
  \\section \\subsection \\paragraph \\label \\ref \\cite, \\emph \\textbf \\texttt \\textsc \\url,
  \\hd \\overbudget \\stat, itemize / enumerate / abstract / glance / figure / table /
  thebibliography, tabular with booktabs rules and \\rowcolor, and the inline math in MATH below.
"""
import html
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEX = os.path.join(HERE, "main.tex")
SITE = os.path.join(ROOT, "docs", "report")
PDF_NAME = "WaveSense_report.pdf"
REPO = "https://github.com/jack-temko/eecs635-final-project"

MATH = {r"\times": " × ", r"\to": " → ", r"\ge": " ≥ ", r"\pm": "±", r"\cdot": " · "}
DROP = [r"\noindent", r"\centering", r"\small", r"\footnotesize", r"\hfill", r"\medskip", r"\smallskip"]


# ------------------------------------------------------------------ PDF
def pdflatex():
    exe = shutil.which("pdflatex")
    if not exe:
        guess = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "MiKTeX", "miktex", "bin", "x64",
                             "pdflatex.exe")
        exe = guess if os.path.exists(guess) else None
    if not exe:
        sys.exit("pdflatex not found: install MiKTeX or TeX Live, or run with --html")
    return exe


def build_pdf():
    exe = pdflatex()
    for _ in range(2):                                   # twice, for the cross-references
        r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=HERE,
                           capture_output=True, text=True, errors="replace")
        if r.returncode:
            print(r.stdout[-3000:])
            sys.exit("pdflatex failed (see report/main.log)")
    log = open(os.path.join(HERE, "main.log"), errors="replace").read()
    pages = re.search(r"Output written on main\.pdf \((\d+) pages?", log)
    warn = re.findall(r"(?:Overfull|Underfull) \\hbox.*", log)
    os.makedirs(SITE, exist_ok=True)
    shutil.copy(os.path.join(HERE, "main.pdf"), os.path.join(SITE, PDF_NAME))
    print(f"PDF: {pages.group(1) if pages else '?'} pages -> docs/report/{PDF_NAME}")
    for w in warn:
        if w.startswith("Overfull"):
            print("  " + w)


# ------------------------------------------------------------------ LaTeX -> HTML
def strip_comments(s):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in s.splitlines())


def arg(s, i):
    """Index i is at '{': return (content, index after the matching '}')."""
    assert s[i] == "{", s[i:i + 30]
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces: " + s[i:i + 60])


class Doc:
    def __init__(self, src):
        self.src = src
        self.labels = {}           # label -> (kind, number, html id)
        self.cites = {}
        self.sections = []         # (number, title, id)
        self.subsections = []      # (number, title, id)
        self.number()

    # first pass: numbers for sections, figures, tables and references, in source order
    def number(self):
        sec = sub = fig = tab = 0
        pat = re.compile(r"\\(section|subsection)\{|\\begin\{(figure|table)\}|\\bibitem\{([^}]*)\}")
        for m in pat.finditer(self.src):
            if m.group(1):
                title, end = arg(self.src, m.end() - 1)
                if m.group(1) == "section":
                    sec, sub = sec + 1, 0
                    num = str(sec)
                else:
                    sub += 1
                    num = f"{sec}.{sub}"
                lab = re.match(r"\s*\\label\{([^}]*)\}", self.src[end:])
                hid = "sec-" + (lab.group(1).split(":")[-1] if lab else re.sub(r"\W+", "-", title.lower()).strip("-"))
                if lab:
                    self.labels[lab.group(1)] = ("Section", num, hid)
                (self.sections if m.group(1) == "section" else self.subsections).append((num, title, hid))
            elif m.group(2):
                end = self.src.index(r"\end{" + m.group(2) + "}", m.end())
                labs = re.findall(r"\\label\{([^}]*)\}", self.src[m.end():end])
                if m.group(2) == "figure":
                    fig += 1
                    self.labels[labs[0]] = ("Figure", str(fig), labs[0].replace(":", "-"))
                else:                    # a table float may hold several tables in minipages
                    for lab in labs:
                        tab += 1
                        self.labels[lab] = ("Table", str(tab), lab.replace(":", "-"))
            else:
                self.cites[m.group(3)] = len(self.cites) + 1

    # inline text
    def inline(self, s):
        s = s.strip()
        s = re.sub(r"\s+", " ", s)
        out, i = [], 0
        while i < len(s):
            c = s[i]
            if c == "$":
                j = s.index("$", i + 1)
                out.append(self.math(s[i + 1:j]))
                i = j + 1
            elif c == "\\":
                i = self.command(s, i, out)
            elif c in "{}":
                i += 1
            elif c == "~":
                out.append("\u00a0")
                i += 1
            elif s.startswith("``", i):
                out.append("\u201c")
                i += 2
            elif s.startswith("''", i):
                out.append("\u201d")
                i += 2
            elif s.startswith("---", i):
                out.append("\u2014")
                i += 3
            elif s.startswith("--", i):
                out.append("\u2013")
                i += 2
            else:
                out.append(html.escape(c, quote=False))
                i += 1
        return "".join(out).strip()

    def math(self, m):
        for k, v in MATH.items():
            m = m.replace(k, v)
        m = m.replace("{", "").replace("}", "").replace("=", " = ")
        if "\\" in m:
            raise ValueError("unknown math: " + m)
        m = re.sub(r"\s+", " ", m).strip()
        m = re.sub(r"^p ", "<i>p</i> ", m)
        return m

    def command(self, s, i, out):
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        name = m.group(1)
        j = i + len(m.group(0))
        simple = {",": "\u202f", "%": "%", "&": "&amp;", " ": " ", "_": "_", "#": "#", "\\": " "}
        if name in simple:
            out.append(simple[name])
            return j
        if "\\" + name in DROP:
            return j
        if name in ("ref",):
            key, j = arg(s, j)
            kind, num, hid = self.labels[key]
            out.append(f'<a href="#{hid}">{num}</a>')
            return j
        if name == "cite":
            keys, j = arg(s, j)
            nums = [f'<a class="cite" href="#ref-{k.strip()}">{self.cites[k.strip()]}</a>' for k in keys.split(",")]
            out.append("[" + ", ".join(nums) + "]")
            return j
        if name in ("emph", "textbf", "texttt", "textsc", "hd", "overbudget", "url"):
            body, j = arg(s, j)
            inner = self.inline(body) if name != "url" else html.escape(body)
            tag = {"emph": ("<em>", "</em>"), "textbf": ("<strong>", "</strong>"),
                   "texttt": ("<code>", "</code>"), "textsc": ('<span class="sc">', "</span>"),
                   "hd": ("", ""), "overbudget": ('<strong class="over">', "</strong>"),
                   "url": (f'<a href="{html.escape(body)}">', "</a>")}[name]
            out.append(tag[0] + inner + tag[1])
            return j
        if name == "textcolor":
            _, j = arg(s, j)
            body, j = arg(s, j)
            out.append(self.inline(body))
            return j
        raise ValueError(f"unsupported command \\{name} near: {s[i:i + 60]}")

    def refs_as_links(self, s):
        """'Figure~\\ref{fig:x}a' -> one link over 'Figure 3a' (done before inline())."""
        def rep(m):
            kind, num, hid = self.labels[m.group(2)]
            return f"@@LINK{hid}|{m.group(1)}\u00a0{num}{m.group(3) or ''}@@"
        return re.sub(r"(Figure|Table|Section)~\\ref\{([^}]*)\}([a-z](?![a-z]))?", rep, s)

    def para(self, s):
        s = self.refs_as_links(s)
        h = self.inline(s)
        return re.sub(r"@@LINK([^|]*)\|(.*?)@@", r'<a href="#\1">\2</a>', h)

    # blocks
    def figure(self, body):
        img = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body).group(1)
        cap, _ = arg(body, body.index(r"\caption") + len(r"\caption"))
        lab = re.search(r"\\label\{([^}]*)\}", body).group(1)
        kind, num, hid = self.labels[lab]
        capt = self.para(cap)
        alt = html.escape(re.sub(r"<[^>]+>", "", capt), quote=True)
        if os.path.exists(os.path.join(SITE, "fig", img + ".svg")):
            pic = (f'<picture><source srcset="fig/{img}-dark.svg" media="(prefers-color-scheme: dark)">'
                   f'<img src="fig/{img}.svg" alt="{alt}" loading="lazy"></picture>')
            box = "fig-box"
        else:
            pic = f'<img src="fig/{img}.jpg" alt="{alt}">'
            box = "fig-box plate"
        return (f'<figure id="{hid}">\n  <div class="{box}">{pic}</div>\n'
                f'  <figcaption><span class="fig-num">Figure {num}.</span> {capt}</figcaption>\n</figure>')

    def table(self, body):
        if r"\begin{minipage}" in body:  # side-by-side tables in the PDF, stacked on the web
            parts = re.findall(r"\\begin\{minipage\}(?:\[[^\]]*\])?\{[^}]*\}(.*?)\\end\{minipage\}", body, re.S)
            return "\n".join(self.table(p) for p in parts)
        cap, _ = arg(body, body.index(r"\caption") + len(r"\caption"))
        lab = re.search(r"\\label\{([^}]*)\}", body).group(1)
        kind, num, hid = self.labels[lab]
        m = re.search(r"\\begin\{tabular\}\{([^}]*)\}(.*)\\end\{tabular\}", body, re.S)
        spec, rows = m.group(1), m.group(2)
        rows = re.sub(r"\\arrayrulecolor\{[^}]*\}", "", rows)
        rows = re.sub(r"\\(toprule|bottomrule)(\[[^\]]*\])?", "", rows)
        head, body_rows, sep = [], [], False
        in_head = True
        for raw in re.split(r"\\\\", rows):
            raw = raw.strip()
            if raw.startswith(r"\midrule"):
                if in_head:
                    in_head = False
                else:
                    sep = True
                raw = raw[len(r"\midrule"):].strip()
            if not raw:
                continue
            hl = raw.startswith(r"\rowcolor")
            if hl:
                raw = re.sub(r"^\\rowcolor\{[^}]*\}", "", raw)
            cells = [self.para(c) for c in re.split(r"(?<!\\)&", raw)]
            (head if in_head else body_rows).append((cells, hl, sep))
            sep = False
        align = [{"l": "", "c": "num", "r": "num"}[c] for c in spec if c in "lcr"]
        out = [f'<figure class="table" id="{hid}">',
               f'  <figcaption><span class="fig-num">Table {num}.</span> {self.para(cap)}</figcaption>',
               '  <div class="table-wrap"><table>']
        if head:                     # several header rows (e.g. name / date) become one
            cells = ["<br>".join(c for c in col if c) for col in zip(*[h[0] for h in head])]
            out.append("    <thead><tr>" + "".join(
                f'<th class="{align[k]}">{c}</th>' for k, c in enumerate(cells)) + "</tr></thead>")
        out.append("    <tbody>")
        for cells, hl, sep in body_rows:
            cls = " ".join(x for x in ("hl" if hl else "", "sep" if sep else "") if x)
            out.append(f'      <tr{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}>' + "".join(
                f'<td class="{align[k]}">{c}</td>' for k, c in enumerate(cells)) + "</tr>")
        out.append("    </tbody>\n  </table></div>\n</figure>")
        return "\n".join(out)

    def items(self, body):
        parts = re.split(r"\\item\b", body)[1:]
        return [self.para(p) for p in parts]

    def render(self):
        s = self.src
        out, open_sec, runin, n_sub = [], False, None, 0
        pos = 0
        pat = re.compile(r"\\(section|subsection|paragraph)\{|\\begin\{(abstract|glance|figure|table|itemize|"
                         r"enumerate|thebibliography)\}")

        def text_block(t):
            nonlocal runin
            t = re.sub(r"\\label\{[^}]*\}", "", t)
            for p in re.split(r"\n\s*\n", t):
                if not p.strip():
                    continue
                h = self.para(p)
                if runin:
                    h = f"<strong>{runin}</strong> {h}"
                    runin = None
                out.append(f"<p>{h}</p>")

        for m in pat.finditer(s):
            if m.start() < pos:
                continue
            text_block(s[pos:m.start()])
            if m.group(1) in ("section", "subsection"):
                title, end = arg(s, m.end() - 1)
                lab = re.match(r"\s*\\label\{([^}]*)\}", s[end:])
                if lab:
                    end += lab.end()
                if m.group(1) == "section":
                    num, _, hid = next(x for x in self.sections if x[1] == title)
                    if open_sec:
                        out.append("</section>")
                    out.append(f'<section id="{hid}">\n<h2><span class="num">{num}</span>{self.inline(title)}</h2>')
                    open_sec = True
                else:
                    num, _, sid = self.subsections[n_sub]
                    n_sub += 1
                    out.append(f'<h3 id="{sid}"><span class="num">{num}</span>{self.inline(title)}</h3>')
                pos = end
            elif m.group(1) == "paragraph":
                title, end = arg(s, m.end() - 1)
                runin = self.inline(title)
                pos = end
            else:
                env = m.group(2)
                endtag = r"\end{" + env + "}"
                end = s.index(endtag, m.end())
                body = s[m.end():end]
                pos = end + len(endtag)
                if runin and env not in ("itemize", "enumerate"):
                    out.append(f"<p><strong>{runin}</strong></p>")
                    runin = None
                if env == "abstract":
                    out.append('<section id="abstract">\n<h2>Abstract</h2>\n'
                               f"<p>{self.para(body)}</p>\n</section>")
                elif env == "glance":
                    stats = re.findall(r"\\stat\{((?:[^{}]|\{[^}]*\})*)\}\{([^}]*)\}", body)
                    out.append('<div class="glance">' + "".join(
                        f'<div class="stat"><span class="v">{self.inline(v)}</span>'
                        f'<span class="k">{self.inline(k)}</span></div>' for v, k in stats) + "</div>")
                elif env == "figure":
                    out.append(self.figure(body))
                elif env == "table":
                    out.append(self.table(body))
                elif env in ("itemize", "enumerate"):
                    tag = "ul" if env == "itemize" else "ol"
                    if runin:
                        out.append(f'<p class="runin"><strong>{runin}</strong></p>')
                        runin = None
                    out.append(f'<{tag} class="{"bullets" if tag == "ul" else "steps"}">' +
                               "".join(f"<li>{x}</li>" for x in self.items(body)) + f"</{tag}>")
                elif env == "thebibliography":
                    body = re.sub(r"^\{[^}]*\}", "", body.strip())
                    body = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", body)
                    if open_sec:
                        out.append("</section>")
                        open_sec = False
                    items = re.split(r"\\bibitem\{([^}]*)\}", body)[1:]
                    out.append('<section id="references">\n<h2>References</h2>\n<ol class="refs">' + "".join(
                        f'<li id="ref-{k}">{self.para(v)}</li>' for k, v in zip(items[::2], items[1::2])) +
                        "</ol>\n</section>")
        text_block(s[pos:])
        if open_sec:
            out.append("</section>")
        return "\n".join(out)


def build_html():
    full = open(TEX, encoding="utf-8").read()
    title = re.search(r"\\title\{(.*?)\}\n", full).group(1)
    authors = [a.strip() for a in re.search(r"\\author\{(.*?)\}\n", full).group(1).split(r"\and")]
    body = full[full.index(r"\begin{document}") + len(r"\begin{document}"):full.index(r"\end{document}")]
    body = re.sub(r"% @title-begin.*?% @title-end", "", body, flags=re.S)
    body = strip_comments(body)
    doc = Doc(body)
    main = doc.render()
    toc = "\n".join(f'    <a href="#{h}">{n}&nbsp;&nbsp;{doc.inline(t)}</a>' for n, t, h in doc.sections)
    page = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
    for k, v in (("TITLE_HTML", doc.inline(title)), ("TITLE", html.escape(title)),
                 ("AUTHORS", " · ".join(html.escape(a) for a in authors)), ("TOC", toc), ("MAIN", main),
                 ("PDF", PDF_NAME), ("REPO", REPO)):
        page = page.replace(f"%%{k}%%", v)
    if "\\" in re.sub(r"<[^>]+>", "", main):
        raise ValueError("a LaTeX command reached the page")
    os.makedirs(SITE, exist_ok=True)
    with open(os.path.join(SITE, "index.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print("HTML -> docs/report/index.html")


if __name__ == "__main__":
    if "--html" not in sys.argv:
        build_pdf()
    build_html()
