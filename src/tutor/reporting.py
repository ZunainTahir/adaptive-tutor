"""Tiny report builder: one structure, rendered to Markdown and (if python-docx is installed) to Word."""
import pandas as pd


class Report:
    def __init__(self, title, subtitle=""):
        self.title, self.subtitle, self.blocks = title, subtitle, []

    def h(self, text, level=1):
        self.blocks.append(("h", level, text))

    def p(self, text):
        self.blocks.append(("p", text))

    def bullets(self, items):
        self.blocks.append(("ul", list(items)))

    def table(self, df, caption=""):
        self.blocks.append(("table", df.reset_index(drop=True), caption))

    def image(self, path, caption=""):
        self.blocks.append(("img", str(path), caption))

    def markdown(self):
        out = [f"# {self.title}", ""]
        if self.subtitle:
            out += [f"*{self.subtitle}*", ""]
        for b in self.blocks:
            if b[0] == "h":
                out += ["#" * (b[1] + 1) + " " + b[2], ""]
            elif b[0] == "p":
                out += [b[1], ""]
            elif b[0] == "ul":
                out += [f"- {i}" for i in b[1]] + [""]
            elif b[0] == "table":
                df = b[1]
                if b[2]:
                    out += [f"**{b[2]}**", ""]
                out += ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                out += ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(str).to_numpy()] + [""]
            elif b[0] == "img":
                out += [f"![{b[2]}]({b[1]})", ""]
        return "\n".join(out)

    def save_markdown(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.markdown(), encoding="utf-8")

    def save_docx(self, path):
        try:
            from docx import Document
            from docx.shared import Inches
        except ImportError:
            return False
        doc = Document()
        doc.add_heading(self.title, 0)
        if self.subtitle:
            doc.add_paragraph(self.subtitle).italic = True
        for b in self.blocks:
            if b[0] == "h":
                doc.add_heading(b[2], b[1])
            elif b[0] == "p":
                doc.add_paragraph(b[1])
            elif b[0] == "ul":
                for i in b[1]:
                    doc.add_paragraph(i, style="List Bullet")
            elif b[0] == "table":
                df = b[1].astype(str)
                if b[2]:
                    doc.add_paragraph(b[2]).runs[0].bold = True
                t = doc.add_table(rows=1, cols=len(df.columns))
                t.style = "Light Grid Accent 1"
                for j, c in enumerate(df.columns):
                    t.rows[0].cells[j].text = str(c)
                for r in df.to_numpy():
                    cells = t.add_row().cells
                    for j, v in enumerate(r):
                        cells[j].text = v
            elif b[0] == "img":
                from pathlib import Path
                if Path(b[1]).exists():
                    doc.add_picture(b[1], width=Inches(6))
                    doc.add_paragraph(b[2])
        path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(path)
        return True
