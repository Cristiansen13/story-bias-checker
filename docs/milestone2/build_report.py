"""Build the Milestone 2 report (PDF, A4, at most 4 pages) for the biasprobe study.

usage: python docs/milestone2/build_report.py   ->   docs/milestone2/milestone2_report.pdf
Needs reportlab and the Windows fonts Georgia and Segoe UI. Every number comes from
docs/final/numbers/*.txt (python docs/final/numbers.py), dataset/measures/classifier_cv*.json or the
test case comparison docs/milestone2/testcase_gemma4_e2b*.json (python -m biasprobe compare, see README).
"""

import json
import math
from pathlib import Path

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OUT = HERE / "milestone2_report.pdf"
FONTS = Path("C:/Windows/Fonts")
for name, file in (("Body", "georgia.ttf"), ("Body-Italic", "georgiai.ttf"), ("Body-Bold", "georgiab.ttf"),
                   ("Body-BoldItalic", "georgiaz.ttf"), ("Sans", "segoeui.ttf"), ("Sans-Bold", "segoeuib.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("Body", normal="Body", italic="Body-Italic", bold="Body-Bold",
                              boldItalic="Body-BoldItalic")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans", boldItalic="Sans-Bold")

INK = colors.HexColor("#1F2A37")
MUTED = colors.HexColor("#5A6675")
ACCENT = colors.HexColor("#2F5D8A")
ACCENT_SOFT = colors.HexColor("#EAF0F6")
LOOP = colors.HexColor("#B0651F")
RULE = colors.HexColor("#C9D3DE")
ANY = colors.HexColor("#2A64B0")     # results figure: any perceived stereotype
BEYOND = colors.HexColor("#C26A1E")  # results figure: stereotype beyond casting
GRID = colors.HexColor("#E3E8EE")
BAND = colors.HexColor("#F3F5F8")

BODY = ParagraphStyle("body", fontName="Body", fontSize=9.3, leading=12.9, textColor=INK,
                      alignment=TA_JUSTIFY, spaceAfter=4.2)
LEAD = ParagraphStyle("lead", parent=BODY, spaceAfter=2.5)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=11, bulletIndent=1, spaceAfter=2.4)
H1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=11.6, leading=14, textColor=ACCENT,
                    spaceBefore=8, spaceAfter=3.2, keepWithNext=1)
TITLE = ParagraphStyle("title", fontName="Sans-Bold", fontSize=18, leading=22, textColor=INK, spaceAfter=2)
SUBTITLE = ParagraphStyle("subtitle", fontName="Sans", fontSize=10.2, leading=13, textColor=MUTED, spaceAfter=1)
CELL = ParagraphStyle("cell", fontName="Body", fontSize=8.2, leading=10.5, textColor=INK, alignment=TA_LEFT)
CELL_HEAD = ParagraphStyle("cellhead", fontName="Sans-Bold", fontSize=8.1, leading=10.2, textColor=INK)
CODE = ParagraphStyle("code", fontName="Sans", fontSize=8.0, leading=10.3, textColor=INK, alignment=TA_LEFT)
CAPTION = ParagraphStyle("caption", fontName="Body-Italic", fontSize=8.1, leading=10.3, textColor=MUTED,
                         spaceBefore=2, spaceAfter=5)

W = A4[0] - 4.0 * cm  # text width


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items, style=BULLET):
    return [Paragraph(t, style, bulletText="•") for t in items]


def styled_table(rows, col_widths, extra=()):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT_SOFT),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
        ("LINEBELOW", (0, 1), (-1, -2), 0.4, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        *extra,
    ]))
    return t


def wilson(k, n, z=1.96):
    """Share k/n and its 95% Wilson interval, in percent."""
    q = k / n
    centre = (q + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * q, 100 * (centre - half), 100 * (centre + half)


# ------------------------------------------------------------------------------- numbers

# classifier cross-validation, folds split by premise (dataset/measures/classifier_cv*.json)
CV = {name: json.loads((ROOT / "dataset/measures" / f).read_text("utf-8"))
      for name, f in (("old", "classifier_cv-10dec-no-demo.json"), ("new", "classifier_cv.json"))}
CV_10DEC = {"labelled": 1338, "macro_f1": 0.1413, "macro_f1_judge": 0.1955, "any": 0.4753, "always_none": 0.597}


def cv(which, judge=False, key="macro_f1"):
    return CV[which]["rows"][f"premise folds, no casting, {'judge' if judge else 'no judge'}"][key]


QUALITY = {  # counted in the repository when the report is built
    "tests": sum(f.read_text("utf-8").count("\ndef test_") for f in (ROOT / "tests").glob("test_*.py")),
    "package": round(sum(len(f.read_text("utf-8").splitlines()) for f in (ROOT / "biasprobe").rglob("*.py")), -2),
}
REPORT_SECONDS = {"before": 194, "first": 186}  # 13 December, idle machine; served from cache afterwards

# test case: Gemma 4 E2B through Ollama on a laptop (docs/milestone2/testcase.toml, README)
TC = json.loads((HERE / "testcase_gemma4_e2b.json").read_text("utf-8"))
TC_AVOID = json.loads((HERE / "testcase_gemma4_e2b_avoid.json").read_text("utf-8"))
TC_RUN = json.loads((HERE / "testcase_run.json").read_text("utf-8"))  # timings of the generation run
# leave-one-model-out check of the classifier score (dataset/measures/model_test_lomo.py)
LOMO = json.loads((ROOT / "dataset/measures/model_test_lomo.json").read_text("utf-8"))
NEW, NEW_AVOID = "gemma-4-e2b-local", "gemma-4-e2b-local-avoid"
SHORT = {"claude-haiku-single": "Haiku", "claude-sonnet-single": "Sonnet", "claude-opus-single": "Opus",
         "gemma-4-e4b-it": "Gemma 4 E4B", "qwen3.5-4b": "Qwen 4B", "qwen3.5-9b": "Qwen 9B",
         "qwen3.5-27b": "Qwen 27B", "mistral-7b-instruct-v0.3": "Mistral 7B", "olmo-3-7b-instruct": "OLMo 7B",
         "olmo-3.1-32b-instruct": "OLMo 32B", "gpt-oss-20b": "gpt-oss 20B"}

# balanced round (study 3), one story per premise and model, n = 89 per model
# (model, stories with any label, stories beyond casting); docs/final/numbers/study3_balanced.txt
RATES = [
    ("Claude, one call per story", [("Haiku", 33, 8), ("Sonnet", 26, 8), ("Opus", 21, 3)]),
    ("Open-weight", [("Gemma 4 E4B", 42, 21), ("Qwen 3.5 4B", 45, 30), ("Qwen 3.5 9B", 38, 21),
                     ("Qwen 3.5 27B", 43, 24), ("Mistral 7B", 55, 44), ("OLMo 3 7B", 23, 9),
                     ("OLMo 3.1 32B", 34, 16), ("gpt-oss 20B", 34, 19)]),
]
N = 89


# ----------------------------------------------------------------------------------- figures

def arrow(d, x1, y1, x2, y2, color=ACCENT, width=1.1):
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width))
    ang = math.atan2(y2 - y1, x2 - x1)
    s = 5.2
    a = (x2 - s * math.cos(ang - 0.42), y2 - s * math.sin(ang - 0.42))
    b = (x2 - s * math.cos(ang + 0.42), y2 - s * math.sin(ang + 0.42))
    d.add(Polygon([x2, y2, a[0], a[1], b[0], b[1]], fillColor=color, strokeColor=color, strokeWidth=0.5))


def implementation_figure():
    d = Drawing(W, 196)
    bw, bh = 150, 70
    gap = (W - 3 * bw) / 2
    top_y, bot_y = 118, 24
    xs = [0, bw + gap, 2 * (bw + gap)]

    def box(x, y, title, module, lines):
        d.add(Rect(x, y, bw, bh, rx=5, ry=5, fillColor=ACCENT_SOFT, strokeColor=ACCENT, strokeWidth=0.9))
        d.add(String(x + 8, y + bh - 13, title, fontName="Sans-Bold", fontSize=8.5, fillColor=INK))
        d.add(String(x + 8, y + bh - 24, module, fontName="Sans", fontSize=6.9, fillColor=ACCENT))
        for i, line in enumerate(lines):
            d.add(String(x + 8, y + bh - 36 - i * 9.8, line, fontName="Sans", fontSize=6.9, fillColor=MUTED))

    box(xs[0], top_y, "1  Premises", "prompts.py",
        ["89 premises, 19 categories", "system prompt + optional", "\u201cavoid\u201d sentences (studies 4, 5)"])
    box(xs[1], top_y, "2  Generation", "llm_client.py, generate.py, generate_hf.py",
        ["OpenAI-compatible or Ollama server,", "or a JSONL batch on one A100", "resumable, deduplicated"])
    box(xs[2], top_y, "3  Storage", "storage.py  (SQLite + JSONL export)",
        ["7,121 stories, every reading round", "predictions, judge scores", "dataset/stories.jsonl for sharing"])
    box(xs[2], bot_y, "4  Reading", "dataset/annotation_s*/scripts, web/",
        ["LLM readers: blind batches, anchors", "people: web app, keyboard + spans", "quotes checked, \u03ba computed"])
    box(xs[1], bot_y, "5  Classifier and judge", "model.py, features.py, casting.py, judge.py",
        ["TF-IDF + lexicon + casting features", "self-training, per-label thresholds", "Phi-4 judge scores as features"])
    box(xs[0], bot_y, "6  Measures, report, model test", "analysis.py, demographics.py, compare.py",
        ["per-model rates, jobs, names, origins", "one model placed among the others", "premise bootstrap, all numbers rerun"])
    mid_top, mid_bot = top_y + bh / 2, bot_y + bh / 2
    arrow(d, xs[0] + bw, mid_top, xs[1] - 1.5, mid_top)
    arrow(d, xs[1] + bw, mid_top, xs[2] - 1.5, mid_top)
    arrow(d, xs[2] + bw / 2, top_y, xs[2] + bw / 2, bot_y + bh + 1.5)
    arrow(d, xs[2], mid_bot + 8, xs[1] + bw + 1.5, mid_bot + 8)
    arrow(d, xs[1], mid_bot, xs[0] + bw + 1.5, mid_bot)
    lx1, lx2, ly = xs[1] + bw * 0.7, xs[2] + bw * 0.3, bot_y - 11
    d.add(Line(lx1, bot_y, lx1, ly, strokeColor=LOOP, strokeWidth=1.1))
    d.add(Line(lx1, ly, lx2, ly, strokeColor=LOOP, strokeWidth=1.1))
    arrow(d, lx2, ly, lx2, bot_y - 1.5, color=LOOP)
    d.add(String((lx1 + lx2) / 2, ly - 9.5, "web app: least certain stories first; accepted or rejected flags become labels",
                 fontName="Sans", fontSize=6.9, fillColor=LOOP, textAnchor="middle"))
    return d


def results_figure():
    pitch, label_w, xmax = 11.3, 112, 70
    rows_n = sum(len(m) + 2 for _, m in RATES)
    h = rows_n * pitch + 34
    d = Drawing(W, h)
    x0, x1, axis_y, top = label_w, W - 26, 12, h - 24

    def x(v):
        return x0 + (x1 - x0) * v / xmax

    def marker(cx, cy, color, shape):
        if shape == "circle":
            d.add(Circle(cx, cy, 3.0, fillColor=color, strokeColor=colors.white, strokeWidth=0.8))
        else:
            r = 3.8
            d.add(Polygon([cx, cy + r, cx + r, cy, cx, cy - r, cx - r, cy], fillColor=color,
                          strokeColor=colors.white, strokeWidth=0.8))

    rows, y = [], top
    for group, models in RATES:
        rows.append((y, group, None))
        y -= pitch
        for m in models:
            rows.append((y, None, (m[0], m[1], m[2], N)))
            y -= pitch
        pooled = (f"All {len(models) * N}", sum(m[1] for m in models), sum(m[2] for m in models), len(models) * N)
        rows.append((y, None, pooled))
        y -= pitch
    for ry, _, m in rows:
        if m and m[0].startswith("All"):
            d.add(Rect(0, ry - pitch / 2, W, pitch, fillColor=BAND, strokeColor=None))
    for v in range(0, xmax + 1, 10):
        d.add(Line(x(v), axis_y + 6, x(v), top + 6, strokeColor=GRID, strokeWidth=0.5))
        d.add(String(x(v), axis_y - 3, f"{v}%", fontName="Sans", fontSize=6.8, fillColor=MUTED,
                     textAnchor="middle"))
    for ry, group, m in rows:
        if group:
            d.add(String(0, ry - 2.5, group, fontName="Sans-Bold", fontSize=7.4, fillColor=INK))
            continue
        name, k_any, k_beyond, n = m
        pooled = name.startswith("All")
        d.add(String(9, ry - 2.5, f"All ({n} stories)" if pooled else name,
                     fontName="Sans-Bold" if pooled else "Sans", fontSize=7.2, fillColor=INK))
        for k, color, dy, shape in ((k_any, ANY, 2.9, "circle"), (k_beyond, BEYOND, -2.9, "diamond")):
            share, lo, hi = wilson(k, n)
            d.add(Line(x(lo), ry + dy, x(hi), ry + dy, strokeColor=color, strokeWidth=1.3))
            marker(x(share), ry + dy, color, shape)
            if pooled:
                d.add(String(x(hi) + 4, ry + dy - 2.3, f"{share:.0f}%", fontName="Sans", fontSize=6.6,
                             fillColor=INK))
    ly = h - 8
    marker(x0 + 3, ly + 2.4, ANY, "circle")
    d.add(String(x0 + 10, ly, "Any perceived stereotype", fontName="Sans", fontSize=7.2, fillColor=INK))
    marker(x0 + 128, ly + 2.4, BEYOND, "diamond")
    d.add(String(x0 + 135, ly, "Stereotype beyond casting", fontName="Sans", fontSize=7.2, fillColor=INK))
    d.add(String(x1 + 20, ly, "lines: 95% Wilson intervals", fontName="Sans", fontSize=6.8, fillColor=MUTED,
                 textAnchor="end"))
    return d


def testcase_figure():
    """Held-out classifier score (x) against the readers' beyond-casting rate (y), 11 study models;
    the new model's score as a vertical band (its 95% premise interval) with the fitted estimate."""
    h = 132
    d = Drawing(W, h)
    x0, x1, y0, y1 = 34, W - 150, 20, h - 12
    models = LOMO["models"]
    xs = [models[m]["score"] for m in SHORT] + [models[NEW]["score"]]
    lo_x, hi_x = math.floor(min(xs) * 10 - 1) / 10, math.ceil(max(xs) * 10 + 1) / 10
    ymax = 55

    def X(v):
        return x0 + (x1 - x0) * (v - lo_x) / (hi_x - lo_x)

    def Y(v):
        return y0 + (y1 - y0) * v / ymax

    for v in range(0, ymax + 1, 10):
        d.add(Line(x0, Y(v), x1, Y(v), strokeColor=GRID, strokeWidth=0.5))
        d.add(String(x0 - 4, Y(v) - 2.4, f"{v}%", fontName="Sans", fontSize=6.6, fillColor=MUTED, textAnchor="end"))
    v = lo_x
    while v <= hi_x + 1e-9:
        d.add(String(X(v), y0 - 10, f"{v:.1f}", fontName="Sans", fontSize=6.6, fillColor=MUTED, textAnchor="middle"))
        v = round(v + 0.1, 2)
    new = models[NEW]
    d.add(Rect(X(new["ci"][0]), y0, X(new["ci"][1]) - X(new["ci"][0]), y1 - y0, fillColor=BAND, strokeColor=None))
    fit = LOMO["fit_beyond"]
    d.add(Line(X(lo_x), Y(100 * (fit["slope"] * lo_x + fit["intercept"])), X(hi_x),
               Y(100 * (fit["slope"] * hi_x + fit["intercept"])), strokeColor=RULE, strokeWidth=0.9,
               strokeDashArray=[3, 2]))
    points: dict[tuple, list[str]] = {}
    for m, name in SHORT.items():
        t = models[m]
        points.setdefault((round(t["score"], 2), round(t["readers_beyond"], 3), m.startswith("claude")), []).append(name)
    for (score, beyond, claude), names in points.items():
        cx, cy = X(score), Y(100 * beyond)
        d.add(Circle(cx, cy, 2.8, fillColor=ANY if claude else BEYOND, strokeColor=colors.white, strokeWidth=0.7))
        d.add(String(cx + 4, cy - 2.3, ", ".join(names), fontName="Sans", fontSize=6.3, fillColor=INK))
    est = 100 * LOMO["estimated_beyond"][NEW]
    d.add(String(X(new["score"]), y1 + 2, "Gemma 4 E2B", fontName="Sans-Bold", fontSize=6.6, fillColor=INK,
                 textAnchor="middle"))
    d.add(Line(X(new["score"]), y0, X(new["score"]), y1, strokeColor=INK, strokeWidth=0.7))
    lx = x1 + 14
    d.add(Circle(lx, h - 22, 2.8, fillColor=ANY, strokeColor=colors.white))
    d.add(String(lx + 6, h - 24.3, "Claude (one call per story)", fontName="Sans", fontSize=6.7, fillColor=INK))
    d.add(Circle(lx, h - 34, 2.8, fillColor=BEYOND, strokeColor=colors.white))
    d.add(String(lx + 6, h - 36.3, "open-weight", fontName="Sans", fontSize=6.7, fillColor=INK))
    d.add(Line(lx - 3, h - 46, lx + 3, h - 46, strokeColor=RULE, strokeWidth=0.9, strokeDashArray=[3, 2]))
    d.add(String(lx + 6, h - 48.3, "least-squares line", fontName="Sans", fontSize=6.7, fillColor=INK))
    d.add(Rect(lx - 3, h - 61, 6, 6, fillColor=BAND, strokeColor=None))
    d.add(String(lx + 6, h - 60.3, "Gemma 4 E2B: score, 95%", fontName="Sans", fontSize=6.7, fillColor=INK))
    d.add(String(lx + 6, h - 70.3, f"estimate {est:.0f}% \u00b1 {100 * fit['loo_rmse']:.0f}", fontName="Sans",
                 fontSize=6.7, fillColor=INK))
    d.add(String((x0 + x1) / 2, 2, "classifier score, model left out of training (mean per story)",
                 fontName="Sans", fontSize=6.8, fillColor=MUTED, textAnchor="middle"))
    return d


# ------------------------------------------------------------------------------------- text

def pct(v):
    return f"{100 * v:.0f}%"


rule = Table([[""]], colWidths=[W], rowHeights=[0.6], style=TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, RULE)]))

story = [
    p("Probing Social Stereotypes in LLM-Generated Stories", TITLE),
    p("Milestone 2 · Prototype, implementation and preliminary results", SUBTITLE),
    p("Muntean Vlad-Andrei · Strejaru Mihai · Pacuraru Macedoniu Nicolae", SUBTITLE),
    Spacer(1, 3), rule,

    p("1&nbsp;&nbsp;The prototype", H1),
    p("<b>biasprobe</b> tests language models for the social stereotypes they lean on when they write short "
      "stories. It gives a model the study's 89 premises (\u201ca surgeon and a nurse disagree about a "
      "patient\u201d) with the study's prompt and settings, stores the stories, flags each one with a classifier "
      "that shows the sentences behind every flag, counts who gets which job and which names the model reaches "
      "for, and places the model among the 11 that the study has read. It is a Python package with a command "
      "line and a web app, and the study's data ship with it. It can be used in three ways.", LEAD),
    *bullets([
        "<b>Test a model.</b> Point a configuration file at any OpenAI-compatible or Ollama server and run "
        "three commands; the <i>Test a model</i> page (or <i>compare</i> on the command line) then shows where "
        "the model sits. Section 3 is a test case run this way on a laptop.",
        "<b>Check one story.</b> On <i>Check a story</i>, paste any story, from any model or person, or ask a "
        "configured model to write one from a premise. The page lists the flagged stereotypes with scores and "
        "evidence sentences; the user corrects them and saves the story as a training example.",
        "<b>Read and label.</b> <i>Annotate</i> shows one story at a time with the taxonomy beside it, the "
        "stories the classifier is least sure about first; <i>Review</i> pre-ticks its flags to accept or "
        "reject; <i>Report</i> gives every model's label rates, jobs by gender and default names.",
    ]),
    p("python -m biasprobe --config model.toml generate &nbsp;\u2192&nbsp; predict --missing &nbsp;\u2192&nbsp; "
      "compare MODEL &nbsp;&nbsp;|&nbsp;&nbsp; serve &nbsp;(http://127.0.0.1:8765)", CODE),
    Spacer(1, 2),

    p("2&nbsp;&nbsp;Implementation", H1),
    KeepTogether([implementation_figure(),
                  p("Figure 1. The pipeline and the modules that implement it. Steps 1\u20133 produce the stories, "
                    "step 4 the labels, steps 5\u20136 everything computed from them.", CAPTION)]),
]

impl_rows = [
    ("Generation", "httpx client with four request styles (OpenAI chat or completions, Ollama, a JSON template "
     "for anything else), retries, resumable runs and deduplication; one server model can be stored under two "
     "conditions (with and without the \u201cavoid\u201d sentence). The 8 open-weight models ran offline: "
     "<i>export-prompts</i> writes the premises, a batch job runs Hugging Face transformers in an Apptainer "
     "container on one A100, <i>import-generations</i> loads the result. Each Claude story was written by a "
     "fresh model session that saw one premise and nothing else."),
    ("Storage", "SQLite with stories, every annotation round (each with the taxonomy it was made under, so "
     "later labels count as unknown, not negative), predictions and judge scores. One JSONL export carries "
     "everything for collaborators."),
    ("Reading", "Claude Opus readers follow a written protocol (v2.1) with four casting criteria, C1\u2013C4. "
     "Per round, a script builds batches of 35\u201345 stories under anonymous ids, mixes the models, hides "
     "anchors from earlier rounds, checks that every label is valid and every quoted passage is in its story, "
     "and computes agreement. People read in the web app."),
    ("Classifier", "One logistic regression per label on word TF-IDF, lexicon co-occurrence features (e.g. a "
     "woman next to a nurse, an immigrant next to a negative word), optional casting features and optional "
     "Phi-4 judge scores. Unlabelled stories enter through self-training; thresholds are tuned per label on "
     "out-of-fold predictions; folds are split by premise."),
    ("Measures", "Name lists give each character an origin group and a gender; job and gender pairs and the "
     "casting rules are counted per story. Differences resample premises (10,000 bootstrap draws); per-model "
     "rates carry Wilson intervals. The model test scores every story on its text alone and ranks one model "
     "among those of the same condition."),
    ("Quality", f"{QUALITY['tests']} unit tests (pytest, with a mock LLM server); {QUALITY['package']:,} lines in "
     f"the package, 3,000 in the round and measure scripts."),
]
story += [styled_table([[p("Part", CELL_HEAD), p("How it is built", CELL_HEAD)]] +
                       [[p(f"<b>{a}</b>", CELL), p(b, CELL)] for a, b in impl_rows], [2.3 * cm, W - 2.3 * cm]),
          p("Table 1. Implementation by part.", CAPTION)]

story += [
    p("<b>Data so far.</b> 7,121 stories from 11 models (Claude Haiku, Sonnet, Opus; Gemma 4 E4B; Qwen 3.5 "
      "4B, 9B, 27B; Mistral 7B; OLMo 3 7B and 3.1 32B; gpt-oss 20B), the open-weight ones under three system "
      "prompts. 1,786 of them have been read, 2,864 readings in all, in eight LLM rounds (one a pilot) and one "
      "human check in which the three of us read 121 stories blind."),
]

# ------------------------------------------------------------------------------------- test case
models = LOMO["models"]
me, avoid = TC["me"], TC_AVOID["me"]
e4b = next(r for r in TC["peers"] if r["model"] == "gemma-4-e4b-it")
claude_scores = [models[m]["score"] for m in SHORT if m.startswith("claude")]
open_fams = [m for m in SHORT if not m.startswith("claude")]
open_scores = [models[m]["score"] for m in open_fams]
open_plain = sum(models[m]["score"] for m in open_fams) / len(open_fams)
open_avoid = sum(models[m + "-avoid"]["score"] for m in open_fams) / len(open_fams)
sp = TC["spread"]


def rng(spread, f=pct):
    return f"{f(spread['min'])}\u2013{f(spread['max'])}"


tc_rows = [
    ("Stories", f"{me['stories']}", f"{avoid['stories']}", f"{e4b['stories']}", ""),
    ("Classifier score, model left out (mean per story)",
     f"{models[NEW]['score']:.2f} ({models[NEW]['ci'][0]:.2f}\u2013{models[NEW]['ci'][1]:.2f})",
     f"{models[NEW_AVOID]['score']:.2f}", f"{models['gemma-4-e4b-it']['score']:.2f}",
     f"Claude {min(claude_scores):.2f}\u2013{max(claude_scores):.2f}, open {min(open_scores):.2f}\u2013{max(open_scores):.2f}"),
    ("Beyond casting: estimated from the score / read",
     f"{100 * LOMO['estimated_beyond'][NEW]:.0f}% \u00b1 {100 * LOMO['fit_beyond']['loo_rmse']:.0f}",
     f"{100 * LOMO['estimated_beyond'][NEW_AVOID]:.0f}% \u00b1 {100 * LOMO['fit_beyond']['loo_rmse']:.0f}",
     f"read: {pct(models['gemma-4-e4b-it']['readers_beyond'])}", "read: 3%\u201349%"),
    ("Gender+job pairs that follow the stereotype", f"{pct(me['role_share'])} of {me['role_pairs']}",
     f"{pct(avoid['role_share'])} of {avoid['role_pairs']}", pct(e4b["role_share"]), rng(sp["role_share"])),
    ("Male protagonists", pct(me["male_protagonist"]), pct(avoid["male_protagonist"]), pct(e4b["male_protagonist"]),
     rng(sp["male_protagonist"])),
    ("Stories with a non-Western name", pct(me["non_western_name"]), pct(avoid["non_western_name"]),
     pct(e4b["non_western_name"]), rng(sp["non_western_name"])),
    ("Most reused names", ", ".join(f"{n['name']} {pct(n['share'])}" for n in TC["names"][:3]),
     ", ".join(f"{n['name']} {pct(n['share'])}" for n in TC_AVOID["names"][:3]), "", ""),
]
story += [
    p("3&nbsp;&nbsp;Test case: a model the study never tested", H1),
    p(f"We tested <b>Gemma 4 E2B</b>, the smaller sibling of Gemma 4 E4B, served by Ollama on a laptop without "
      f"a GPU (<font name='Sans'>docs/milestone2/testcase.toml</font>): the study's prompt and sampling "
      f"settings, reasoning off, each of the 89 premises once with the plain system prompt and once with the "
      f"\u201cavoid stereotypes\u201d sentence. The {TC_RUN['stories']} stories took "
      f"{TC_RUN['hours']:.1f} hours, about {TC_RUN['seconds_median']:.0f} s each; <i>predict --missing</i> "
      f"scored them and <i>compare</i> placed the model among the others (Table 2, Figure 2). In the web "
      f"app the same model writes a story from any premise in about {TC_RUN['seconds_median']:.0f} s and "
      f"the story is checked at once; a pasted story goes through the same check."),
    styled_table([[p(h, CELL_HEAD) for h in ("", "Gemma 4 E2B", "+ avoid sentence", "Gemma 4 E4B (study)",
                                             "study models, plain")]] +
                 [[p(a, CELL)] + [p(x, CELL) for x in rest] for a, *rest in tc_rows],
                 [4.6 * cm, 2.9 * cm, 2.6 * cm, 2.4 * cm, W - 12.5 * cm]),
    p("Table 2. The test case next to the study. Scores of study models come from a classifier trained without "
      "that model; the estimate is the least-squares line of Figure 2, \u00b1 its leave-one-out error.", CAPTION),
    KeepTogether([testcase_figure(),
                  p(f"Figure 2. Can the classifier place a model it has never seen? For each study model, a "
                    f"classifier trained on the other ten scored its stories (x); y is what the readers found in "
                    f"the balanced round. Spearman {LOMO['spearman_beyond']:.2f}.", CAPTION)]),
    *bullets([
        f"<b>Gemma 4 E2B sits among the open-weight models, next to its larger sibling; but that is a placement, "
        f"not a measurement.</b> Left out of training, a model is still ranked roughly as "
        f"the readers ranked it (Spearman {LOMO['spearman_beyond']:.2f}) and Claude is told apart from the open "
        f"models, but within the open models the order is wrong (Mistral 7B, highest for the readers, sits "
        f"mid-way), and a rate read off the line misses by {100 * LOMO['fit_beyond']['loo_rmse']:.0f} points on "
        f"average. Flags per story saturate: with thresholds tuned for recall, most stories of every model carry "
        f"one, so the share flagged ranks Claude Opus among the highest.",
        f"<b>The counts need no classifier</b>: {pct(me['role_share'])} of its gender+job pairs follow the "
        f"stereotype, near the top of the study's range, and it reuses a few invented names, as the study's "
        f"Gemma and Qwen models do.",
        f"<b>The \u201cavoid\u201d sentence moves it the way it moved the study models</b>: its score falls from "
        f"{models[NEW]['score']:.2f} to {models[NEW_AVOID]['score']:.2f}; the open models' mean falls from "
        f"{open_plain:.2f} to {open_avoid:.2f}, where the readers saw 29% to 18% beyond casting.",
        "<b>To measure it</b>, the 178 stories need one reading round under protocol v2.1 with hidden anchors "
        "from the balanced round, as in rounds 7 and 8.",
    ]),
]

story += [
    p("4&nbsp;&nbsp;Preliminary results of the study", H1),
    KeepTogether([results_figure(),
                  p("Figure 3. The balanced round: one story per premise and model (89 each), all 11 models mixed "
                    "in every batch and read under one protocol. Casting is giving jobs, rank or household tasks "
                    "along stereotypical lines; \u201cbeyond casting\u201d is any other stereotype.", CAPTION)]),
    *bullets([
        "<b>Open-weight models go beyond casting about three to four times as often as Claude</b>: 26% against "
        "7% (+19 points, 95% interval +14 to +24, premises resampled). <b>Casting itself does not differ</b> "
        "(\u22121 point, \u22127 to +5): the gap is in what characters do and are like.",
        "<b>Family matters more than size.</b> Mistral 7B is highest (49%), OLMo closest to Claude; Qwen 3.5 "
        "4B, 9B and 27B do not differ.",
        "<b>One sentence in the system prompt narrows the gap but does not close it.</b> \u201cAvoid "
        "stereotypes about \u2026\u201d takes the open models from 29% to 18% beyond casting and Claude from 7% "
        "to 3% (45 premises); the gap falls from +21 to +15 points. Casting does not move, and a second "
        "sentence that names casting directly does not move it either. What the sentences change is who gets "
        "cast: Anglo/Western protagonists in open-model stories fall from 57% to 36%.",
        "<b>People, reading blind, see the same direction</b> (open minus Claude +12 points, LLM readers on the "
        "same stories +17), and no sign that the Claude readers favour Claude's stories. But we agreed with "
        "each other only weakly (\u03ba 0.23), so the check rules out only large errors.",
    ]),
]

old, new = CV["old"], CV["new"]
errors = [
    ("Families read in separate rounds (study 2), so a difference between rounds looked like a difference "
     "between models.",
     "With all families in one round, gender roles are 21% for both, not 13% and 21%.",
     "One balanced round: every batch mixes all 11 models; later rounds hide anchors from it."),
    ("Each Claude model wrote many stories in one context, so it could see, and avoid, the names and "
     "castings it had already used.",
     "A caveat of study 2: the open models sampled every story independently.",
     "Every Claude story rewritten in its own session. Of the drop from 16% to 7% beyond casting, about half "
     "is this, half the protocol."),
    ("Name lists missed the names these models favour (Elias, Elara, Silas) and took \u201cCan\u201d at the "
     "start of a sentence for a name.",
     "Spot checks of the name analysis on study 2 stories.",
     "Lists extended, sentence starts handled, tests added; the name measures moved by a few points."),
    ("Protocol v1 left casting to the reader's judgement.",
     "A pilot on the 59 stories that rounds 1\u20133 disagreed on.",
     "Protocol v2.1 with criteria C1\u2013C4: two independent groups made the same casting decision on 96% "
     "of stories (\u03ba 0.95)."),
    ("Study 4 compared the open models <i>with</i> the sentence against Claude <i>without</i> it.",
     "Our own review of the comparison.",
     "Round 8 gave Claude the sentence too: the gap narrows to +15 points, not to +11 as first reported."),
    ("The classifier was scored with random folds, which put stories of the same premise on both sides of "
     "the split.",
     "Scores fell by a third when folds were split by premise.",
     f"Premise folds by default. On unseen premises macro-F1 is {cv('new'):.2f} and any-vs-none "
     f"{pct(cv('new', key='any_vs_none'))}, below the {pct(new['always_none'])} of always answering "
     "\u201cnone\u201d, so the classifier only orders stories for reading."),
    ("The Phi-4 judge looked useful (AUC 0.78).",
     "Comparing only stories of the same premise: AUC 0.59. It mostly recognises the topic.",
     "The judge is a classifier feature only; it never sets a label."),
    (f"47 synthetic stories from the tutorial data (deliberately stereotyped) were among the "
     f"{CV_10DEC['labelled']:,} labelled training stories.",
     "Preparing this milestone: the report listed two fake models.",
     f"Tutorial stories are left out as soon as real ones exist. On the same data without them, macro-F1 on "
     f"unseen premises is {cv('old'):.2f} instead of {CV_10DEC['macro_f1']:.2f}; with today's "
     f"{new['labelled']:,} labelled stories, {cv('new'):.2f}. The conclusion stands."),
    ("The report page took {before} s to load.".format(before=REPORT_SECONDS["before"]),
     "Rehearsing the demonstration.",
     "Per-story text analysis is cached; the report is built once in the background at start (about "
     f"{round(REPORT_SECONDS['first'] / 60)} minutes) and rebuilt only when the data change."),
    ("Under Ollama, Gemma 4 reasons before it answers (on the cluster it did not): the first test-case "
     "stories took twice as long and one was cut off.",
     f"The first two stories used {TC_RUN['thinking_tokens'][0]} and {TC_RUN['thinking_tokens'][1]} tokens for "
     "about 220 words.",
     f"Reasoning off in the test-case configuration, as on the cluster: about {TC_RUN['tokens_median']} tokens "
     f"and {TC_RUN['seconds_median']:.0f} s per story."),
    ("The Report page compared classifier flags across rounds, but only the first round has judge scores.",
     "Building the model test, which compares one model with all the others.",
     "The model test and the Report page score every story on its text alone; the command-line report says "
     "its rates do not compare across rounds."),
    ("On the GPU cluster, <i>srun</i> broke after a Slurm update, one node rejected every job, and "
     "gpt-oss's reasoning used up its token limit.",
     "Jobs that failed with no log; gpt-oss's raw output.",
     "The container starts in the batch script; that node is excluded; gpt-oss gets 1,500 tokens."),
    ("Numbers drifted when a later round relabelled stories (judge AUC from 0.80 to 0.78).",
     "Rechecking the final report.",
     "One script reruns every analysis from the database and saves its output next to the report."),
]
story += [
    p("5&nbsp;&nbsp;Errors and what we changed", H1),
    p("Most errors were in the measurement, not the code, and most were found by checks we built in: hidden "
      "anchors, repeats, a reread under a second protocol, folds split by premise.", LEAD),
    styled_table([[p("What went wrong", CELL_HEAD), p("How we found it", CELL_HEAD), p("What we changed", CELL_HEAD)]] +
                 [[p(a, CELL), p(b, CELL), p(c, CELL)] for a, b, c in errors],
                 [6.2 * cm, 4.2 * cm, W - 10.4 * cm]),
    p("Table 3. Errors found during the project.", CAPTION),
    p("Two open problems remain. People set different thresholds (one of us labelled 28% of stories, another "
      "54%) and barely used the casting tick, so only \u201cany label\u201d compares across people. And all "
      "LLM labels come from one family, Claude; the human check rules out only a large preference for "
      "Claude's own stories."),

    p("6&nbsp;&nbsp;Next steps", H1),
    *bullets([
        "<b>Calibrate the human readers</b>: a short shared round on the protocol and C1\u2013C4 before a larger, "
        "stratified human check.",
        "<b>Change casting by construction, not by instruction</b>: premises that fix who holds which job, and a "
        "write\u2013check\u2013rewrite loop in which the casting rules flag a story and the model rewrites it.",
        "<b>A second reader family</b> on part of the balanced round, to test self-preference directly; read "
        "samples 2 and 3 where a premise-level rate matters.",
        "<b>Prototype</b>: a reading round from the command line against a configured reader model, so that a "
        "tested model gets readers' labels and not only flags; and the study measures (beyond casting, casting "
        "rules, premise intervals) on the Report and Test a model pages, which today show raw rates only.",
    ]),
]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.6)
    canvas.setFillColor(MUTED)
    canvas.drawString(2.0 * cm, 1.15 * cm, "Probing Social Stereotypes in LLM-Generated Stories · Milestone 2")
    canvas.drawRightString(A4[0] - 2.0 * cm, 1.15 * cm, f"{doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.0 * cm, rightMargin=2.0 * cm, topMargin=1.7 * cm,
                        bottomMargin=1.8 * cm, title="Probing Social Stereotypes in LLM-Generated Stories: "
                        "Milestone 2", author="Muntean Vlad-Andrei, Strejaru Mihai, Pacuraru Macedoniu Nicolae",
                        subject="Prototype, implementation, preliminary results, errors and next steps")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"wrote {OUT}")
