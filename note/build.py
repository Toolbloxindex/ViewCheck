"""Generate the five-page research note from checked local study records."""

from pathlib import Path
import math
import json
import io

import argparse

import matplotlib
from pypdf import PdfReader
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def read(name):
    return json.loads((BASE / name).read_bytes())


import sys
import numpy as np
from reportlab.lib.utils import ImageReader
from PIL import Image

sys.path.insert(0, str(BASE / "witness"))
from guard import lock, load, ready, archive, STARTS, digest
from score import targets
from falsify import project, deposition, Q

PARTS, FOLDER = lock(False)
ready(FOLDER)
DOC = read("witness/scores.json")
N = DOC["results"]["neural"]
A = N["summary"]
C = DOC["results"]["conventional"]["summary"]
S = read("witness/sensitivity.json")
assert N["passes"] is False
assert DOC["results"]["admitted"] == dict(ct=56, photo=53)
assert len(PARTS) == 14 and round(A["after"]["mean"], 6) == 0.113083
assert round(A["increase"]["mean"], 6) == 0.080931 and A["increase"]["wins"] == 10
assert (
    digest(FOLDER / "scores.json")
    == "afa4d81e5c263d114bed782c72539a6de364499bbb5e41e73cfb35e02aa02268"
)
FOUR = load(FOLDER, "four")
FIVE = load(FOLDER, "five")
VER = load(FOLDER, "evidence")
with archive() as z:
    REFS = {key: targets(z, key, PARTS)[0] for key in PARTS}
fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
for a, b in {
    "sans": "DejaVuSans",
    "mono": "DejaVuSansMono",
    "bold": "DejaVuSans-Bold",
    "book": "STIXGeneral",
    "title": "STIXGeneralBol",
    "italic": "STIXGeneralItalic",
}.items():
    fm.registerFont(TTFont(a, str(fonts / (b + ".ttf"))))
W, H = 612, 792
L, R = 46, 566
ink = "#122D3C"
light = "#476069"
brand = "#006E68"
gold = "#B34526"
blue = "#3B6688"
line = "#CEDCD7"
pale = "#E9F5EF"
sand = "#FCF2E9"
white = "#FFFFFF"
fog = "#F1F4F4"
graph = "#B9CAC4"
dest = io.BytesIO()
c = canvas.Canvas(dest, pagesize=(W, H), pageCompression=1, invariant=1, lang="en")
c.setAuthor("ViewCheck")
c.setTitle("ViewCheck | What one extra projection can prove")
c.setSubject(
    "An integer lower bound on sparse-view reconstruction errors and a failed calibration test"
)
c.setCreator("ViewCheck / note/build.py")
ISSUES = set()


def rect(x, y, w, h, color, roundness=0):
    c.setFillColor(HexColor(color))
    c.roundRect(x, H - y - h, w, h, roundness, stroke=0, fill=1)


def dot(x, y, r, color):
    c.setFillColor(HexColor(color))
    c.circle(x, H - y, r, fill=1, stroke=0)


def rule(x, y, u, v, col=line, s=0.6, dash=None):
    c.setLineWidth(s)
    c.setStrokeColor(HexColor(col))
    if dash:
        c.setDash(dash)
    c.line(x, H - y, u, H - v)
    if dash:
        c.setDash()


def path(coords, col, s=1.6):
    it = iter(coords)
    x, y = next(it)
    p = c.beginPath()
    p.moveTo(x, H - y)
    for x, y in it:
        p.lineTo(x, H - y)
    c.setLineWidth(s)
    c.setStrokeColor(HexColor(col))
    c.drawPath(p, fill=0, stroke=1)


def width(t, f, size):
    return sum(
        fm.stringWidth(ch, "sans" if f == "book" and ch in "₂⁻¹" else f, size)
        for ch in str(t)
    )


def at(x, y, t, size=10, f="sans", col=ink, anchor="left", limit=None):
    t = str(t)
    w = width(t, f, size)
    px = x - w * (1 if anchor == "right" else 0.5 if anchor == "center" else 0)
    if px < 12 or px + w > W - 12 or (limit and w > limit + 0.1):
        raise ValueError((t, round(w, 1), x, y, limit))
    if f == "book" and any(ch in t for ch in "₂⁻¹"):
        import re

        for seg in re.split("([₂⁻¹]+)", t):
            if seg:
                px += at(px, y, seg, size, "sans" if seg[0] in "₂⁻¹" else "book", col)
        return w
    for ch in t:
        if ord(ch) > 127 and ord(ch) not in fm.getFont(f).face.charWidths:
            ISSUES.add((f, ch))
    c.setFillColor(HexColor(col))
    c.setFont(f, size)
    c.drawString(px, H - y, t)
    return w


def para(x, y, t, w, sz=13.0, step=16.3, f="book", col=ink, bottom=738):
    acc = ""
    for v in t.split():
        trial = acc + " " + v if acc else v
        if acc and width(trial, f, sz) > w:
            at(x, y, acc, sz, f, col, limit=w)
            acc = v
            y += step
        else:
            acc = trial
    if acc:
        at(x, y, acc, sz, f, col, limit=w)
    if y > bottom:
        raise ValueError(("text extent", t[:22], y, bottom))
    return y


def caption(x, y, t, w=520, bottom=739):
    return para(x, y, t, w, 8.7, 12.4, "sans", light, bottom)


def tag(x, y, t, col=brand):
    at(x, y, t.upper(), 8, "bold", col)


def title(y, t, sz=28):
    at(L, y, t, sz, "title", limit=520)


def link(x, y, label, url, size=9):
    w = at(x, y, label, size, "sans", brand, limit=R - x)
    rule(x, y + 2, x + w, y + 2, brand, 0.45)
    c.linkURL(url, (x, H - y - 3, x + w, H - y + size), relative=0, thickness=0)


def start(n, topic):
    c.bookmarkPage(str(n))
    c.addOutlineEntry(topic, str(n))
    rect(L, 26, 10, 10, brand, 1)
    rect(L + 6, 30, 10, 10, "#6BC3A0", 1)
    at(L + 23, 37, "ViewCheck", 11, "bold")
    at(R, 37, topic.upper(), 8.2, "mono", brand, "right")
    rule(L, 51, R, 51, ink, 1)
    rule(L, 750, R, 750)
    at(L, 766, "COMPUTATIONAL IMAGING    /    HELSINKI 2022", 8, "mono", light)
    at(R, 766, f"{n:02d}   /   05", 8.5, "mono", ink, "right")


def finish():
    c.showPage()


def head(y, t):
    at(L, y, t, 16, "title", ink, limit=520)


def prediction(z, part):
    return np.kron(z["neural"][PARTS.index(part) * 4] >= 128, np.ones((4, 4), bool))


def display(x, y, w, binary, other=None):
    rows, cols = np.indices((512, 512))
    circle = (rows - 255.5) ** 2 + (cols - 255.5) ** 2 <= 235.13**2
    v = np.zeros((512, 512, 3), np.uint8)
    v[:] = [16, 41, 57]
    v[circle] = [46, 77, 91]
    v[binary] = [221, 248, 241]
    if other is not None:
        v[binary & ~other] = [255, 141, 81]
        v[~binary & other] = [41, 214, 190]
    c.drawImage(ImageReader(Image.fromarray(v)), x, H - y - w, w, w)


def cover():
    start(1, "The decision")
    tag(L, 80, "14 reserved parts   /   56 orientations   /   560 row checks")
    title(118, "What one extra X-ray can prove", 32)
    para(
        L,
        147,
        "A plausible four-view reconstruction can violate a measurement that it never saw. We prove a lower bound on how many pixels would have to change under an explicit model. A separate optical check shows where the claim breaks down.",
        520,
        14,
        18,
        bottom=203,
    )
    k = "04a"
    p = prediction(FOUR, k)
    q = prediction(FIVE, k)
    r = REFS[k]["ct"]
    item = DOC["objects"][k]["angles"]["0"]["models"]["neural"]
    assert (
        item["after"][2] == 7074 and np.sum(p != r) == 24428 and np.sum(q != r) == 8906
    )
    for j, (label, mask, other) in enumerate(
        [
            ("Four views", p, None),
            ("Disagreement", p, r),
            ("Using all five", q, None),
            ("Full CT proxy", r, None),
        ]
    ):
        x = L + 132 * j
        display(x, 219, 124, mask, other)
        at(x, 360, label, 9, "bold", ink, limit=124)
    caption(
        L,
        380,
        "Disc 04A at 0°. Green marks holes missed by the model, orange marks added holes. This comparison uses the full CT image after prediction. The lower bound itself cannot identify which pixels are wrong.",
    )
    rect(L, 424, 520, 82, pale, 6)
    for x, num, label in [
        (60, "0", "Floor from four views"),
        (211, "7,074", "With unused projection"),
        (393, "24,428", "CT disagreements"),
    ]:
        at(x, 462, num, 26, "bold", brand)
        at(x, 485, label, 9, "sans", ink)
    head(543, "The reserved test missed its reliability requirement")
    para(
        L,
        570,
        "The extra view raised the mean lower bound from 3.22% to 11.31% of the observed CT disagreements. Ten of fourteen objects improved. The integer checker reproduced every per-view certificate on both reconstruction methods.",
        520,
        bottom=628,
    )
    rect(L, 638, 520, 85, sand, 6)
    tag(L + 14, 659, "No-go for the physical reliability claim", gold)
    para(
        L + 14,
        681,
        "A photograph yielded an empty mask despite four holes. A second part exceeded the permitted discrepancy even with a usable mask. The conditional calculation remains useful for studying model failure.",
        490,
        12.3,
        15.2,
        bottom=717,
    )
    finish()


def mechanism():
    start(2, "A withheld measurement")
    title(94, "The fifth angle tests the first image")
    para(
        L,
        123,
        "The Helsinki challenge provides measured fan projections and reference images of drilled plastic discs. We selected four widely spaced directions, then used a fixed intermediate angle solely to challenge the original prediction.",
        520,
        bottom=176,
    )
    rect(L, 193, 520, 169, fog, 7)
    dot(146, 274, 46, "#D0E4E2")
    for deg in [0, 45, 90, 135, 22.5]:
        r = math.radians(deg)
        x, y = math.sin(r), math.cos(r)
        col = gold if deg == 22.5 else brand
        rule(
            146 - 62 * x,
            274 - 62 * y,
            146 + 47 * x,
            274 + 47 * y,
            col,
            1.4,
            [3, 2] if deg == 22.5 else None,
        )
        dot(146 - 62 * x, 274 - 62 * y, 3.8, col)
    at(158, 218, "0°", 9, "bold", brand)
    at(51, 279, "90°", 9, "bold", brand)
    at(75, 225, "45°", 9, "bold", brand)
    at(66, 326, "135°", 9, "bold", brand)
    at(139, 345, "22.5° audit", 9, "bold", gold)
    at(241, 218, "Four measurements in", 12, "bold")
    para(
        241,
        238,
        "A simulation-trained network predicts internal holes. A constrained iterative correction compares the prediction to the four measured rows.",
        303,
        11.8,
        14.4,
        bottom=282,
    )
    at(241, 302, "One unused angle", 12, "bold", gold)
    para(
        241,
        322,
        "Use the original center and gain. Compare each detector group with the four-view prediction.",
        301,
        11.8,
        14.4,
        bottom=353,
    )
    head(398, "Disc 04A, extra projection at 22.5°")
    ix = PARTS.index("04a") * 4
    predicted = project(deposition(22.5), prediction(FOUR, "04a")) / Q
    measured = VER["y"][ix, -1] / Q
    X = lambda j: L + 30 + j * 477 / 139
    lower = math.floor(min(0, min(measured)) / 100) * 100
    upper = math.ceil(max(max(measured), max(predicted)) / 100) * 100
    Y = lambda v: 570 - (v - lower) * 128 / (upper - lower)
    for t in (0, upper // 2, upper):
        y = Y(t)
        rule(X(0), y, X(139), y)
        at(L + 23, y + 3, str(int(t)), 8, "mono", light, "right")
    for s, col in [(measured, brand), (predicted, gold)]:
        path([(X(j), Y(v)) for j, v in enumerate(s)], col, 1.6)
    for j in (0, 34, 69, 104, 139):
        at(X(j), 585, str(j + 1), 8, "mono", light, "center")
    for x, t, col in [
        (L, "Measured deficit", brand),
        (L + 157, "Four-view prediction", gold),
    ]:
        rule(x, 419, x + 18, 419, col, 2)
        at(x + 23, 422, t, 8.7, "sans", col)
    caption(
        L,
        608,
        "Each of the 140 groups combines four detector channels. The vertical scale gives estimated missing material in pixel-area units. The signed discrepancies drive the proof.",
    )
    head(660, "A different use for the same measurement")
    para(
        L,
        685,
        "Reconstructing again with all five measurements improved mean CT Dice from 82.81% to 88.18%. That measures overlap with a proxy. The error floor tests the original four-view prediction and does not depend on the updated image.",
        520,
        bottom=730,
    )
    finish()


def proof():
    start(3, "Mathematical certificate")
    title(94, "How many corrections are unavoidable?")
    para(
        L,
        124,
        "Fix any proposed binary void image p. Let x be an unknown binary image. Each pixel is either left alone or flipped. The vector e of absolute differences is binary, and x − p is e multiplied element by element by the sign pattern 1 − 2p.",
        520,
        bottom=179,
    )
    head(204, "1   State what the scanner is allowed to get wrong")
    para(
        L,
        228,
        "Each projection uses a discrete fan matrix A, with integer weights scaled by Q = 16,384. Let y be the measured void deficit in those units and m the rounded material path vector. A compatible image must obey both Euclidean limits for every view.",
        520,
        bottom=279,
    )
    rect(L, 287, 520, 54, fog, 5)
    at(L + 13, 308, "r = (y − Ax) / Q                  ||r||₂ ≤ 550", 10.8, "mono")
    at(
        L + 13,
        327,
        "For some |b| ≤ 0.1                ||r − b m||₂ ≤ 545",
        10.8,
        "mono",
    )
    head(376, "2   Test a signed combination of detector groups")
    para(
        L,
        399,
        "Choose any integer weights w. Multiply the observation by w and subtract the most favorable measurement error. Cauchy–Schwarz bounds the two possible penalties, so the smaller of the two is valid. Write dot(a,b) for the inner product.",
        520,
        bottom=450,
    )
    rect(L, 458, 520, 89, pale, 5)
    for j, t in enumerate(
        [
            "B₁ = ceil(10 Q × 550 ||w||₂)",
            "B₂ = ceil(10 Q × 545 ||w||₂) + Q |dot(w,m)|",
            "T = 10 dot(w, y − Ap) − min(B₁, B₂)",
            "T ≤ sum of c over flipped pixels,  c = 10 (1 − 2p) × transpose(A)w",
        ]
    ):
        at(L + 12, 478 + 18 * j, t, 10.1, "sans", ink)
    head(579, "3   Give the image every advantage")
    para(
        L,
        603,
        "Sort the positive pixel coefficients from largest to smallest. If the k largest contributions still sum to less than T, more than k pixels must change. The first prefix reaching T gives a lower bound. If T is nonpositive the contrast proves nothing.",
        520,
        bottom=655,
    )
    para(
        L,
        670,
        "The search for a contrast may use floating point. The final square-root ceilings and prefix comparisons use integer arithmetic. Take the largest bound across the five rows. Adding the counts could charge the same pixel twice.",
        520,
        bottom=728,
    )
    finish()


def table():
    start(4, "Results by part")
    title(94, "Every object contributed four starts")
    para(
        L,
        123,
        "We reserved all A and C examples before looking at any of their scans. Each estimate is the mean over starts at 0°, 45°, 90° and 135°. The two percentages compare the lower bound with the CT disagreement count, before and after the extra measurement.",
        520,
        bottom=181,
    )
    rect(L, 191, 520, 27, ink, 3)
    for x, h in [
        (57, "Part"),
        (146, "4-view Dice"),
        (229, "5-view Dice"),
        (299, "Before"),
        (363, "After"),
        (475, "After, 0–40%"),
        (554, "Optical"),
    ]:
        at(x, 208, h, 8.2, "bold", white, "left" if x == 57 else "right")
    for j, k in enumerate(PARTS):
        row = N["by_object"][k]
        y = 237 + 22 * j
        if not j % 2:
            rect(L, y - 14, 520, 22, fog)
        at(57, y, k.upper(), 9.2, "bold")
        for x, key in [
            (146, "dice_ct"),
            (229, "five_ct"),
            (299, "before"),
            (363, "after"),
        ]:
            at(
                x,
                y,
                f"{100 * row[key]:.2f}%",
                9.3,
                "mono",
                brand if key == "after" else ink,
                "right",
            )
        rule(385, y - 3, 472, y - 3, line, 6)
        if row["after"] > 0:
            rule(385, y - 3, 385 + 87 * row["after"] / 0.4, y - 3, brand, 6)
        bad = k in ("01a", "05a")
        at(
            554,
            y,
            {"01a": "Empty", "05a": "3 of 4"}.get(k, "4 of 4"),
            8.5,
            "bold" if bad else "sans",
            gold if bad else light,
            "right",
        )
    rule(L, 536, R, 536, ink)
    at(57, 554, "Mean", 9.1, "bold")
    for x, key in [(146, "dice_ct"), (229, "five_ct"), (299, "before"), (363, "after")]:
        at(
            x,
            554,
            f"{100 * A[key]['mean']:.2f}%",
            9.3,
            "mono",
            brand if key == "after" else ink,
            "right",
        )
    at(554, 554, "53 of 56*", 8.4, "bold", gold, "right")
    caption(
        L,
        581,
        "* Numerical admission only. The unusable 01A photo mask passes two starts by accident. All CT masks met the model. The extra measurement raised the mean lower bound by 8.09 percentage points. The 95% resampling interval was 3.63–13.40 points by object and 2.64–14.04 by difficulty level.",
    )
    head(648, "A smaller role for the sorting step")
    para(
        L,
        673,
        "The simple triangle inequality covered 1.69% of CT disagreements. Scaling a signed test by its single largest coefficient reached 10.92%. Sorting improved it to 11.31%. Most of the gain came from signed detector contrasts. The binary TV reconstruction gave 14.09% with more disagreement overall.",
        520,
        12.5,
        15.8,
        bottom=732,
    )
    finish()


def scope():
    start(5, "Failure analysis and replay")
    title(94, "Two distinct failures")
    for j, (k, label) in enumerate([("01a", "01A"), ("05a", "05A")]):
        y = 124 + 157 * j
        for h, name in enumerate(["ct", "photo"]):
            display(L + h * 119, y, 111, REFS[k][name])
            at(
                L + h * 119,
                y + 126,
                "Full CT mask" if h == 0 else "Optical mask",
                8.6,
                "bold",
                light,
            )
        at(L + 250, y + 15, label, 13, "bold", gold)
        if j == 0:
            s = "Four physical apertures are visible in the photograph, but a bright, mottled surface joins bright regions to the rim under the frozen threshold. The optical extractor returned no holes and raised three quality flags."
        else:
            s = "The optical mask had no quality flag. At a 90° start the extra view produced residual norms 650.65 and 647.98, beyond the allowed 550 and 545. The CT proxy fit both limits. Masks at left use the original orientation."
        para(L + 250, y + 39, s, 268, 12.6, 15.6, bottom=y + 130)
    head(449, "The follow-up did not reverse the decision")
    para(
        L,
        475,
        "Applying a minimum optical threshold after scoring brought numerical admission to 55 of 56. This variant found five regions on the four-hole 01A image. Increasing both limits by 200 admitted all alternative masks. The fraction of CT errors bounded then fell to 8.11%, below the 10% target. This analysis was retrospective.",
        520,
        12.8,
        16,
        bottom=535,
    )
    head(562, "Reproduce the result")
    para(
        L,
        585,
        "Run the standalone NumPy checker to test all 560 bounds without a trained model. The full replay additionally verifies both data archives, predictions, masks, and the 20,000-resample decision. The public repository includes the failed cases.",
        520,
        12.6,
        16,
        bottom=626,
    )
    at(L, 646, "python -B witness/verify.py", 10.3, "mono", brand)
    link(
        L + 246,
        646,
        "ViewCheck repository and reproducibility guide",
        "https://github.com/Toolbloxindex/ViewCheck",
    )
    caption(
        L,
        670,
        "Derived from Helsinki Tomography Challenge 2022, v1.4.0, by Alexander Meaney, Fernando Silva de Moura, Markus Juvonen and Samuli Siltanen. Figures use calibrated projection groups, binary masks and reoriented reconstructions. The source authors have not endorsed this study. No medical or manufacturing qualification is implied.",
    )
    link(L, 724, "HTC2022 data", "https://doi.org/10.5281/zenodo.8041800")
    link(155, 724, "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
    link(
        252,
        724,
        "Binary tomography bounds",
        "https://doi.org/10.1016/j.dam.2012.11.010",
    )
    link(417, 724, "Helsinki challenge", "https://doi.org/10.3934/ammc.2023010")
    finish()


def build():
    if not __debug__:
        raise SystemExit("enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for fn in (cover, mechanism, proof, table, scope):
        fn()
    c.save()
    if ISSUES:
        raise RuntimeError(sorted(ISSUES))
    v = dest.getvalue()
    doc = PdfReader(io.BytesIO(v))
    assert len(doc.pages) == len(doc.outline) == 5
    pages = [page.extract_text() for page in doc.pages]
    for j, k in enumerate(("7,074", "22.5", "16,384", "11.31%", "650.65")):
        assert k in pages[j], (k, pages[j][:120])
    print("pages", list(map(len, pages)), "bytes", len(v))
    p = HERE / "ViewCheck.pdf"
    if args.check:
        assert p.read_bytes() == v
    else:
        p.write_bytes(v)


if __name__ == "__main__":
    build()
