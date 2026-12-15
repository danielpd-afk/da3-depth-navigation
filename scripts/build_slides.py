"""Build the final-presentation deck (16:9) from the results and the figures in outputs/slides/.

Needs python-pptx (not in requirements.txt; install it in any environment):
  pip install python-pptx
  python scripts/make_slide_figures.py      # figures first (project venv)
  python scripts/build_slides.py            # -> outputs/slides/442_Final_Presentation.pptx

Theme matches the group's Google Slides deck: navy background, blue + mint corner shapes,
Montserrat titles, Lato body text.
"""
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

FIG = "outputs/slides"
OUT = f"{FIG}/442_Final_Presentation.pptx"

BG, CARD, BORDER = "1B1F2A", "26303D", "8A93A3"
BLUE, MINT, WHITE, MUTED = "0441A6", "84C7A6", "FFFFFF", "B8BEC8"
TITLE_FONT, BODY_FONT = "Montserrat", "Lato"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
PX = 13.333 / 1456          # the original deck's corner shapes were measured in 1456-px-wide renders


def rgb(h):
    return RGBColor.from_string(h)


def polygon(slide, pts_px, color, name):
    pts = [(Emu(int(Inches(x * PX))), Emu(int(Inches(y * PX)))) for x, y in pts_px]
    ff = slide.shapes.build_freeform(*pts[0])
    ff.add_line_segments(pts[1:], close=True)
    shp = ff.convert_to_shape()
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(color)
    shp.line.fill.background()
    shp.name = name
    return shp


def new_slide(title=None, corner=True):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    if corner:   # the deck's motif: blue + mint diagonal shapes in the top-left corner
        polygon(s, [(0, 62), (130, 190), (65, 190), (0, 125)], BLUE, "Corner blue")
        polygon(s, [(37, 93), (100, 93), (165, 158), (165, 222)], MINT, "Corner mint")
    if title:
        text(s, title, 2.17, 0.62, 10.6, 0.85, size=40, font=TITLE_FONT, name="Title")
    return s


def text(slide, content, x, y, w, h, size=18, color=WHITE, bold=False, font=BODY_FONT,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, name=None):
    """content: a string, or a list of paragraphs, each a string or a list of (text, {opts}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def bullets(slide, items, x, y, w, h, size=20, space=10, name="Bullets"):
    """items: strings, or lists of (text, opts) runs; rendered as real bullets."""
    tb = text(slide, items, x, y, w, h, size=size, name=name)
    for p in tb.text_frame.paragraphs:
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.32))))
        pPr.set("indent", str(int(-Inches(0.32))))
        bu = etree.SubElement(pPr, qn("a:buChar"))
        bu.set("char", "•")
    return tb


def box(slide, x, y, w, h, fill, label, size=20, color=WHITE, name=None):
    shp = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))   # 1 = rectangle
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(label.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = line
        r.font.name, r.font.size, r.font.color.rgb = BODY_FONT, Pt(size), rgb(color)
    return shp


def arrow(slide, x, y, name):
    shp = slide.shapes.add_shape(33, Inches(x), Inches(y), Inches(0.42), Inches(0.3))   # 33 = right arrow
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb("B8C2CF")
    shp.line.fill.background()
    shp.shadow.inherit = False
    shp.name = name


def cell_border(cell, color=BORDER, width=Pt(0.75)):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = etree.SubElement(tcPr, qn(tag), w=str(int(width)), cap="flat", cmpd="sng", algn="ctr")
        fill = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(fill, qn("a:srgbClr"), val=color)
        etree.SubElement(ln, qn("a:prstDash"), val="solid")


def table(slide, rows, x, y, col_w, row_h, header_h, size=18, name="Table"):
    row_hs = row_h if isinstance(row_h, list) else [row_h] * (len(rows) - 1)
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(sum(col_w)), Inches(header_h + sum(row_hs)))
    shape.name = name
    tbl = shape.table
    tbl.first_row = tbl.horz_banding = False
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(header_h if i == 0 else row_hs[i - 1])
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(BLUE if i == 0 else CARD)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.12)
            tf = c.text_frame
            tf.word_wrap = True
            for k, line in enumerate(str(val).split("\n")):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = line
                r.font.name, r.font.size = BODY_FONT, Pt(size)
                r.font.bold = i == 0
                r.font.color.rgb = rgb(WHITE if (i == 0 or j == 0) else "DDE2EA")
            cell_border(c)
    return tbl


def picture(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y),
                                   Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


# 1 ─ Title ───────────────────────────────────────────────────────────────────
s = new_slide(corner=False)
polygon(s, [(0, 15), (365, 365), (185, 365), (0, 180)], BLUE, "Title blue")
polygon(s, [(105, 93), (288, 93), (470, 275), (470, 458)], MINT, "Title mint")
text(s, ["Depth Anything 3", "for Scene Navigation"], 5.6, 2.45, 7.4, 1.9, size=46, font=TITLE_FONT, name="Title")
text(s, "Daniel Perkovic, Andy Tang, Sanjay Raman", 5.9, 5.75, 6.95, 0.4, size=18, align=PP_ALIGN.RIGHT, name="Authors")

# 2 ─ Problem and motivation ──────────────────────────────────────────────────
s = new_slide("Problem and motivation")
bullets(s, ["Evaluate DA3 depth predictions in indoor and outdoor scenes.",
            "Test whether depth errors cause missed obstacles or false alarms."], 2.17, 1.7, 10.6, 0.95)
text(s, "How do model size and scene conditions affect navigation cues?", 2.17, 2.85, 10.6, 0.45,
     size=20, color=MINT, bold=True, name="Question")
H = 2.45
picture(s, f"{FIG}/scene_indoor.png", 0.65, 3.55, h=H, name="Indoor example")
picture(s, f"{FIG}/scene_outdoor.png", 0.65 + H * 560 / 426 + 0.35, 3.55, h=H, name="Outdoor example")
text(s, "Indoor: NYUv2", 0.65, 6.1, 3.2, 0.35, size=14, color=MUTED, name="Indoor caption")
text(s, "Outdoor: KITTI", 0.65 + H * 560 / 426 + 0.35, 6.1, 4, 0.35, size=14, color=MUTED, name="Outdoor caption")

# 3 ─ Method ──────────────────────────────────────────────────────────────────
s = new_slide("Method: from image to obstacle map")
bullets(s, ["DA3 predicts a depth value for each pixel.",
            "Calibrated scale and camera intrinsics place points in 3D.",
            "Ground removal separates nearby floor from raised obstacles."], 2.17, 1.7, 10.6, 1.45)
bw, bh, by, gap = 2.3, 1.3, 3.55, 0.55
x0 = (13.333 - (4 * bw + 3 * gap)) / 2
labels = [("RGB image", CARD, WHITE), ("DA3\nDepth prediction", BLUE, WHITE),
          ("Calibrated\n3D points", CARD, WHITE), ("Ground removal\nObstacle mask", MINT, "16202C")]
for i, (lab, fill, col) in enumerate(labels):
    bx = x0 + i * (bw + gap)
    box(s, bx, by, bw, bh, fill, lab, color=col, name=f"Step {i + 1}")
    if i < 3:
        arrow(s, bx + bw + 0.1, by + bh / 2 - 0.15, f"Arrow {i + 1}")
text(s, "Pretrained model", x0 + bw + gap, by + bh + 0.15, bw, 0.35, size=14, color=MUTED, align=PP_ALIGN.CENTER)
text(s, ["Floor = lowest flat surface,", "aligned with gravity"], x0 + 3 * (bw + gap) - 0.2, by + bh + 0.15,
     bw + 0.4, 0.6, size=14, color=MINT, align=PP_ALIGN.CENTER, name="Ground note")
text(s, "Our work: compare checkpoints and evaluate the obstacle-mapping pipeline.", 2.17, 5.85, 10.6, 0.45,
     size=20, color=MINT, name="Our work")
text(s, "DA3: Lin et al. (2025), arXiv:2511.10647", 2.17, 6.75, 6, 0.3, size=12, color="8FA8E0", name="Citation")

# 4 ─ Experimental setup ──────────────────────────────────────────────────────
s = new_slide("Experimental setup")
B = lambda label, rest: [(label, {"bold": True}), (rest, {})]
bullets(s, [B("Data: ", "NYUv2 indoor test set and KITTI outdoor validation selection."),
            B("Models: ", "pretrained DA3 Small, Base, Large and Metric-Large."),
            B("Depth: ", "AbsRel, RMSE and threshold accuracy."),
            B("Obstacles: ", "IoU, precision and recall vs. masks from sensor depth."),
            B("Safety distance: ", "3 m indoors, 10 m outdoors."),
            B("Efficiency: ", "inference time and peak GPU memory (Tesla V100, batch 1)."),
            B("Scale: ", "per-image median scaling to ground truth; Metric-Large also unscaled.")],
        2.17, 1.7, 7.0, 4.9, size=18, space=9)
for i, (num, lab) in enumerate([("654", "indoor test images"), ("1,000", "outdoor street images"),
                                 ("4", "DA3 checkpoints")]):
    cy = 1.75 + i * 1.62
    box(s, 9.65, cy, 3.1, 1.42, CARD, "", name=f"Stat card {i + 1}")
    text(s, num, 9.65, cy + 0.12, 3.1, 0.75, size=40, color=MINT, bold=True, font=TITLE_FONT,
         align=PP_ALIGN.CENTER, name=f"Stat {i + 1}")
    text(s, lab, 9.65, cy + 0.88, 3.1, 0.4, size=15, color=MUTED, align=PP_ALIGN.CENTER, name=f"Stat label {i + 1}")

# 5 ─ Depth accuracy and efficiency ───────────────────────────────────────────
s = new_slide("Depth accuracy and efficiency")
table(s, [["Model", "Indoor AbsRel", "Outdoor AbsRel", "Latency (ms)\nin / out", "GPU mem (GB)"],
          ["DA3 Small", "0.108", "0.130", "57 / 52", "0.27"],
          ["DA3 Base", "0.083", "0.126", "76 / 60", "0.79"],
          ["DA3 Large", "0.070", "0.077", "175 / 104", "2.1"],
          ["DA3 Metric-Large", "0.061\n(0.080 unscaled)", "0.064\n(0.109 unscaled)", "139 / 82", "1.6"]],
      1.95, 1.65, [2.6, 2.25, 2.25, 2.2, 1.75], [0.68, 0.68, 0.68, 1.0], 0.95, size=17, name="Depth table")
text(s, ["AbsRel: average relative depth error; lower is better. Unscaled: no ground-truth scaling.",
         "Latency on a Tesla V100, batch 1; KITTI frames are processed at a smaller size."],
     2.0, 5.75, 11.3, 0.75, size=15, color=MUTED, name="Footnote")

# 6 ─ Obstacle mapping ────────────────────────────────────────────────────────
s = new_slide("Obstacle mapping (DA3-Large)")
text(s, ["Baseline: flag nearby pixels.",
         "Ground-aware method: flag nearby points above the estimated floor."], 2.17, 1.7, 10.6, 0.85, size=20)
table(s, [["Method", "Indoor\nIoU / P / R", "Outdoor\nIoU / P / R", "Free-space IoU\n(in / out)"],
          ["Depth threshold", "0.69 / 0.71 / 0.95", "0.18 / 0.18 / 0.84", "– / –"],
          ["Threshold + ground removal", "0.83 / 0.93 / 0.88", "0.58 / 0.74 / 0.72", "0.75 / 0.74"]],
      2.0, 2.85, [3.6, 2.6, 2.6, 2.5], 0.72, 0.9, name="Obstacle table")
text(s, ["Precision: fewer false alarms. Recall: fewer missed obstacles.",
         "IoU: overlap with the reference obstacle mask. Safety distance: 3 m indoors, 10 m outdoors."],
     2.0, 5.55, 11.3, 0.75, size=15, color=MUTED, name="Footnote")

# 7 ─ Example obstacle maps ───────────────────────────────────────────────────
s = new_slide("Example obstacle maps")
picture(s, f"{FIG}/obstacle_examples.png", 0.95, 1.6, w=11.45, name="Obstacle examples")   # 12.3 x 5.35 in figure
legend_y = 1.6 + 11.45 * 5.35 / 12.3 + 0.12
for i, (col, lab) in enumerate([("2EB82E", "Free space"), ("E03030", "Obstacle")]):
    lx = 0.95 + i * 2.1
    sq = s.shapes.add_shape(1, Inches(lx), Inches(legend_y + 0.06), Inches(0.24), Inches(0.24))
    sq.fill.solid(); sq.fill.fore_color.rgb = rgb(col); sq.line.fill.background(); sq.shadow.inherit = False
    sq.name = f"Legend swatch {i + 1}"
    text(s, lab, lx + 0.34, legend_y, 1.6, 0.36, size=15, color=MUTED, name=f"Legend {i + 1}")

# 8 ─ Key findings ────────────────────────────────────────────────────────────
s = new_slide("Key findings")
cd = CategoryChartData()
cd.categories = ["Small", "Base", "Large", "Metric-Large"]
cd.add_series("Indoor (NYUv2)", (0.108, 0.083, 0.070, 0.061))
cd.add_series("Outdoor (KITTI)", (0.130, 0.126, 0.077, 0.064))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.95), Inches(1.65), Inches(7.3), Inches(4.95), cd)
gf.name = "AbsRel chart"
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Depth error (AbsRel) by model, lower is better"
tp = ch.chart_title.text_frame.paragraphs[0]
tp.runs[0].font.size, tp.runs[0].font.bold, tp.runs[0].font.color.rgb = Pt(16), False, rgb(WHITE)
tp.runs[0].font.name = BODY_FONT
ch.font.name, ch.font.size, ch.font.color.rgb = BODY_FONT, Pt(14), rgb(MUTED)
ch.has_legend = True
ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
ch.legend.font.color.rgb = rgb(WHITE)
va = ch.value_axis
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb("3A4352")
va.format.line.fill.background()
va.tick_labels.font.color.rgb = rgb(MUTED)
va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0.00", False
va.maximum_scale, va.minimum_scale = 0.15, 0.0
ca = ch.category_axis
ca.format.line.color.rgb = rgb("5A6372")
ca.tick_labels.font.color.rgb = rgb(WHITE)
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, -10
for ser, col in zip(plot.series, ["2F6FE0", MINT]):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(col)
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format, dl.number_format_is_linked = "0.000", False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.color.rgb = Pt(11), rgb(WHITE)

stats = [("0.18 → 0.74", "Outdoor obstacle precision\nwith ground removal"),
         ("0.75 → 0.84", "Indoor obstacle IoU,\nSmall → Metric-Large"),
         ("0.080 / 0.109", "Unscaled Metric-Large AbsRel,\nindoor / outdoor")]
for i, (num, lab) in enumerate(stats):
    cy = 1.65 + i * 1.7
    box(s, 8.65, cy, 4.15, 1.5, CARD, "", name=f"Finding card {i + 1}")
    text(s, num, 8.85, cy + 0.12, 3.8, 0.65, size=32, color=MINT, bold=True, font=TITLE_FONT, name=f"Finding {i + 1}")
    text(s, lab.split("\n"), 8.85, cy + 0.8, 3.8, 0.62, size=14, color=MUTED, name=f"Finding label {i + 1}")

# 9 ─ Limitations and failure cases ───────────────────────────────────────────
s = new_slide("Limitations and failure cases")
picture(s, f"{FIG}/failure_case.png", 0.95, 1.55, w=11.45, name="Failure case")      # 12.3 x 2.55 in figure
bullets(s, ["Glass: the depth sensor sees through windows; DA3 treats them as wall.",
            "No visible floor: the lowest flat surface (here a desk) is labeled free space.",
            "Scale: without ground-truth scaling, error rises, most outdoors.",
            "Hardest cases: bathrooms (mirrors, glass, tile) and obstacles closer than 1 m.",
            "KITTI: 1,000-image validation selection, not the Eigen split."],
        0.95, 4.2, 11.45, 2.7, size=18, space=7)

prs.save(OUT)
print("Saved", OUT)
