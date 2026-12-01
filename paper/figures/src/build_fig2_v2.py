"""Fig. 2 v2 (usage, from paper/figures/src: python build_fig2_v2.py ../AlignTac_Fig2.pptx ../AlignTac_Fig2_v2.pptx; assets fig2v2_*.png must be copied to Rk.png, r1_*.png, rend_*.png): add the K-shot renderer R_K (step 1), the confidence gate (step 2) and rendered images (step 3)."""
import copy, sys
from pptx import Presentation
from pptx.util import Inches, Emu

SRC, OUT = sys.argv[1], sys.argv[2]
p = Presentation(SRC); s = p.slides[0]; tree = s.shapes._spTree
by = {sh.shape_id: sh for sh in s.shapes}
I = lambda v: int(round(v * 914400))
nid = [max(by) + 1]
DY = 1.1                                    # extra height for the new rows


def pos(sh, x=None, y=None, w=None, h=None):
    if x is not None: sh.left = I(x)
    if y is not None: sh.top = I(y)
    if w is not None: sh.width = I(w)
    if h is not None: sh.height = I(h)
    return sh


def clone(i, x=None, y=None, w=None, h=None, text=None, name=None):
    el = copy.deepcopy(by[i]._element); tree.append(el)
    sh = s.shapes[-1]
    c = el.xpath(".//p:cNvPr")[0]; c.set("id", str(nid[0])); nid[0] += 1
    if name: c.set("name", name)
    if text is not None:
        ts = el.xpath(".//a:t"); ts[0].text = text
        for t in ts[1:]: t.text = ""
    return pos(sh, x, y, w, h)


def set_text(i, text):
    ts = by[i]._element.xpath(".//a:t"); ts[0].text = text
    for t in ts[1:]: t.text = ""


def recolor_box(sh, fill, line):
    sp = sh._element.spPr
    for tag, col in (("a:solidFill", fill),):
        f = sp.xpath("./a:solidFill")[0]
        for ch in list(f): f.remove(ch)
        e = f.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}srgbClr", {"val": col}); f.append(e)
    lf = sp.xpath("./a:ln/a:solidFill")[0]
    for ch in list(lf): lf.remove(ch)
    lf.append(lf.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}srgbClr", {"val": line}))


def fsz(sh, sz):
    for r in sh._element.xpath(".//a:rPr"): r.set("sz", str(sz))
    return sh


def flip_h(sh, on=True):
    x = sh._element.spPr.xpath("./a:xfrm")[0]
    if on: x.set("flipH", "1")
    elif "flipH" in x.attrib: del x.attrib["flipH"]


def swap(sh, path):
    _, rid = s.part.get_or_add_image_part(path)
    sh._element.xpath(".//a:blip")[0].set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed", rid)
    return sh


def pic(path, x, y, w, h, name):
    sh = s.shapes.add_picture(path, I(x), I(y), I(w), I(h)); sh.name = name; return sh


# ---------------- canvas: taller top panels, bottom panels moved down ----------------
p.slide_height = I(7.399305555555555 + DY)
for i, sh in by.items():
    if sh.top >= I(4.85) and i != 104:
        sh.top = sh.top + I(DY)
for i in (3, 4):
    by[i].height = by[i].height + I(DY)

# ---------------- step 1: renderer row ----------------
set_text(8, "Train teacher, aligner and renderer")
Y3 = 5.12                                   # centre line of the new row
pos(by[16], h=Y3 - 2.02)                    # split line now reaches the third row
clone(28, y=Y3, name="Labeled data to renderer row")
fsz(clone(38, x=1.80, y=Y3 + 0.39, w=1.46, text="mesh at GT state", name="Renderer input caption"), 1300)
swap(clone(26, x=2.17, y=Y3 - 0.36, w=0.72, h=0.72, name="Mesh depth at GT state"), "r1_depth.png")
clone(32, x=2.93, y=Y3, w=0.25, name="Mesh depth to renderer")
rk = fsz(clone(19, x=3.16, y=Y3 - 0.40, w=1.17, text="Renderer", name="Renderer (training)"), 1600)
pos(by[31], x=1.95)
recolor_box(rk, "E3F1EE", "2F7F6F")
pic("Rk.png", 3.745 - 0.23, Y3 + 0.04, 0.46, 0.33, "Renderer (training) / symbol")
clone(35, y=Y3, name="Renderer to output")
pic("r1_render.png", 4.51, Y3 - 0.37, 0.74, 0.74, "Rendered image (training)")
clone(38, y=Y3 + 0.39, text="rendered", name="Rendered image caption")
clone(39, y=Y3, name="Renderer loss / line")
clone(40, y=Y3 - 0.31, name="Renderer loss / label")
swap(clone(84, x=5.69, y=Y3 - 0.33, w=0.66, h=0.66, name="Real image (renderer target)"), "r1_real.png")
fsz(clone(27, x=5.52, y=Y3 + 0.39, w=1.0, text="real image", name="Renderer target caption"), 1300)

# ---------------- step 2: confidence gate ----------------
set_text(45, "Pseudo-label and gate the unlabeled real images")
YG = 4.15                                   # gate row centre
pos(by[77], y=3.42, h=YG - 0.40 - 3.42)      # aligned state -> renderer
rk2 = fsz(clone(19, x=14.42, y=YG - 0.40, w=1.17, text="Renderer", name="Renderer (gate)"), 1600)
recolor_box(rk2, "E3F1EE", "2F7F6F")
pic("Rk.png", 15.0 - 0.23, YG + 0.04, 0.46, 0.33, "Renderer (gate) / symbol")
a1 = clone(57, x=13.98, y=YG, w=0.40, name="Renderer to rendered image"); flip_h(a1)
pic("rend_b.png", 13.18, YG - 0.38, 0.76, 0.76, "Image rendered at aligned state")
clone(54, x=12.95, y=YG + 0.42, w=1.25, text="re-rendered", name="Rendered image caption (gate)")
a2 = clone(57, x=12.86, y=YG, w=0.28, name="Rendered image to gate"); flip_h(a2)
g = clone(36, x=9.95, y=YG - 0.45, w=2.87, h=0.90, name="Confidence gate")
recolor_box(g, "FFFFFF", "2F7F6F")
gp = g._element.xpath(".//a:p")[0]
for k, (txt, sz, b, it, col) in enumerate([("Confidence gate", "1600", "1", "0", "222222"),
                                           ("render error vs. real image", "1200", "0", "1", "6B6B6B"),
                                           ("low → dense + pose;  high → pose only", "1150", "0", "0", "2F7F6F")]):
    para = gp if k == 0 else copy.deepcopy(gp)
    if k: gp.getparent().append(para)
    r = para.xpath("./a:r")[0]; r.xpath("./a:t")[0].text = txt
    rp = r.xpath("./a:rPr")[0]; rp.set("sz", sz); rp.set("b", b); rp.set("i", it)
    c = rp.xpath(".//a:srgbClr")[0]; c.set("val", col)
YP = 3.52 + DY                              # pseudo-label group top after the shift
for i in (67, 68, 69, 70, 71, 72, 73, 74, 75, 76):
    by[i].top = by[i].top + I(DY)
gx = 9.95 + 2.87 / 2
clone(77, x=gx, y=YG + 0.45, h=(YP + 0.565) - (YG + 0.45), name="Gate down")
pos(by[78], x=9.48, y=YP + 0.565, w=gx - 9.48)          # left arrow into the pseudo-label group
pos(by[79], x=gx + 0.12, y=YP + 0.38)                    # "Pseudo-label = mesh projected at q_T"
pos(by[104], y=YP + 1.13, h=(5.65 + DY) - (YP + 1.13))

# ---------------- step 3: three inputs ----------------
S = 0.72
pos(by[84], x=0.45, w=S, h=S); pos(by[83], x=0.52, w=S, h=S)
pos(by[88], x=1.20)
for i, x in ((87, 1.52), (86, 1.59), (85, 1.66)):
    pos(by[i], x=x, w=S, h=S)
clone(88, x=2.42, name="Student inputs plus 2")
clone(85, x=2.86, name="Rendered images / back"); clone(86, x=2.79, name="Rendered images / middle")
pic("rend_c.png", 2.72, by[87].top / 914400, S, S, "Rendered images (student input)")
pos(by[89], x=0.40, w=0.78, h=0.243); by[89].top += I(0.02); pos(by[90], x=1.22, w=1.45)
cap = clone(90, x=2.66, w=0.92, text="rendered", name="Student rendered caption")
pos(by[91], x=3.62, w=0.18)
pos(by[92], x=3.84, w=1.00); pos(by[93], x=3.84 + 0.5 - 0.145)
pos(by[94], x=4.88, w=0.14)
pos(by[95], x=5.04, w=0.78); pos(by[96], x=4.89)
pos(by[98], x=5.85, w=0.24); pos(by[99], x=5.71)
pos(by[97], x=6.12, w=1.62)
pos(by[100], x=6.18, w=0.62, h=0.62); pos(by[101], x=7.06, w=0.62, h=0.62)
fsz(by[102], 1200); pos(by[102], x=6.04, w=0.90)
fsz(by[103], 1200); pos(by[103], x=6.87, w=1.0)
pos(by[104], x=7.06 + 0.31)
p.save(OUT)
print("saved", OUT)
