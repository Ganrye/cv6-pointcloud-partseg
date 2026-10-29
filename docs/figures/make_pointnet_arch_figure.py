"""Generate the PointNet part-segmentation architecture figure as SVG."""
import math, random

W, H = 1800, 930
FONT = "'Noto Sans SC','Noto Sans CJK SC','Microsoft YaHei','PingFang SC',sans-serif"
MONO = "'JetBrains Mono','Consolas','DejaVu Sans Mono',monospace"

INK = "#1F2933"
MUTED = "#5B6675"
FAINT = "#9AA4B1"
LINE = "#4A5562"
XYZ = "#0072B2"
NRM = "#D55E00"
CLS = "#B5487F"
GLOB = "#22313F"
TNET_FILL = "#F4F1EA"
TNET_STROKE = "#A39470"
LOCAL = ["#B9D7DD", "#8DBDC8", "#62A2B2", "#3D8598", "#24657A"]  # out1..out5
HEAD = "#D5DAE1"

out = []
def a(s): out.append(s)

def text(x, y, s, size=15, color=INK, anchor="middle", weight=400, family=FONT, extra=""):
    a(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" fill="{color}" '
      f'text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>')

def hbar(c):
    return 11 * math.log2(c) - 8

def bar(cx, cy, c, fill, w=28, label=None, sub=None, stroke=None):
    h = hbar(c)
    st = stroke or "rgba(0,0,0,0.18)"
    a(f'<rect x="{cx-w/2}" y="{cy-h/2}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="{st}" stroke-width="1"/>')
    if label:
        text(cx, cy + h/2 + 20, label, 13, INK, family=MONO)
    if sub:
        text(cx, cy + h/2 + 37, sub, 12, MUTED)
    return h

def arrow(x1, y1, x2, y2, color=LINE, w=1.8, dash=None, marker="arr"):
    d = f'stroke-dasharray="{dash}"' if dash else ""
    a(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" {d} marker-end="url(#{marker})"/>')

def path(d, color=LINE, w=1.8, dash=None, marker="arr", fill="none"):
    ds = f'stroke-dasharray="{dash}"' if dash else ""
    m = f'marker-end="url(#{marker})"' if marker else ""
    a(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{w}" {ds} {m} stroke-linejoin="round" stroke-linecap="round"/>')

def box(x, y, w, h, fill="#fff", stroke=LINE, rx=10, dash=None, sw=1.4):
    d = f'stroke-dasharray="{dash}"' if dash else ""
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {d}/>')

def op(cx, cy, sym, color=LINE, r=13):
    a(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="{color}" stroke-width="1.8"/>')
    if sym == "x":
        k = r * 0.45
        a(f'<path d="M{cx-k},{cy-k}L{cx+k},{cy+k}M{cx+k},{cy-k}L{cx-k},{cy+k}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
    else:
        k = r * 0.55
        a(f'<path d="M{cx-k},{cy}L{cx+k},{cy}M{cx},{cy-k}L{cx},{cy+k}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')

def badge(cx, cy, s, color, r=11):
    a(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}"/>')
    text(cx, cy + 4.5, s, 13, "#fff", weight=700, family=FONT)

def bracket(x1, x2, y, s, color=MUTED):
    a(f'<path d="M{x1},{y+7}L{x1},{y}L{x2},{y}L{x2},{y+7}" fill="none" stroke="{FAINT}" stroke-width="1.2"/>')
    text((x1+x2)/2, y - 8, s, 13, color)

# ------------------------------------------------------------------ point clouds
def chair_points(n, seed):
    rng = random.Random(seed)
    pts = []
    def boxp(x0, x1, y0, y1, z0, z1, part, k):
        for _ in range(k):
            pts.append((rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(z0, z1), part))
    boxp(-0.5, 0.5, -0.5, 0.5, 0.0, 0.08, "seat", int(n*0.34))
    boxp(-0.5, 0.5, 0.42, 0.5, 0.08, 1.0, "back", int(n*0.34))
    for sx in (-0.45, 0.4):
        for sy in (-0.45, 0.4):
            boxp(sx, sx+0.06, sy, sy+0.06, -0.75, 0.0, "leg", int(n*0.08))
    return pts

def project(p, cx, cy, s):
    x, y, z = p[:3]
    ang = math.radians(35)
    u = x*math.cos(ang) - y*math.sin(ang)
    v = -z*0.95 - (x*math.sin(ang) + y*math.cos(ang))*0.42
    return cx + u*s, cy + v*s

def cloud(cx, cy, s, mode):
    pts = chair_points(560, 7)
    pts.sort(key=lambda p: (p[0]*math.sin(math.radians(35)) + p[1]*math.cos(math.radians(35))), reverse=True)
    colors = {"seat": "#E69F00", "back": "#56B4E9", "leg": "#009E73"}
    rng = random.Random(3)
    for i, p in enumerate(pts):
        X, Y = project(p, cx, cy, s)
        if mode == "in":
            a(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="1.35" fill="{XYZ}" fill-opacity="0.8"/>')
        else:
            a(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="1.5" fill="{colors[p[3]]}"/>')
    if mode == "in":  # a few surface normals
        for p in pts[::41]:
            X, Y = project(p, cx, cy, s)
            if p[3] == "seat":
                nx, ny = 0, -11
            elif p[3] == "back":
                nx, ny = 7, 5
            else:
                continue
            a(f'<line x1="{X:.1f}" y1="{Y:.1f}" x2="{X+nx:.1f}" y2="{Y+ny:.1f}" stroke="{NRM}" stroke-width="1.3" stroke-linecap="round"/>')

# ------------------------------------------------------------------ canvas
a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
a('''<defs>
<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.8L9.5,5L0,9.2z" fill="#4A5562"/></marker>
<marker id="arrO" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.8L9.5,5L0,9.2z" fill="#D55E00"/></marker>
<marker id="arrB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.8L9.5,5L0,9.2z" fill="#0072B2"/></marker>
<marker id="arrC" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.8L9.5,5L0,9.2z" fill="#B5487F"/></marker>
<marker id="arrT" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.8L9.5,5L0,9.2z" fill="#3D8598"/></marker>
<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#F6D7C3"/><line x1="0" y1="0" x2="0" y2="6" stroke="#D55E00" stroke-width="2"/></pattern>
</defs>''')
a(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

# title
text(40, 46, "PointNet 部件分割网络（本项目实现）", 24, INK, "start", 700)
text(40, 74, "ShapeNetPart · 16 个物体类别 / 50 个部件 · 每个物体采样 N = 2048 点 · 张量记为“点数 × 通道”，省略 batch 维", 14, MUTED, "start")

Y = 262  # row A centre line

# ---------------- input
cloud(78, Y + 10, 62, "in")
text(78, Y + 92, "输入点云", 13, MUTED)
# input tensor: xyz part + normal part
tx, tw = 150, 40
a(f'<rect x="{tx}" y="{Y-62}" width="{tw}" height="58" rx="4" fill="{XYZ}" fill-opacity="0.88"/>')
text(tx + tw/2, Y - 28, "xyz", 13, "#fff", weight=700, family=MONO)
a(f'<rect x="{tx}" y="{Y+4}" width="{tw}" height="58" rx="4" fill="url(#hatch)" stroke="{NRM}" stroke-width="1.4" stroke-dasharray="4 3"/>')
text(tx + tw/2, Y + 38, "n", 15, NRM, weight=700, family=MONO)
text(tx + tw/2, Y + 84, "N × D", 13, INK, family=MONO)
text(tx + tw/2, Y + 101, "D = 3 / 6", 12, MUTED, family=MONO)

# input T-Net
tn_x, tn_w, tn_y, tn_h = 238, 128, 112, 58
box(tn_x, tn_y, tn_w, tn_h, TNET_FILL, TNET_STROKE, 9)
text(tn_x + tn_w/2, tn_y + 24, "输入 T-Net", 15, INK, weight=600)
text(tn_x + tn_w/2, tn_y + 44, "STN3d · 3×3", 12, MUTED, family=MONO)
# all D channels into T-Net
path(f"M{tx-5},{Y-64} L{tx-12},{Y-64} L{tx-12},{Y+64} L{tx-5},{Y+64}", LINE, 1.5, marker=None)
path(f"M{tx-12},{Y-64} L{tx-12},{tn_y+tn_h/2} L{tn_x-2},{tn_y+tn_h/2}", LINE, 1.5)
text(tx + tw/2 + 8, tn_y + 18, "全部 D 通道", 11, MUTED, "start")

mx = 302  # matrix-multiply node on xyz lane
lane_xyz = Y - 33
lane_n = Y + 33
arrow(tx + tw + 2, lane_xyz, mx - 15, lane_xyz, XYZ, 2, marker="arrB")
arrow(mx, tn_y + tn_h + 1, mx, lane_xyz - 15, TNET_STROKE, 1.6)
op(mx, lane_xyz, "x", XYZ)
cx1 = 392  # concat node
path(f"M{mx+13},{lane_xyz} L{cx1-20},{lane_xyz} Q{cx1},{lane_xyz} {cx1},{Y-15}", XYZ, 2, marker="arrB")
path(f"M{tx+tw+2},{lane_n} L{cx1-20},{lane_n} Q{cx1},{lane_n} {cx1},{Y+15}", NRM, 2, dash="6 4", marker="arrO")
text(300, lane_n + 22, "法向量保持原值，直接拼回", 11.5, NRM)
op(cx1, Y, "c", LINE)

# ---------------- shared MLP 1
xs = {"o1": 470, "o2": 548, "o3": 626, "o4": 862, "o5": 940}
arrow(cx1 + 14, Y, xs["o1"] - 16, Y)
bar(xs["o1"], Y, 64, LOCAL[0], label="64", sub="out1")
arrow(xs["o1"] + 15, Y, xs["o2"] - 16, Y)
bar(xs["o2"], Y, 128, LOCAL[1], label="128", sub="out2")
arrow(xs["o2"] + 15, Y, xs["o3"] - 16, Y)
bar(xs["o3"], Y, 128, LOCAL[2], label="128", sub="out3")
bracket(450, 646, 140, "共享 MLP：Conv1d(1×1) + BN + ReLU")
text(431, Y - 8, "D→64", 11, MUTED, family=MONO)

# feature T-Net
ft_x, ft_w = 680, 132
box(ft_x, tn_y, ft_w, tn_h, TNET_FILL, TNET_STROKE, 9)
text(ft_x + ft_w/2, tn_y + 24, "特征 T-Net", 15, INK, weight=600)
text(ft_x + ft_w/2, tn_y + 44, "STNkd · 128×128", 12, MUTED, family=MONO)
badge(ft_x + ft_w - 2, tn_y + 2, "A", TNET_STROKE, 11)
fx = 746
path(f"M{xs['o3']},{Y-hbar(128)/2-2} L{xs['o3']},{tn_y+tn_h/2} L{ft_x-2},{tn_y+tn_h/2}", LINE, 1.5)
arrow(xs["o3"] + 15, Y, fx - 15, Y)
arrow(fx, tn_y + tn_h + 1, fx, Y - 15, TNET_STROKE, 1.6)
op(fx, Y, "x", LINE)
text(fx, Y + 34, "out3 · A", 11.5, MUTED, family=MONO)

arrow(fx + 14, Y, xs["o4"] - 16, Y)
bar(xs["o4"], Y, 512, LOCAL[3], label="512", sub="out4")
arrow(xs["o4"] + 15, Y, xs["o5"] - 16, Y)
bar(xs["o5"], Y, 2048, LOCAL[4], label="2048", sub="out5（BN，无 ReLU）")
bracket(842, 960, 140, "共享 MLP")

# max pool
mp_x, mp_w = 1000, 92
arrow(xs["o5"] + 15, Y, mp_x - 2, Y)
box(mp_x, Y - 32, mp_w, 64, "#fff", LINE, 9)
text(mp_x + mp_w/2, Y - 6, "最大池化", 14, INK, weight=600)
text(mp_x + mp_w/2, Y + 15, "沿 N 个点", 12, MUTED)
gx = 1140
arrow(mp_x + mp_w, Y, gx - 11, Y)
gh = hbar(2048)
a(f'<rect x="{gx-9}" y="{Y-gh/2}" width="18" height="{gh}" rx="4" fill="{GLOB}"/>')
text(gx, Y + gh/2 + 20, "1 × 2048", 13, INK, family=MONO)
text(gx, Y + gh/2 + 37, "全局特征", 12, MUTED)

# class one-hot
cl_x, cl_w = 1170, 150
box(cl_x, tn_y - 6, cl_w, tn_h + 12, "#FBEFF5", CLS, 9)
text(cl_x + cl_w/2, tn_y + 20, "已知物体类别 c", 14, INK, weight=600)
text(cl_x + cl_w/2, tn_y + 42, "one-hot · 16 维", 12, CLS, family=FONT)
badge(cl_x + cl_w - 2, tn_y - 4, "c", CLS, 11)
ax = 1210
arrow(gx + 10, Y, ax - 15, Y)
op(ax, Y, "c", LINE)
path(f"M{cl_x+40},{tn_y+tn_h+6} L{cl_x+40},{Y-30} Q{cl_x+40},{Y-14} {ax-8},{Y-12}", CLS, 1.8, marker="arrC")
# 1x2064 vector
vx = 1268
arrow(ax + 14, Y, vx - 11, Y)
a(f'<rect x="{vx-9}" y="{Y-gh/2}" width="18" height="{gh}" rx="4" fill="{GLOB}"/>')
a(f'<rect x="{vx-9}" y="{Y+gh/2-12}" width="18" height="12" rx="3" fill="{CLS}"/>')
text(vx, Y + gh/2 + 20, "1 × 2064", 13, INK, family=MONO)
# repeat
rp_x, rp_w = 1310, 96
arrow(vx + 10, Y, rp_x - 2, Y)
box(rp_x, Y - 32, rp_w, 64, "#fff", LINE, 9)
text(rp_x + rp_w/2, Y - 6, "复制 N 份", 14, INK, weight=600)
text(rp_x + rp_w/2, Y + 15, "每点共享", 12, MUTED)
CX = 1530  # concat column
arrow(rp_x + rp_w, Y, CX - 18, Y)
a(f'<rect x="{CX-16}" y="{Y-gh/2}" width="32" height="{gh}" rx="4" fill="{GLOB}"/>')
a(f'<rect x="{CX-16}" y="{Y+gh/2-12}" width="32" height="12" rx="3" fill="{CLS}"/>')
text(CX + 26, Y - 4, "N × 2064", 13, INK, "start", family=MONO)
text(CX + 26, Y + 14, "全局 + 类别", 12, MUTED, "start")

# ---------------- skip connections bus
BUS = 420
for i, k in enumerate(["o1", "o2", "o3", "o4", "o5"]):
    x = xs[k]
    y0 = Y + hbar([64,128,128,512,2048][i])/2 + 50
    a(f'<line x1="{x}" y1="{y0}" x2="{x}" y2="{BUS}" stroke="{LOCAL[i]}" stroke-width="3" stroke-linecap="round"/>')
    a(f'<circle cx="{x}" cy="{BUS}" r="4.5" fill="{LOCAL[i]}" stroke="#fff" stroke-width="1.5"/>')
text(744, BUS + 24, "跳跃连接：5 层逐点特征", 13, "#24657A", weight=600)

# concat stack
segs = [("全局特征", 2048, GLOB), ("类别 one-hot", 16, CLS),
        ("out1", 64, LOCAL[0]), ("out2", 128, LOCAL[1]), ("out3", 128, LOCAL[2]),
        ("out4", 512, LOCAL[3]), ("out5", 2048, LOCAL[4])]
seg_h = {2048: 64, 16: 18, 64: 20, 128: 24, 512: 36}
top = 486
total = sum(seg_h[c] for _, c, _ in segs)
cw = 40
y = top
seg_pos = {}
for name, c, col in segs:
    h = seg_h[c]
    a(f'<rect x="{CX-cw/2}" y="{y}" width="{cw}" height="{h}" fill="{col}" stroke="#fff" stroke-width="1.5"/>')
    a(f'<line x1="{CX+cw/2+6}" y1="{y+h/2}" x2="{CX+cw/2+18}" y2="{y+h/2}" stroke="{FAINT}" stroke-width="1"/>')
    text(CX + cw/2 + 24, y + h/2 + 4.5, f'{name} <tspan font-family="{MONO}" fill="{MUTED}">{c}</tspan>', 12.5, INK, "start")
    seg_pos[name] = (y, h)
    y += h
a(f'<rect x="{CX-cw/2}" y="{top}" width="{cw}" height="{total}" rx="5" fill="none" stroke="{LINE}" stroke-width="1.4"/>')
text(CX, top - 12, "N × 4944", 14, INK, weight=700, family=MONO)
text(CX + cw/2 + 24, top + total + 4, "逐点拼接（cat）", 12.5, MUTED, "start")
arrow(CX, Y + gh/2 + 2, CX, top - 30)
ly0 = seg_pos["out1"][0]
ly1 = seg_pos["out5"][0] + seg_pos["out5"][1]
lmid = (ly0 + ly1) / 2
path(f"M{xs['o1']},{BUS} L{CX-110},{BUS} Q{CX-80},{BUS} {CX-80},{BUS+30} L{CX-80},{lmid-24} Q{CX-80},{lmid} {CX-56},{lmid} L{CX-cw/2-14},{lmid}", "#3D8598", 3, marker="arrT")
a(f'<path d="M{CX-cw/2-8},{ly0+2} L{CX-cw/2-8},{ly1-2}" stroke="#3D8598" stroke-width="1.6"/>')

# ---------------- segmentation head (right → left)
HY = 770
hx = {"s1": 1380, "s2": 1280, "s3": 1180, "s4": 1080}
path(f"M{CX},{top+total+2} L{CX},{HY-18} Q{CX},{HY} {CX-18},{HY} L{hx['s1']+16},{HY}", LINE, 1.8)
bar(hx["s1"], HY, 256, HEAD, label="256")
arrow(hx["s1"] - 15, HY, hx["s2"] + 16, HY)
bar(hx["s2"], HY, 256, HEAD, label="256")
arrow(hx["s2"] - 15, HY, hx["s3"] + 16, HY)
bar(hx["s3"], HY, 128, HEAD, label="128")
arrow(hx["s3"] - 15, HY, hx["s4"] + 16, HY)
bar(hx["s4"], HY, 50, "#8E99A8", label="50")
bracket(1062, 1398, HY - 56, "分割 MLP：Conv1d(1×1)，前三层 + BN + ReLU")
text(1452, HY - 8, "4944→256", 11, MUTED, family=MONO)

ls_x, ls_w = 900, 112
arrow(hx["s4"] - 15, HY, ls_x + ls_w + 2, HY)
box(ls_x, HY - 32, ls_w, 64, "#fff", LINE, 9)
text(ls_x + ls_w/2, HY - 6, "log-softmax", 14, INK, weight=600, family=MONO)
text(ls_x + ls_w/2, HY + 15, "对数概率 N × 50", 11, MUTED)
arrow(ls_x - 2, HY, 872, HY)
cloud(310, HY + 6, 60, "out")
text(310, HY + 80, "分割结果示意", 13, MUTED)

# ---------------- explanation cards
def card(x, y, w, h, title, lines, accent, tag=None):
    box(x, y, w, h, "#FAFBFC", "#DCE1E7", 10, sw=1)
    a(f'<rect x="{x}" y="{y+12}" width="4" height="{h-24}" rx="2" fill="{accent}"/>')
    text(x + 20, y + 28, title, 15, INK, "start", 700)
    for i, (s, fam) in enumerate(lines):
        text(x + 20, y + 54 + i*22, s, 13, INK if i == 0 else MUTED, "start", family=fam)
    if tag:
        badge(x + w - 20, y + 22, tag, accent, 10)

cy0, ch, cw2 = 478, 124, 420
card(40, cy0, cw2, ch, "两种输入：主干及输入 T-Net 首层通道改变",
     [("XYZ：D = 3　|　XYZ＋法向量：D = 6", FONT),
      ("T-Net 读入全部 D 通道，但只对 xyz 做 3×3 变换", FONT),
      ("训练增强（随机缩放、平移）也只作用于 xyz", FONT)], NRM)
card(480, cy0, cw2, ch, "训练损失",
     [("L = NLL + 0.001 · mean ‖AAᵀ − I‖_F", MONO),
      ("NLL：对全部点的真值标签负对数概率取平均", FONT),
      ("正则项对批次取平均，约束 A 接近正交", FONT)], TNET_STROKE, "A")
card(920, cy0, cw2, ch, "拼接维度：逐点特征 + 全局形状 + 类别先验",
     [("2048 + 16 + 64 + 128 + 128 + 512 + 2048 = 4944", MONO),
      ("与第一层分割卷积 Conv1d(4944, 256) 一致", FONT),
      ("同一物体所有点共享同一份全局与类别向量", FONT)], "#3D8598")
ex, ew = 480, 390
card(ex, HY - 62, ew, ch, "评测：类别约束预测",
     [("ŷ = argmax，只在类别 c 的合法部件中取", FONT),
      ("例：Chair → {arm, back, leg, seat}", FONT),
      ("预测后计算指标：Instance / Class mIoU", FONT)], CLS, "c")
arrow(ex - 2, HY, 372, HY)

# ---------------- legend
LY = 900
items = [(XYZ, "xyz 坐标", "solid"), (NRM, "法向量（仅 D=6）", "hatch"), (LOCAL[2], "逐点特征", "solid"),
         (GLOB, "全局特征", "solid"), (CLS, "类别编码", "solid"), (TNET_FILL, "T-Net / 变换矩阵", "tnet"), (HEAD, "分割头", "solid")]
x = 40
for col, s, kind in items:
    if kind == "hatch":
        a(f'<rect x="{x}" y="{LY-11}" width="16" height="14" rx="3" fill="url(#hatch)" stroke="{NRM}" stroke-width="1"/>')
    elif kind == "tnet":
        a(f'<rect x="{x}" y="{LY-11}" width="16" height="14" rx="3" fill="{col}" stroke="{TNET_STROKE}" stroke-width="1.2"/>')
    else:
        a(f'<rect x="{x}" y="{LY-11}" width="16" height="14" rx="3" fill="{col}"/>')
    text(x + 24, LY + 1, s, 13, INK, "start")
    w_ = sum(13 if ord(ch_) > 255 else 7.5 for ch_ in s)
    x += 24 + w_ + 30
op(x + 10, LY - 4, "x", LINE, 10); text(x + 26, LY + 1, "矩阵乘", 13, INK, "start"); x += 100
op(x + 10, LY - 4, "c", LINE, 10); text(x + 26, LY + 1, "通道拼接", 13, INK, "start"); x += 112
text(W - 40, LY + 1, "点云为结构示意，非实验预测", 12, MUTED, "end")
a(f'<line x1="40" y1="{LY-30}" x2="{W-40}" y2="{LY-30}" stroke="#E6E9ED" stroke-width="1"/>')

a('</svg>')
import sys
from pathlib import Path
Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('pointnet_partseg_arch.svg')).write_text("\n".join(out), encoding='utf-8', newline='\n')
print("ok", top, total)
