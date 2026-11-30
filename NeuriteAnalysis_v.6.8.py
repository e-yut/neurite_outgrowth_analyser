#!/usr/bin/env python3
"""
Neurite Outgrowth Analysis v6.8 (desktop edition)

New in v6.8: multi-pin ROI polygons (3 to 20 pins), several included and excluded polygons
per image, .pnoa ROI files shared with the web edition, an ROI list panel, undo/redo and
resizable panels. The ROI mask is applied again after thresholding.
"""

import copy
import csv
import json
import math
import os
import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, colorchooser, simpledialog
from PIL import Image, ImageTk
import cv2
import numpy as np
import pandas as pd  # required for Excel export

APP_VERSION = "6.8"
APP_NAME = f"Neurite Outgrowth Analyser v{APP_VERSION} (desktop)"

MIN_PINS = 3
MAX_PINS = 20
MAX_POLYGONS = 20
PNOA_VERSION = 1
UNDO_LIMIT = 100

IMAGE_TYPES = [("Images", "*.png *.jpg *.jpeg *.tif *.tiff"), ("All files", "*.*")]
PNOA_TYPES = [("Neurite ROI polygons", "*.pnoa"), ("All files", "*.*")]


# --------------------------
# ROI geometry (same rules as static/js/roi.js in the web edition)
# --------------------------
def _orient(a, b, c):
    v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (v > 0) - (v < 0)


def _on_segment(a, b, c):
    return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and
            min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))


def _segments_touch(a, b, c, d):
    o1, o2, o3, o4 = _orient(a, b, c), _orient(a, b, d), _orient(c, d, a), _orient(c, d, b)
    if o1 != o2 and o3 != o4:
        return True
    return ((o1 == 0 and _on_segment(a, b, c)) or (o2 == 0 and _on_segment(a, b, d)) or
            (o3 == 0 and _on_segment(c, d, a)) or (o4 == 0 and _on_segment(c, d, b)))


def self_intersects(pts):
    """True when two pins coincide, an edge folds back, or two non-neighbouring edges touch."""
    n = len(pts)
    for i in range(n):
        a, b, c = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        if a[0] == b[0] and a[1] == b[1]:
            return True
        if _orient(a, b, c) == 0 and (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) < 0:
            return True
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_touch(a, b, pts[j], pts[(j + 1) % n]):
                return True
    return False


def polygon_area(pts):
    n = len(pts)
    return abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))) / 2


def polygon_perimeter(pts):
    n = len(pts)
    return sum(math.dist(pts[i], pts[(i + 1) % n]) for i in range(n))


def point_in_polygon(pts, p):
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        if (pts[i][1] > p[1]) != (pts[j][1] > p[1]) and \
                p[0] < (pts[j][0] - pts[i][0]) * (p[1] - pts[i][1]) / (pts[j][1] - pts[i][1]) + pts[i][0]:
            inside = not inside
        j = i
    return inside


def longest_edge(pts):
    n = len(pts)
    return max(range(n), key=lambda i: (math.dist(pts[i], pts[(i + 1) % n]), -i))


def next_name(polys, kind):
    base = "Exclusion" if kind == "exclude" else "ROI"
    used = {q["name"] for q in polys}
    i = 1
    while f"{base} {i}" in used:
        i += 1
    return f"{base} {i}"


def geometry_key(polys):
    return [(q["type"], [tuple(p) for p in q["points"]]) for q in polys]


def full_roi(w, h):
    return [{"name": "ROI 1", "type": "include", "points": [[0, 0], [w, 0], [w, h], [0, h]], "visible": True}]


# --------------------------
# .pnoa files
# --------------------------
def to_pnoa(image_name, width, height, polys):
    doc = {
        "format": "pnoa",
        "version": PNOA_VERSION,
        "app": APP_NAME,
        "image": {"name": image_name, "width": int(width), "height": int(height)},
        "polygons": [{"name": q["name"], "type": q["type"], "points": [[int(x), int(y)] for x, y in q["points"]]}
                     for q in polys],
    }
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_whole(v):
    return _is_number(v) and float(v).is_integer()


def parse_pnoa(text, width, height):
    """Parse and validate a .pnoa file for an image of the given size.
    Returns the polygon list or raises ValueError with a message for the user."""
    try:
        doc = json.loads(text)
    except ValueError:
        raise ValueError("This is not a valid .pnoa file (it could not be read as JSON).") from None
    if not isinstance(doc, dict) or doc.get("format") != "pnoa" or not isinstance(doc.get("polygons"), list):
        raise ValueError("This is not a valid .pnoa file.")
    version = doc.get("version")
    if not _is_number(version) or version < 1 or version > PNOA_VERSION:
        raise ValueError(f"This .pnoa file uses format version {version}, which this app cannot read.")
    image = doc.get("image") if isinstance(doc.get("image"), dict) else {}
    iw, ih = image.get("width"), image.get("height")
    if not _is_whole(iw) or not _is_whole(ih):
        raise ValueError("This .pnoa file does not record the size of its source image.")
    iw, ih = int(iw), int(ih)
    if iw != width or ih != height:
        raise ValueError(f"ROI not loaded: it was saved for a {iw}×{ih} image, "
                         f"but this image is {width}×{height}.")
    if not 1 <= len(doc["polygons"]) <= MAX_POLYGONS:
        raise ValueError(f"A .pnoa file must contain 1 to {MAX_POLYGONS} polygons.")
    polys = []
    for i, q in enumerate(doc["polygons"]):
        label = f"Polygon {i + 1}"
        if not isinstance(q, dict) or q.get("type") not in ("include", "exclude"):
            raise ValueError(f'{label} must be of type "include" or "exclude".')
        raw = q.get("points")
        if not isinstance(raw, list) or not MIN_PINS <= len(raw) <= MAX_PINS:
            raise ValueError(f"{label} must have {MIN_PINS} to {MAX_PINS} pins.")
        points = []
        for p in raw:
            if not isinstance(p, list) or len(p) != 2 or not _is_number(p[0]) or not _is_number(p[1]):
                raise ValueError(f"{label} has an invalid pin.")
            x, y = math.floor(p[0] + 0.5), math.floor(p[1] + 0.5)
            if x < 0 or y < 0 or x > width or y > height:
                raise ValueError(f"{label} has a pin outside the image.")
            points.append([x, y])
        if self_intersects(points):
            raise ValueError(f"{label} crosses itself.")
        name = q.get("name")
        name = name.strip()[:40] if isinstance(name, str) else ""
        polys.append({"name": name, "type": q["type"], "points": points, "visible": True})
    if not any(q["type"] == "include" for q in polys):
        raise ValueError("A .pnoa file must contain at least one include polygon.")
    for q in polys:
        if not q["name"]:
            q["name"] = next_name(polys, q["type"])
    return polys


# --------------------------
# Image pipeline
# --------------------------
def read_image(path):
    """cv2.imread that also works for paths with non-ASCII characters on Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def write_image(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise OSError(f"Could not encode {os.path.basename(path)}")
    buf.tofile(path)


def detect_gap(gray):
    """Rows of the scratch gap: (y1, y2, found)."""
    h = gray.shape[0]
    edges = cv2.Canny(gray, 50, 150)
    rs = edges.sum(axis=1).astype(float)
    sm = cv2.GaussianBlur(rs.reshape(-1, 1), (51, 1), 0).flatten()
    norm = (sm - sm.min()) / (sm.max() - sm.min() + 1e-9)
    gap = np.where(norm < 0.1)[0]
    if gap.size:
        groups = np.split(gap, np.where(np.diff(gap) != 1)[0] + 1)
        lg = max(groups, key=len)
        y1, y2 = int(lg[0]), int(lg[-1])
        if y2 > y1:
            return y1, y2, True
    return 0, h, False


def roi_mask(shape, polys):
    """Mask = union of the include polygons minus the union of the exclude polygons.
    Returns (mask, net area px, excluded area px); the areas are pixel counts."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    # Each polygon is filled on its own so that overlapping polygons form a union.
    for q in polys:
        if q["type"] == "include":
            cv2.fillPoly(mask, [np.array(q["points"], dtype=np.int32)], 255)
    included = cv2.countNonZero(mask)
    for q in polys:
        if q["type"] == "exclude":
            cv2.fillPoly(mask, [np.array(q["points"], dtype=np.int32)], 0)
    net = cv2.countNonZero(mask)
    return mask, net, included - net


def analyse_image(img, polys, top_hat=15, otsu_off=0.0, manual_thresh=0, min_area=150, min_length=50):
    """Runs the detection pipeline on a BGR image.
    Returns (neurite lengths in px, skeleton, net ROI area px, excluded area px)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask, net, excluded = roi_mask(gray.shape, polys)
    roi = cv2.bitwise_and(gray, mask)

    eq = cv2.equalizeHist(roi)
    inv = cv2.bitwise_not(eq)
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (top_hat,) * 2)
    tht = cv2.morphologyEx(inv, cv2.MORPH_TOPHAT, ker)
    blur = cv2.GaussianBlur(tht, (5, 5), 0)

    if manual_thresh > 0:
        _, bw = cv2.threshold(blur, manual_thresh, 255, cv2.THRESH_BINARY)
    else:
        otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tv = int(max(0, min(255, otsu_val + otsu_off)))
        _, bw = cv2.threshold(blur, tv, 255, cv2.THRESH_BINARY)
    # Mask again: the enhancement steps leave a rim along the polygon edges.
    bw = cv2.bitwise_and(bw, mask)

    n_lbl, lab, stat, _ = cv2.connectedComponentsWithStats(bw)
    keep = np.zeros(n_lbl, dtype=np.uint8)
    keep[1:][stat[1:, cv2.CC_STAT_AREA] >= min_area] = 255
    clean = keep[lab]

    sk = np.zeros_like(clean)
    m = clean.copy()
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        er = cv2.erode(m, elem)
        di = cv2.dilate(er, elem)
        sk = cv2.bitwise_or(sk, cv2.subtract(m, di))
        m = er
        if cv2.countNonZero(m) == 0:
            break

    cnts = cv2.findContours(sk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    lengths = [len(c) for c in cnts if len(c) >= min_length]
    return lengths, sk, net, excluded


# --------------------------
# Small helper: ToolTip class
# --------------------------
class ToolTip:
    """Simple tooltip for showing descriptive text on hover."""
    def __init__(self, widget):
        self.widget = widget
        self.tipwindow = None

    def show(self, text, x, y):
        if self.tipwindow or not text:
            return
        self.tipwindow = tk.Toplevel(self.widget)
        self.tipwindow.wm_overrideredirect(True)
        self.tipwindow.wm_geometry(f"+{x+20}+{y+10}")
        tk.Label(self.tipwindow, text=text, background="#ffffe0", foreground="black",
                 relief="solid", borderwidth=1,
                 font=("tahoma", "8", "normal"), justify="left").pack(ipadx=4, ipady=2)

    def hide(self):
        if self.tipwindow:
            self.tipwindow.destroy()
        self.tipwindow = None


# --------------------------
# One loaded image and its ROI polygons
# --------------------------
class Item:
    def __init__(self, path, img):
        self.path = path
        self.name = os.path.basename(path)
        self.img = img
        self.h, self.w = img.shape[:2]
        self.polys = full_roi(self.w, self.h)
        self.sel = 0
        self.undo = []
        self.redo = []
        self.custom = False
        self.result = None
        self.stale = False


# --------------------------
# ROI editor canvas
# --------------------------
class RoiEditor:
    """Shows one image with its polygons. The selected polygon has draggable pins,
    round markers in the middle of its edges that add a pin, and can be dragged as a whole."""
    PAD = 16
    HIT = 9
    GHOST_MIN_EDGE = 44
    COLORS = {"include": "#19c37d", "exclude": "#ff5a5f"}

    def __init__(self, parent, on_before_edit, on_edit, on_select, on_status):
        self.on_before_edit = on_before_edit
        self.on_edit = on_edit
        self.on_select = on_select
        self.on_status = on_status
        self.frame = tk.Frame(parent)
        self.canvas = tk.Canvas(self.frame, bg="#202020", highlightthickness=0)
        hbar = tk.Scrollbar(self.frame, orient="horizontal", command=self.canvas.xview)
        vbar = tk.Scrollbar(self.frame, orient="vertical", command=self.canvas.yview)
        self.canvas.config(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")
        self.frame.grid_rowconfigure(0, weight=1)
        self.frame.grid_columnconfigure(0, weight=1)

        self.item = None
        self.pil = None
        self.photo = None
        self.scale = 0.25
        self.pin = -1
        self.drag = None

        c = self.canvas
        c.bind("<ButtonPress-1>", self._down)
        c.bind("<B1-Motion>", self._move)
        c.bind("<ButtonRelease-1>", self._up)
        c.bind("<Button-3>", self._context)
        c.bind("<Button-2>", self._context)  # right button on macOS
        c.bind("<MouseWheel>", lambda e: self.zoom_by(1.15 ** (e.delta / 120)))
        c.bind("<Button-4>", lambda e: self.zoom_by(1.15))
        c.bind("<Button-5>", lambda e: self.zoom_by(1 / 1.15))
        c.bind("<Double-Button-1>", self._double)

    # ----- view -----
    def set_item(self, item, fit=True):
        self.item = item
        self.pin = -1
        self.drag = None
        self.pil = Image.fromarray(cv2.cvtColor(item.img, cv2.COLOR_BGR2RGB)) if item else None
        if item and fit:
            self.fit()
        else:
            self._render()

    def fit(self):
        if not self.item:
            self._render()
            return
        self.canvas.update_idletasks()
        cw = max(50, self.canvas.winfo_width() - 2 * self.PAD)
        ch = max(50, self.canvas.winfo_height() - 2 * self.PAD)
        self.scale = max(0.02, min(2.0, cw / self.item.w, ch / self.item.h))
        self._render()

    def zoom_by(self, f):
        if not self.item:
            return
        s = max(0.02, min(2.0, self.scale * f))
        if abs(s - self.scale) > 1e-6:
            self.scale = s
            self._render()

    def _render(self):
        c = self.canvas
        c.delete("all")
        if not self.item:
            c.config(scrollregion=(0, 0, 1, 1))
            return
        w = max(1, int(round(self.item.w * self.scale)))
        h = max(1, int(round(self.item.h * self.scale)))
        self.photo = ImageTk.PhotoImage(self.pil.resize((w, h), Image.BILINEAR))
        c.create_image(self.PAD, self.PAD, anchor="nw", image=self.photo)
        c.config(scrollregion=(0, 0, w + 2 * self.PAD, h + 2 * self.PAD))
        self.draw()

    def _to_screen(self, p):
        return p[0] * self.scale + self.PAD, p[1] * self.scale + self.PAD

    def _to_image(self, e):
        return ((self.canvas.canvasx(e.x) - self.PAD) / self.scale,
                (self.canvas.canvasy(e.y) - self.PAD) / self.scale)

    def _selected(self):
        it = self.item
        return it.polys[it.sel] if it and 0 <= it.sel < len(it.polys) else None

    def draw(self):
        c = self.canvas
        c.delete("roi")
        it = self.item
        if not it:
            return
        for i, q in enumerate(it.polys):
            if q.get("visible", True) is False:
                continue
            col = self.COLORS[q["type"]]
            coords = [v for p in q["points"] for v in self._to_screen(p)]
            sel = i == it.sel
            c.create_polygon(*coords, outline=col, fill="", width=3 if sel else 2,
                             dash=() if q["type"] == "include" else (6, 4), tags=("roi",))
            if not sel:
                x, y = self._to_screen(q["points"][0])
                c.create_text(x + 6, y + 6, anchor="nw", text=q["name"], fill=col, tags=("roi",))
        q = self._selected()
        if not q or q.get("visible", True) is False:
            return
        col = self.COLORS[q["type"]]
        for g in self._ghosts():
            c.create_oval(g[1] - 4, g[2] - 4, g[1] + 4, g[2] + 4, outline=col, fill="#202020", tags=("roi",))
        for i, p in enumerate(q["points"]):
            x, y = self._to_screen(p)
            r = 7 if i == self.pin else 6
            c.create_oval(x - r, y - r, x + r, y + r, fill="#ffd400" if i == self.pin else "white",
                          outline=col, width=2, tags=("roi",))

    # ----- hit tests -----
    def _hit_pin(self, e):
        q = self._selected()
        if not q or q.get("visible", True) is False:
            return -1
        x, y = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        best, best_d = -1, self.HIT
        for i, p in enumerate(q["points"]):
            sx, sy = self._to_screen(p)
            d = math.hypot(sx - x, sy - y)
            if d <= best_d:
                best, best_d = i, d
        return best

    def _ghosts(self):
        q = self._selected()
        if not q or len(q["points"]) >= MAX_PINS:
            return []
        pts = [self._to_screen(p) for p in q["points"]]
        out = []
        for i, a in enumerate(pts):
            b = pts[(i + 1) % len(pts)]
            if math.dist(a, b) >= self.GHOST_MIN_EDGE:
                out.append((i, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        return out

    def _hit_ghost(self, e):
        x, y = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        for edge, gx, gy in self._ghosts():
            if math.hypot(gx - x, gy - y) <= self.HIT:
                return edge
        return -1

    def _hit_polygon(self, ip):
        it = self.item
        q = self._selected()
        if q and q.get("visible", True) is not False and point_in_polygon(q["points"], ip):
            return it.sel
        for i in range(len(it.polys) - 1, -1, -1):
            p = it.polys[i]
            if i != it.sel and p.get("visible", True) is not False and point_in_polygon(p["points"], ip):
                return i
        return -1

    # ----- pins -----
    def insert_pin(self, edge=None):
        """Adds a pin in the middle of an edge (the longest one by default). Returns its index or -1."""
        q = self._selected()
        if not q:
            return -1
        pts = q["points"]
        if len(pts) >= MAX_PINS:
            self.on_status(f"A polygon can have at most {MAX_PINS} pins.")
            return -1
        if edge is None:
            edge = longest_edge(pts)
        a, b = pts[edge], pts[(edge + 1) % len(pts)]
        mid = [int(round((a[0] + b[0]) / 2)), int(round((a[1] + b[1]) / 2))]
        if mid == list(a) or mid == list(b):
            self.on_status("That edge is too short for another pin.")
            return -1
        self.on_before_edit()
        pts.insert(edge + 1, mid)
        self.pin = edge + 1
        return self.pin

    def remove_pin(self, idx=None):
        q = self._selected()
        if not q:
            return False
        idx = self.pin if idx is None else idx
        if not 0 <= idx < len(q["points"]):
            self.on_status("Click a pin first, then remove it (or right-click a pin).")
            return False
        if len(q["points"]) <= MIN_PINS:
            self.on_status(f"A polygon needs at least {MIN_PINS} pins.")
            return False
        pts = q["points"][:idx] + q["points"][idx + 1:]
        if self_intersects(pts) or polygon_area(pts) == 0:
            self.on_status("That pin cannot be removed: the polygon would cross itself.")
            return False
        self.on_before_edit()
        q["points"] = pts
        self.pin = -1
        self.draw()
        self.on_edit(True)
        return True

    # ----- mouse -----
    def _down(self, e):
        it = self.item
        if not it:
            return
        self.canvas.focus_set()
        hit = self._hit_pin(e)
        if hit >= 0:
            self.pin = hit
            self.drag = {"type": "pin", "pin": hit, "started": False, "moved": False}
            self.draw()
            return
        hit = self._hit_ghost(e)
        if hit >= 0:
            pin = self.insert_pin(hit)
            if pin >= 0:
                # The pin exists from now on, so releasing without moving still counts as a change.
                self.drag = {"type": "pin", "pin": pin, "started": True, "moved": True}
            self.draw()
            return
        ip = self._to_image(e)
        hit = self._hit_polygon(ip)
        if hit >= 0:
            if hit != it.sel:
                it.sel = hit
                self.pin = -1
                self.on_select(hit)
            self.drag = {"type": "shape", "start": ip, "orig": [p[:] for p in it.polys[hit]["points"]],
                         "started": False, "moved": False}
            self.draw()
        else:
            self.canvas.scan_mark(e.x, e.y)
            self.drag = {"type": "pan"}

    def _move(self, e):
        d, it = self.drag, self.item
        if not d or not it:
            return
        if d["type"] == "pan":
            self.canvas.scan_dragto(e.x, e.y, gain=1)
            return
        q = it.polys[it.sel]
        ip = self._to_image(e)
        if d["type"] == "pin":
            nxt = [max(0, min(it.w, int(round(ip[0])))), max(0, min(it.h, int(round(ip[1]))))]
            if nxt == list(q["points"][d["pin"]]):
                return
            pts = [p[:] for p in q["points"]]
            pts[d["pin"]] = nxt
            if self_intersects(pts):
                return  # the pin stays where it was
            if not d["started"]:
                self.on_before_edit()
                d["started"] = True
            q["points"] = pts
        else:
            # Rigid move: clamp the offset so every pin stays inside the image.
            dx = int(round(ip[0] - d["start"][0]))
            dy = int(round(ip[1] - d["start"][1]))
            for o in d["orig"]:
                dx = max(-o[0], min(it.w - o[0], dx))
                dy = max(-o[1], min(it.h - o[1], dy))
            if not d["started"]:
                if not dx and not dy:
                    return
                self.on_before_edit()
                d["started"] = True
            q["points"] = [[o[0] + dx, o[1] + dy] for o in d["orig"]]
        d["moved"] = True
        self.draw()
        self.on_edit(False)

    def _up(self, _e):
        d = self.drag
        self.drag = None
        if d and d["type"] != "pan" and d.get("moved"):
            self.on_edit(True)

    def _context(self, e):
        if not self.item:
            return
        hit = self._hit_pin(e)
        if hit >= 0:
            self.remove_pin(hit)

    def _double(self, e):
        if self.item and self._hit_pin(e) < 0 and self._hit_polygon(self._to_image(e)) < 0:
            self.fit()


# --------------------------
# Main application
# --------------------------
class NeuriteApp:
    COLS = ('file', 'num', 'tot_px', 'tot_um', 'max_px', 'max_um', 'avg_px', 'avg_um', 'med_px', 'med_um',
            'roi_area_px2', 'roi_area_um2', 'excluded_area_px2', 'excluded_area_um2')
    DISPLAY_COLS = ('File', 'Neurite Count', 'Total Neurite Length (px)', 'Total Neurite Length (µm)',
                    'Max Neurite Length (px)', 'Max Neurite Length (µm)',
                    'Average Neurite Length (px)', 'Average Neurite Length (µm)',
                    'Median Neurite Length (px)', 'Median Neurite Length (µm)',
                    'ROI Area (px²)', 'ROI Area (µm²)', 'Excluded Area (px²)', 'Excluded Area (µm²)')
    COLUMN_TOOLTIPS = {
        'file': 'Name of the image file.',
        'num': 'Total number of neurite segments detected.',
        'tot_px': 'Sum of the lengths of all detected neurites in pixels.',
        'tot_um': 'Sum of the lengths of all detected neurites in microns.',
        'max_px': 'Length of the longest detected neurite segment in pixels.',
        'max_um': 'Length of the longest detected neurite segment in microns.',
        'avg_px': 'Mean length of detected neurites in pixels.',
        'avg_um': 'Mean length of detected neurites in microns.',
        'med_px': 'Median length of detected neurites in pixels.',
        'med_um': 'Median length of detected neurites in microns.',
        'roi_area_px2': 'Analysed area in pixels: included polygons minus excluded polygons.',
        'roi_area_um2': 'Analysed area in square microns.',
        'excluded_area_px2': 'Area removed from the included polygons by exclusions, in pixels.',
        'excluded_area_um2': 'Area removed from the included polygons by exclusions, in square microns.',
    }

    def __init__(self, master):
        self.master = master
        master.title(f"Neurite Outgrowth Analysis v{APP_VERSION} (by Eylan Yutuc)")
        master.geometry("1500x900")

        # state
        self.ref = None      # Item of the reference image
        self.images = []     # Items to analyse
        self.current = None  # Item shown in the editor

        # settings
        self.overlay_color = (0, 0, 255)
        self.overlay_mode = tk.StringVar(value="Color")
        self.px_per_um = tk.DoubleVar(value=0.287)
        self.overlay_thickness = tk.IntVar(value=3)

        self.add_scalebar = tk.BooleanVar(value=False)
        self.scalebar_length_um = tk.DoubleVar(value=1000.0)
        self.scalebar_position = tk.StringVar(value="Bottom Right")
        self.scalebar_label = tk.StringVar(value="1000 µm")
        self.scalebar_color = (255, 255, 255)

        self.top_hat = tk.IntVar(value=15)
        self.otsu_off = tk.DoubleVar(value=0.0)
        self.manual_thresh = tk.IntVar(value=100)
        self.min_area = tk.IntVar(value=150)
        self.min_length = tk.IntVar(value=50)

        self.status = tk.StringVar(value="Load a reference image and the images to analyse.")
        tk.Label(master, textvariable=self.status, anchor="w", relief="sunken").pack(side="bottom", fill="x")

        # Panels separated by draggable borders: settings | editor over results | ROI list
        outer = ttk.PanedWindow(master, orient="horizontal")
        outer.pack(fill="both", expand=True)
        left = tk.Frame(outer)
        middle = ttk.PanedWindow(outer, orient="vertical")
        right = tk.Frame(outer)
        outer.add(left, weight=0)
        outer.add(middle, weight=1)
        outer.add(right, weight=0)
        work = tk.Frame(middle)
        bottom = tk.Frame(middle)
        middle.add(work, weight=3)
        middle.add(bottom, weight=1)

        self._build_settings(left)
        self._build_editor(work)
        self._build_results(bottom)
        self._build_roi_panel(right)

        master.bind("<Control-z>", lambda e: self.undo())
        master.bind("<Control-y>", lambda e: self.redo())
        master.bind("<Control-Z>", lambda e: self.redo())
        self._refresh()

    # --------------------------
    # Layout
    # --------------------------
    def _build_settings(self, left):
        ctrl = tk.LabelFrame(left, text="Images"); ctrl.pack(fill='x', padx=5, pady=5)
        tk.Label(ctrl, text="Reference (0 h image):").grid(row=0, column=0, sticky='w')
        self.ref_entry = tk.Entry(ctrl, width=28); self.ref_entry.grid(row=1, column=0, sticky='ew')
        tk.Button(ctrl, text="Browse", command=self.load_reference).grid(row=1, column=1)

        tk.Label(ctrl, text="Images to analyse:").grid(row=2, column=0, sticky='w')
        self.img_entry = tk.Entry(ctrl, width=28); self.img_entry.grid(row=3, column=0, sticky='ew')
        tk.Button(ctrl, text="Browse", command=self.load_images).grid(row=3, column=1)

        tk.Label(ctrl, text="Output folder:").grid(row=4, column=0, sticky='w')
        self.out_entry = tk.Entry(ctrl, width=28); self.out_entry.grid(row=5, column=0, sticky='ew')
        tk.Button(ctrl, text="Browse", command=self.load_output).grid(row=5, column=1)
        ctrl.grid_columnconfigure(0, weight=1)

        ov = tk.LabelFrame(left, text="Overlay"); ov.pack(fill='x', padx=5, pady=5)
        tk.Label(ov, text="Overlay mode:").grid(row=0, column=0, sticky='w')
        tk.OptionMenu(ov, self.overlay_mode, "Color", "Grayscale", "B/W").grid(row=0, column=1, sticky='w')
        tk.Label(ov, text="Pixels per µm:").grid(row=1, column=0, sticky='w')
        tk.Entry(ov, textvariable=self.px_per_um, width=10).grid(row=1, column=1, sticky='w')
        tk.Label(ov, text="Overlay thickness (px):").grid(row=2, column=0, sticky='w')
        tk.Scale(ov, from_=1, to=10, orient='horizontal',
                 variable=self.overlay_thickness).grid(row=2, column=1, sticky='w')
        tk.Button(ov, text="Overlay Colour", command=self.choose_color).grid(row=3, column=1, sticky='w')

        sbf = tk.LabelFrame(left, text="Scale Bar Settings"); sbf.pack(fill='x', padx=5, pady=5)
        tk.Checkbutton(sbf, text="Add scale bar", variable=self.add_scalebar).grid(row=0, column=0, sticky='w')
        tk.Label(sbf, text="Length (µm):").grid(row=1, column=0, sticky='w')
        tk.Entry(sbf, textvariable=self.scalebar_length_um, width=10).grid(row=1, column=1, sticky='w')
        tk.Label(sbf, text="Position:").grid(row=2, column=0, sticky='w')
        tk.OptionMenu(sbf, self.scalebar_position,
                      "Bottom Right", "Bottom Left", "Top Right", "Top Left").grid(row=2, column=1, sticky='w')
        tk.Label(sbf, text="Label:").grid(row=3, column=0, sticky='w')
        tk.Entry(sbf, textvariable=self.scalebar_label, width=10).grid(row=3, column=1, sticky='w')
        tk.Button(sbf, text="Bar Colour", command=self.choose_scalebar_color).grid(row=4, column=1, sticky='w')

        param = tk.LabelFrame(left, text="Detection Parameters"); param.pack(fill='x', padx=5, pady=5)
        rows = [
            ("Top-hat size (px):", dict(from_=3, to=51, resolution=2, variable=self.top_hat)),
            ("Otsu offset:", dict(from_=-50, to=50, variable=self.otsu_off)),
            ("Manual thresh (0=auto):", dict(from_=0, to=255, variable=self.manual_thresh)),
            ("Min area (px):", dict(from_=0, to=5000, resolution=10, variable=self.min_area)),
            ("Min length (px):", dict(from_=0, to=200, variable=self.min_length)),
        ]
        for i, (label, opts) in enumerate(rows):
            tk.Label(param, text=label).grid(row=i, column=0, sticky='w')
            tk.Scale(param, orient='horizontal', **opts).grid(row=i, column=1, sticky='ew')
        param.grid_columnconfigure(1, weight=1)

        btnf = tk.Frame(left); btnf.pack(fill='x', padx=5, pady=5)
        tk.Button(btnf, text="Run Analysis", command=self.run_analysis).pack(side='left', padx=5)
        tk.Button(btnf, text="Export CSV & Overlays", command=self.export).pack(side='left', padx=5)

    def _build_editor(self, work):
        bar = tk.Frame(work); bar.pack(fill='x', padx=5, pady=(5, 0))
        tk.Label(bar, text="Image:").pack(side='left')
        self.item_box = ttk.Combobox(bar, state="readonly", width=48)
        self.item_box.pack(side='left', padx=4)
        self.item_box.bind("<<ComboboxSelected>>", lambda e: self._select_item_index(self.item_box.current()))
        tk.Button(bar, text="Fit", command=lambda: self.editor.fit()).pack(side='left', padx=2)
        tk.Button(bar, text="Zoom +", command=lambda: self.editor.zoom_by(1.25)).pack(side='left', padx=2)
        tk.Button(bar, text="Zoom −", command=lambda: self.editor.zoom_by(0.8)).pack(side='left', padx=2)

        tools = tk.Frame(work); tools.pack(fill='x', padx=5, pady=3)
        self.btn = {}

        def add(key, text, cmd, gap=2):
            b = tk.Button(tools, text=text, command=cmd)
            b.pack(side='left', padx=(gap, 2))
            self.btn[key] = b

        add('auto', "Auto-detect gap", self.auto_detect)
        add('reset', "Use reference ROI", self.use_reference_roi)
        add('apply', "Apply reference ROI to all", self.apply_reference_to_all)
        add('addpin', "+ Pin", self.add_pin, gap=12)
        add('delpin', "− Pin", self.remove_pin)
        add('addinc', "+ ROI", lambda: self.add_polygon("include"))
        add('addexc', "+ Exclusion", lambda: self.add_polygon("exclude"))
        add('save', "Save ROI", self.save_roi, gap=12)
        add('load', "Load ROI", self.load_roi)
        add('undo', "Undo", self.undo, gap=12)
        add('redo', "Redo", self.redo)

        self.readout = tk.StringVar(value="")
        tk.Label(work, textvariable=self.readout, anchor='w', justify='left').pack(fill='x', padx=5)

        self.editor = RoiEditor(work, self._before_edit, self._edited, self._select_polygon, self.set_status)
        self.editor.frame.pack(fill='both', expand=True, padx=5, pady=5)
        self.editor.canvas.bind("<Delete>", lambda e: self.remove_pin())

    def _build_results(self, bottom):
        self.tree = ttk.Treeview(bottom, columns=self.COLS, show='headings', height=6)
        for col, display_col in zip(self.COLS, self.DISPLAY_COLS):
            self.tree.heading(col, text=display_col)
            self.tree.column(col, width=120 if col != 'file' else 220, anchor='center', stretch=False)
        self.tree.tag_configure('stale', foreground='gray55')
        hbar = ttk.Scrollbar(bottom, orient='horizontal', command=self.tree.xview)
        vbar = ttk.Scrollbar(bottom, orient='vertical', command=self.tree.yview)
        self.tree.configure(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        vbar.grid(row=0, column=1, sticky='ns')
        hbar.grid(row=1, column=0, sticky='ew')
        bottom.grid_rowconfigure(0, weight=1)
        bottom.grid_columnconfigure(0, weight=1)

        self.tooltip = ToolTip(self.tree)
        self.current_column = None

        def on_motion(event):
            col_key = None
            if self.tree.identify("region", event.x, event.y) == "heading":
                try:
                    col_key = self.COLS[int(self.tree.identify_column(event.x).replace('#', '')) - 1]
                except (ValueError, IndexError):
                    col_key = None
            if col_key != self.current_column:
                self.tooltip.hide()
                self.current_column = col_key
                if col_key:
                    self.tooltip.show(self.COLUMN_TOOLTIPS.get(col_key, ""), event.x_root, event.y_root)

        def on_leave(_event):
            self.tooltip.hide()
            self.current_column = None

        self.tree.bind('<Motion>', on_motion)
        self.tree.bind('<Leave>', on_leave)

    def _build_roi_panel(self, right):
        tk.Label(right, text="ROI polygons", font=("TkDefaultFont", 10, "bold")).pack(anchor='w', padx=5, pady=(5, 0))
        tk.Label(right, text="Double-click a row to rename it.", fg="gray40").pack(anchor='w', padx=5)
        self.roi_tree = ttk.Treeview(right, columns=('type', 'name', 'pins', 'area'), show='headings', height=10)
        for col, text, width in (('type', 'Type', 70), ('name', 'Name', 100), ('pins', 'Pins', 40),
                                 ('area', 'Area (px²)', 80)):
            self.roi_tree.heading(col, text=text)
            self.roi_tree.column(col, width=width, anchor='w' if col == 'name' else 'center')
        self.roi_tree.tag_configure('include', foreground='#0a7d4f')
        self.roi_tree.tag_configure('exclude', foreground='#c0392b')
        self.roi_tree.pack(fill='both', expand=True, padx=5, pady=5)
        self.roi_tree.bind('<<TreeviewSelect>>', self._roi_row_selected)
        self.roi_tree.bind('<Double-1>', lambda e: self.rename_polygon())

        rb = tk.Frame(right); rb.pack(fill='x', padx=5)
        self.btn['type'] = tk.Button(rb, text="Include ↔ Exclude", command=self.switch_polygon_type)
        self.btn['rename'] = tk.Button(rb, text="Rename", command=self.rename_polygon)
        self.btn['hide'] = tk.Button(rb, text="Show / Hide", command=self.toggle_visible)
        self.btn['delete'] = tk.Button(rb, text="Delete", command=self.delete_polygon)
        for i, key in enumerate(('type', 'rename', 'hide', 'delete')):
            self.btn[key].grid(row=i // 2, column=i % 2, sticky='ew', padx=2, pady=2)
        rb.grid_columnconfigure(0, weight=1)
        rb.grid_columnconfigure(1, weight=1)
        self.roi_totals = tk.StringVar(value="")
        tk.Label(right, textvariable=self.roi_totals, anchor='w', justify='left', wraplength=280).pack(
            fill='x', padx=5, pady=5)

    # --------------------------
    # Small UI helpers
    # --------------------------
    def set_status(self, text):
        self.status.set(text)

    @staticmethod
    def _ask_bgr():
        clr = colorchooser.askcolor()[1]
        if not clr:
            return None
        h = clr.lstrip('#')
        return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)

    def choose_color(self):
        self.overlay_color = self._ask_bgr() or self.overlay_color

    def choose_scalebar_color(self):
        self.scalebar_color = self._ask_bgr() or self.scalebar_color

    def load_output(self):
        d = filedialog.askdirectory()
        if d:
            self.out_entry.delete(0, tk.END)
            self.out_entry.insert(0, d)

    def _items(self):
        return ([self.ref] if self.ref else []) + self.images

    def _is_ref(self, it):
        return it is not None and it is self.ref

    def _ppm(self):
        try:
            v = self.px_per_um.get()
        except tk.TclError:
            return 0.0
        return v if v > 0 else 0.0

    # --------------------------
    # Loading
    # --------------------------
    def load_reference(self):
        p = filedialog.askopenfilename(filetypes=IMAGE_TYPES)
        if not p:
            return
        img = read_image(p)
        if img is None:
            messagebox.showerror("Error", f"Could not read {os.path.basename(p)}")
            return
        it = Item(p, img)
        y1, y2, found = detect_gap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        it.polys = [{"name": "ROI 1", "type": "include",
                     "points": [[0, y1], [it.w, y1], [it.w, y2], [0, y2]], "visible": True}]
        self.ref = it
        self.ref_entry.delete(0, tk.END)
        self.ref_entry.insert(0, p)
        self._propagate(False)
        self._show(it)
        self.set_status(f"Reference loaded; scratch gap detected at rows {y1}–{y2}." if found
                        else "Reference loaded; no scratch gap detected, ROI set to the full image.")

    def load_images(self):
        paths = filedialog.askopenfilenames(filetypes=IMAGE_TYPES)
        if not paths:
            return
        items, failed = [], []
        for p in paths:
            img = read_image(p)
            if img is None:
                failed.append(os.path.basename(p))
                continue
            it = Item(p, img)
            it.polys = self._ref_rois_for(it)
            items.append(it)
        if failed:
            messagebox.showwarning("Some images were skipped", "Could not read:\n" + "\n".join(failed))
        if not items:
            return
        self.images = items
        self.img_entry.delete(0, tk.END)
        self.img_entry.insert(0, ";".join(it.path for it in items))
        self.tree.delete(*self.tree.get_children())
        self._show(self.current if self._is_ref(self.current) else items[0])
        self.set_status(f"{len(items)} image{'s' if len(items) != 1 else ''} ready.")

    # --------------------------
    # ROI polygon sets
    # --------------------------
    def _ref_rois_for(self, it):
        """The reference polygon set fitted to an image (pins are clamped to its size)."""
        if not self.ref:
            return full_roi(it.w, it.h)
        rois = []
        for q in self.ref.polys:
            pts = [[min(it.w, p[0]), min(it.h, p[1])] for p in q["points"]]
            if polygon_area(pts) > 0 and not self_intersects(pts):
                rois.append({"name": q["name"], "type": q["type"], "points": pts, "visible": True})
        return rois if any(q["type"] == "include" for q in rois) else full_roi(it.w, it.h)

    def _propagate(self, force):
        for it in self.images:
            if it.custom and not force:
                continue
            rois = self._ref_rois_for(it)
            if geometry_key(rois) != geometry_key(it.polys):
                it.polys = rois
                it.sel = min(it.sel, len(rois) - 1)
                it.undo, it.redo = [], []
                self._mark_stale(it)
            else:
                for q, r in zip(it.polys, rois):
                    q["name"] = r["name"]
            it.custom = False

    def _mark_stale(self, it):
        if it.result and not it.stale:
            it.stale = True
            if self.tree.exists(str(id(it))):
                self.tree.item(str(id(it)), tags=('stale',))

    @staticmethod
    def _snapshot(it):
        return copy.deepcopy(it.polys), it.sel, it.custom

    def _before_edit(self):
        it = self.current
        if not it:
            return
        it.undo.append(self._snapshot(it))
        del it.undo[:-UNDO_LIMIT]
        it.redo = []

    def _changed(self, geometry=True):
        """Call after the polygon set of the current image changed."""
        it = self.current
        if self._is_ref(it):
            self._propagate(False)
        elif geometry:
            it.custom = True
            self._mark_stale(it)
        self.editor.draw()
        self._refresh()

    def _edited(self, final):
        if final:
            self._changed(True)
        else:
            self._update_readout()

    def _step_history(self, src, dst):
        it = self.current
        if not it or not getattr(it, src):
            return
        getattr(it, dst).append(self._snapshot(it))
        before = geometry_key(it.polys)
        it.polys, it.sel, custom = getattr(it, src).pop()
        changed = geometry_key(it.polys) != before
        self.editor.pin = -1
        if self._is_ref(it):
            self._propagate(False)
        else:
            it.custom = custom or geometry_key(it.polys) != geometry_key(self._ref_rois_for(it))
            if changed:
                self._mark_stale(it)
        self.editor.draw()
        self._refresh()

    def undo(self):
        self._step_history('undo', 'redo')

    def redo(self):
        self._step_history('redo', 'undo')

    def _include_count(self, it):
        return sum(1 for q in it.polys if q["type"] == "include")

    def add_pin(self):
        if self.current and self.editor.insert_pin() >= 0:
            self._changed(True)

    def remove_pin(self):
        if self.current:
            self.editor.remove_pin()

    def add_polygon(self, kind):
        it = self.current
        if not it:
            return
        if len(it.polys) >= MAX_POLYGONS:
            self.set_status(f"An image can have at most {MAX_POLYGONS} polygons.")
            return
        self._before_edit()
        # A box around the image centre, shifted a little each time so new polygons do not stack exactly.
        k = 0.375 + (len(it.polys) % 6) * 0.03
        x0, y0 = int(round(it.w * k)), int(round(it.h * k))
        x1, y1 = int(round(it.w * (k + 0.25))), int(round(it.h * (k + 0.25)))
        q = {"name": next_name(it.polys, kind), "type": kind,
             "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "visible": True}
        it.polys.append(q)
        it.sel = len(it.polys) - 1
        self.editor.pin = -1
        self._changed(True)
        self.set_status(f"{q['name']} added: the area inside it is left out of the analysis. Drag its pins into place."
                        if kind == "exclude" else f"{q['name']} added. Drag its pins into place.")

    def _last_include(self, it, q):
        if q["type"] == "include" and self._include_count(it) == 1:
            self.set_status("At least one included ROI must remain.")
            return True
        return False

    def delete_polygon(self):
        it = self.current
        if not it or self._last_include(it, it.polys[it.sel]):
            return
        self._before_edit()
        q = it.polys.pop(it.sel)
        it.sel = max(0, min(it.sel, len(it.polys) - 1))
        self.editor.pin = -1
        self._changed(True)
        self.set_status(f"{q['name']} deleted.")

    def switch_polygon_type(self):
        it = self.current
        if not it:
            return
        q = it.polys[it.sel]
        if self._last_include(it, q):
            return
        self._before_edit()
        kind = "exclude" if q["type"] == "include" else "include"
        # Default names follow the type; a name the user chose is kept.
        if re.fullmatch(r"(ROI|Exclusion) \d+", q["name"]):
            q["name"] = next_name([p for p in it.polys if p is not q], kind)
        q["type"] = kind
        self._changed(True)
        self.set_status(f"{q['name']} is now excluded from the analysis." if kind == "exclude"
                        else f"{q['name']} is now included in the analysis.")

    def rename_polygon(self):
        it = self.current
        if not it:
            return
        q = it.polys[it.sel]
        name = simpledialog.askstring("Rename polygon", "Name:", initialvalue=q["name"], parent=self.master)
        name = (name or "").strip()[:40]
        if not name or name == q["name"]:
            return
        self._before_edit()
        q["name"] = name
        self._changed(False)

    def toggle_visible(self):
        it = self.current
        if not it:
            return
        q = it.polys[it.sel]
        q["visible"] = not q.get("visible", True)
        self.editor.draw()
        self._refresh()
        self.set_status(f"The outline of {q['name']} is hidden (it still counts in the analysis)."
                        if not q["visible"] else f"The outline of {q['name']} is shown.")

    def auto_detect(self):
        it = self.ref
        if not it:
            return
        self._show(it, fit=False)
        y1, y2, found = detect_gap(cv2.cvtColor(it.img, cv2.COLOR_BGR2GRAY))
        self._before_edit()
        target = it.polys[it.sel] if it.polys[it.sel]["type"] == "include" else \
            next(q for q in it.polys if q["type"] == "include")
        target["points"] = [[0, y1], [it.w, y1], [it.w, y2], [0, y2]]
        it.sel = it.polys.index(target)
        self.editor.pin = -1
        self._changed(True)
        self.set_status("Scratch gap detected." if found else "No scratch gap detected; ROI set to the full image.")

    def use_reference_roi(self):
        it = self.current
        if not it or self._is_ref(it) or not self.ref:
            return
        self._before_edit()
        it.polys = self._ref_rois_for(it)
        it.sel = 0
        it.custom = False
        self._mark_stale(it)
        self.editor.pin = -1
        self.editor.draw()
        self._refresh()
        self.set_status(f"{it.name} uses the reference ROI again.")

    def apply_reference_to_all(self):
        if not self.ref or not self.images:
            return
        self._propagate(True)
        self.editor.draw()
        self._refresh()
        self.set_status("Reference ROI copied to every image.")

    def save_roi(self):
        it = self.current
        if not it:
            return
        p = filedialog.asksaveasfilename(defaultextension=".pnoa", filetypes=PNOA_TYPES,
                                         initialfile=os.path.splitext(it.name)[0] + ".pnoa")
        if not p:
            return
        try:
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(to_pnoa(it.name, it.w, it.h, it.polys))
        except OSError as e:
            messagebox.showerror("ROI not saved", str(e))
            return
        self.set_status(f"ROI saved as {os.path.basename(p)} ({len(it.polys)} polygon"
                        f"{'s' if len(it.polys) != 1 else ''}).")

    def load_roi(self):
        it = self.current
        if not it:
            return
        p = filedialog.askopenfilename(filetypes=PNOA_TYPES)
        if not p:
            return
        try:
            with open(p, "r", encoding="utf-8-sig") as f:
                polys = parse_pnoa(f.read(), it.w, it.h)
        except (OSError, UnicodeDecodeError, ValueError) as e:
            messagebox.showwarning("ROI not loaded", f"{os.path.basename(p)} was not loaded.\n\n{e}")
            self.set_status(f"{os.path.basename(p)} was not loaded. {e}")
            return
        self._before_edit()
        it.polys = polys
        it.sel = 0
        self.editor.pin = -1
        self._changed(True)
        self.set_status(f"{os.path.basename(p)} loaded: {len(polys)} polygon{'s' if len(polys) != 1 else ''}" +
                        (", copied to every image without its own ROI." if self._is_ref(it) else f" for {it.name}."))

    # --------------------------
    # Selection and refresh
    # --------------------------
    def _show(self, it, fit=True):
        changed = it is not self.current
        self.current = it
        if changed or fit:
            self.master.update_idletasks()
            self.editor.set_item(it, fit=True)
        self._refresh()

    def _select_item_index(self, i):
        items = self._items()
        if 0 <= i < len(items):
            self._show(items[i])

    def _select_polygon(self, i):
        it = self.current
        if it and 0 <= i < len(it.polys):
            it.sel = i
            self._refresh()

    def _roi_row_selected(self, _event):
        it = self.current
        sel = self.roi_tree.selection()
        if not it or not sel or self._filling:
            return
        i = int(sel[0])
        if i != it.sel and 0 <= i < len(it.polys):
            it.sel = i
            self.editor.pin = -1
            self.editor.draw()
            self._update_readout()
            self._update_buttons()

    def _update_readout(self):
        it = self.current
        if not it:
            self.readout.set("")
            return
        q = it.polys[it.sel]
        per, area = polygon_perimeter(q["points"]), polygon_area(q["points"])
        text = f"{q['name']}: {len(q['points'])}/{MAX_PINS} pins | P:{per:.1f}px | A:{area:.0f}px²"
        ppm = self._ppm()
        if ppm:
            text += f"   P:{per / ppm:.1f}µm | A:{area / ppm ** 2:.0f}µm²"
        self.readout.set(text)

    def _update_buttons(self):
        it = self.current
        q = it.polys[it.sel] if it else None

        def enable(key, on):
            self.btn[key].config(state='normal' if on else 'disabled')

        enable('auto', self.ref is not None)
        enable('reset', it is not None and not self._is_ref(it) and self.ref is not None)
        enable('apply', self.ref is not None and bool(self.images))
        enable('addpin', q is not None and len(q["points"]) < MAX_PINS)
        enable('delpin', q is not None and len(q["points"]) > MIN_PINS)
        enable('addinc', it is not None and len(it.polys) < MAX_POLYGONS)
        enable('addexc', it is not None and len(it.polys) < MAX_POLYGONS)
        enable('save', it is not None)
        enable('load', it is not None)
        enable('undo', it is not None and bool(it.undo))
        enable('redo', it is not None and bool(it.redo))
        last = q is not None and q["type"] == "include" and self._include_count(it) == 1
        enable('type', q is not None and not last)
        enable('delete', q is not None and not last)
        enable('rename', q is not None)
        enable('hide', q is not None)

    _filling = False

    def _refresh(self):
        items = self._items()
        labels = []
        for it in items:
            if self._is_ref(it):
                labels.append(f"Reference: {it.name}")
            else:
                labels.append(f"Image {self.images.index(it) + 1}: {it.name}" + ("  [own ROI]" if it.custom else ""))
        self.item_box.config(values=labels)
        if self.current in items:
            self.item_box.current(items.index(self.current))
        else:
            self.item_box.set("")

        self._filling = True
        self.roi_tree.delete(*self.roi_tree.get_children())
        it = self.current
        if it:
            for i, q in enumerate(it.polys):
                kind = "Included" if q["type"] == "include" else "Excluded"
                name = q["name"] + ("" if q.get("visible", True) else " (hidden)")
                self.roi_tree.insert("", "end", iid=str(i), tags=(q["type"],),
                                     values=(kind, name, len(q["points"]), f"{polygon_area(q['points']):,.0f}"))
            self.roi_tree.selection_set(str(it.sel))
            inc = self._include_count(it)
            self.roi_totals.set(f"{inc} included, {len(it.polys) - inc} excluded "
                                f"({len(it.polys)} of {MAX_POLYGONS} polygons).\n"
                                "Analysed area = included polygons minus excluded polygons.")
        else:
            self.roi_totals.set("No image loaded.")
        self.master.update_idletasks()
        self._filling = False
        self._update_readout()
        self._update_buttons()

    # --------------------------
    # Run analysis
    # --------------------------
    def run_analysis(self):
        if not self.images:
            messagebox.showerror("Error", "No images loaded")
            return
        ppm = self._ppm()
        if ppm <= 0:
            messagebox.showerror("Error", "Pixels per µm must be positive")
            return

        self.tree.delete(*self.tree.get_children())
        thickness = self.overlay_thickness.get()
        top_hat = self.top_hat.get() | 1

        for n, it in enumerate(self.images):
            self.set_status(f"Analysing {it.name} ({n + 1} of {len(self.images)})…")
            self.master.update_idletasks()
            img = it.img
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lengths_px, sk, net, excluded = analyse_image(
                img, it.polys, top_hat=top_hat, otsu_off=self.otsu_off.get(),
                manual_thresh=self.manual_thresh.get(), min_area=self.min_area.get(),
                min_length=self.min_length.get())
            lengths_um = [lp / ppm for lp in lengths_px]

            mode = self.overlay_mode.get()
            if mode == "Color":
                overlay = img.copy()
            elif mode == "Grayscale":
                overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                _, b2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                overlay = cv2.cvtColor(b2, cv2.COLOR_GRAY2BGR)
            if thickness > 1:
                kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
                sk = cv2.dilate(sk, kern)
            overlay[sk > 0] = self.overlay_color

            r = {
                'file': it.name, 'num': len(lengths_px),
                'tot_px': sum(lengths_px), 'tot_um': sum(lengths_um),
                'max_px': max(lengths_px) if lengths_px else 0,
                'max_um': max(lengths_um) if lengths_um else 0.0,
                'avg_px': float(np.mean(lengths_px)) if lengths_px else 0.0,
                'avg_um': float(np.mean(lengths_um)) if lengths_um else 0.0,
                'med_px': float(np.median(lengths_px)) if lengths_px else 0.0,
                'med_um': float(np.median(lengths_um)) if lengths_um else 0.0,
                'roi_area_px2': int(net), 'roi_area_um2': float(net / ppm ** 2),
                'excluded_area_px2': int(excluded), 'excluded_area_um2': float(excluded / ppm ** 2),
                'overlay': overlay,
                # The polygons as analysed, so the exported .pnoa always matches the numbers.
                'pnoa': to_pnoa(it.name, it.w, it.h, it.polys),
            }
            it.result = r
            it.stale = False
            self.tree.insert("", "end", iid=str(id(it)), values=(
                r['file'], r['num'],
                r['tot_px'], f"{r['tot_um']:.2f}",
                r['max_px'], f"{r['max_um']:.2f}",
                f"{r['avg_px']:.1f}", f"{r['avg_um']:.2f}",
                f"{r['med_px']:.1f}", f"{r['med_um']:.2f}",
                r['roi_area_px2'], f"{r['roi_area_um2']:.0f}",
                r['excluded_area_px2'], f"{r['excluded_area_um2']:.0f}"
            ))

        self.set_status(f"Analysis complete: {len(self.images)} image{'s' if len(self.images) != 1 else ''}.")
        messagebox.showinfo("Done", f"Processed {len(self.images)} images")

    # --------------------------
    # Export results (CSV + Excel + overlay images + ROI files)
    # --------------------------
    def export(self):
        done = [it for it in self.images if it.result]
        if not done:
            messagebox.showerror("Error", "No results to export")
            return
        out = self.out_entry.get()
        if not out:
            messagebox.showerror("Error", "No output folder set")
            return
        if any(it.stale for it in done) and not messagebox.askyesno(
                "ROI changed since the analysis",
                "The ROI of at least one image changed after the analysis (grey rows).\n"
                "The export contains the results and ROI files of the last analysis.\n\nExport anyway?"):
            return
        os.makedirs(out, exist_ok=True)
        results = [it.result for it in done]
        fields = [c for c in self.COLS]

        with open(os.path.join(out, "neurite_results.csv"), 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in results:
                writer.writerow({k: r.get(k, "") for k in fields})

        try:
            pd.DataFrame([{k: r[k] for k in fields} for r in results]).to_excel(
                os.path.join(out, "neurite_results.xlsx"), index=False)
        except Exception as e:
            # not fatal; warn user but continue saving CSV and overlays
            messagebox.showwarning("Excel export failed", f"Could not write Excel file: {e}")

        for r in results:
            img = r['overlay'].copy()
            if self.add_scalebar.get():
                ppm = self._ppm()
                length_px = int(self.scalebar_length_um.get() * ppm)
                h, w = img.shape[:2]
                m = 10
                pos = self.scalebar_position.get()
                if pos == "Bottom Right":
                    x1, y1 = w - m - length_px, h - m
                elif pos == "Bottom Left":
                    x1, y1 = m, h - m
                elif pos == "Top Right":
                    x1, y1 = w - m - length_px, m + 10
                else:
                    x1, y1 = m, m + 10
                cv2.line(img, (x1, y1), (x1 + length_px, y1), self.scalebar_color, thickness=5)
                cv2.putText(img, self.scalebar_label.get(),
                            (x1, y1 - 10 if "Bottom" in pos else y1 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.scalebar_color, 2,
                            lineType=cv2.LINE_AA)

            outname = os.path.join(out, f"overlay_{r['file']}")
            if os.path.splitext(outname)[1] == "":
                outname += ".png"
            write_image(outname, img)

            stem = os.path.splitext(r['file'])[0]
            with open(os.path.join(out, f"roi_{stem}.pnoa"), "w", encoding="utf-8", newline="\n") as f:
                f.write(r['pnoa'])

        messagebox.showinfo("Exported", f"Saved CSV, overlays and ROI files to {out}")


def _selftest(root):
    """Used by the standalone build (--selftest): checks that the packaged app starts,
    analyses an image and can write its export formats, then exits with 0 or 1."""
    import tempfile
    import traceback
    log = os.environ.get("NOA_SELFTEST_LOG")
    try:
        root.update()
        img = np.full((200, 300, 3), 200, dtype=np.uint8)
        cv2.line(img, (20, 100), (280, 100), (20, 20, 20), 5)
        polys = [{"name": "ROI 1", "type": "include", "points": [[0, 0], [300, 0], [300, 200], [0, 200]]},
                 {"name": "Exclusion 1", "type": "exclude", "points": [[200, 0], [300, 0], [300, 200], [200, 200]]}]
        lengths, sk, net, excluded = analyse_image(img, polys, manual_thresh=100)
        assert lengths and net == 40000 and excluded > 0, (lengths, net, excluded)
        ImageTk.PhotoImage(Image.fromarray(sk))
        with tempfile.TemporaryDirectory() as tmp:
            write_image(os.path.join(tmp, "overlay.tif"), img)
            assert read_image(os.path.join(tmp, "overlay.tif")) is not None
            pd.DataFrame([{"num": len(lengths)}]).to_excel(os.path.join(tmp, "results.xlsx"), index=False)
        message, code = f"selftest ok: {len(lengths)} neurite(s), net {net}, excluded {excluded}", 0
    except Exception:
        message, code = traceback.format_exc(), 1
    if log:
        with open(log, "w", encoding="utf-8") as f:
            f.write(message + "\n")
    else:
        print(message)
    root.destroy()
    sys.exit(code)


# --------------------------
# Run application & optional config
# --------------------------
if __name__ == "__main__":
    root = tk.Tk()

    # Optionally load config.json (safe: wrap in try/except)
    cfg_path = "config.json"
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r") as f:
                config = json.load(f)
            if config.get("dark_mode"):
                try:
                    root.tk_setPalette(background="#2e2e2e", foreground="white",
                                       activeBackground="#3e3e3e", activeForeground="white")
                except Exception:
                    pass
        except Exception:
            # do not block startup on bad config
            pass

    app = NeuriteApp(root)
    if "--selftest" in sys.argv:
        _selftest(root)
    root.mainloop()
