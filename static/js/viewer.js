// Image viewer with zoom/pan and an editable set of ROI polygons (3 to 20 pins each).

import { MIN_PINS, MAX_PINS, selfIntersects, pointInPolygon, longestEdge } from './roi.js';

const HANDLE = 6; // pin half-size in CSS pixels
const HIT = 12;
const GHOST = 4; // radius of the "add a pin here" marker in the middle of an edge
const GHOST_MIN_EDGE = 36; // edges shorter than this on screen get no marker

const COLORS = {
  include: { line: '#ffd60a', fill: 'rgba(255, 214, 10, 0.10)' },
  exclude: { line: '#ff453a', fill: 'rgba(255, 69, 58, 0.10)' },
};

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.source = null;
    this.w = 0;
    this.h = 0;
    this.polys = null; // [{ name, type, points, visible }], edited in place
    this.sel = -1; // index of the selected polygon
    this.pin = -1; // index of the active pin in the selected polygon
    this.editable = false;
    this.scale = 1;
    this.ox = 0;
    this.oy = 0;
    this.message = '';
    this.onBeforeEdit = null; // () => void, once before each change (undo snapshot)
    this.onEdit = null; // (done) => void, while dragging (done = false) and when a change is complete
    this.onSelect = null; // (index) => void
    this.onReject = null; // (message) => void
    this.drag = null;
    this._fitted = false;
    this._hatch = null;

    canvas.addEventListener('pointerdown', (e) => this._down(e));
    canvas.addEventListener('pointermove', (e) => this._move(e));
    canvas.addEventListener('pointerup', (e) => this._up(e));
    canvas.addEventListener('pointercancel', (e) => this._up(e));
    canvas.addEventListener('wheel', (e) => this._wheel(e), { passive: false });
    canvas.addEventListener('dblclick', () => this.fit());
    canvas.addEventListener('contextmenu', (e) => this._context(e));
    new ResizeObserver(() => this._resize()).observe(canvas.parentElement);
    this._resize();
  }

  // source: anything drawImage accepts (or null). Keeps the view when the size is unchanged.
  setSource(source, w, h, message) {
    const sameSize = this.source && source && this.w === w && this.h === h;
    this.source = source;
    this.message = message || '';
    if (source) {
      this.w = w;
      this.h = h;
      if (!sameSize || !this._fitted) this.fit();
    }
    this.draw();
  }

  setRois(polys, sel, editable) {
    if (polys !== this.polys || sel !== this.sel) this.pin = -1;
    this.polys = polys;
    this.sel = polys && sel >= 0 && sel < polys.length ? sel : -1;
    this.editable = !!editable;
    this.draw();
  }

  fit() {
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    if (!this.source || !cw || !ch) return;
    const pad = 16;
    this.scale = Math.min((cw - 2 * pad) / this.w, (ch - 2 * pad) / this.h);
    if (!(this.scale > 0)) this.scale = 1;
    this.ox = (cw - this.w * this.scale) / 2;
    this.oy = (ch - this.h * this.scale) / 2;
    this._fitted = true;
    this.draw();
  }

  zoomBy(factor, cx, cy) {
    if (!this.source) return;
    if (cx === undefined) {
      cx = this.canvas.clientWidth / 2;
      cy = this.canvas.clientHeight / 2;
    }
    const s = Math.max(0.02, Math.min(40, this.scale * factor));
    const ix = (cx - this.ox) / this.scale;
    const iy = (cy - this.oy) / this.scale;
    this.scale = s;
    this.ox = cx - ix * s;
    this.oy = cy - iy * s;
    this.draw();
  }

  /* ---------- pin editing ---------- */

  _selected() {
    const q = this.editable && this.polys && this.sel >= 0 ? this.polys[this.sel] : null;
    return q && q.visible !== false ? q : null; // a hidden polygon cannot be edited
  }

  _reject(message) {
    if (this.onReject) this.onReject(message);
  }

  // Inserts a pin in the middle of an edge (edge i runs from pin i to pin i + 1).
  // Returns the index of the new pin, or -1 when it could not be added.
  _insertPin(edge) {
    const q = this._selected();
    if (!q) return -1;
    if (q.points.length >= MAX_PINS) {
      this._reject(`A polygon can have at most ${MAX_PINS} pins.`);
      return -1;
    }
    const a = q.points[edge];
    const b = q.points[(edge + 1) % q.points.length];
    const next = q.points.slice();
    next.splice(edge + 1, 0, [Math.round((a[0] + b[0]) / 2), Math.round((a[1] + b[1]) / 2)]);
    if (selfIntersects(next)) {
      this._reject('That edge is too short for another pin.');
      return -1;
    }
    if (this.onBeforeEdit) this.onBeforeEdit();
    q.points = next;
    this.pin = edge + 1;
    return this.pin;
  }

  // Adds a pin on the longest edge of the selected polygon.
  addPin() {
    const q = this._selected();
    if (!q || this._insertPin(longestEdge(q.points)) < 0) return false;
    this.draw();
    if (this.onEdit) this.onEdit(true);
    return true;
  }

  // Removes the given pin (default: the active pin, else the last one).
  removePin(index) {
    const q = this._selected();
    if (!q) return false;
    if (q.points.length <= MIN_PINS) {
      this._reject(`A polygon needs at least ${MIN_PINS} pins.`);
      return false;
    }
    if (index === undefined) index = this.pin >= 0 && this.pin < q.points.length ? this.pin : q.points.length - 1;
    const next = q.points.slice();
    next.splice(index, 1);
    if (selfIntersects(next)) {
      this._reject('That pin cannot be removed: the polygon would cross itself.');
      return false;
    }
    if (this.onBeforeEdit) this.onBeforeEdit();
    q.points = next;
    this.pin = -1;
    this.draw();
    if (this.onEdit) this.onEdit(true);
    return true;
  }

  /* ---------- pointer handling ---------- */

  _resize() {
    const c = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const cw = c.clientWidth;
    const ch = c.clientHeight;
    if (!cw || !ch) return;
    c.width = Math.round(cw * dpr);
    c.height = Math.round(ch * dpr);
    if (this.source && !this.drag) this.fit();
    else this.draw();
  }

  _pos(e) {
    const r = this.canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  _toImage(p) {
    return [(p[0] - this.ox) / this.scale, (p[1] - this.oy) / this.scale];
  }

  _toScreen(p) {
    return [p[0] * this.scale + this.ox, p[1] * this.scale + this.oy];
  }

  _hitPin(p) {
    const q = this._selected();
    if (!q) return -1;
    let best = -1;
    let bestD = HIT;
    q.points.forEach((pt, i) => {
      const s = this._toScreen(pt);
      const d = Math.hypot(s[0] - p[0], s[1] - p[1]);
      if (d <= bestD) {
        bestD = d;
        best = i;
      }
    });
    return best;
  }

  // Screen positions of the edge midpoints that offer "add a pin here".
  _ghosts() {
    const q = this._selected();
    if (!q || q.points.length >= MAX_PINS) return [];
    const out = [];
    const pts = q.points.map((pt) => this._toScreen(pt));
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      if (Math.hypot(a[0] - b[0], a[1] - b[1]) >= GHOST_MIN_EDGE) {
        out.push({ edge: i, x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 });
      }
    }
    return out;
  }

  _hitGhost(p) {
    for (const g of this._ghosts()) {
      if (Math.hypot(g.x - p[0], g.y - p[1]) <= GHOST + 5) return g.edge;
    }
    return -1;
  }

  // Polygon under an image point: the selected one first, then the others from the top down.
  _hitPolygon(ip) {
    if (!this.editable || !this.polys) return -1;
    const q = this._selected();
    if (q && q.visible !== false && pointInPolygon(q.points, ip)) return this.sel;
    for (let i = this.polys.length - 1; i >= 0; i--) {
      if (i !== this.sel && this.polys[i].visible !== false && pointInPolygon(this.polys[i].points, ip)) return i;
    }
    return -1;
  }

  _capture(e) {
    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch (err) {
      /* capture is a convenience only */
    }
    e.preventDefault();
  }

  _down(e) {
    if (!this.source || e.button > 1) return;
    const p = this._pos(e);
    const left = e.button === 0 && !e.shiftKey;
    let hit;
    if (left && (hit = this._hitPin(p)) >= 0) {
      this.pin = hit;
      this.drag = { type: 'pin', pin: hit };
      this.draw();
    } else if (left && (hit = this._hitGhost(p)) >= 0) {
      const pin = this._insertPin(hit);
      // The pin exists from now on, so releasing without moving still counts as a change.
      if (pin >= 0) this.drag = { type: 'pin', pin, started: true, moved: true };
      this.draw();
      if (pin < 0) return;
    } else if (left && (hit = this._hitPolygon(this._toImage(p))) >= 0) {
      if (hit !== this.sel) {
        this.sel = hit;
        this.pin = -1;
        if (this.onSelect) this.onSelect(hit);
      }
      this.drag = { type: 'shape', start: this._toImage(p), orig: this.polys[hit].points.map((q) => q.slice()) };
      this.draw();
    } else {
      this.drag = { type: 'pan', start: p, ox: this.ox, oy: this.oy };
    }
    this._capture(e);
  }

  _move(e) {
    const p = this._pos(e);
    const d = this.drag;
    if (!d) {
      let c = 'default';
      if (this.source) {
        c = this._hitPin(p) >= 0 ? 'crosshair'
          : this._hitGhost(p) >= 0 ? 'copy'
            : this._hitPolygon(this._toImage(p)) >= 0 ? 'move' : 'grab';
      }
      this.canvas.style.cursor = c;
      return;
    }
    if (d.type === 'pan') {
      this.ox = d.ox + p[0] - d.start[0];
      this.oy = d.oy + p[1] - d.start[1];
      this.draw();
      return;
    }
    const q = this.polys[this.sel];
    const ip = this._toImage(p);
    if (d.type === 'pin') {
      const next = [
        Math.max(0, Math.min(this.w, Math.round(ip[0]))),
        Math.max(0, Math.min(this.h, Math.round(ip[1]))),
      ];
      const prev = q.points[d.pin];
      if (next[0] === prev[0] && next[1] === prev[1]) return;
      const pts = q.points.slice();
      pts[d.pin] = next;
      if (selfIntersects(pts)) return; // the pin stays where it was
      if (!d.started && this.onBeforeEdit) this.onBeforeEdit();
      d.started = true;
      q.points = pts;
    } else {
      // Rigid move: clamp the offset so every pin stays inside the image.
      let dx = Math.round(ip[0] - d.start[0]);
      let dy = Math.round(ip[1] - d.start[1]);
      for (const o of d.orig) {
        dx = Math.max(-o[0], Math.min(this.w - o[0], dx));
        dy = Math.max(-o[1], Math.min(this.h - o[1], dy));
      }
      if (!d.started) {
        if (!dx && !dy) return;
        if (this.onBeforeEdit) this.onBeforeEdit();
        d.started = true;
      }
      q.points = d.orig.map((o) => [o[0] + dx, o[1] + dy]);
    }
    d.moved = true;
    this.draw();
    if (this.onEdit) this.onEdit(false);
  }

  _up(e) {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
    if (d.moved && d.type !== 'pan' && this.onEdit) this.onEdit(true);
  }

  _context(e) {
    if (!this.source || !this.editable) return;
    e.preventDefault();
    const hit = this._hitPin(this._pos(e));
    if (hit >= 0) this.removePin(hit);
  }

  _wheel(e) {
    if (!this.source) return;
    e.preventDefault();
    const p = this._pos(e);
    this.zoomBy(Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)), p[0], p[1]);
  }

  /* ---------- drawing ---------- */

  _hatchPattern() {
    if (!this._hatch) {
      const t = document.createElement('canvas');
      t.width = 8;
      t.height = 8;
      const g = t.getContext('2d');
      g.strokeStyle = 'rgba(255, 69, 58, 0.55)';
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(-2, 2);
      g.lineTo(2, -2);
      g.moveTo(0, 8);
      g.lineTo(8, 0);
      g.moveTo(6, 10);
      g.lineTo(10, 6);
      g.stroke();
      this._hatch = this.ctx.createPattern(t, 'repeat');
    }
    return this._hatch;
  }

  _drawPolygon(q, selected) {
    const ctx = this.ctx;
    const col = COLORS[q.type] || COLORS.include;
    const pts = q.points.map((pt) => this._toScreen(pt));
    ctx.beginPath();
    pts.forEach((s, i) => (i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1])));
    ctx.closePath();
    if (this.editable) {
      ctx.fillStyle = col.fill;
      ctx.fill();
      if (q.type === 'exclude') {
        ctx.fillStyle = this._hatchPattern();
        ctx.fill();
      }
    }
    ctx.lineWidth = selected ? 2.5 : 1.5;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.65)';
    ctx.setLineDash([]);
    ctx.stroke();
    ctx.strokeStyle = col.line;
    ctx.setLineDash(this.editable ? [] : [6, 5]);
    ctx.stroke();
    ctx.setLineDash([]);
    if (!this.editable) return;

    if (q.name) {
      ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      const x = pts[0][0] + 10;
      const y = pts[0][1] - 8;
      ctx.lineWidth = 3;
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.75)';
      ctx.strokeText(q.name, x, y);
      ctx.fillStyle = col.line;
      ctx.fillText(q.name, x, y);
    }
    if (!selected) return;

    for (const g of this._ghosts()) {
      ctx.beginPath();
      ctx.arc(g.x, g.y, GHOST, 0, 2 * Math.PI);
      ctx.fillStyle = 'rgba(0, 0, 0, 0.45)';
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = col.line;
      ctx.stroke();
    }
    pts.forEach((s, i) => {
      ctx.fillStyle = i === this.pin ? '#ffffff' : col.line;
      ctx.strokeStyle = '#111';
      ctx.lineWidth = 1.5;
      ctx.fillRect(s[0] - HANDLE, s[1] - HANDLE, 2 * HANDLE, 2 * HANDLE);
      ctx.strokeRect(s[0] - HANDLE, s[1] - HANDLE, 2 * HANDLE, 2 * HANDLE);
    });
  }

  draw() {
    const c = this.canvas;
    const ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cw = c.clientWidth;
    const ch = c.clientHeight;

    if (this.source) {
      ctx.imageSmoothingEnabled = this.scale < 1;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(this.source, this.ox, this.oy, this.w * this.scale, this.h * this.scale);
    }

    if (this.source && this.polys) {
      this.polys.forEach((q, i) => {
        if (q.visible !== false && i !== this.sel) this._drawPolygon(q, false);
      });
      const q = this.sel >= 0 ? this.polys[this.sel] : null;
      if (q && q.visible !== false) this._drawPolygon(q, this.editable);
    }

    if (this.message) {
      ctx.font = '15px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const tw = ctx.measureText(this.message).width + 28;
      ctx.fillStyle = 'rgba(15, 20, 28, 0.82)';
      ctx.fillRect((cw - tw) / 2, ch / 2 - 20, tw, 40);
      ctx.fillStyle = '#e8edf3';
      ctx.fillText(this.message, cw / 2, ch / 2);
    }
  }
}
