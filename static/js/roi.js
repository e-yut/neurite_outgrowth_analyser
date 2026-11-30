// ROI polygon sets: geometry helpers and the .pnoa file format (shared with the desktop app).

export const MIN_PINS = 3;
export const MAX_PINS = 20;
export const MAX_POLYGONS = 20;
export const PNOA_VERSION = 1;

export function clonePolys(polys) {
  return polys.map((q) => Object.assign({}, q, { points: q.points.map((p) => p.slice()) }));
}

// Geometry and type only: what the analysis depends on.
export function geometryKey(polys) {
  return polys.map((q) => q.type + ':' + q.points.join(';')).join('|');
}

function orient(a, b, c) {
  return Math.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
}

function onSegment(a, b, c) {
  return Math.min(a[0], b[0]) <= c[0] && c[0] <= Math.max(a[0], b[0]) &&
    Math.min(a[1], b[1]) <= c[1] && c[1] <= Math.max(a[1], b[1]);
}

// True when the closed segments ab and cd share at least one point.
function segmentsTouch(a, b, c, d) {
  const o1 = orient(a, b, c);
  const o2 = orient(a, b, d);
  const o3 = orient(c, d, a);
  const o4 = orient(c, d, b);
  if (o1 !== o2 && o3 !== o4) return true;
  return (o1 === 0 && onSegment(a, b, c)) || (o2 === 0 && onSegment(a, b, d)) ||
    (o3 === 0 && onSegment(c, d, a)) || (o4 === 0 && onSegment(c, d, b));
}

// A polygon is rejected when two pins coincide, an edge folds back on its neighbour,
// or two edges that are not neighbours touch or cross.
export function selfIntersects(pts) {
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    const c = pts[(i + 2) % n];
    if (a[0] === b[0] && a[1] === b[1]) return true;
    if (orient(a, b, c) === 0 && (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) < 0) return true;
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue; // neighbours across the closing edge
      if (segmentsTouch(a, b, pts[j], pts[(j + 1) % n])) return true;
    }
  }
  return false;
}

export function polygonArea(pts) {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    s += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
  }
  return Math.abs(s) / 2;
}

export function polygonPerimeter(pts) {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    s += Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
  }
  return s;
}

export function pointInPolygon(pts, p) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    if ((pts[i][1] > p[1]) !== (pts[j][1] > p[1]) &&
      p[0] < ((pts[j][0] - pts[i][0]) * (p[1] - pts[i][1])) / (pts[j][1] - pts[i][1]) + pts[i][0]) {
      inside = !inside;
    }
  }
  return inside;
}

// Index of the longest edge (edge i runs from pin i to pin i + 1).
export function longestEdge(pts) {
  let best = 0;
  let bestLen = -1;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    const len = Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
    if (len > bestLen) {
      bestLen = len;
      best = i;
    }
  }
  return best;
}

export function nextName(polys, type) {
  const base = type === 'exclude' ? 'Exclusion' : 'ROI';
  const used = new Set(polys.map((q) => q.name));
  for (let i = 1; ; i++) {
    if (!used.has(`${base} ${i}`)) return `${base} ${i}`;
  }
}

/* ---------- .pnoa files ---------- */

export function toPnoa(imageName, width, height, polys) {
  return JSON.stringify({
    format: 'pnoa',
    version: PNOA_VERSION,
    app: 'Neurite Outgrowth Analyser v6.8 (web)',
    image: { name: imageName, width, height },
    polygons: polys.map((q) => ({ name: q.name, type: q.type, points: q.points.map((p) => p.slice()) })),
  }, null, 2) + '\n';
}

// Parses and validates a .pnoa file for an image of the given size.
// Returns the polygon list or throws an Error with a message for the user.
export function parsePnoa(text, width, height) {
  let doc;
  try {
    doc = JSON.parse(text);
  } catch (e) {
    throw new Error('This is not a valid .pnoa file (it could not be read as JSON).');
  }
  if (!doc || doc.format !== 'pnoa' || !Array.isArray(doc.polygons)) {
    throw new Error('This is not a valid .pnoa file.');
  }
  if (!(doc.version >= 1) || doc.version > PNOA_VERSION) {
    throw new Error(`This .pnoa file uses format version ${doc.version}, which this app cannot read.`);
  }
  const iw = doc.image && doc.image.width;
  const ih = doc.image && doc.image.height;
  if (!Number.isInteger(iw) || !Number.isInteger(ih)) {
    throw new Error('This .pnoa file does not record the size of its source image.');
  }
  if (iw !== width || ih !== height) {
    throw new Error(`ROI not loaded: it was saved for a ${iw}×${ih} image, but this image is ${width}×${height}.`);
  }
  if (!doc.polygons.length || doc.polygons.length > MAX_POLYGONS) {
    throw new Error(`A .pnoa file must contain 1 to ${MAX_POLYGONS} polygons.`);
  }
  const polys = [];
  doc.polygons.forEach((q, i) => {
    const label = `Polygon ${i + 1}`;
    if (!q || (q.type !== 'include' && q.type !== 'exclude')) {
      throw new Error(`${label} must be of type "include" or "exclude".`);
    }
    if (!Array.isArray(q.points) || q.points.length < MIN_PINS || q.points.length > MAX_PINS) {
      throw new Error(`${label} must have ${MIN_PINS} to ${MAX_PINS} pins.`);
    }
    const points = q.points.map((p) => {
      if (!Array.isArray(p) || p.length !== 2 || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) {
        throw new Error(`${label} has an invalid pin.`);
      }
      const x = Math.round(p[0]);
      const y = Math.round(p[1]);
      if (x < 0 || y < 0 || x > width || y > height) throw new Error(`${label} has a pin outside the image.`);
      return [x, y];
    });
    if (selfIntersects(points)) throw new Error(`${label} crosses itself.`);
    const name = typeof q.name === 'string' && q.name.trim() ? q.name.trim().slice(0, 40) : '';
    polys.push({ name, type: q.type, points, visible: true });
  });
  if (!polys.some((q) => q.type === 'include')) {
    throw new Error('A .pnoa file must contain at least one include polygon.');
  }
  for (const q of polys) {
    if (!q.name) q.name = nextName(polys, q.type);
  }
  return polys;
}
