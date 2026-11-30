// Neurite Outgrowth Analyser - web edition: user interface.
import { Viewer } from './viewer.js';
import { COLUMNS, cellText, readoutText } from './format.js';
import { buildZip, download, drawScaleBar, fileStem } from './exporter.js';
import {
  MIN_PINS, MAX_PINS, MAX_POLYGONS, clonePolys, geometryKey, polygonArea, polygonPerimeter,
  nextName, toPnoa, parsePnoa,
} from './roi.js';

const Pipeline = globalThis.NeuritePipeline; // pure helpers (statistics)
const STORE_KEY = 'neurite-outgrowth-web-v1';
const LAYOUT_KEY = 'neurite-outgrowth-layout';
const UNDO_LIMIT = 100;
const DEMO = ['demo_image_0h_post-scratch.tif', 'demo_image_120h_post-scratch.tif'];

const DEFAULTS = {
  topHat: 15,
  otsuOffset: 0,
  manualThresh: 100,
  minArea: 150,
  minLength: 50,
  ppm: 0.287,
  mode: 'Color',
  color: '#ff0000',
  thickness: 3,
  sbOn: false,
  sbLength: 1000,
  sbPosition: 'Bottom Right',
  sbLabel: '1000 µm',
  sbColor: '#ffffff',
};

const SLIDERS = [
  { key: 'topHat', label: 'Top-hat size', min: 3, max: 51, step: 2, hint: 'Structuring element for top-hat (odd).',
    tip: 'Size of the square structuring element for the top-hat filter that enhances thin, bright structures (odd, 3\u201351, default 15)' },
  { key: 'otsuOffset', label: 'Otsu offset', min: -50, max: 50, step: 1, hint: 'Adjust Otsu threshold.',
    tip: 'Shifts the automatic Otsu threshold up or down (\u221250\u202650, default 0). Only used when the manual threshold is 0' },
  { key: 'manualThresh', label: 'Manual thresh (0 = auto)', min: 0, max: 255, step: 1, hint: '0 uses Otsu + offset.',
    tip: 'Fixed binary threshold (1\u2013255). Set to 0 to use the automatic Otsu threshold plus the offset instead (default 100)' },
  { key: 'minArea', label: 'Min area (px)', min: 0, max: 5000, step: 10, hint: 'Discard small components.',
    tip: 'Connected components smaller than this many pixels are discarded as noise (default 150)' },
  { key: 'minLength', label: 'Min length (px)', min: 0, max: 200, step: 1, hint: 'Discard short skeletons.',
    tip: 'Skeleton traces shorter than this many pixels are discarded (default 50)' },
];
const DETECTION_KEYS = ['topHat', 'otsuOffset', 'manualThresh', 'minArea', 'minLength'];

const $ = (id) => document.getElementById(id);

const state = {
  params: loadParams(),
  ref: null,
  images: [],
  sel: null, // item id
  tab: 'roi',
  preview: null, // { key, canvas, info }
  busy: false,
};

/* ---------- worker RPC ---------- */

const worker = new Worker(new URL('./worker.js', import.meta.url));
const pending = new Map();
let seq = 0;
worker.onmessage = (ev) => {
  const { seq: s, ok, result, error } = ev.data;
  const p = pending.get(s);
  if (!p) return;
  pending.delete(s);
  if (ok) p.resolve(result);
  else p.reject(new Error(error));
};
worker.onerror = (ev) => {
  setStatus('Image engine failed to load: ' + (ev.message || 'unknown error'), 'error');
  for (const p of pending.values()) p.reject(new Error('Worker error'));
  pending.clear();
};
function call(op, args, transfer) {
  return new Promise((resolve, reject) => {
    const s = ++seq;
    pending.set(s, { resolve, reject });
    worker.postMessage({ seq: s, op, args }, transfer || []);
  });
}

/* ---------- parameters ---------- */

function loadParams() {
  const p = Object.assign({}, DEFAULTS);
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY) || '{}');
    for (const k of Object.keys(DEFAULTS)) {
      if (typeof saved[k] === typeof DEFAULTS[k]) p[k] = saved[k];
    }
  } catch (e) { /* storage unavailable or corrupt: use defaults */ }
  return p;
}

function saveParams() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(state.params));
  } catch (e) { /* ignore */ }
}

function detectionParams() {
  const p = state.params;
  return {
    topHat: p.topHat,
    otsuOffset: p.otsuOffset,
    manualThresh: p.manualThresh,
    minArea: p.minArea,
    minLength: p.minLength,
  };
}

function overlayParams() {
  const p = state.params;
  const hex = /^#[0-9a-f]{6}$/i.test(p.color) ? p.color : DEFAULTS.color;
  return {
    mode: p.mode,
    thickness: p.thickness,
    color: [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)),
  };
}

function scaleBar() {
  const p = state.params;
  return { on: p.sbOn, lengthUm: p.sbLength, position: p.sbPosition, label: p.sbLabel, color: p.sbColor };
}

function clampNum(v, min, max, step) {
  if (!Number.isFinite(v)) return null;
  v = Math.max(min, Math.min(max, v));
  return min + Math.round((v - min) / step) * step;
}

function buildParamControls() {
  const host = $('sliders');
  for (const s of SLIDERS) {
    const row = document.createElement('div');
    row.className = 'param';
    row.title = s.tip;
    row.innerHTML =
      `<label for="r-${s.key}">${s.label}</label>` +
      `<div class="pair"><input type="range" id="r-${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" title="${s.tip}">` +
      `<input type="number" id="n-${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" aria-label="${s.label}" title="${s.tip}"></div>` +
      `<small>${s.hint}</small>`;
    host.appendChild(row);
    const range = $('r-' + s.key);
    const num = $('n-' + s.key);
    const apply = (raw, commit) => {
      const v = clampNum(Number(raw), s.min, s.max, s.step);
      if (v === null) return;
      range.value = v;
      if (commit || Number(num.value) !== v) num.value = v;
      setParam(s.key, v);
    };
    range.addEventListener('input', () => apply(range.value, true));
    num.addEventListener('change', () => apply(num.value, true));
  }

  const bind = (id, key, read, ev) => {
    $(id).addEventListener(ev || 'change', () => {
      const v = read($(id));
      if (v !== null) setParam(key, v);
    });
  };
  bind('ppm', 'ppm', (el) => (Number(el.value) > 0 ? Number(el.value) : null));
  bind('mode', 'mode', (el) => el.value);
  bind('color', 'color', (el) => el.value, 'input');
  bind('thickness', 'thickness', (el) => clampNum(Number(el.value), 1, 10, 1), 'input');
  bind('sbOn', 'sbOn', (el) => el.checked);
  bind('sbPosition', 'sbPosition', (el) => el.value);
  bind('sbLabel', 'sbLabel', (el) => el.value, 'input');
  bind('sbColor', 'sbColor', (el) => el.value, 'input');
  $('sbLength').addEventListener('change', () => {
    const v = Number($('sbLength').value);
    if (!(v > 0)) return;
    // Keep the label in step with the length unless the user wrote their own label.
    if (state.params.sbLabel === `${state.params.sbLength} µm`) {
      state.params.sbLabel = `${v} µm`;
      $('sbLabel').value = state.params.sbLabel;
    }
    setParam('sbLength', v);
  });
}

function showParams() {
  const p = state.params;
  for (const s of SLIDERS) {
    $('r-' + s.key).value = p[s.key];
    $('n-' + s.key).value = p[s.key];
  }
  $('ppm').value = p.ppm;
  $('mode').value = p.mode;
  $('color').value = p.color;
  $('thickness').value = p.thickness;
  $('thicknessVal').textContent = p.thickness;
  $('sbOn').checked = p.sbOn;
  $('sbLength').value = p.sbLength;
  $('sbPosition').value = p.sbPosition;
  $('sbLabel').value = p.sbLabel;
  $('sbColor').value = p.sbColor;
}

function setParam(key, value) {
  if (state.params[key] === value) return;
  state.params[key] = value;
  saveParams();
  $('thicknessVal').textContent = state.params.thickness;
  if (DETECTION_KEYS.includes(key) || key === 'ppm') {
    markStale();
    if (key !== 'ppm') schedulePreview();
    updateReadout();
    renderRoiList();
  } else if (key === 'mode' || key === 'color' || key === 'thickness') {
    scheduleRepaint();
  } else {
    refreshView();
  }
}

/* ---------- loading images ---------- */

let nextId = 1;

function isTiff(file) {
  return /\.tiff?$/i.test(file.name) || file.type === 'image/tiff';
}

async function loadFile(file) {
  const id = 'img' + nextId++;
  let width;
  let height;
  let imageData;
  if (isTiff(file)) {
    const buffer = await file.arrayBuffer();
    const r = await call('decodeTiff', { id, buffer }, [buffer]);
    width = r.width;
    height = r.height;
    imageData = new ImageData(r.rgba, width, height);
  } else {
    const bmp = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    width = bmp.width;
    height = bmp.height;
    const tmp = document.createElement('canvas');
    tmp.width = width;
    tmp.height = height;
    const tctx = tmp.getContext('2d', { willReadFrequently: true });
    tctx.drawImage(bmp, 0, 0);
    bmp.close();
    imageData = tctx.getImageData(0, 0, width, height);
    const copy = new Uint8Array(imageData.data); // the worker keeps this copy
    await call('store', { id, width, height, rgba: copy }, [copy.buffer]);
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  canvas.getContext('2d').putImageData(imageData, 0, 0);
  return {
    id, name: file.name, width, height, canvas,
    rois: null, // [{ name, type: 'include' | 'exclude', points, visible }]
    selRoi: 0,
    undo: [],
    redo: [],
    custom: false, result: null, overlay: null, stale: false,
  };
}

/* ---------- ROI polygon sets ---------- */

function fullRoi(it) {
  return [{
    name: 'ROI 1',
    type: 'include',
    points: [[0, 0], [it.width, 0], [it.width, it.height], [0, it.height]],
    visible: true,
  }];
}

// The reference polygon set, fitted to an image (pins are clamped to its size).
function refRoisFor(it) {
  if (!state.ref) return fullRoi(it);
  const rois = state.ref.rois
    .map((q) => ({
      name: q.name,
      type: q.type,
      points: q.points.map((p) => [Math.min(it.width, p[0]), Math.min(it.height, p[1])]),
      visible: true,
    }))
    .filter((q) => polygonArea(q.points) > 0); // collapsed by clamping on a smaller image
  return rois.some((q) => q.type === 'include') ? rois : fullRoi(it);
}

function propagateRefRoi(force) {
  for (const it of state.images) {
    if (!force && it.custom) continue;
    const rois = refRoisFor(it);
    if (geometryKey(rois) !== geometryKey(it.rois)) {
      it.rois = rois;
      it.selRoi = Math.min(it.selRoi, rois.length - 1);
      it.undo = [];
      it.redo = [];
      if (it.result) it.stale = true;
    } else {
      rois.forEach((q, i) => { it.rois[i].name = q.name; });
    }
    it.custom = false;
  }
}

function snapshot(it) {
  return { rois: clonePolys(it.rois), selRoi: it.selRoi, custom: it.custom };
}

function pushUndo(it) {
  it.undo.push(snapshot(it));
  if (it.undo.length > UNDO_LIMIT) it.undo.shift();
  it.redo = [];
}

// Call after the polygon set of an image changed. geometry: false for a rename only.
function roiChanged(it, geometry) {
  if (isRef(it)) {
    propagateRefRoi(false);
  } else if (geometry) {
    it.custom = true;
    if (it.result) it.stale = true;
  }
  renderAll();
  if (geometry) schedulePreview();
}

function stepHistory(from, to) {
  const it = selected();
  if (!it || state.busy || state.tab !== 'roi' || !it[from].length) return;
  it[to].push(snapshot(it));
  const s = it[from].pop();
  const before = geometryKey(it.rois);
  it.rois = s.rois;
  it.selRoi = s.selRoi;
  const changed = geometryKey(it.rois) !== before;
  if (isRef(it)) {
    propagateRefRoi(false);
  } else {
    it.custom = s.custom || geometryKey(it.rois) !== geometryKey(refRoisFor(it));
    if (changed && it.result) it.stale = true;
  }
  renderAll();
}

function includeCount(it) {
  return it.rois.filter((q) => q.type === 'include').length;
}

function addPolygon(type) {
  const it = selected();
  if (!it || state.busy || state.tab !== 'roi') return;
  if (it.rois.length >= MAX_POLYGONS) {
    setStatus(`An image can have at most ${MAX_POLYGONS} polygons.`, 'error');
    return;
  }
  pushUndo(it);
  // A box around the image centre, shifted a little each time so new polygons do not stack exactly.
  const k = 0.375 + (it.rois.length % 6) * 0.03;
  const x0 = Math.round(it.width * k);
  const y0 = Math.round(it.height * k);
  const x1 = Math.round(it.width * (k + 0.25));
  const y1 = Math.round(it.height * (k + 0.25));
  const q = { name: nextName(it.rois, type), type, points: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], visible: true };
  it.rois = it.rois.concat([q]);
  it.selRoi = it.rois.length - 1;
  roiChanged(it, true);
  setStatus(type === 'exclude'
    ? `${q.name} added: the area inside it is left out of the analysis. Drag its pins into place.`
    : `${q.name} added. Drag its pins into place.`);
}

function deletePolygon(i) {
  const it = selected();
  if (!it || state.busy) return;
  const q = it.rois[i];
  if (q.type === 'include' && includeCount(it) === 1) {
    setStatus('At least one included ROI must remain.', 'error');
    return;
  }
  pushUndo(it);
  it.rois = it.rois.filter((_, j) => j !== i);
  if (it.selRoi > i || it.selRoi >= it.rois.length) it.selRoi = Math.max(0, it.selRoi - 1);
  roiChanged(it, true);
  setStatus(`${q.name} deleted.`);
}

function switchPolygonType(i) {
  const it = selected();
  if (!it || state.busy) return;
  const q = it.rois[i];
  if (q.type === 'include' && includeCount(it) === 1) {
    setStatus('At least one included ROI must remain.', 'error');
    return;
  }
  pushUndo(it);
  const type = q.type === 'include' ? 'exclude' : 'include';
  const rest = it.rois.filter((_, j) => j !== i);
  // Default names follow the type; a name the user chose is kept.
  const name = /^(ROI|Exclusion) \d+$/.test(q.name) ? nextName(rest, type) : q.name;
  it.rois = it.rois.map((p, j) => (j === i ? Object.assign({}, p, { type, name }) : p));
  roiChanged(it, true);
  setStatus(type === 'exclude' ? `${name} is now excluded from the analysis.` : `${name} is now included in the analysis.`);
}

function renamePolygon(i, raw) {
  const it = selected();
  const name = raw.trim().slice(0, 40);
  if (!it || !it.rois[i] || !name || name === it.rois[i].name) return false;
  pushUndo(it);
  it.rois[i].name = name;
  roiChanged(it, false);
  return true;
}

function selectPolygon(i) {
  const it = selected();
  if (!it || !it.rois[i]) return;
  it.selRoi = i;
  // Update in place: rebuilding the list here would swallow the double-click that renames.
  Array.from($('roiList').children).forEach((li, j) => li.classList.toggle('sel', j === i));
  if (state.tab !== 'overlay') viewer.setRois(it.rois, i, state.tab === 'roi');
  updateReadout();
  updateButtons();
}

function saveRoiFile() {
  const it = selected();
  if (!it) return;
  const name = fileStem(it.name) + '.pnoa';
  download(toPnoa(it.name, it.width, it.height, it.rois), name, 'application/json');
  setStatus(`ROI saved as ${name} (${it.rois.length} polygon${it.rois.length === 1 ? '' : 's'}).`);
}

async function loadRoiFile(file) {
  const it = selected();
  if (!it || !file || state.busy) return;
  let polys;
  try {
    polys = parsePnoa(await file.text(), it.width, it.height);
  } catch (err) {
    setStatus(`${file.name} was not loaded. ${err.message}`, 'error');
    return;
  }
  pushUndo(it);
  it.rois = polys;
  it.selRoi = 0;
  state.tab = 'roi';
  roiChanged(it, true);
  setStatus(`${file.name} loaded: ${polys.length} polygon${polys.length === 1 ? '' : 's'}` +
    (isRef(it) ? ', copied to every image without its own ROI.' : ` for ${it.name}.`));
}

async function setReference(file) {
  await busy(`Loading reference ${file.name}…`, async () => {
    const it = await loadFile(file);
    const r = await call('autoRoi', { id: it.id });
    it.rois = [{ name: 'ROI 1', type: 'include', points: r.roi, visible: true }];
    it.autoFound = r.found;
    if (state.ref) await call('remove', { id: state.ref.id });
    state.ref = it;
    propagateRefRoi(false);
    state.sel = it.id;
    state.tab = 'roi';
    setStatus(r.found
      ? `Reference loaded; scratch gap detected at rows ${r.roi[0][1]}–${r.roi[2][1]}.`
      : 'Reference loaded; no scratch gap detected, ROI set to the full image.');
  });
}

async function addImages(files) {
  if (!files.length) return;
  await busy('Loading images…', async () => {
    let n = 0;
    const failed = [];
    for (const f of files) {
      setStatus(`Loading ${f.name} (${++n}/${files.length})…`, 'busy');
      try {
        const it = await loadFile(f);
        it.rois = refRoisFor(it);
        state.images.push(it);
        if (!state.sel) state.sel = it.id;
      } catch (err) {
        failed.push(`${f.name}: ${err.message}`);
      }
    }
    if (failed.length) setStatus('Could not load ' + failed.join('; '), 'error');
    else setStatus(`${state.images.length} image${state.images.length === 1 ? '' : 's'} ready.`);
  });
}

async function removeImage(id) {
  const i = state.images.findIndex((it) => it.id === id);
  if (i < 0) return;
  state.images.splice(i, 1);
  await call('remove', { id });
  if (state.sel === id) state.sel = state.ref ? state.ref.id : state.images[0] ? state.images[0].id : null;
  renderAll();
}

async function loadDemo() {
  await busy('Downloading demo images…', async () => {
    const files = [];
    for (const name of DEMO) {
      const resp = await fetch(name);
      if (!resp.ok) throw new Error(`Could not fetch ${name} (HTTP ${resp.status})`);
      files.push(new File([await resp.blob()], name, { type: 'image/tiff' }));
    }
    for (const it of state.images.splice(0)) await call('remove', { id: it.id });
    state.busy = false;
    await setReference(files[0]);
    await addImages(files);
  });
}

/* ---------- analysis ---------- */

function toCanvas(rgba, w, h, canvas) {
  const c = canvas || document.createElement('canvas');
  c.width = w;
  c.height = h;
  c.getContext('2d').putImageData(new ImageData(rgba, w, h), 0, 0);
  return c;
}

async function runAnalysis() {
  if (!state.images.length) {
    setStatus('No images to analyse.', 'error');
    return;
  }
  await busy('Analysing…', async () => {
    const params = detectionParams();
    const ppm = state.params.ppm;
    let n = 0;
    for (const it of state.images) {
      setStatus(`Analysing ${it.name} (${++n}/${state.images.length})…`, 'busy');
      const roi = clonePolys(it.rois);
      const r = await call('analyse', { id: it.id, roi, params, overlay: overlayParams() });
      it.result = {
        row: Pipeline.summarise(it.name, r.lengths, r.area, ppm),
        pnoa: toPnoa(it.name, it.width, it.height, roi), // the ROI these numbers were measured with
        thr: r.thr,
        otsu: r.otsu,
        components: r.components,
        kept: r.kept,
      };
      it.overlay = toCanvas(r.overlay, it.width, it.height, it.overlay);
      it.stale = false;
      renderResults();
    }
    if (state.sel === (state.ref && state.ref.id) && !state.images.includes(state.ref)) {
      state.sel = state.images[0].id;
    }
    state.tab = 'overlay';
    setStatus(`Analysis complete: ${state.images.length} image${state.images.length === 1 ? '' : 's'}.`);
  });
}

function markStale() {
  let any = false;
  for (const it of state.images) {
    if (it.result && !it.stale) {
      it.stale = true;
      any = true;
    }
  }
  if (any) renderResults();
}

let repaintTimer = 0;
let repainting = false;
let repaintAgain = false;
function scheduleRepaint() {
  clearTimeout(repaintTimer);
  repaintTimer = setTimeout(repaintOverlays, 120);
}
async function repaintOverlays() {
  if (repainting) {
    repaintAgain = true;
    return;
  }
  repainting = true;
  try {
    do {
      repaintAgain = false;
      const ov = overlayParams();
      // Selected image first so the viewer updates quickly.
      const order = state.images.filter((it) => it.overlay).sort((a, b) => (b.id === state.sel) - (a.id === state.sel));
      for (const it of order) {
        if (repaintAgain) break;
        const r = await call('overlay', { id: it.id, overlay: ov });
        if (r.overlay) toCanvas(r.overlay, it.width, it.height, it.overlay);
        if (it.id === state.sel) refreshView();
      }
    } while (repaintAgain);
  } catch (err) {
    setStatus(err.message, 'error');
  } finally {
    repainting = false;
  }
}

async function exportZip() {
  const done = state.images.filter((it) => it.result);
  if (!done.length) {
    setStatus('No results to export.', 'error');
    return;
  }
  await busy('Building ZIP…', async () => {
    const entries = done.map((it) => ({ row: it.result.row, overlay: it.overlay, pnoa: it.result.pnoa }));
    const { zip, xlsxError } = await buildZip(entries, scaleBar(), state.params.ppm);
    download(zip, 'neurite_results.zip', 'application/zip');
    setStatus(xlsxError
      ? `Exported CSV, overlays and ROI files (Excel export failed: ${xlsxError.message}).`
      : `Exported CSV, XLSX and ${done.length} overlay${done.length === 1 ? '' : 's'} with ROI files as neurite_results.zip.`);
  });
}

/* ---------- threshold preview ---------- */

function previewKey(it) {
  return it.id + '|' + geometryKey(it.rois) + '|' + JSON.stringify(detectionParams());
}

let previewTimer = 0;
let previewRunning = false;
let previewAgain = false;
function schedulePreview() {
  if (state.tab !== 'preview') return;
  clearTimeout(previewTimer);
  previewTimer = setTimeout(runPreview, 150);
}
async function runPreview() {
  if (previewRunning) {
    previewAgain = true;
    return;
  }
  previewRunning = true;
  try {
    do {
      previewAgain = false;
      const it = selected();
      if (!it || state.tab !== 'preview') break;
      const key = previewKey(it);
      if (state.preview && state.preview.key === key) break;
      $('viewInfo').textContent = 'Computing threshold preview…';
      const r = await call('preview', { id: it.id, roi: clonePolys(it.rois), params: detectionParams() });
      state.preview = {
        key,
        canvas: toCanvas(r.rgba, it.width, it.height, state.preview && state.preview.canvas),
        info: r,
      };
      refreshView();
    } while (previewAgain);
  } catch (err) {
    setStatus(err.message, 'error');
  } finally {
    previewRunning = false;
  }
}

/* ---------- rendering ---------- */

let viewer;
const composed = document.createElement('canvas');

function selected() {
  if (state.ref && state.ref.id === state.sel) return state.ref;
  return state.images.find((it) => it.id === state.sel) || null;
}

function isRef(it) {
  return !!state.ref && it === state.ref;
}

function setStatus(text, kind) {
  const el = $('status');
  el.textContent = text;
  el.className = 'status' + (kind ? ' ' + kind : '');
}

async function busy(text, fn) {
  if (state.busy) return;
  state.busy = true;
  setStatus(text, 'busy');
  updateButtons();
  try {
    await fn();
  } catch (err) {
    setStatus(err && err.message ? err.message : String(err), 'error');
  } finally {
    state.busy = false;
    renderAll();
  }
}

function updateButtons() {
  const hasResults = state.images.some((it) => it.result);
  const stale = state.images.some((it) => it.stale || !it.result);
  $('btnRun').disabled = state.busy || !state.images.length;
  $('btnExport').disabled = state.busy || !hasResults || stale;
  $('btnExport').title = hasResults && stale ? 'Results are out of date: run the analysis again before exporting.' : '';
  $('btnDemo').disabled = state.busy;
  const it = selected();
  $('btnAuto').disabled = state.busy || !it || !isRef(it);
  $('btnResetRoi').disabled = state.busy || !it || isRef(it);
  $('btnApplyAll').disabled = state.busy || !state.ref || !state.images.length;

  const editing = !state.busy && !!it && state.tab === 'roi';
  const q = editing ? it.rois[it.selRoi] : null;
  const pins = q && q.visible !== false ? q.points.length : 0;
  $('btnAddPin').disabled = !pins || pins >= MAX_PINS;
  $('btnRemovePin').disabled = !pins || pins <= MIN_PINS;
  $('btnAddInclude').disabled = !editing || it.rois.length >= MAX_POLYGONS;
  $('btnAddExclude').disabled = !editing || it.rois.length >= MAX_POLYGONS;
  $('btnSaveRoi').disabled = state.busy || !it;
  $('btnLoadRoi').disabled = state.busy || !it;
  $('btnUndo').disabled = !editing || !it.undo.length;
  $('btnRedo').disabled = !editing || !it.redo.length;
}

function areaText(px2) {
  const ppm = state.params.ppm;
  const px = `${Math.round(px2).toLocaleString('en-US')} px²`;
  return ppm > 0 ? `${px} · ${Math.round(px2 / (ppm * ppm)).toLocaleString('en-US')} µm²` : px;
}

function startRename(i, label) {
  const it = selected();
  if (!it || state.busy) return;
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'roi-rename';
  input.maxLength = 40;
  input.value = it.rois[i].name;
  input.setAttribute('aria-label', 'Polygon name');
  let finished = false;
  const finish = (commit) => {
    if (finished) return;
    finished = true;
    if (!commit || !renamePolygon(i, input.value)) renderRoiList();
  };
  input.addEventListener('click', (e) => e.stopPropagation());
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') finish(true);
    else if (e.key === 'Escape') finish(false);
  });
  input.addEventListener('blur', () => finish(true));
  label.replaceWith(input);
  input.focus();
  input.select();
}

function renderRoiList() {
  const it = selected();
  const list = $('roiList');
  list.textContent = '';
  if (!it) {
    $('roiPanelHint').textContent = 'Load an image to see its polygons.';
    $('roiTotals').textContent = '';
    return;
  }
  $('roiPanelHint').textContent = isRef(it)
    ? `Reference: ${it.name}`
    : `${it.name} (${it.custom ? 'own ROI' : state.ref ? 'reference ROI' : 'no reference'})`;
  const lastInclude = includeCount(it) === 1;
  it.rois.forEach((q, i) => {
    const li = document.createElement('li');
    if (i === it.selRoi) li.classList.add('sel');
    if (q.visible === false) li.classList.add('hidden-roi');
    li.addEventListener('click', () => selectPolygon(i));

    const head = document.createElement('div');
    head.className = 'roi-head';
    const locked = q.type === 'include' && lastInclude;

    const badge = document.createElement('button');
    badge.type = 'button';
    badge.className = 'badge ' + q.type;
    badge.textContent = q.type === 'include' ? 'Included' : 'Excluded';
    badge.disabled = locked;
    badge.title = locked
      ? 'At least one included ROI must remain.'
      : q.type === 'include' ? 'Included in the analysis. Click to exclude this area instead.'
        : 'Excluded from the analysis. Click to include this area instead.';
    badge.addEventListener('click', (e) => {
      e.stopPropagation();
      switchPolygonType(i);
    });

    const label = document.createElement('span');
    label.className = 'roi-name';
    label.textContent = q.name;
    label.title = q.name + ' (double-click to rename)';
    label.addEventListener('dblclick', () => startRename(i, label));

    const eye = document.createElement('button');
    eye.type = 'button';
    eye.className = 'icon';
    eye.textContent = q.visible === false ? '◌' : '●';
    eye.title = q.visible === false
      ? `Show the outline of ${q.name}`
      : `Hide the outline of ${q.name} (it still counts in the analysis)`;
    eye.setAttribute('aria-label', eye.title);
    eye.addEventListener('click', (e) => {
      e.stopPropagation();
      q.visible = q.visible === false;
      renderRoiList();
      refreshView();
      updateButtons();
    });

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'icon';
    del.textContent = '×';
    del.disabled = locked;
    del.title = locked ? 'At least one included ROI must remain.' : 'Delete ' + q.name;
    del.setAttribute('aria-label', 'Delete ' + q.name);
    del.addEventListener('click', (e) => {
      e.stopPropagation();
      deletePolygon(i);
    });

    head.append(badge, label, eye, del);
    const meta = document.createElement('div');
    meta.className = 'roi-meta';
    meta.textContent = `${q.points.length} pins · ${areaText(polygonArea(q.points))}`;
    li.append(head, meta);
    list.appendChild(li);
  });
  const inc = includeCount(it);
  $('roiTotals').textContent =
    `${inc} included, ${it.rois.length - inc} excluded (${it.rois.length} of ${MAX_POLYGONS} polygons).`;
}

function renderLists() {
  $('refName').textContent = state.ref ? `${state.ref.name} (${state.ref.width}×${state.ref.height})` : 'None loaded';
  $('clearRef').hidden = !state.ref;
  const list = $('imgList');
  list.textContent = '';
  for (const it of state.images) {
    const li = document.createElement('li');
    if (it.id === state.sel) li.className = 'sel';
    const name = document.createElement('button');
    name.type = 'button';
    name.className = 'link';
    name.textContent = it.name;
    name.title = `${it.width}×${it.height}` + (it.custom ? ', ROI adjusted individually' : '');
    name.addEventListener('click', () => select(it.id));
    const tag = document.createElement('span');
    tag.className = 'tag';
    tag.textContent = it.custom ? 'own ROI' : '';
    const rm = document.createElement('button');
    rm.type = 'button';
    rm.className = 'icon';
    rm.textContent = '×';
    rm.title = 'Remove ' + it.name;
    rm.setAttribute('aria-label', 'Remove ' + it.name);
    rm.addEventListener('click', () => removeImage(it.id));
    li.append(name, tag, rm);
    list.appendChild(li);
  }
  $('clearImgs').hidden = !state.images.length;

  const sel = $('itemSel');
  sel.textContent = '';
  const add = (it, label) => {
    const o = document.createElement('option');
    o.value = it.id;
    o.textContent = label;
    sel.appendChild(o);
  };
  if (state.ref) add(state.ref, 'Reference: ' + state.ref.name);
  state.images.forEach((it, i) => add(it, `Image ${i + 1}: ${it.name}`));
  if (state.sel) sel.value = state.sel;
  sel.disabled = !sel.options.length;
}

function renderResults() {
  const body = $('resultsBody');
  body.textContent = '';
  const rows = state.images.filter((it) => it.result);
  for (const it of rows) {
    const tr = document.createElement('tr');
    if (it.stale) tr.className = 'stale';
    if (it.id === state.sel) tr.classList.add('sel');
    tr.addEventListener('click', () => {
      state.tab = 'overlay';
      select(it.id);
    });
    for (const col of COLUMNS) {
      const td = document.createElement('td');
      td.textContent = cellText(col, it.result.row);
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
  $('resultsEmpty').hidden = rows.length > 0;
  const stale = rows.some((it) => it.stale);
  $('staleNote').hidden = !stale;
  updateButtons();
}

function updateReadout() {
  const it = selected();
  const q = it ? it.rois[it.selRoi] : null;
  $('readout').textContent = q
    ? readoutText({
      name: q.name,
      pins: q.points.length,
      maxPins: MAX_PINS,
      perimeter: polygonPerimeter(q.points),
      area: polygonArea(q.points),
    }, state.params.ppm)
    : '';
}

function refreshView() {
  const it = selected();
  document.querySelectorAll('.tab').forEach((b) => {
    const on = b.dataset.tab === state.tab;
    b.classList.toggle('active', on);
    b.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  const info = $('viewInfo');
  if (!it) {
    viewer.setRois(null, -1, false);
    viewer.setSource(null, 0, 0, 'Load a reference image and images to analyse, or try the demo images.');
    info.textContent = '';
    updateReadout();
    return;
  }
  if (state.tab === 'roi') {
    viewer.setRois(it.rois, it.selRoi, true);
    viewer.setSource(it.canvas, it.width, it.height);
    const how = 'Drag a pin or the whole shape; click a dot on an edge to add a pin, right-click a pin to remove it.';
    info.textContent = isRef(it)
      ? how + ' The reference ROI is copied to every image that has not been adjusted individually.'
      : (it.custom ? 'This image has its own ROI. ' : 'Using the reference ROI. ') + how + ' Changes apply to this image only.';
  } else if (state.tab === 'preview') {
    viewer.setRois(it.rois, it.selRoi, false);
    const pv = state.preview && state.preview.key === previewKey(it) ? state.preview : null;
    if (pv) {
      viewer.setSource(pv.canvas, it.width, it.height);
      const r = pv.info;
      const thr = r.otsu === null
        ? `Threshold ${r.thr} (manual)`
        : `Threshold ${r.thr} (Otsu ${r.otsu} ${state.params.otsuOffset < 0 ? '−' : '+'} ${Math.abs(state.params.otsuOffset)})`;
      info.textContent = `${thr}. ${r.kept} of ${r.components} components kept by min area. White: kept; dark red: removed as too small.`;
    } else {
      viewer.setSource(it.canvas, it.width, it.height, 'Computing threshold preview…');
      runPreview();
    }
  } else {
    viewer.setRois(null, -1, false);
    if (it.overlay && it.result) {
      let src = it.overlay;
      if (state.params.sbOn) {
        composed.width = it.width;
        composed.height = it.height;
        const ctx = composed.getContext('2d');
        ctx.drawImage(it.overlay, 0, 0);
        drawScaleBar(ctx, it.width, it.height, scaleBar(), state.params.ppm);
        src = composed;
      }
      viewer.setSource(src, it.width, it.height);
      const row = it.result.row;
      info.textContent = `${row.num} neurite segment${row.num === 1 ? '' : 's'}, threshold ${it.result.thr}` +
        (it.stale ? '. Out of date: parameters or ROI changed since this was computed.' : '.');
    } else {
      viewer.setSource(it.canvas, it.width, it.height,
        isRef(it) ? 'The reference image only defines the ROI. Add it to the images to analyse it.' : 'Run the analysis to see the overlay.');
      info.textContent = '';
    }
  }
  updateReadout();
}

function renderAll() {
  renderLists();
  renderRoiList();
  renderResults();
  refreshView();
  updateButtons();
}

function select(id) {
  state.sel = id;
  renderAll();
}

/* ---------- wiring ---------- */

function wireViewer() {
  viewer.onBeforeEdit = () => {
    const it = selected();
    if (it) pushUndo(it);
  };
  viewer.onEdit = (done) => {
    const it = selected();
    if (!it) return;
    if (done) roiChanged(it, true);
    else updateReadout();
  };
  viewer.onSelect = (i) => selectPolygon(i);
  viewer.onReject = (message) => setStatus(message, 'error');
}

/* ---------- resizable panels ---------- */

const SPLITS = [
  { id: 'splitLeft', prop: '--left-w', horizontal: true, sign: 1, min: 220,
    max: () => Math.min(600, window.innerWidth * 0.45), pane: () => document.querySelector('aside.panel') },
  { id: 'splitRight', prop: '--right-w', horizontal: true, sign: -1, min: 180,
    max: () => Math.min(500, window.innerWidth * 0.4), pane: () => $('roiPanel') },
  { id: 'splitBottom', prop: '--bottom-h', horizontal: false, sign: -1, min: 80,
    max: () => document.querySelector('.work').clientHeight * 0.7, pane: () => document.querySelector('.tablewrap') },
];

function loadLayout() {
  try {
    const saved = JSON.parse(localStorage.getItem(LAYOUT_KEY) || '{}');
    return saved && typeof saved === 'object' ? saved : {};
  } catch (e) {
    return {};
  }
}

function initSplitters() {
  const layout = loadLayout();
  const root = document.documentElement;
  const save = () => {
    try {
      localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout));
    } catch (e) { /* ignore */ }
  };
  for (const s of SPLITS) {
    const el = $(s.id);
    const size = () => {
      const r = s.pane().getBoundingClientRect();
      return s.horizontal ? r.width : r.height;
    };
    const set = (px) => {
      const v = Math.round(Math.max(s.min, Math.min(Math.max(s.min, s.max()), px)));
      root.style.setProperty(s.prop, v + 'px');
      layout[s.prop] = v;
    };
    if (Number.isFinite(layout[s.prop])) set(layout[s.prop]);

    let drag = null;
    el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      drag = { at: s.horizontal ? e.clientX : e.clientY, size: size() };
      try {
        el.setPointerCapture(e.pointerId);
      } catch (err) { /* capture is a convenience only */ }
      el.classList.add('dragging');
      document.body.classList.add('resizing', s.horizontal ? 'resizing-v' : 'resizing-h');
      e.preventDefault();
    });
    el.addEventListener('pointermove', (e) => {
      if (drag) set(drag.size + s.sign * ((s.horizontal ? e.clientX : e.clientY) - drag.at));
    });
    const end = () => {
      if (!drag) return;
      drag = null;
      el.classList.remove('dragging');
      document.body.classList.remove('resizing', 'resizing-v', 'resizing-h');
      save();
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    el.addEventListener('dblclick', () => {
      root.style.removeProperty(s.prop);
      delete layout[s.prop];
      save();
    });
    el.addEventListener('keydown', (e) => {
      const keys = s.horizontal ? { ArrowLeft: -1, ArrowRight: 1 } : { ArrowUp: -1, ArrowDown: 1 };
      if (!(e.key in keys)) return;
      e.preventDefault();
      set(size() + s.sign * keys[e.key] * 16);
      save();
    });
  }
}

function dropZone(id, input, handler) {
  const zone = $(id);
  const pick = $(input);
  zone.addEventListener('click', (e) => {
    if (e.target.closest('button') && e.target.closest('button') !== zone) return;
    pick.click();
  });
  zone.addEventListener('keydown', (e) => {
    if (e.target === zone && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      pick.click();
    }
  });
  pick.addEventListener('change', () => {
    const files = Array.from(pick.files);
    pick.value = '';
    handler(files);
  });
  ['dragenter', 'dragover'].forEach((t) => zone.addEventListener(t, (e) => {
    e.preventDefault();
    zone.classList.add('over');
  }));
  ['dragleave', 'drop'].forEach((t) => zone.addEventListener(t, (e) => {
    e.preventDefault();
    zone.classList.remove('over');
  }));
  zone.addEventListener('drop', (e) => handler(Array.from(e.dataTransfer.files)));
}

function init() {
  const head = $('resultsHead');
  for (const col of COLUMNS) {
    const th = document.createElement('th');
    th.textContent = col.label;
    th.title = col.tip;
    th.scope = 'col';
    head.appendChild(th);
  }

  buildParamControls();
  showParams();

  viewer = new Viewer($('view'));
  wireViewer();
  initSplitters();

  dropZone('dropRef', 'fileRef', (files) => files[0] && setReference(files[0]));
  dropZone('dropImgs', 'fileImgs', addImages);
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => e.preventDefault());

  $('btnDemo').addEventListener('click', loadDemo);
  $('btnRun').addEventListener('click', runAnalysis);
  $('btnExport').addEventListener('click', exportZip);
  $('btnDefaults').addEventListener('click', () => {
    state.params = Object.assign({}, DEFAULTS);
    saveParams();
    showParams();
    markStale();
    scheduleRepaint();
    renderAll();
  });
  $('clearRef').addEventListener('click', async (e) => {
    e.stopPropagation();
    if (!state.ref) return;
    const id = state.ref.id;
    state.ref = null;
    await call('remove', { id });
    if (state.sel === id) state.sel = state.images[0] ? state.images[0].id : null;
    renderAll();
  });
  $('clearImgs').addEventListener('click', async (e) => {
    e.stopPropagation();
    for (const it of state.images.splice(0)) await call('remove', { id: it.id });
    state.sel = state.ref ? state.ref.id : null;
    renderAll();
  });

  $('itemSel').addEventListener('change', () => select($('itemSel').value));
  document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => {
    state.tab = b.dataset.tab;
    refreshView();
    updateButtons();
  }));
  $('zoomIn').addEventListener('click', () => viewer.zoomBy(1.25));
  $('zoomOut').addEventListener('click', () => viewer.zoomBy(0.8));
  $('zoomFit').addEventListener('click', () => viewer.fit());

  $('btnAuto').addEventListener('click', () => busy('Detecting scratch gap…', async () => {
    const it = state.ref;
    const r = await call('autoRoi', { id: it.id });
    pushUndo(it);
    // The detected gap replaces the selected included ROI (else the first one); exclusions are kept.
    const cur = it.rois[it.selRoi];
    const i = cur && cur.type === 'include' ? it.selRoi : it.rois.findIndex((q) => q.type === 'include');
    it.rois = it.rois.map((q, j) => (j === i ? Object.assign({}, q, { points: r.roi, visible: true }) : q));
    it.selRoi = i;
    propagateRefRoi(false);
    setStatus(r.found ? 'Scratch gap detected.' : 'No scratch gap detected; ROI set to the full image.');
  }));
  $('btnResetRoi').addEventListener('click', () => {
    const it = selected();
    if (!it || isRef(it)) return;
    const rois = refRoisFor(it);
    pushUndo(it);
    if (geometryKey(rois) !== geometryKey(it.rois) && it.result) it.stale = true;
    it.rois = rois;
    it.selRoi = 0;
    it.custom = false;
    renderAll();
    schedulePreview();
  });
  $('btnApplyAll').addEventListener('click', () => {
    propagateRefRoi(true);
    renderAll();
  });

  $('btnAddPin').addEventListener('click', () => viewer.addPin());
  $('btnRemovePin').addEventListener('click', () => viewer.removePin());
  $('btnAddInclude').addEventListener('click', () => addPolygon('include'));
  $('btnAddExclude').addEventListener('click', () => addPolygon('exclude'));
  $('btnSaveRoi').addEventListener('click', saveRoiFile);
  $('btnLoadRoi').addEventListener('click', () => $('roiFile').click());
  $('roiFile').addEventListener('change', () => {
    const file = $('roiFile').files[0];
    $('roiFile').value = '';
    loadRoiFile(file);
  });
  $('btnUndo').addEventListener('click', () => stepHistory('undo', 'redo'));
  $('btnRedo').addEventListener('click', () => stepHistory('redo', 'undo'));
  document.addEventListener('keydown', (e) => {
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k !== 'z' && k !== 'y') return;
    if (e.target.closest && e.target.closest('input, select, textarea, dialog')) return;
    if ($('helpDialog').open) return;
    e.preventDefault();
    if (k === 'y' || e.shiftKey) stepHistory('redo', 'undo');
    else stepHistory('undo', 'redo');
  });

  renderAll();
  setStatus('Loading image engine (OpenCV.js, about 10 MB, first visit only)…', 'busy');
  call('init').then(
    () => setStatus('Ready. Images are processed on this device and are never uploaded.'),
    (err) => setStatus('Image engine failed to start: ' + err.message, 'error')
  );
}

init();
