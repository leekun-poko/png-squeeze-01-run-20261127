// Squeeze screenshots into the smallest PNG: a lossless PNG re-encoder written from scratch.
//
// For each screenshot (1280x720 RGBA, stored unfiltered in the input PNG) this program:
//   1. decodes the input PNG itself (chunk parsing, inflate, un-filtering),
//   2. analyses the pixels (grey or not, opaque or not, how many distinct colours, a possible
//      single transparent key colour),
//   3. builds every lossless form that can hold the image exactly (palette, grey, grey+alpha,
//      RGB, RGBA, and the tRNS-key forms), with several palette orderings for palette forms,
//   4. filters each form's rows in several ways (each fixed filter, and per-row choices by the
//      minimum-sum heuristic and by a per-row entropy estimate),
//   5. compresses every candidate with zlib at level 9 under a few strategies, and writes the
//      smallest resulting PNG.
// Everything is deterministic: candidates are tried in a fixed order, ties keep the first
// candidate, and no decision reads the clock, so two runs write identical bytes.

import { deflateSync, inflateSync, constants } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// --------------------------------------------------------------------------- PNG basics

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const ascii = (s: string) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

/** Assemble a PNG file from [type, data] chunks with correct lengths and CRCs. */
function pngOf(chunks: [string, Uint8Array][]): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8; // bit depth
  d[9] = colourType;
  return d;
}

// --------------------------------------------------------------------------- decoding

const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(left: number, above: number, upLeft: number): number {
  const p = left + above - upLeft;
  const pl = Math.abs(p - left);
  const pa = Math.abs(p - above);
  const pu = Math.abs(p - upLeft);
  if (pl <= pa && pl <= pu) return left;
  if (pa <= pu) return above;
  return upLeft;
}

/** Decode a PNG (the accepted subset: depth 8, no interlace) into RGBA bytes. */
function decodePng(bytes: Uint8Array): { rgba: Uint8Array; width: number; height: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let width = 0;
  let height = 0;
  let colourType = 6;
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let idatLen = 0;
  let at = 8;
  while (at + 8 <= bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    if (type === 'IHDR') {
      width = view.getUint32(at + 8);
      height = view.getUint32(at + 12);
      colourType = data[9];
    } else if (type === 'PLTE') plte = data.slice();
    else if (type === 'tRNS') trns = data.slice();
    else if (type === 'IDAT') {
      idat.push(data.slice());
      idatLen += len;
    } else if (type === 'IEND') break;
    at += 12 + len;
  }
  const joined = new Uint8Array(idatLen);
  let off = 0;
  for (const part of idat) {
    joined.set(part, off);
    off += part.length;
  }
  const raw = new Uint8Array(inflateSync(joined));
  const ch = CHANNELS[colourType];
  const stride = width * ch;
  // Un-filter into samples first.
  const samples = new Uint8Array(stride * height);
  for (let y = 0; y < height; y++) {
    const rowAt = y * (stride + 1);
    const outAt = y * stride;
    const f = raw[rowAt];
    const prevAt = outAt - stride;
    for (let x = 0; x < stride; x++) {
      const v = raw[rowAt + 1 + x];
      const left = x >= ch ? samples[outAt + x - ch] : 0;
      const up = y > 0 ? samples[prevAt + x] : 0;
      const upLeft = y > 0 && x >= ch ? samples[prevAt + x - ch] : 0;
      let r: number;
      if (f === 0) r = v;
      else if (f === 1) r = v + left;
      else if (f === 2) r = v + up;
      else if (f === 3) r = v + ((left + up) >> 1);
      else r = v + paeth(left, up, upLeft);
      samples[outAt + x] = r & 0xff;
    }
  }
  if (colourType === 6) return { rgba: samples, width, height };
  // Expand every other colour type to RGBA, honouring PLTE and tRNS exactly.
  const rgba = new Uint8Array(width * height * 4);
  const keyGrey = colourType === 0 && trns ? (trns[0] << 8) | trns[1] : -1;
  const keyRgb =
    colourType === 2 && trns
      ? [((trns[0] << 8) | trns[1]) & 0xff, ((trns[2] << 8) | trns[3]) & 0xff, ((trns[4] << 8) | trns[5]) & 0xff]
      : null;
  for (let i = 0, s = 0, d = 0; i < width * height; i++, s += ch, d += 4) {
    if (colourType === 0) {
      const g = samples[s];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = g === keyGrey ? 0 : 255;
    } else if (colourType === 4) {
      const g = samples[s];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = samples[s + 1];
    } else if (colourType === 2) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] =
        keyRgb && samples[s] === keyRgb[0] && samples[s + 1] === keyRgb[1] && samples[s + 2] === keyRgb[2] ? 0 : 255;
    } else {
      // colour type 3, palette
      const idx = samples[s];
      rgba[d] = plte![idx * 3];
      rgba[d + 1] = plte![idx * 3 + 1];
      rgba[d + 2] = plte![idx * 3 + 2];
      rgba[d + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }
  return { rgba, width, height };
}

// --------------------------------------------------------------------------- analysis

interface ColourInfo {
  word: number;
  r: number;
  g: number;
  b: number;
  a: number;
  count: number;
  first: number;
}

interface Analysis {
  opaque: boolean;
  grey: boolean;
  colours: ColourInfo[] | null; // null when more than 256 distinct colours
}

function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map<number, ColourInfo>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      // Pack the colour into one number key (r,g,b,a each a byte).
      const key = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
      const hit = counts.get(key);
      if (hit === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(key, { word: key, r, g, b, a, count: 1, first: i });
      } else hit.count++;
    }
  }
  return { opaque, grey, colours: many ? null : [...counts.values()] };
}

/** The single fully-transparent colour value usable as a tRNS key, or null. */
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

// --------------------------------------------------------------------------- filtering

/** Filter one row of samples with filter type t into out (without the filter byte). */
function filterRow(
  t: number,
  cur: Uint8Array,
  prev: Uint8Array | null,
  bpp: number,
  out: Uint8Array,
): void {
  const n = cur.length;
  if (t === 0) {
    out.set(cur);
    return;
  }
  for (let x = 0; x < n; x++) {
    const left = x >= bpp ? cur[x - bpp] : 0;
    const up = prev ? prev[x] : 0;
    const upLeft = prev && x >= bpp ? prev[x - bpp] : 0;
    let pred = 0;
    if (t === 1) pred = left;
    else if (t === 2) pred = up;
    else if (t === 3) pred = (left + up) >> 1;
    else pred = paeth(left, up, upLeft);
    out[x] = (cur[x] - pred) & 0xff;
  }
}

function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

const LOG2 = (() => {
  const t = new Float64Array(721);
  for (let i = 1; i < t.length; i++) t[i] = Math.log2(i);
  return t;
})();

/** A quick entropy estimate of a filtered row: sum over byte values of c * log2(n / c). */
function entropyCost(row: Uint8Array, hist: Int32Array): number {
  hist.fill(0);
  for (let i = 0; i < row.length; i++) hist[row[i]]++;
  const n = row.length;
  let bits = 0;
  for (let v = 0; v < 256; v++) {
    const c = hist[v];
    if (c > 0) bits += c * (LOG2[n] - Math.log2(c));
  }
  return bits;
}

type FilterChoice = number | 'minsum' | 'entropy' | 'pairs' | 'lz' | 'lzmix' | 'brute';

/** How many distinct adjacent byte pairs a filtered row holds (a compressibility proxy). */
function pairsCost(row: Uint8Array, seen: Int32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

/** How many positions of a filtered row start a 3-byte sequence seen in earlier chosen rows. */
function lzHits(row: Uint8Array, grams: Set<number>): number {
  let hits = 0;
  for (let i = 0; i + 2 < row.length; i++) {
    if (grams.has((row[i] << 16) | (row[i + 1] << 8) | row[i + 2])) hits++;
  }
  return hits;
}

function addGrams(row: Uint8Array, grams: Set<number>): void {
  for (let i = 0; i + 2 < row.length; i++) grams.add((row[i] << 16) | (row[i + 1] << 8) | row[i + 2]);
}

/** Build the filtered byte stream of a sample plane under one filter choice. */
function filtered(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: FilterChoice,
): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trials: Uint8Array[] = [];
  for (let t = 0; t < 5; t++) trials.push(new Uint8Array(stride));
  const hist = new Int32Array(256);
  const seen = new Int32Array(65536);
  let stamp = 0;
  const grams = new Set<number>();
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let bestType = 0;
    let bestCost = Infinity;
    // 'brute' weighs each trial row by really deflating it (level 4) against the stream
    // chosen so far as dictionary; the trial buffers then need their filter byte in front.
    const bruteTrials: Uint8Array[] | null =
      choice === 'brute'
        ? Array.from({ length: 5 }, (_, t) => {
            const row = new Uint8Array(stride + 1);
            row[0] = t;
            return row;
          })
        : null;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trials[t]);
      let cost: number;
      if (choice === 'minsum') cost = signedSum(trials[t]);
      else if (choice === 'entropy') cost = entropyCost(trials[t], hist);
      else if (choice === 'pairs') cost = pairsCost(trials[t], seen, ++stamp);
      else if (choice === 'lz') cost = -lzHits(trials[t], grams);
      else if (choice === 'brute') {
        bruteTrials![t].set(trials[t], 1);
        const context = raw.subarray(Math.max(0, at - 32768), at);
        const opts: { level: number; memLevel: number; dictionary?: Uint8Array } = { level: 4, memLevel: 9 };
        if (context.length > 0) opts.dictionary = context;
        cost = deflateSync(bruteTrials![t], opts).length;
      } else cost = entropyCost(trials[t], hist) - 20 * lzHits(trials[t], grams); // 'lzmix'
      if (cost < bestCost) {
        bestCost = cost;
        bestType = t;
      }
    }
    raw[at] = bestType;
    raw.set(trials[bestType], at + 1);
    if (choice === 'lz' || choice === 'lzmix') addGrams(trials[bestType], grams);
  }
  return raw;
}

// --------------------------------------------------------------------------- forms

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  /** Filter choices worth trying for this form, in a fixed order. */
  choices: FilterChoice[];
}

const CHANNEL_CHOICES: FilterChoice[] = [2, 4, 'minsum', 'entropy', 'pairs', 'lz', 'lzmix'];
const CHANNEL_CHOICES_BPP1: FilterChoice[] = [2, 4, 'minsum', 'entropy', 'pairs', 'lz', 'lzmix', 'brute'];
const PALETTE_CHOICES: FilterChoice[] = [2, 'minsum', 'entropy', 'pairs', 'lz', 'lzmix', 'brute'];

/** Palette entries in the order a trial writes them: transparent ones first (so tRNS stays short). */
function orderPalette(colours: ColourInfo[], mode: string): ColourInfo[] {
  const lum = (c: ColourInfo) => 299 * c.r + 587 * c.g + 114 * c.b;
  const byAlpha = (x: ColourInfo, y: ColourInfo) => {
    const ta = x.a === 255 ? 1 : 0;
    const tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    return 0;
  };
  if (mode === 'greedy') {
    // Transparent entries first (by alpha), then a nearest-neighbour walk over the opaque
    // entries starting from the most frequent one: neighbouring palette indices then tend to
    // hold similar colours, which the Sub and Paeth filters predict well.
    const trans = colours.filter((c) => c.a !== 255).sort((x, y) => byAlpha(x, y) || y.count - x.count);
    const rest = colours.filter((c) => c.a === 255);
    rest.sort((x, y) => y.count - x.count || x.word - y.word);
    const out: ColourInfo[] = [...trans];
    if (rest.length > 0) {
      const used = new Uint8Array(rest.length);
      let cur = 0;
      used[0] = 1;
      out.push(rest[0]);
      for (let placed = 1; placed < rest.length; placed++) {
        let best = -1;
        let bestDist = Infinity;
        for (let i = 0; i < rest.length; i++) {
          if (used[i]) continue;
          const dr = rest[i].r - rest[cur].r;
          const dg = rest[i].g - rest[cur].g;
          const db = rest[i].b - rest[cur].b;
          const dist = dr * dr * 3 + dg * dg * 6 + db * db + (rest[i].count === 0 ? 0 : 0);
          if (dist < bestDist) {
            bestDist = dist;
            best = i;
          }
        }
        used[best] = 1;
        out.push(rest[best]);
        cur = best;
      }
    }
    return out;
  }
  return [...colours].sort((x, y) => {
    const a = byAlpha(x, y);
    if (a !== 0) return a;
    if (mode === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    if (mode === 'first') return x.first - y.first;
    return y.count - x.count || x.word - y.word; // 'count'
  });
}

function paletteForm(rgba: Uint8Array, colours: ColourInfo[], mode: string): Form {
  const entries = orderPalette(colours, mode);
  const index = new Map<number, number>(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const key = ((rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3]) >>> 0;
    indices[i] = index.get(key)!;
  }
  return { colourType: 3, bpp: 1, samples: indices, plte, trns, choices: PALETTE_CHOICES };
}

function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

/** Every lossless form that can hold this image, in a fixed trial order. */
function formsOf(rgba: Uint8Array, info: Analysis): Form[] {
  const forms: Form[] = [];
  if (info.colours !== null && !info.grey) {
    for (const mode of ['count', 'luminance', 'greedy']) {
      forms.push(paletteForm(rgba, info.colours, mode));
    }
    return forms;
  }
  // Grey images are held at least as well by the grey forms below (one byte a pixel, no
  // palette chunk), so palette forms are not tried for them.
  const key = info.opaque ? null : transparentKey(rgba, info.grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (info.grey) {
    ct = info.opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = info.opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct]!;
  forms.push({
    colourType: ct,
    bpp,
    samples: samplesOf(rgba, ct),
    plte: null,
    trns,
    choices: bpp === 1 ? CHANNEL_CHOICES_BPP1 : CHANNEL_CHOICES,
  });
  return forms;
}

// --------------------------------------------------------------------------- squeezing

const BASE_TRIAL = { level: 9, strategy: constants.Z_DEFAULT_STRATEGY, memLevel: 8 };
const EXTRA_TRIALS: { level: number; strategy: number; memLevel: number }[] = [
  { level: 9, strategy: constants.Z_DEFAULT_STRATEGY, memLevel: 9 },
  { level: 9, strategy: constants.Z_FILTERED, memLevel: 8 },
  { level: 9, strategy: constants.Z_FILTERED, memLevel: 9 },
  { level: 9, strategy: constants.Z_RLE, memLevel: 8 },
];

/** The smallest PNG this program can write for one image. */
function squeeze(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const info = analyse(rgba);
  let best: Uint8Array | null = null;
  let bestLen = Infinity;
  const consider = (form: Form, z: Buffer) => {
    const chunkBytes = (form.plte ? 12 + form.plte.length : 0) + (form.trns ? 12 + form.trns.length : 0);
    const total = z.length + chunkBytes;
    if (total < bestLen) {
      bestLen = total;
      const chunks: [string, Uint8Array][] = [['IHDR', ihdrOf(width, height, form.colourType)]];
      if (form.plte) chunks.push(['PLTE', form.plte]);
      if (form.trns) chunks.push(['tRNS', form.trns]);
      chunks.push(['IDAT', new Uint8Array(z.buffer, z.byteOffset, z.length)]);
      chunks.push(['IEND', new Uint8Array(0)]);
      best = pngOf(chunks);
    }
  };
  for (const form of formsOf(rgba, info)) {
    // Stage one: every filter choice of this form under the base zlib setting.
    let bestData: Uint8Array | null = null;
    let bestDataLen = Infinity;
    for (const choice of form.choices) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const z = deflateSync(data, BASE_TRIAL);
      if (z.length < bestDataLen) {
        bestDataLen = z.length;
        bestData = data;
      }
      consider(form, z);
    }
    // Stage two: the remaining zlib settings, but only on this form's winning filtered data.
    if (bestData !== null) {
      for (const trial of EXTRA_TRIALS) {
        if (trial.strategy === constants.Z_RLE && form.bpp > 1) continue;
        consider(form, deflateSync(bestData, trial));
      }
    }
  }
  return best!;
}

// --------------------------------------------------------------------------- main

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), squeeze(image.rgba, image.width, image.height));
}
