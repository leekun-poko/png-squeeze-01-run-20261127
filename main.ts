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
  let bestForm: Form | null = null;
  let bestStream: Uint8Array | null = null;
  const consider = (form: Form, z: Uint8Array, data?: Uint8Array) => {
    const chunkBytes = (form.plte ? 12 + form.plte.length : 0) + (form.trns ? 12 + form.trns.length : 0);
    const total = z.length + chunkBytes;
    if (total < bestLen) {
      bestLen = total;
      bestForm = form;
      bestStream = data ?? null;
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
      consider(form, z, data);
    }
    // Stage two: the remaining zlib settings, but only on this form's winning filtered data.
    if (bestData !== null) {
      for (const trial of EXTRA_TRIALS) {
        if (trial.strategy === constants.Z_RLE && form.bpp > 1) continue;
        consider(form, deflateSync(bestData, trial), bestData);
      }
    }
  }
  // Final stage: the optimal-parse deflater on the winning filtered stream.
  // It replaces the zlib result only when its finished stream is smaller,
  // so this stage can never make an image worse.
  if (bestForm !== null && bestStream !== null) {
    consider(bestForm, deflateOptimal(bestStream), bestStream);
  }
  return best!;
}


// --------------------------------------------------------------------------- optimal-parse deflate
// A bounded-work optimal-parse deflater (zopfli-style): hash-chain match
// candidates (at most MAX_WALK per position, two best lengths plus the
// nearest), a backward dynamic-programming parse over integer bit costs
// from length-limited Huffman codes (package-merge), iterated twice from
// a greedy seed. All bounds are work counts, never the clock, so the
// output is deterministic. It only ever replaces the zlib result for a
// stream when the finished stream is strictly smaller.

// Bounded-work optimal-parse deflate (zopfli-style), deterministic.
// Emits a complete zlib stream. Work is bounded by fixed candidate caps,
// never by the clock.

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

const LEN_SYM = new Int32Array(259);
const LEN_VAL = new Int32Array(259);
for (let s = 0; s < 29; s++) {
  const lo = LEN_BASE[s], hi = s === 28 ? 258 : LEN_BASE[s] + (1 << LEN_EXTRA[s]) - 1;
  for (let l = lo; l <= hi && l <= 258; l++) { LEN_SYM[l] = s; LEN_VAL[l] = l - lo; }
}
const DIST_SYM = new Int32Array(32769);
const DIST_VAL = new Int32Array(32769);
for (let s = 0; s < 30; s++) {
  const lo = DIST_BASE[s], hi = DIST_BASE[s] + (1 << DIST_EXTRA[s]) - 1;
  for (let d = lo; d <= hi; d++) { DIST_SYM[d] = s; DIST_VAL[d] = d - lo; }
}

// ---- length-limited Huffman code lengths via package-merge ----
function limitedLengths(freq, maxbits) {
  const n = freq.length;
  const lengths = new Int32Array(n);
  const leaves = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) leaves.push({ w: freq[i], sym: i, l: null, r: null });
  leaves.sort((a, b) => a.w - b.w || a.sym - b.sym);
  const K = leaves.length;
  if (K === 0) return lengths;
  if (K === 1) { lengths[leaves[0].sym] = 1; return lengths; }
  let chain = leaves;
  for (let level = 1; level < maxbits; level++) {
    const packaged = [];
    for (let i = 0; i + 1 < chain.length; i += 2) packaged.push({ w: chain[i].w + chain[i + 1].w, sym: -1, l: chain[i], r: chain[i + 1] });
    const merged = [];
    let a = 0, b = 0;
    while (a < leaves.length || b < packaged.length) {
      if (b >= packaged.length || (a < leaves.length && leaves[a].w <= packaged[b].w)) merged.push(leaves[a++]);
      else merged.push(packaged[b++]);
    }
    chain = merged;
  }
  const take = 2 * K - 2;
  const stack = [];
  for (let i = 0; i < take && i < chain.length; i++) stack.push(chain[i]);
  while (stack.length) {
    const node = stack.pop();
    if (node.sym >= 0) lengths[node.sym]++;
    else { stack.push(node.l); stack.push(node.r); }
  }
  return lengths;
}

// Ensure at least two codes so the Huffman code is complete (deflate
// rejects a lone 1-bit code in the distance and code-length alphabets).
function fixupLengths(lengths) {
  let used = 0, firstUnused = -1;
  for (let i = 0; i < lengths.length; i++) {
    if (lengths[i] > 0) used++;
    else if (firstUnused < 0) firstUnused = i;
  }
  if (used === 0) { lengths[0] = 1; lengths[1] = 1; }
  else if (used === 1) { lengths[firstUnused] = 1; }
  return lengths;
}

function canonicalCodes(lengths) {
  let maxlen = 0;
  for (const l of lengths) if (l > maxlen) maxlen = l;
  const blCount = new Int32Array(maxlen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const next = new Int32Array(maxlen + 1);
  let code = 0;
  for (let b = 1; b <= maxlen; b++) { code = (code + blCount[b - 1]) << 1; next[b] = code; }
  const codes = new Int32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) codes[i] = next[lengths[i]]++;
  return codes;
}
function revBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>= 1; }
  return r;
}

class BitWriter {
  constructor() { this.bytes = []; this.acc = 0; this.n = 0; }
  bits(value, count) {
    this.acc |= value << this.n; this.n += count;
    while (this.n >= 8) { this.bytes.push(this.acc & 255); this.acc >>= 8; this.n -= 8; }
  }
  code(codeVal, len) { this.bits(revBits(codeVal, len), len); }
  finish() { if (this.n > 0) { this.bytes.push(this.acc & 255); this.acc = 0; this.n = 0; } return Uint8Array.from(this.bytes); }
}

function adler32(data) {
  let a = 1, b = 0;
  for (let i = 0; i < data.length; i++) {
    a += data[i]; b += a;
    if ((i & 8191) === 8191) { a %= 65521; b %= 65521; }
  }
  a %= 65521; b %= 65521;
  return ((b << 16) | a) >>> 0;
}

const BLOCK = 1 << 19;
const HASH_BITS = 15, HASH_SIZE = 1 << HASH_BITS;
const MAX_WALK = 64;           // hash-chain candidates examined per position (work bound)
const GOOD_LEN = 128;        // stop walking once a match this long is found
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

const FIXED_LIT = new Int32Array(288);
for (let i = 0; i < 288; i++) FIXED_LIT[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
const FIXED_DIST = new Int32Array(32).fill(5);

function blockDataBits(tokens, litFreq, distFreq, litLen, distLen) {
  let bits = 0;
  for (let s = 0; s < 288; s++) bits += litFreq[s] * litLen[s];
  for (let s = 0; s < 30; s++) bits += distFreq[s] * distLen[s];
  for (let t = 0; t < tokens.n; t++) {
    const len = tokens.len[t];
    if (len >= 3) bits += LEN_EXTRA[LEN_SYM[len]] + DIST_EXTRA[DIST_SYM[tokens.dist[t]]];
  }
  return bits;
}

function rleLengths(seq) {
  const out = []; const freq = new Int32Array(19);
  const emit = (sym, val) => { out.push({ sym, val }); freq[sym]++; };
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const u = Math.min(r, 138); emit(18, u - 11); r -= u; }
      if (r >= 3) { emit(17, r - 3); r = 0; }
      while (r-- > 0) emit(0, 0);
    } else {
      emit(v, 0);
      let r = run - 1;
      while (r >= 3) { const u = Math.min(r, 6); emit(16, u - 3); r -= u; }
      while (r-- > 0) emit(v, 0);
    }
    i += run;
  }
  return { out, freq };
}

function dynamicHeader(litLen, distLen) {
  let hlit = 288; while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30; while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const seq = [...litLen.slice(0, hlit), ...distLen.slice(0, hdist)];
  const { out, freq } = rleLengths(seq);
  const clLen = fixupLengths(limitedLengths(freq, 7));
  let hclen = 19; while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 3 + 5 + 5 + 4 + (hclen - 4) * 3;
  for (const { sym } of out) {
    bits += clLen[sym];
    if (sym === 16) bits += 2; else if (sym === 17) bits += 3; else if (sym === 18) bits += 7;
  }
  return { bits, hlit, hdist, hclen, rle: out, clLen, litLen, distLen };
}

function writeBlock(bw, tokens, last, dyn) {
  let litLen, distLen;
  if (dyn) {
    litLen = dyn.litLen; distLen = dyn.distLen;
    bw.bits(last ? 1 : 0, 1); bw.bits(2, 2);
    bw.bits(dyn.hlit - 257, 5); bw.bits(dyn.hdist - 1, 5); bw.bits(dyn.hclen - 4, 4);
    const clCodes = canonicalCodes(dyn.clLen);
    for (let i = 0; i < dyn.hclen; i++) bw.bits(dyn.clLen[CL_ORDER[i]], 3);
    for (const { sym, val } of dyn.rle) {
      bw.code(clCodes[sym], dyn.clLen[sym]);
      if (sym === 16) bw.bits(val, 2); else if (sym === 17) bw.bits(val, 3); else if (sym === 18) bw.bits(val, 7);
    }
  } else {
    litLen = FIXED_LIT; distLen = FIXED_DIST;
    bw.bits(last ? 1 : 0, 1); bw.bits(1, 2);
  }
  const litCodes = canonicalCodes(litLen);
  const distCodes = canonicalCodes(distLen);
  for (let t = 0; t < tokens.n; t++) {
    const len = tokens.len[t];
    if (len === 1) {
      const b = tokens.lit[t];
      bw.code(litCodes[b], litLen[b]);
    } else {
      const ls = LEN_SYM[len];
      bw.code(litCodes[257 + ls], litLen[257 + ls]);
      if (LEN_EXTRA[ls] > 0) bw.bits(LEN_VAL[len], LEN_EXTRA[ls]);
      const d = tokens.dist[t], ds = DIST_SYM[d];
      bw.code(distCodes[ds], distLen[ds]);
      if (DIST_EXTRA[ds] > 0) bw.bits(DIST_VAL[d], DIST_EXTRA[ds]);
    }
  }
  bw.code(litCodes[256], litLen[256]);
}

function makeBufs() {
  return {
    d1: new Int32Array(BLOCK), l1: new Uint16Array(BLOCK),
    d2: new Int32Array(BLOCK), l2: new Uint16Array(BLOCK),
    d3: new Int32Array(BLOCK), l3: new Uint16Array(BLOCK),
    litCost: new Int32Array(288), distCost: new Int32Array(30),
    cost: new Int32Array(BLOCK + 1), chLen: new Uint16Array(BLOCK), chDist: new Int32Array(BLOCK),
    tLen: new Int32Array(BLOCK), tLit: new Int32Array(BLOCK), tDist: new Int32Array(BLOCK),
  };
}

// Forward pass: fill candidate buffers for block [b0, b1). Runs once per block.
function findMatches(data, b0, b1, head, prev, bufs) {
  const n = data.length;
  const { d1, l1, d2, l2, d3, l3 } = bufs;
  for (let i = b0; i < b1; i++) {
    const bi = i - b0;
    let bd1 = 0, bl1 = 0, bd2 = 0, bl2 = 0, bd3 = 0, bl3 = 0;
    if (i + 3 <= n) {
      const h = (Math.imul((data[i] << 16) ^ (data[i + 1] << 8) ^ data[i + 2], 2654435761) >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
      let cand = head[h];
      let walk = 0;
      const maxLen = Math.min(258, b1 - i);
      while (cand >= 0 && walk < MAX_WALK) {
        const dist = i - cand;
        if (dist > 32768) break;
        if (bl1 === 0 || data[cand + bl1] === data[i + bl1]) {
          let len = 0;
          while (len < maxLen && data[cand + len] === data[i + len]) len++;
          if (len >= 3) {
            if (bd3 === 0) { bd3 = dist; bl3 = len; } // nearest match
            if (len > bl1 || (len === bl1 && dist < bd1)) { bd2 = bd1; bl2 = bl1; bd1 = dist; bl1 = len; if (len >= GOOD_LEN) break; }
            else if (len > bl2 || (len === bl2 && dist < bd2)) { bd2 = dist; bl2 = len; }
          }
        }
        cand = prev[cand]; walk++;
      }
      prev[i] = head[h]; head[h] = i;
    }
    d1[bi] = bd1; l1[bi] = bl1; d2[bi] = bd2; l2[bi] = bl2; d3[bi] = bd3; l3[bi] = bl3;
  }
}

// Greedy parse over the stored candidates; used to seed symbol frequencies.
function greedyFreqs(data, b0, b1, bufs) {
  const size = b1 - b0;
  const { d1, l1 } = bufs;
  const litFreq = new Int32Array(288), distFreq = new Int32Array(30);
  let bi = 0;
  while (bi < size) {
    const ml = l1[bi];
    if (ml >= 3) { litFreq[257 + LEN_SYM[ml]]++; distFreq[DIST_SYM[d1[bi]]]++; bi += ml; }
    else { litFreq[data[b0 + bi]]++; bi += 1; }
  }
  litFreq[256]++;
  return { litFreq, distFreq };
}

// DP optimal parse over the stored candidates with given integer bit costs.
function dpParse(data, b0, b1, litLenC, distLenC, bufs) {
  const size = b1 - b0;
  const { d1, l1, d2, l2, d3, l3, cost, chLen, chDist, tLen, tLit, tDist } = bufs;
  // symbols with no code in the model cost the maximum length, never zero:
  // a zero cost would make the DP prefer tokens the model cannot price
  const litCost = bufs.litCost, distCost = bufs.distCost;
  for (let s = 0; s < 288; s++) litCost[s] = litLenC[s] > 0 ? litLenC[s] : 15;
  for (let s = 0; s < 30; s++) distCost[s] = distLenC[s] > 0 ? distLenC[s] : 15;
  cost[size] = 0;
  for (let bi = size - 1; bi >= 0; bi--) {
    const i = b0 + bi;
    let best = litCost[data[i]] + cost[bi + 1];
    let bl = 1, bd = 0;
    for (let c = 0; c < 3; c++) {
      const d = c === 0 ? d1[bi] : c === 1 ? d2[bi] : d3[bi];
      const ml = c === 0 ? l1[bi] : c === 1 ? l2[bi] : l3[bi];
      if (ml < 3) continue;
      const ds = DIST_SYM[d];
      const base = distCost[ds] + DIST_EXTRA[ds];
      if (c > 0) {
        // secondary candidates: only their longest length is evaluated
        const s = LEN_SYM[ml];
        const v = litCost[257 + s] + LEN_EXTRA[s] + base + cost[bi + ml];
        if (v < best) { best = v; bl = ml; bd = d; }
        continue;
      }
      for (let s = 0; s < 29; s++) {
        if (LEN_BASE[s] > ml) break;
        let len = LEN_BASE[s] + (1 << LEN_EXTRA[s]) - 1;
        if (len > ml) len = ml;
        const v = litCost[257 + s] + LEN_EXTRA[s] + base + cost[bi + len];
        if (v < best) { best = v; bl = len; bd = d; }
      }
    }
    cost[bi] = best; chLen[bi] = bl; chDist[bi] = bd;
  }
  const litFreq = new Int32Array(288), distFreq = new Int32Array(30);
  let tn = 0, bi = 0;
  while (bi < size) {
    const len = chLen[bi];
    if (len === 1) { const b = data[b0 + bi]; tLen[tn] = 1; tLit[tn] = b; tDist[tn] = 0; litFreq[b]++; tn++; bi += 1; }
    else { const d = chDist[bi]; tLen[tn] = len; tLit[tn] = 0; tDist[tn] = d; litFreq[257 + LEN_SYM[len]]++; distFreq[DIST_SYM[d]]++; tn++; bi += len; }
  }
  litFreq[256]++;
  return { tokens: { n: tn, len: tLen.slice(0, tn), lit: tLit.slice(0, tn), dist: tDist.slice(0, tn) }, litFreq, distFreq };
}

function deflateOptimal(data, iterations = 2) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(Math.max(n, 1)).fill(-1);
  const bufs = makeBufs();
  const bw = new BitWriter();
  bw.bits(0x78, 8); bw.bits(0xDA, 8);
  if (n === 0) {
    bw.bits(1, 1); bw.bits(1, 2);
    const c = canonicalCodes(FIXED_LIT);
    bw.code(c[256], FIXED_LIT[256]);
  }
  for (let b0 = 0; b0 < n; b0 += BLOCK) {
    const b1 = Math.min(n, b0 + BLOCK);
    const last = b1 >= n;
    findMatches(data, b0, b1, head, prev, bufs);
    // seed the cost model from a greedy parse's frequencies
    const seed = greedyFreqs(data, b0, b1, bufs);
    let costLit = limitedLengths(seed.litFreq, 15);
    let costDist = fixupLengths(limitedLengths(seed.distFreq, 15));
    let best = null;
    for (let it = 0; it < iterations; it++) {
      const parsed = dpParse(data, b0, b1, costLit, costDist, bufs);
      const encLit = limitedLengths(parsed.litFreq, 15);
      const encDist = fixupLengths(limitedLengths(parsed.distFreq, 15));
      const hdr = dynamicHeader(encLit, encDist);
      const dynBits = hdr.bits + blockDataBits(parsed.tokens, parsed.litFreq, parsed.distFreq, encLit, encDist);
      const fixBits = 3 + blockDataBits(parsed.tokens, parsed.litFreq, parsed.distFreq, FIXED_LIT, FIXED_DIST);
      const cand = dynBits <= fixBits
        ? { bits: dynBits, dyn: hdr, tokens: parsed.tokens }
        : { bits: fixBits, dyn: null, tokens: parsed.tokens };
      if (!best || cand.bits < best.bits) best = cand;
      costLit = encLit; costDist = encDist;
    }
    writeBlock(bw, best.tokens, last, best.dyn);
  }
  const body = bw.finish();
  const ad = adler32(data);
  const out = new Uint8Array(body.length + 4);
  out.set(body, 0);
  out[body.length] = (ad >>> 24) & 255; out[body.length + 1] = (ad >>> 16) & 255;
  out[body.length + 2] = (ad >>> 8) & 255; out[body.length + 3] = ad & 255;
  return out;
}

// --------------------------------------------------------------------------- main

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), squeeze(image.rgba, image.width, image.height));
}
