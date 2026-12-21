#!/usr/bin/env node
// Use the original transparent portrait embedded in docs/assets/readme/voice-flow.svg.
// Keep a byte-for-byte copy in build/ so README changes can't silently change the app icon.
// https://github.com/kkcc-1/Alicization/blob/d596c330c92ca86294ee76f7f0c0e36672461fce/docs/assets/readme/voice-flow.svg
//
//   build/generated/icon.ico          16..256 px, used by electron-builder (installer, shortcuts, exe resource)
//   build/generated/icon.png          512 px
//   src/renderer/public/brand/*.png   app-32/64/128/256 and tray-<state>[@2x].png (idle / listening / speaking /
//                                     thinking / error / offline), loaded by the main process from the renderer bundle
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { crc32, deflateSync } from 'node:zlib';
import webp from '@cwasm/webp';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const SRC = resolve(root, 'build/alice-avatar.webp');
const OUT_BUILD = resolve(root, 'build/generated');
const OUT_PUBLIC = resolve(root, 'src/renderer/public/brand');

// state colours: keep in sync with src/shared/status.ts (STATUS_COLORS)
const TRAY_STATES = {
  idle: null,
  listening: [56, 189, 248],
  thinking: [167, 139, 250],
  speaking: [242, 179, 61],
  tool: [52, 211, 153],
  error: [239, 68, 68],
  offline: [148, 163, 184],
};

const src = webp.decode(readFileSync(SRC));

// Premultiply before filtering so transparent pixels don't leave dark edges on the hair.
const rgba = Float32Array.from(src.data);
for (let i = 0; i < rgba.length; i += 4) {
  const alpha = rgba[i + 3] / 255;
  rgba[i] *= alpha;
  rgba[i + 1] *= alpha;
  rgba[i + 2] *= alpha;
  rgba[i + 3] = alpha;
}

/** Bilinear portrait sample over a blue tile. The background stays fixed at every zoom level. */
function sample(u, v, shade) {
  const x = Math.min(src.width - 1, Math.max(0, u * src.width - 0.5));
  const y = Math.min(src.height - 1, Math.max(0, v * src.height - 0.5));
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const x1 = Math.min(src.width - 1, x0 + 1), y1 = Math.min(src.height - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const px = (xx, yy, c) => rgba[(yy * src.width + xx) * 4 + c];
  const out = [0, 0, 0, 0];
  for (let c = 0; c < 4; c++) {
    const a = px(x0, y0, c) * (1 - fx) + px(x1, y0, c) * fx;
    const b = px(x0, y1, c) * (1 - fx) + px(x1, y1, c) * fx;
    out[c] = a * (1 - fy) + b * fy;
  }
  const bg = 1 - out[3];
  out[0] += bg * (154 - 104 * shade);
  out[1] += bg * (208 - 138 * shade);
  out[2] += bg * (255 - 88 * shade);
  return out;
}

/**
 * Render a size x size RGBA image. shape: 'squircle' (rounded square, app icon) or 'circle' (tray).
 * Keep the hair curl and bow in large icons. Frame the face tightly in the tray and title bar.
 */
function render(size, { shape = 'squircle', dot = null } = {}) {
  const img = new Uint8Array(size * size * 4);
  const tray = shape === 'circle';
  const radius = tray ? 0.5 : 0.23;
  const crop = tray || size <= 24 ? 0.63 : size <= 48 ? 0.76 : 0.96;
  const left = tray ? 0.285 : (1 - crop) * 0.68;
  const top = tray ? 0.235 : (1 - crop) * 0.71 - 0.055;
  const ss = Math.max(4, Math.ceil(src.width * crop / size));
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let sy = 0; sy < ss; sy++) {
        for (let sx = 0; sx < ss; sx++) {
          const u = (x + (sx + 0.5) / ss) / size;
          const v = (y + (sy + 0.5) / ss) / size;
          const d = dot ? Math.hypot(u - dot.cx, v - dot.cy) : Infinity;
          let col;
          if (dot && d <= dot.r + dot.ring) {
            col = d <= dot.r ? dot.color : [255, 255, 255];
          } else {
            if (!inside(u, v, radius)) continue;
            col = sample(left + u * crop, top + v * crop, 0.35 * u + 0.65 * v);
          }
          r += col[0]; g += col[1]; b += col[2]; a += 1;
        }
      }
      const i = (y * size + x) * 4;
      const n = ss * ss;
      if (a > 0) { img[i] = r / a; img[i + 1] = g / a; img[i + 2] = b / a; }
      img[i + 3] = Math.round((a / n) * 255);
    }
  }
  return img;
}

function inside(u, v, radius) {
  if (radius >= 0.5) return Math.hypot(u - 0.5, v - 0.5) <= 0.5;
  const cx = Math.min(Math.max(u, radius), 1 - radius);
  const cy = Math.min(Math.max(v, radius), 1 - radius);
  return Math.hypot(u - cx, v - cy) <= radius;
}

function png(size, rgba) {
  const raw = Buffer.alloc((size * 4 + 1) * size);
  for (let y = 0; y < size; y++) {
    raw[y * (size * 4 + 1)] = 0;
    Buffer.from(rgba.buffer, rgba.byteOffset + y * size * 4, size * 4).copy(raw, y * (size * 4 + 1) + 1);
  }
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td) >>> 0);
    return Buffer.concat([len, td, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0); ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; ihdr[9] = 6; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw, { level: 9 })), chunk('IEND', Buffer.alloc(0)),
  ]);
}

function ico(entries) {
  // ICONDIR + ICONDIRENTRY[] + PNG payloads (Vista+ accepts PNG-compressed entries at every size)
  const head = Buffer.alloc(6 + 16 * entries.length);
  head.writeUInt16LE(0, 0); head.writeUInt16LE(1, 2); head.writeUInt16LE(entries.length, 4);
  let offset = head.length;
  entries.forEach(({ size, data }, i) => {
    const o = 6 + i * 16;
    head[o] = size >= 256 ? 0 : size; head[o + 1] = size >= 256 ? 0 : size;
    head[o + 2] = 0; head[o + 3] = 0;
    head.writeUInt16LE(1, o + 4); head.writeUInt16LE(32, o + 6);
    head.writeUInt32LE(data.length, o + 8); head.writeUInt32LE(offset, o + 12);
    offset += data.length;
  });
  return Buffer.concat([head, ...entries.map((e) => e.data)]);
}

mkdirSync(OUT_BUILD, { recursive: true });
mkdirSync(OUT_PUBLIC, { recursive: true });

const icoSizes = [16, 24, 32, 48, 64, 128, 256];
const icoEntries = icoSizes.map((size) => ({ size, data: png(size, render(size, { shape: 'squircle' })) }));
writeFileSync(resolve(OUT_BUILD, 'icon.ico'), ico(icoEntries));
const large = png(512, render(512, { shape: 'squircle' }));
writeFileSync(resolve(OUT_BUILD, 'icon.png'), large);
const iconBlocks = [['ic07', icoEntries.find(e => e.size === 128).data], ['ic08', icoEntries.at(-1).data], ['ic09', large]]
  .map(([type, data]) => {
    const header = Buffer.alloc(8);
    header.write(type);
    header.writeUInt32BE(data.length + 8, 4);
    return Buffer.concat([header, data]);
  });
const macIcon = Buffer.concat([Buffer.from('icns    '), ...iconBlocks]);
macIcon.writeUInt32BE(macIcon.length, 4);
writeFileSync(resolve(OUT_BUILD, 'icon.icns'), macIcon);
for (const size of [32, 64, 128, 256]) {
  writeFileSync(resolve(OUT_PUBLIC, `app-${size}.png`), png(size, render(size, { shape: 'squircle' })));
}
for (const [state, color] of Object.entries(TRAY_STATES)) {
  for (const [suffix, size] of [['', 16], ['@2x', 32]]) {
    const dot = color ? { cx: 0.76, cy: 0.76, r: 0.16, ring: 0.055, color } : null;
    writeFileSync(resolve(OUT_PUBLIC, `tray-${state}${suffix}.png`), png(size, render(size, { shape: 'circle', dot })));
  }
}
console.log(`make-icons: icon.ico (${icoSizes.join('/')}), icon.png, ${Object.keys(TRAY_STATES).length * 2} tray icons`);
