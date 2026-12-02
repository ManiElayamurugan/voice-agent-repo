// Generates the extension icons (static/icons/*.png) with no dependencies:
// a blue rounded square with two overlapping white speech bubbles.
import { deflateSync } from "node:zlib";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const out = join(dirname(fileURLToPath(import.meta.url)), "static", "icons");
mkdirSync(out, { recursive: true });

const crcTable = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
const crc32 = (buf) => {
  let c = 0xffffffff;
  for (const b of buf) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};
const chunk = (type, data) => {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
};

function png(size) {
  const S = 4; // supersampling
  const px = Buffer.alloc(size * (size * 4 + 1));
  const inRoundRect = (x, y, r) => {
    const cx = Math.min(Math.max(x, r), 1 - r), cy = Math.min(Math.max(y, r), 1 - r);
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r;
  };
  const inEllipse = (x, y, cx, cy, rx, ry) => ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;
  for (let y = 0; y < size; y++) {
    px[y * (size * 4 + 1)] = 0;
    for (let x = 0; x < size; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let sy = 0; sy < S; sy++) for (let sx = 0; sx < S; sx++) {
        const u = (x + (sx + 0.5) / S) / size, v = (y + (sy + 0.5) / S) / size;
        if (!inRoundRect(u, v, 0.22)) continue;
        let col = [26, 115, 232];
        const b1 = inEllipse(u, v, 0.4, 0.4, 0.25, 0.19) || (u > 0.24 && u < 0.36 && v > 0.5 && v < 0.68 && u - 0.24 < (0.68 - v) * 1.2);
        const b2 = inEllipse(u, v, 0.62, 0.6, 0.23, 0.17) || (u > 0.66 && u < 0.78 && v > 0.68 && v < 0.84 && 0.78 - u < (0.84 - v) * 1.4);
        if (b2) col = [255, 255, 255];
        else if (b1) col = [210, 228, 252];
        r += col[0]; g += col[1]; b += col[2]; a += 255;
      }
      const n = S * S, o = y * (size * 4 + 1) + 1 + x * 4, cov = a / 255 || 1;
      px[o] = r / cov; px[o + 1] = g / cov; px[o + 2] = b / cov; px[o + 3] = a / n;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0); ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; ihdr[9] = 6;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", ihdr), chunk("IDAT", deflateSync(px)), chunk("IEND", Buffer.alloc(0)),
  ]);
}

for (const s of [16, 32, 48, 128]) writeFileSync(join(out, `icon${s}.png`), png(s));
console.log("icons written to", out);
