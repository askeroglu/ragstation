/**
 * Generates the OCR error-rate measurement corpus into test/ocr-eval/corpus/ (`npx tsx scripts/make-ocr-eval-fixtures.ts`).
 *
 * Every fixture is a scanned page drawn from text held in this file, so the correct text is exact by construction:
 * the `<name>.truth.txt` next to each PNG is the very string the pixels were drawn from, not a transcription typed
 * afterwards. The raster/PNG helpers are the ones of make-sample-documents.ts, copied so the two generators stay
 * independent; the measurement itself is scripts/ocr-eval.ts.
 *
 * The pages are clean synthetic scans. That is deliberate — the measurement compares language settings against one
 * another (Turkish letters with eng alone against eng,tur, the question the roadmap asks), not one scanner against
 * another, and a page no engine could read would say nothing about the language data. The text of each language is
 * dense in the letters that decide it: ş, ğ, ı, İ, ç, ö, ü for Turkish; ä, ö, ü, ß for German.
 *
 * The generated files are committed; running this script again reproduces them byte for byte (no clocks, no
 * randomness).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { crc32, deflateSync } from "node:zlib";
import { createCanvas } from "@napi-rs/canvas";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outDir = path.join(root, "test", "ocr-eval", "corpus");

function write(name: string, content: string | Buffer): void {
  fs.writeFileSync(path.join(outDir, name), content);
  console.log(`wrote ${name} (${Buffer.byteLength(content)} bytes)`);
}

type Raster = { width: number; height: number; rgb: Buffer };

/** The raster text drawing of make-sample-documents.ts: sans-serif lines on a light paper tint. */
function drawText(lines: string[], options: { fontSize: number; lineStep: number; margin: number; minWidth?: number }): Raster {
  const canvas = createCanvas(1, 1);
  const measuring = canvas.getContext("2d");
  measuring.font = `${options.fontSize}px sans-serif`;
  const widest = Math.max(...lines.map((line) => measuring.measureText(line).width));
  const width = Math.ceil(Math.max(options.minWidth ?? 0, widest + options.margin * 2));
  const height = options.margin * 2 + (lines.length - 1) * options.lineStep + options.fontSize;

  const context = createCanvas(width, height).getContext("2d");
  context.fillStyle = "#f7f6f2";
  context.fillRect(0, 0, width, height);
  context.fillStyle = "#1b1b1b";
  context.font = `${options.fontSize}px sans-serif`;
  context.textBaseline = "top";
  lines.forEach((line, index) => context.fillText(line, options.margin, options.margin + index * options.lineStep));

  const rgba = context.getImageData(0, 0, width, height).data;
  const rgb = Buffer.alloc(width * height * 3);
  for (let source = 0, target = 0; source < rgba.length; source += 4, target += 3) {
    rgb[target] = rgba[source]!;
    rgb[target + 1] = rgba[source + 1]!;
    rgb[target + 2] = rgba[source + 2]!;
  }
  return { width, height, rgb };
}

function pngChunk(type: string, data: Buffer): Buffer {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, "latin1"), data]);
  const checksum = Buffer.alloc(4);
  checksum.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([length, body, checksum]);
}

/** A PNG of a raster: 8-bit true colour, every scanline with the "none" filter, one fixed zlib setting. */
function encodePng(raster: Raster): Buffer {
  const stride = raster.width * 3;
  const raw = Buffer.alloc((stride + 1) * raster.height);
  for (let y = 0; y < raster.height; y += 1) {
    raster.rgb.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(raster.width, 0);
  ihdr.writeUInt32BE(raster.height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // colour type: true colour
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", deflateSync(raw, { level: 6 })),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

/** The fixtures: file stem, the language the page is in, and its exact lines. */
const PAGES: Array<{ stem: string; language: string; lines: string[] }> = [
  {
    stem: "scan-eng-office-notice",
    language: "eng",
    lines: [
      "Office notice - archive room",
      "",
      "The archive room closes at 18:00 on weekdays. Boxes",
      "leaving the room are signed out at the front desk,",
      "and the register is checked every Friday morning.",
      "",
      "Archive code of this notice: CRANBERRY-512.",
    ],
  },
  {
    stem: "scan-tur-saha-raporu",
    language: "tur",
    lines: [
      "Saha raporu - Iğdır şantiyesi",
      "",
      "Iğdır'daki çalışma arkadaşlarımız şantiye girişindeki",
      "güvenliği sıkılaştırdı. Öğün saatlerinde sığınak çevresinde",
      "kısıtlı alan bulunduğundan, ağır iş makineleri ölçüm",
      "cihazlarına yaklaştırılmıyor. İş güvenliği uzmanı düşük",
      "ışık koşullarında yüksek dikkat istediğini vurguladı.",
      "",
      "Raporun arşiv kodu: ŞAFAK-ğüş-731.",
    ],
  },
  {
    stem: "scan-deu-betriebsanweisung",
    language: "deu",
    lines: [
      "Betriebsanweisung - Lager Süd",
      "",
      "Große Geräte dürfen die Lagerhalle nur über das nördliche",
      "Tor verlassen. Fußgänger benutzen ausschließlich die",
      "gekennzeichneten Wege; bei Nebel gilt erhöhte Vorsicht.",
      "Die tägliche Prüfung der Waage erfolgt vor Öffnung.",
      "",
      "Archivcode dieser Anweisung: MÜLLER-ÄÖÜ-208.",
    ],
  },
];

function main(): void {
  fs.mkdirSync(outDir, { recursive: true });
  for (const page of PAGES) {
    write(`${page.stem}.png`, encodePng(drawText(page.lines, { fontSize: 34, lineStep: 58, margin: 120, minWidth: 1400 })));
    write(`${page.stem}.truth.txt`, `${page.lines.join("\n")}\n`);
    write(`${page.stem}.language`, `${page.language}\n`);
  }
}

main();
