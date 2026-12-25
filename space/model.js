// Runs the classifier in the browser. Preprocessing reproduces the Python eval transform
// (torchvision Resize(256) on a PIL image, CenterCrop(224), ImageNet normalisation), because a
// browser's own canvas scaling gives different pixels and so different answers.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";

const HUB = "https://huggingface.co/wargunashes/plantvillage-effnet-b0/resolve/main";
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const RESIZE = 256;
const CROP = 224;
const MAX_PIXELS = 12e6; // iOS Safari refuses larger canvases

ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which Spaces do not set

async function get(name) {
  const res = await fetch(`${HUB}/${name}`);
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  return res;
}

export async function loadModel() {
  const [weights, classes] = await Promise.all([
    get("plantvillage_effnet_b0.onnx").then((r) => r.arrayBuffer()),
    get("class_names.json").then((r) => r.json()),
  ]);
  const session = await ort.InferenceSession.create(weights, { executionProviders: ["wasm"] });
  return { session, classes };
}

function readPixels(bitmap) {
  const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (bitmap.width * bitmap.height)));
  const width = Math.round(bitmap.width * scale);
  const height = Math.round(bitmap.height * scale);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, width, height);
  const { data } = ctx.getImageData(0, 0, width, height);
  const rgb = new Uint8ClampedArray(width * height * 3);
  for (let i = 0, j = 0; i < data.length; i += 4) {
    rgb[j++] = data[i];
    rgb[j++] = data[i + 1];
    rgb[j++] = data[i + 2];
  }
  return { rgb, width, height };
}

// One axis of PIL's antialiased bilinear resize: `lines` runs of `size` pixels.
function resizeAxis(src, size, newSize, lines, step, lineStep, outStep, outLineStep) {
  if (size === newSize && step === outStep && lineStep === outLineStep) return src;
  const out = new Uint8ClampedArray(newSize * lines * 3);
  const scale = size / newSize;
  const support = Math.max(scale, 1);
  for (let i = 0; i < newSize; i++) {
    const center = (i + 0.5) * scale;
    const lo = Math.max(0, Math.trunc(center - support + 0.5));
    const hi = Math.min(size, Math.trunc(center + support + 0.5));
    const weights = [];
    for (let k = lo; k < hi; k++) {
      weights.push(Math.max(0, 1 - Math.abs((k + 0.5 - center) / support)));
    }
    const total = weights.reduce((a, b) => a + b, 0);
    for (let line = 0; line < lines; line++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = lo; k < hi; k++) sum += src[line * lineStep + k * step + c] * weights[k - lo];
        out[line * outLineStep + i * outStep + c] = sum / total;
      }
    }
  }
  return out;
}

// Python's round() sends halves to the even neighbour.
function cropStart(size) {
  const floor = Math.floor((size - CROP) / 2);
  return (size - CROP) % 2 ? floor + (floor % 2) : floor;
}

function toTensor(bitmap) {
  const { rgb, width, height } = readPixels(bitmap);
  const short = Math.min(width, height);
  const w = width <= height ? RESIZE : Math.trunc((RESIZE * width) / short);
  const h = width <= height ? Math.trunc((RESIZE * height) / short) : RESIZE;
  const wide = resizeAxis(rgb, width, w, height, 3, width * 3, 3, w * 3);
  const small = resizeAxis(wide, height, h, w, w * 3, 3, w * 3, 3);

  const left = cropStart(w);
  const top = cropStart(h);
  const input = new Float32Array(3 * CROP * CROP);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < CROP; y++) {
      for (let x = 0; x < CROP; x++) {
        const value = small[((y + top) * w + x + left) * 3 + c] / 255;
        input[(c * CROP + y) * CROP + x] = (value - MEAN[c]) / STD[c];
      }
    }
  }
  return new ort.Tensor("float32", input, [1, 3, CROP, CROP]);
}

export function decode(blob) {
  return createImageBitmap(blob, { colorSpaceConversion: "none" });
}

/** Class probabilities for one image, in `classes` order. */
export async function predict({ session }, bitmap) {
  const { logits } = await session.run({ input: toTensor(bitmap) });
  const max = Math.max(...logits.data);
  const exp = Array.from(logits.data, (v) => Math.exp(v - max));
  const total = exp.reduce((a, b) => a + b, 0);
  return exp.map((v) => v / total);
}
