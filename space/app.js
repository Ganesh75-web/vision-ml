import { decode, loadModel, predict } from "./model.js";

const EXAMPLES = [
  ["strawberry-leaf-scorch", "Strawberry___Leaf_scorch"],
  ["tomato-early-blight", "Tomato___Early_blight"],
  ["corn-northern-leaf-blight", "Corn_(maize)___Northern_Leaf_Blight"],
  ["blueberry-healthy", "Blueberry___healthy"],
  ["tomato-yellow-leaf-curl", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"],
  ["grape-black-rot", "Grape___Black_rot"],
];
const LOW_CONFIDENCE = 0.7;
const CROPS = {
  "Corn_(maize)": "Corn",
  "Cherry_(including_sour)": "Cherry",
  "Pepper,_bell": "Bell pepper",
};
const CONDITIONS = {
  "Haunglongbing_(Citrus_greening)": "Citrus greening",
  "Cercospora_leaf_spot Gray_leaf_spot": "Gray leaf spot",
  "Spider_mites Two-spotted_spider_mite": "Two-spotted spider mite",
  "Esca_(Black_Measles)": "Esca (black measles)",
  "Leaf_blight_(Isariopsis_Leaf_Spot)": "Isariopsis leaf spot",
  Tomato_Yellow_Leaf_Curl_Virus: "Yellow leaf curl virus",
  Tomato_mosaic_virus: "Mosaic virus",
};

const $ = (id) => document.getElementById(id);
const canvas = $("photo");
let model;
let latest = 0;

function names(label) {
  const [crop, condition] = label.split("___");
  const plain = condition.replaceAll("_", " ").trim().toLowerCase();
  return {
    crop: CROPS[crop] ?? crop,
    condition: CONDITIONS[condition] ?? plain[0].toUpperCase() + plain.slice(1),
  };
}

function fullName(label) {
  const { crop, condition } = names(label);
  return `${crop}: ${condition}`;
}

function percent(p) {
  return p > 0.999 ? "over 99.9%" : p < 0.001 ? "under 0.1%" : `${(p * 100).toFixed(1)}%`;
}

function drawPhoto(bitmap) {
  const scale = Math.min(1, 900 / Math.max(bitmap.width, bitmap.height));
  const w = (canvas.width = Math.round(bitmap.width * scale));
  const h = (canvas.height = Math.round(bitmap.height * scale));
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, w, h);
  // Dim what the model never sees: it reads the central 224/256 of the shorter side.
  const side = Math.min(w, h) * (224 / 256);
  const x = (w - side) / 2;
  const y = (h - side) / 2;
  ctx.fillStyle = "rgb(168 161 168 / 0.62)";
  ctx.beginPath();
  ctx.rect(0, 0, w, h);
  ctx.rect(x, y, side, side);
  ctx.fill("evenodd");
}

function message(title, detail = "") {
  $("crop").textContent = "";
  $("condition").textContent = title;
  $("detail").textContent = detail;
  $("truth").textContent = "";
  $("ranking").replaceChildren();
}

function showResult(probs, truth) {
  const ranked = probs.map((p, i) => ({ p, label: model.classes[i] })).sort((a, b) => b.p - a.p);
  const best = ranked[0];
  const { crop, condition } = names(best.label);
  $("crop").textContent = crop;
  $("condition").textContent = condition;
  $("detail").textContent =
    best.p < LOW_CONFIDENCE
      ? `Low confidence, ${percent(best.p)}. Treat this as a guess.`
      : `Confidence ${percent(best.p)}`;

  $("truth").textContent = !truth
    ? ""
    : truth === best.label
      ? "Correct: this matches the dataset label."
      : `Wrong: the dataset label is “${fullName(truth)}”.`;
  $("truth").classList.toggle("wrong", Boolean(truth) && truth !== best.label);

  $("ranking").replaceChildren(
    ...ranked.slice(0, 5).map(({ p, label }) => {
      const row = document.createElement("li");
      const name = document.createElement("span");
      const value = document.createElement("span");
      const bar = document.createElement("i");
      name.textContent = fullName(label);
      value.textContent = percent(p);
      bar.style.setProperty("--p", p);
      row.append(name, value, bar);
      return row;
    }),
  );
}

async function classify(blob, truth) {
  const turn = ++latest;
  let bitmap;
  try {
    bitmap = await decode(blob);
  } catch {
    if (turn === latest) {
      message("Can't open that file", "Use a JPEG, PNG or WebP photo. iPhone HEIC files need converting first.");
    }
    return;
  }
  if (turn !== latest) return;
  drawPhoto(bitmap);
  message("Reading the leaf…");
  await new Promise((resolve) => setTimeout(resolve, 30)); // let the photo paint first
  try {
    const probs = await predict(model, bitmap);
    if (turn === latest) showResult(probs, truth);
  } catch (error) {
    console.error(error);
    if (turn === latest) message("The model failed on this photo", "Try a smaller photo.");
  }
}

function selectExample(button) {
  for (const b of $("examples").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b === button));
  }
}

async function useExample(button, [file, label]) {
  selectExample(button);
  classify(await (await fetch(`examples/${file}.jpg`)).blob(), label);
}

function useFile(file) {
  if (!file || !model) return;
  selectExample(null);
  classify(file);
}

const buttons = EXAMPLES.map((example) => {
  const button = document.createElement("button");
  const img = document.createElement("img");
  img.src = `examples/${example[0]}.jpg`;
  img.alt = "";
  img.width = img.height = 256;
  button.type = "button";
  button.disabled = true;
  button.setAttribute("aria-pressed", "false");
  button.append(img, fullName(example[1]));
  button.addEventListener("click", () => useExample(button, example));
  $("examples").append(button);
  return button;
});

$("file").addEventListener("change", (event) => {
  useFile(event.target.files[0]);
  event.target.value = "";
});
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  useFile(event.dataTransfer.files[0]);
});
addEventListener("paste", (event) => useFile(event.clipboardData.files[0]));

try {
  model = await loadModel();
  $("file").disabled = false;
  for (const button of buttons) button.disabled = false;
  await useExample(buttons[0], EXAMPLES[0]);
} catch (error) {
  console.error(error);
  message("The model didn't load", "Check your connection and reload the page.");
}
