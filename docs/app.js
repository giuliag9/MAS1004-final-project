// The web app. It loads the model that src/export_web.py wrote and runs it
// here in the browser with ONNX Runtime Web. Nothing is uploaded.
//
// The model, the photo preparation and the self test come from the
// Assignment 1 page. toInput() prepares a photo with the same steps as
// prepare_image in src/data.py.

let model = null;      // the contents of model.json
let session = null;    // the network from model.onnx, ready to run

const $ = (id) => document.getElementById(id);

// How each category is shown. The keys are the folder names in data/clean.
const SHOWN = {
  eggs: "eggs",
  kimbap: "kimbap",
  meat: "meat",
  noodles_ramen: "noodles/ramen",
  pasta: "pasta",
  porridge: "porridge",
  rice_with_protein: "rice with protein",
  sandwich_burgers: "sandwich/burgers",
  soup: "soup",
};
const shown = (label) => SHOWN[label] || label;

// GitHub Pages cannot send the headers that multi-threaded WebAssembly needs,
// so run on one thread. For one photo at a time that is fast enough.
ort.env.wasm.numThreads = 1;

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

async function forward(input) {
  const crop = model.input.crop;
  const tensor = new ort.Tensor("float32", input, [1, 3, crop, crop]);
  const outputs = await session.run({ [model.input.name]: tensor });
  return Array.from(outputs[model.output.name].data);
}

function softmax(logits) {
  const biggest = Math.max(...logits);
  const exponentials = logits.map((v) => Math.exp(v - biggest));
  const total = exponentials.reduce((a, b) => a + b, 0);
  return exponentials.map((v) => v / total);
}

// ---------------------------------------------------------------------------
// Preparing a photo, the same way prepare_image does in Python
// ---------------------------------------------------------------------------

const scratch = document.createElement("canvas");

function resizeShorterSide(source, target) {
  // The shorter side becomes `target` and the shape is kept. Halving step by
  // step keeps much more of a large phone photo than one big jump, and lands
  // closer to what Pillow does in Python.
  let width = source.naturalWidth || source.width;
  let height = source.naturalHeight || source.height;
  const scale = target / Math.min(width, height);
  const finalWidth = width <= height ? target : Math.floor(width * scale);
  const finalHeight = width <= height ? Math.floor(height * scale) : target;

  let stage = document.createElement("canvas");
  stage.width = width;
  stage.height = height;
  stage.getContext("2d").drawImage(source, 0, 0, width, height);

  while (width >= finalWidth * 2 && height >= finalHeight * 2) {
    const next = document.createElement("canvas");
    next.width = Math.floor(width / 2);
    next.height = Math.floor(height / 2);
    const context = next.getContext("2d");
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.drawImage(stage, 0, 0, next.width, next.height);
    stage = next;
    width = next.width;
    height = next.height;
  }

  if (width === finalWidth && height === finalHeight) return stage;
  const last = document.createElement("canvas");
  last.width = finalWidth;
  last.height = finalHeight;
  const context = last.getContext("2d");
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(stage, 0, 0, finalWidth, finalHeight);
  return last;
}

function toInput(source) {
  const { resize, crop, mean, std } = model.input;
  const resized = resizeShorterSide(source, resize);

  // Cut out the crop x crop square in the middle.
  const left = Math.round((resized.width - crop) / 2);
  const top = Math.round((resized.height - crop) / 2);
  scratch.width = crop;
  scratch.height = crop;
  const context = scratch.getContext("2d", { willReadFrequently: true });
  context.clearRect(0, 0, crop, crop);
  context.drawImage(resized, left, top, crop, crop, 0, 0, crop, crop);
  const pixels = context.getImageData(0, 0, crop, crop).data;

  // Divide by 255, subtract the mean and divide by the standard deviation of
  // each channel, and put the channels first.
  const area = crop * crop;
  const values = new Float32Array(3 * area);
  for (let p = 0; p < area; p++) {
    for (let c = 0; c < 3; c++) {
      values[c * area + p] = (pixels[p * 4 + c] / 255 - mean[c]) / std[c];
    }
  }
  return values;
}

function loadImage(source) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = source;
  });
}

// A photo's pixels as Python reads them. Many photos, iPhone photos among
// them, carry a colour profile. Browsers apply it and shift the colours, but
// Pillow in Python ignores it, so training saw the colours without it. So the
// profile is cut out of the file before the browser reads it, which works in
// every browser. The rotation tag stays, so photos are still turned the right
// way up.
function withoutColourProfile(bytes) {
  const b = new Uint8Array(bytes);
  // JPEG: drop the APP2 segments that hold an ICC profile.
  if (b[0] === 0xff && b[1] === 0xd8) {
    const kept = [b.subarray(0, 2)];
    let i = 2;
    while (i + 4 <= b.length && b[i] === 0xff) {
      const marker = b[i + 1];
      if (marker === 0xda) break;  // the image data starts: keep everything
      const length = (b[i + 2] << 8) | b[i + 3];
      const end = i + 2 + length;
      const isProfile = marker === 0xe2 &&
        String.fromCharCode(...b.subarray(i + 4, i + 15)) === "ICC_PROFILE";
      if (!isProfile) kept.push(b.subarray(i, end));
      i = end;
    }
    kept.push(b.subarray(i));
    return new Blob(kept, { type: "image/jpeg" });
  }
  // PNG: drop the chunks that describe colours (iCCP, sRGB, gAMA, cHRM).
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) {
    const kept = [b.subarray(0, 8)];
    let i = 8;
    while (i + 8 <= b.length) {
      const length = ((b[i] << 24) | (b[i + 1] << 16) | (b[i + 2] << 8) | b[i + 3]) >>> 0;
      const type = String.fromCharCode(...b.subarray(i + 4, i + 8));
      const end = i + 12 + length;
      if (!["iCCP", "sRGB", "gAMA", "cHRM"].includes(type)) kept.push(b.subarray(i, end));
      i = end;
    }
    return new Blob(kept, { type: "image/png" });
  }
  return new Blob([b]);
}

async function decode(blob) {
  const plain = withoutColourProfile(await blob.arrayBuffer());
  try {
    return await createImageBitmap(plain, {
      colorSpaceConversion: "none",
      imageOrientation: "from-image",
    });
  } catch (error) {
    return loadImage(URL.createObjectURL(plain));  // an older browser
  }
}

// ---------------------------------------------------------------------------
// The self test: does the browser agree with Python?
// ---------------------------------------------------------------------------

async function runSelfTest(cases) {
  let worst = 0;
  for (const test of cases) {
    const blob = await (await fetch("data:image/png;base64," + test.png)).blob();
    const got = await forward(toInput(await decode(blob)));
    for (let i = 0; i < got.length; i++) {
      worst = Math.max(worst, Math.abs(got[i] - test.logits[i]));
    }
  }
  const status = $("selftest");
  if (worst < 0.02) {
    status.className = "status ok";
    status.textContent = `Model check passed: the browser agrees with Python ` +
      `(largest gap ${worst.toFixed(4)}).`;
  } else {
    status.className = "status bad";
    status.textContent = `Model check FAILED: the browser and Python disagree ` +
      `by ${worst.toFixed(3)}. The answers in this app are not to be trusted.`;
  }
}

// ---------------------------------------------------------------------------
// The steps of the app
// ---------------------------------------------------------------------------

const today = {
  guess: null,        // the model's answer: { label, p }
  ranked: [],         // every category with its probability, best first
  lunch: null,        // the category I confirmed or chose, or "other"
  otherText: "",      // what I wrote for an "other" lunch, if anything
};

function show(...steps) {
  for (const id of ["stepPhoto", "stepGuess", "stepCorrect", "stepOther", "stepDinner"]) {
    $(id).hidden = !steps.includes(id);
  }
}

$("pick").onclick = () => $("file").click();

$("file").onchange = async (event) => {
  const chosen = event.target.files[0];
  event.target.value = "";  // so the same photo can be chosen again
  if (!chosen) return;
  $("photo").src = URL.createObjectURL(chosen);
  const image = await decode(chosen);

  const probabilities = softmax(await forward(toInput(image)));
  today.ranked = model.labels
    .map((label, index) => ({ label, p: probabilities[index] }))
    .sort((a, b) => b.p - a.p);
  today.guess = today.ranked[0];
  today.lunch = null;
  today.otherText = "";

  $("guess").textContent = `Is this ${shown(today.guess.label)}?`;
  show("stepGuess");
};

$("yes").onclick = () => chooseLunch(today.guess.label);

$("no").onclick = () => {
  // The model's second guess comes first and bigger, then the rest, then
  // "other".
  const [, second, ...rest] = today.ranked;
  const buttons = [];
  const button = (text, onClick, className = "") => {
    const b = document.createElement("button");
    b.textContent = text;
    b.className = className;
    b.onclick = onClick;
    buttons.push(b);
  };
  button(shown(second.label), () => chooseLunch(second.label), "second");
  for (const item of rest.sort((a, b) => shown(a.label).localeCompare(shown(b.label)))) {
    button(shown(item.label), () => chooseLunch(item.label));
  }
  button("other", () => show("stepOther"));
  $("choices").replaceChildren(...buttons);
  show("stepCorrect");
};

$("otherSave").onclick = () => {
  today.otherText = $("otherText").value.trim();
  chooseLunch("other");
};
$("otherSkip").onclick = () => {
  today.otherText = "";
  chooseLunch("other");
};

function chooseLunch(label) {
  today.lunch = label;
  $("otherText").value = "";
  const lunch = label === "other"
    ? (today.otherText ? `other (${today.otherText})` : "other")
    : shown(label);
  $("lunchWas").textContent = `Lunch: ${lunch}`;
  $("dinner").textContent = suggestDinner(label);
  show("stepDinner");
}

// The dinner rules go here, once they are written (rules.md).
function suggestDinner(lunch) {
  return "Coming soon: the suggestion will follow my rules.";
}

$("again").onclick = () => show("stepPhoto");

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

async function start() {
  try {
    const modelResponse = await fetch("model.json");
    if (!modelResponse.ok) throw new Error("model.json not found");
    model = await modelResponse.json();

    $("pick").textContent = "Loading the model…";
    session = await ort.InferenceSession.create("model.onnx", {
      executionProviders: ["wasm"],
    });
    $("pick").textContent = "Photo of my lunch";
    $("pick").disabled = false;

    const selfTestResponse = await fetch("selftest.json");
    if (selfTestResponse.ok) {
      await runSelfTest((await selfTestResponse.json()).cases);
    } else {
      $("selftest").textContent = "Model check: selftest.json is missing.";
    }
  } catch (error) {
    $("pick").textContent = "The model could not be loaded";
    $("selftest").className = "status bad";
    $("selftest").textContent = "Could not load model.json and model.onnx. " +
      "They have to be in the same folder as this page. (" + error.message + ")";
  }
}

start();
