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
// History, kept on this phone only (localStorage). See rules.js for its shape.
// ---------------------------------------------------------------------------

const STORE = "dinnerFromLunch";

function loadStore() {
  try {
    const stored = JSON.parse(localStorage.getItem(STORE));
    if (stored && stored.days) return { weekend: {}, ...stored };
  } catch (error) { /* nothing stored yet, or unreadable */ }
  return { days: {}, weekend: {} };
}
function saveStore() {
  localStorage.setItem(STORE, JSON.stringify(store));
}
const store = loadStore();
const todayDate = () => Rules.toDay(new Date());

// ---------------------------------------------------------------------------
// The steps of the app
// ---------------------------------------------------------------------------

const today = {
  guess: null,        // the model's answer: { label, p }
  ranked: [],         // every category with its probability, best first
  otherText: "",      // what I wrote for an "other" lunch, if anything
};

function show(...steps) {
  for (const id of ["stepCheck", "stepAte", "stepPhoto", "stepGuess", "stepCorrect",
                    "stepOther", "stepNotAsk", "stepNot", "stepDinner", "stepChange"]) {
    $(id).hidden = !steps.includes(id);
  }
}

// Perla, the cat chef: each <span data-cat="face" data-size="width"> becomes her picture.
for (const place of document.querySelectorAll("[data-cat]")) {
  place.outerHTML = Perla.cat(place.dataset.cat, Number(place.dataset.size));
}
$("today").textContent = new Date().toLocaleDateString("en", { weekday: "long" });

// A word in bold, for the speech bubbles.
function bold(text) {
  const b = document.createElement("b");
  b.textContent = text;
  return b;
}

function button(text, onClick, className = "pill") {
  const b = document.createElement("button");
  b.textContent = text;
  b.className = className;
  b.onclick = onClick;
  return b;
}

// --- Check-in: the most recent earlier day whose suggestion has no answer.

function unansweredDay() {
  const day = Object.keys(store.days).filter((d) => d < todayDate()).sort().pop();
  if (!day) return null;
  const entry = store.days[day];
  return entry.suggestion && (entry.followed === null || entry.followed === undefined) ? day : null;
}

function whenWas(day) {
  const gap = Rules.daysBetween(day, todayDate());
  if (gap === 1) return "Yesterday";
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d).toLocaleDateString("en", { weekday: "long", month: "short", day: "numeric" });
}

function showCheckIn(day) {
  $("checkQuestion").replaceChildren(`${whenWas(day)} I suggested `,
    bold(store.days[day].suggestion), ". Did you have it?");
  $("checkYes").onclick = () => answer(day, true, null);
  $("checkNo").onclick = () => showAteGroups(day);
  show("stepCheck");
}

// What I had instead: first the category, then the dish in it.
function showAteGroups(day) {
  $("ateTitle").textContent = "No problem! What did you have instead?";
  const buttons = Rules.GROUPS.map((group) => button(Rules.shownGroup(group), () => {
    const dishes = Rules.DISHES[group];
    if (dishes.length === 1) return answer(day, false, dishes[0]);  // pizza
    showAteDishes(day, group);
  }));
  buttons.push(button("other", () => answer(day, false, "other"), "pill quiet"));
  const grid = document.createElement("div");
  grid.className = "grid";
  grid.replaceChildren(...buttons);
  // Back to "Did you have it?", after a No by mistake.
  const back = document.createElement("div");
  back.className = "list";
  back.style.marginTop = "12px";
  back.append(button("Back", () => { showCheckIn(day); window.scrollTo(0, 0); }, "link"));
  $("ateChoices").replaceChildren(grid, back);
  show("stepAte");
  window.scrollTo(0, 0);
}

function showAteDishes(day, group) {
  $("ateTitle").textContent = `Which ${Rules.shownGroup(group)}?`;
  const buttons = Rules.DISHES[group].map((dish) => button(dish, () => answer(day, false, dish)));
  // Skip: keep only the category.
  buttons.push(button("Skip", () => answer(day, false, null, group), "pill quiet"));
  buttons.push(button("Back", () => showAteGroups(day), "link"));
  const list = document.createElement("div");
  list.className = "list";
  list.replaceChildren(...buttons);
  $("ateChoices").replaceChildren(list);
  window.scrollTo(0, 0);
}

function answer(day, followed, ate, ateGroup = null) {
  store.days[day].followed = followed;
  store.days[day].ate = ate;
  store.days[day].ateGroup = ateGroup;
  saveStore();
  if (!$("report").hidden) showReport();
  home();
}

// --- Lunch photo, guess, correction.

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
  today.otherText = "";

  $("guess").replaceChildren("I think this is ", bold(shown(today.guess.label)), ". Is that right?");
  show("stepGuess");
};

$("yes").onclick = () => chooseLunch(today.guess.label);

$("no").onclick = () => {
  // The model's second guess comes first and bigger, then the rest, then
  // "other".
  const [, second, ...rest] = today.ranked;
  $("secondGuess").textContent = shown(second.label);
  $("secondGuess").onclick = () => chooseLunch(second.label);
  const buttons = [];
  for (const item of rest.sort((a, b) => shown(a.label).localeCompare(shown(b.label)))) {
    buttons.push(button(shown(item.label), () => chooseLunch(item.label)));
  }
  buttons.push(button("other", () => show("stepOther"), "pill quiet"));
  $("choices").replaceChildren(...buttons);
  show("stepCorrect");
  window.scrollTo(0, 0);
};

// Back from "What was it?" to the guess, after a No by mistake.
$("correctBack").onclick = () => {
  show("stepGuess");
  window.scrollTo(0, 0);
};

// Back from "Do you want to write what you ate?" to "What was it?".
$("otherBack").onclick = () => {
  $("otherText").value = "";
  show("stepCorrect");
  window.scrollTo(0, 0);
};

$("otherSave").onclick = () => {
  today.otherText = $("otherText").value.trim();
  chooseLunch("other");
};
$("otherSkip").onclick = () => {
  today.otherText = "";
  chooseLunch("other");
};

// The lunch is known: first ask whether there is something I don't want for
// dinner today. No: straight to the suggestion. Yes: up to 2 categories.
function chooseLunch(label) {
  $("otherText").value = "";
  const picked = new Set();
  const buttons = Rules.GROUPS.map((group) => {
    const b = button(Rules.shownGroup(group), () => {
      if (picked.has(group)) picked.delete(group);
      else if (picked.size < 2) picked.add(group);
      for (const [g, other] of buttons.map((x, i) => [Rules.GROUPS[i], x])) {
        other.classList.toggle("picked", picked.has(g));
        other.setAttribute("aria-pressed", picked.has(g));
        other.disabled = picked.size === 2 && !picked.has(g);
      }
    });
    b.setAttribute("aria-pressed", "false");
    return b;
  });
  $("notChoices").replaceChildren(...buttons);
  $("notDone").onclick = () => suggestFor(label, [...picked]);
  $("notYes").onclick = () => { show("stepNot"); window.scrollTo(0, 0); };
  $("notNo").onclick = () => suggestFor(label, []);
  $("notBack").onclick = () => { show("stepNotAsk"); window.scrollTo(0, 0); };
  show("stepNotAsk");
  window.scrollTo(0, 0);
}

// Suggest a dinner and remember it with the lunch. A second photo on the
// same day replaces the first. The "not today" categories count only today.
function suggestFor(label, notToday) {
  const day = todayDate();
  const history = { ...store.days };
  delete history[day];
  const { dish } = Rules.suggestDinner(history, day, label, Math.random, notToday);
  store.days[day] = {
    lunch: {
      guess: today.guess.label,
      guessP: Number(today.guess.p.toFixed(3)),
      chosen: label,
      otherText: label === "other" ? today.otherText : "",
    },
    notToday,
    suggestion: dish,
    followed: null,
    ate: null,
  };
  saveStore();
  showDinner();
  window.scrollTo(0, 0);
  if (!$("report").hidden) showReport();
}

function showDinner() {
  const { lunch, suggestion } = store.days[todayDate()];
  const lunchText = lunch.chosen === "other"
    ? (lunch.otherText ? `other (${lunch.otherText})` : "other")
    : shown(lunch.chosen);
  $("lunchWas").replaceChildren("Today's lunch was ", bold(lunchText), ". For dinner, how about…");
  $("dinner").textContent = suggestion;
  show("stepDinner");
}

$("again").onclick = () => show("stepChange");
$("changeYes").onclick = () => {
  show("stepPhoto");
  $("file").click();  // straight to the camera or photo library
};
$("changeNo").onclick = () => show("stepDinner");

// --- The weekly report.

function showReport() {
  // From Friday to Sunday the report shows this week. Monday to Thursday it
  // shows last week, Monday to Sunday, with last weekend's suggestion.
  const weekday = new Date().getDay();              // Sunday 0, Friday 5
  const fromFriday = weekday === 5 || weekday === 6 || weekday === 0;
  const today = todayDate();
  const lastDay = fromFriday ? today : Rules.addDays(Rules.mondayOf(today), -1);  // last Sunday
  const report = Rules.weeklyReport(store.days, lastDay);
  // The weekend suggestion is chosen the first time the report is opened on
  // Friday or later, from the week so far, and then stays the same until
  // Sunday. (Keyed "week of" the Monday: older versions kept entries under
  // plain dates.)
  const key = `week of ${report.monday}`;
  if (fromFriday && !store.weekend[key]) {
    store.weekend[key] = { picks: report.weekend };
    saveStore();
  }
  const weekend = store.weekend[key] ? store.weekend[key].picks : null;
  const nothing = fromFriday ? "Nothing yet this week." : "Nothing last week.";

  const cell = (tag, text) => {
    const c = document.createElement(tag);
    c.textContent = text;
    return c;
  };
  const head = document.createElement("tr");
  head.append(...["Day", "Lunch", "Dinner"].map((t) => cell("th", t)));
  const rows = report.rows.map((row) => {
    const tr = document.createElement("tr");
    const [y, m, d] = row.day.split("-").map(Number);
    const name = new Date(y, m - 1, d).toLocaleDateString("en", { weekday: "short" });
    tr.append(...[name, row.lunch, row.ate].map((t) => cell("td", t)));
    return tr;
  });
  $("reportTable").replaceChildren(head, ...rows);
  if (!rows.length) $("reportTable").replaceChildren(cell("caption", nothing));

  $("reportFollowed").replaceChildren("You followed the suggestion ",
    bold(`${report.followed} of ${report.answered}`),
    report.answered === 1 ? " time." : " times.");

  // The podium: first place in the middle and tallest, second on the left,
  // third on the right.
  const places = [[1, 56], [0, 78], [2, 40]]
    .filter(([place]) => report.ranking[place])
    .map(([place, height]) => {
      const { group, times, dishes } = report.ranking[place];
      const step = document.createElement("div");
      const block = document.createElement("div");
      block.className = "block";
      block.style.height = `${height}px`;
      block.style.background = place === 0 ? "var(--clay)" : "#DDD0BF";
      block.style.color = place === 0 ? "#FFFFFF" : "var(--fg)";
      block.append(cell("span", String(times)), cell("span", times === 1 ? "time" : "times"));
      const name = cell("p", group);
      name.className = "name";
      step.append(name);
      if (dishes.length) {
        const list = cell("p", dishes.join(", "));
        list.className = "dishes";
        step.append(list);
      }
      step.append(block);
      return step;
    });
  if (places.length) $("reportTop").replaceChildren(...places);
  else {
    const none = cell("p", nothing);
    none.className = "empty";
    $("reportTop").replaceChildren(none);
  }
  $("reportTitle").textContent = fromFriday ? "This week" : "Last week";
  $("reportWeekendTitle").textContent = fromFriday ? "This weekend" : "Last weekend";
  $("reportLead").textContent = fromFriday ? "I suggest you eat" : "I suggested";
  $("reportWeekend").textContent = weekend ? weekend.map((w) => w.dish).join(" or ") : "";
  $("reportLead").hidden = $("reportWeekend").hidden = !weekend;
  $("reportNext").hidden = fromFriday;
  $("report").hidden = false;
}

// The weekly report slides up from the bottom; the bar button opens it, and
// closes it when it is open.
function openReport() {
  $("fridayNote").hidden = true;
  showReport();
  $("reportTest").setAttribute("aria-expanded", "true");
  requestAnimationFrame(() => requestAnimationFrame(() => $("report").classList.add("open")));
}

function closeReport() {
  $("report").classList.remove("open");
  $("reportTest").setAttribute("aria-expanded", "false");
  setTimeout(() => {
    if (!$("report").classList.contains("open")) $("report").hidden = true;
  }, 300);
}

$("reportTest").onclick = () => ($("report").hidden ? openReport() : closeReport());
$("fridayOpen").onclick = openReport;
$("reportClose").onclick = closeReport;
$("reportDown").onclick = closeReport;
$("reportShade").onclick = closeReport;

$("clearHistory").onclick = () => {
  if (!confirm("Clear all lunches, suggestions and answers saved on this phone?")) return;
  localStorage.removeItem(STORE);
  store.days = {};
  store.weekend = {};
  closeReport();
  home();
};

// What the page shows when it opens, and after a check-in.
function home() {
  const day = unansweredDay();
  if (day) {
    $("fridayNote").hidden = true;
    return showCheckIn(day);
  }
  if (store.days[todayDate()] && store.days[todayDate()].suggestion) showDinner();
  else show("stepPhoto");
  // Friday: a message that the report is ready; it opens when I tap it.
  $("fridayNote").hidden = !(new Date().getDay() === 5 && $("report").hidden);
  window.scrollTo(0, 0);
}

home();

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

async function start() {
  try {
    const modelResponse = await fetch("model.json");
    if (!modelResponse.ok) throw new Error("model.json not found");
    model = await modelResponse.json();

    $("pickText").textContent = "Loading the model…";
    session = await ort.InferenceSession.create("model.onnx", {
      executionProviders: ["wasm"],
    });
    $("pickText").textContent = "My lunch";
    $("pick").disabled = false;

    const selfTestResponse = await fetch("selftest.json");
    if (selfTestResponse.ok) {
      await runSelfTest((await selfTestResponse.json()).cases);
    } else {
      $("selftest").textContent = "Model check: selftest.json is missing.";
    }
  } catch (error) {
    $("pickText").textContent = "The model could not be loaded";
    $("selftest").className = "status bad";
    $("selftest").textContent = "Could not load model.json and model.onnx. " +
      "They have to be in the same folder as this page. (" + error.message + ")";
  }
}

start();
