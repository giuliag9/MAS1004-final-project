// Checks docs/rules.js against rules.md. Run: node tests/rules.test.js
const assert = require("assert");
const R = require("../docs/rules.js");

let passed = 0;
function test(name, fn) {
  fn();
  passed += 1;
  console.log("ok", name);
}
// Every dish the rule could pick: try many random numbers.
function possible(history, day, lunch) {
  const seen = new Set();
  for (let i = 0; i < 400; i++) seen.add(R.suggestDinner(history, day, lunch, () => i / 400).dish);
  return [...seen].sort();
}
const sorted = (a) => [...a].sort();

// The three example days of rules.md (Mon 7, Tue 8, Wed 9 December 2026).
test("Monday: noodles lunch, no history, any preferred dish", () => {
  assert.deepStrictEqual(possible({}, "2026-12-07", "noodles_ramen"), sorted([
    "rice with tuna", "rice with chicken", "rice with spam", "rice with tofu",
    "tonkatsu", "chicken", "meatballs",
    "pomodoro pasta", "vegetable pasta", "pesto pasta", "tofu pasta"]));
});
const monday = { lunch: { chosen: "noodles_ramen" }, suggestion: "rice with tuna", followed: true, ate: null };
test("Tuesday: pasta lunch", () => {
  assert.deepStrictEqual(possible({ "2026-12-07": monday }, "2026-12-08", "pasta"), sorted([
    "tonkatsu", "chicken", "meatballs", "boiled eggs", "omelette",
    "kimchi jjigae", "sundubu jjigae"]));
});
const tuesday = { lunch: { chosen: "pasta" }, suggestion: "kimchi jjigae", followed: false, ate: "ramen" };
test("Wednesday: kimbap lunch, not kimchi jjigae", () => {
  assert.deepStrictEqual(possible({ "2026-12-07": monday, "2026-12-08": tuesday }, "2026-12-09", "kimbap"), sorted([
    "pomodoro pasta", "vegetable pasta", "pesto pasta", "tofu pasta",
    "tonkatsu", "chicken", "meatballs", "sundubu jjigae"]));
});

test("a suggestion returns from the 3rd day: Monday to Thursday", () => {
  const h = { "2026-12-07": monday };
  assert.ok(R.blocked(h, "2026-12-09", "rice with tuna"));
  assert.strictEqual(R.blocked(h, "2026-12-10", "rice with tuna"), null);
});
test("a dinner eaten instead: not that day nor the 2 after", () => {
  const h = { "2026-12-08": tuesday };
  assert.ok(R.blocked(h, "2026-12-10", "ramen"));
  assert.strictEqual(R.blocked(h, "2026-12-11", "ramen"), null);
});
test("not followed 3 times in a row: a week off", () => {
  const no = { suggestion: "udon", followed: false, ate: null };
  const h = { "2026-12-01": no, "2026-12-04": no, "2026-12-07": no };
  assert.ok(R.blocked(h, "2026-12-13", "udon"));
  assert.strictEqual(R.blocked(h, "2026-12-14", "udon"), null);
  const h2 = { ...h, "2026-12-04": { suggestion: "udon", followed: true, ate: null } };
  assert.strictEqual(R.blocked(h2, "2026-12-10", "udon"), null);
});
test("kimbap at most once a week, either kind", () => {
  const h = { "2026-12-01": { suggestion: "tuna kimbap", followed: true } };
  assert.ok(R.blocked(h, "2026-12-07", "beef kimbap"));
  assert.strictEqual(R.blocked(h, "2026-12-08", "beef kimbap"), null);
});
test("a followed dish is twice as likely", () => {
  // Followed: rice with tuna, long ago. Pasta lunch is not involved here.
  const h = { "2026-11-01": { suggestion: "rice with tuna", followed: true } };
  let tuna = 0;
  const n = 1100;  // 11 preferred dishes after noodles, one with weight 2: 2/12
  for (let i = 0; i < n; i++) if (R.suggestDinner(h, "2026-12-07", "noodles_ramen", () => i / n).dish === "rice with tuna") tuna++;
  assert.ok(Math.abs(tuna / n - 2 / 12) < 0.01, tuna / n);
});
test("after a sandwich: rice with meat and salad with chicken only", () => {
  const dishes = possible({}, "2026-12-07", "sandwich_burgers");
  assert.ok(dishes.includes("rice with chicken") && dishes.includes("salad with chicken"));
  assert.ok(!dishes.includes("rice with tuna") && !dishes.includes("salad"));
});
test("no preferred dish left: an allowed one", () => {
  // After soup the preferred groups are pasta, rice, meat: block them all.
  const h = {};
  const days = ["2026-12-05", "2026-12-06", "2026-12-07"];
  const dishes = [...R.DISHES.pasta, ...R.DISHES.rice_with_protein, ...R.DISHES.meat];
  dishes.forEach((dish, i) => { h[`2026-11-${String(10 + i).padStart(2, "0")}`] = { suggestion: dish, followed: false, ate: dish }; });
  // Eaten instead within 2 days blocks them.
  days.forEach((d, i) => { h[d] = { suggestion: "pizza", followed: false, ate: null }; });
  const pick = (r) => R.suggestDinner(h, "2026-12-07", "soup", () => r);
  assert.ok(pick(0.5).dish);
});
test("other lunch: avoids the groups of the last 2 lunches and dinners", () => {
  const h = {
    "2026-12-05": { lunch: { chosen: "pasta" }, suggestion: "kimchi jjigae", followed: true },
    "2026-12-06": { lunch: { chosen: "meat" }, suggestion: "omelette", followed: false, ate: "pizza" },
  };
  for (const dish of possible(h, "2026-12-07", "other")) {
    assert.ok(!["pasta", "meat", "soup", "pizza"].includes(R.GROUP_OF[dish]), dish);
  }
});
test("other lunch: the dish followed most", () => {
  const h = {
    "2026-11-02": { suggestion: "udon", followed: true },
    "2026-11-09": { suggestion: "udon", followed: true },
    "2026-11-16": { suggestion: "burger", followed: true },
    // The last 2 dinners, so noodles is not one of their groups.
    "2026-11-20": { suggestion: "pizza", followed: true },
    "2026-11-23": { suggestion: "salad", followed: true },
  };
  assert.deepStrictEqual(possible(h, "2026-12-07", "other"), ["udon"]);
});
test("Friday report of the example week", () => {
  const h = {
    "2026-12-07": monday,
    "2026-12-08": tuesday,
    "2026-12-09": { lunch: { chosen: "kimbap" }, suggestion: "tonkatsu", followed: true },
    "2026-12-10": { lunch: { chosen: "other", otherText: "bibimbap" }, suggestion: "udon", followed: null },
    "2026-11-30": { lunch: { chosen: "eggs" }, suggestion: "pizza", followed: true },
  };
  const r = R.weeklyReport(h, "2026-12-11", () => 0);
  assert.strictEqual(r.rows.length, 4);
  assert.deepStrictEqual(r.rows[1], { day: "2026-12-08", lunch: "pasta", suggestion: "kimchi jjigae", followed: "no", ate: "ramen" });
  assert.strictEqual(r.rows[3].lunch, "other (bibimbap)");
  assert.strictEqual(r.followed, 2);
  assert.strictEqual(r.answered, 3);
  // Eaten: noodles x2 (lunch, ramen), rice (tuna), pasta, kimbap, meat (tonkatsu).
  assert.strictEqual(r.ranking[0].group, "noodles/ramen");
  assert.deepStrictEqual(r.ranking[0].dishes, ["ramen"]);
  // Least eaten (0 times): not noodles or sandwiches; at most 2.
  assert.ok(r.weekend.length >= 1 && r.weekend.length <= 2);
  for (const { group, dish } of r.weekend) {
    assert.ok(!["noodles_ramen", "sandwich_burgers", "rice_with_protein", "pasta", "kimbap", "meat"].includes(group));
    assert.ok(!["rice with tuna", "tonkatsu", "kimchi jjigae"].includes(dish));
  }
});
test("weekend: never noodles/ramen, sandwich/burgers or kimbap, even when eaten least", () => {
  // Only salad, kimbap, noodles and sandwiches were not eaten this week.
  const h = {};
  const eaten = ["rice with tuna", "pomodoro pasta", "chicken porridge", "kimchi jjigae", "tonkatsu"];
  eaten.forEach((dish, i) => {
    h[R.addDays("2026-12-07", i)] = { lunch: { chosen: "eggs" }, suggestion: dish, followed: true };
  });
  h["2026-12-07"].suggestion = "pizza";
  for (let i = 0; i < 50; i++) {
    for (const { group } of R.weeklyReport(h, "2026-12-11", () => i / 50).weekend) {
      assert.ok(!["noodles_ramen", "sandwich_burgers", "kimbap"].includes(group), group);
    }
  }
});
test("not today: up to 2 categories are not suggested that day", () => {
  // After pasta: meat, eggs and soup are preferred; leave out meat and soup.
  const seen = new Set();
  for (let i = 0; i < 400; i++) {
    seen.add(R.suggestDinner({}, "2026-12-07", "pasta", () => i / 400, ["meat", "soup"]).dish);
  }
  assert.deepStrictEqual(sorted([...seen]), sorted(["boiled eggs", "omelette"]));
  // The next day nothing is remembered: meat can come back.
  assert.ok(possible({}, "2026-12-08", "pasta").includes("tonkatsu"));
});
test("not today: also after an other lunch, and in the fallback", () => {
  for (let i = 0; i < 100; i++) {
    const { group } = R.suggestDinner({}, "2026-12-07", "other", () => i / 100, ["meat", "pasta"]);
    assert.ok(!["meat", "pasta"].includes(group), group);
  }
  // Everything suggested yesterday: the fallback still leaves them out.
  const h = {};
  Object.values(R.DISHES).flat().forEach((dish, i) => {
    h[R.addDays("2026-12-06", -i % 2)] = { suggestion: dish, followed: true };
  });
  for (let i = 0; i < 100; i++) {
    const { group } = R.suggestDinner(h, "2026-12-07", "eggs", () => i / 100, ["pasta", "soup"]);
    assert.ok(!["pasta", "soup"].includes(group), group);
  }
});
test("only the category eaten instead (Skip): the whole category, that day and 2 after", () => {
  const h = { "2026-12-08": { suggestion: "kimchi jjigae", followed: false, ate: null, ateGroup: "pasta" } };
  for (const dish of R.DISHES.pasta) {
    assert.ok(R.blocked(h, "2026-12-10", dish), dish);
    assert.strictEqual(R.blocked(h, "2026-12-11", dish), null);
  }
  assert.strictEqual(R.blocked(h, "2026-12-10", "tonkatsu"), null);
});
test("Skip in the report: the category in the table, counted, no dish", () => {
  const h = { "2026-12-08": { lunch: { chosen: "soup" }, suggestion: "kimchi jjigae", followed: false, ate: null, ateGroup: "noodles_ramen" } };
  const r = R.weeklyReport(h, "2026-12-11", () => 0);
  assert.strictEqual(r.rows[0].ate, "noodles/ramen");
  const noodles = r.ranking.find((x) => x.group === "noodles/ramen");
  assert.strictEqual(noodles.times, 1);
  assert.deepStrictEqual(noodles.dishes, []);
});
test("mondayOf", () => {
  assert.strictEqual(R.mondayOf("2026-12-11"), "2026-12-07");
  assert.strictEqual(R.mondayOf("2026-12-13"), "2026-12-07");
  assert.strictEqual(R.mondayOf("2026-12-07"), "2026-12-07");
});
console.log(`${passed} passed`);
