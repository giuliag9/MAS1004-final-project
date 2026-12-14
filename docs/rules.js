// The dinner rules from rules.md, as code. Nothing here touches the page, so
// the same file runs in the browser and in the tests (node tests/rules.test.js).
//
// The history is one entry per day, keyed by date ("2026-12-10"):
//   { lunch:      { guess, guessP, chosen, otherText }
//                  guess/guessP: the model's answer and its probability,
//                  chosen: the group I confirmed or picked, or "other",
//     suggestion: "rice with tuna"             the dish suggested for dinner
//     followed:   true | false | null          from the next check-in
//     ate:        "ramen" | "other" | null     when I did not follow it
//     ateGroup:   "pasta"                      when I chose only the category
//                                              (Skip), and no dish }
// `random` is a function giving numbers in [0, 1), like Math.random.

(function (exports) {
  // Groups and their dinner options (rules.md, "Dinner options").
  const DISHES = {
    rice_with_protein: ["rice with tuna", "rice with chicken", "rice with spam", "rice with tofu"],
    pasta: ["pomodoro pasta", "vegetable pasta", "pesto pasta", "tofu pasta"],
    porridge: ["chicken porridge", "vegetable porridge"],
    soup: ["kimchi jjigae", "sundubu jjigae"],
    meat: ["tonkatsu", "chicken", "meatballs"],
    kimbap: ["tuna kimbap", "beef kimbap"],
    noodles_ramen: ["ramen", "cup noodles", "udon"],
    eggs: ["boiled eggs", "omelette"],
    sandwich_burgers: ["ham sandwich", "subway sandwich", "burger"],
    salad: ["salad", "salad with chicken"],
    pizza: ["pizza"],
  };
  const GROUPS = Object.keys(DISHES);
  const GROUP_OF = {};
  for (const group of GROUPS) for (const dish of DISHES[group]) GROUP_OF[dish] = group;

  const SHOWN = {
    rice_with_protein: "rice with protein", noodles_ramen: "noodles/ramen",
    sandwich_burgers: "sandwich/burgers",
  };
  const shownGroup = (group) => SHOWN[group] || group;

  // Dinner after each lunch (rules.md, "Dinner after each lunch"). `prefer`
  // holds groups, or single dishes where the rule names a dish.
  const AFTER = {
    pasta: { dont: ["rice_with_protein", "sandwich_burgers"], prefer: ["meat", "eggs", "soup"] },
    eggs: { dont: ["meat", "sandwich_burgers"], prefer: ["pasta", "rice_with_protein", "soup"] },
    kimbap: { dont: ["rice_with_protein", "eggs"], prefer: ["pasta", "meat", "soup"] },
    noodles_ramen: { dont: ["sandwich_burgers", "eggs", "porridge"], prefer: ["rice_with_protein", "meat", "pasta"] },
    sandwich_burgers: { dont: ["noodles_ramen", "eggs"],
                        prefer: ["porridge", "rice with chicken", "rice with spam", "pasta", "salad with chicken"] },
    meat: { dont: ["rice_with_protein", "eggs", "sandwich_burgers"], prefer: ["pasta", "soup", "porridge"] },
    porridge: { dont: ["pasta", "rice_with_protein"], prefer: ["meat", "eggs", "salad", "soup"] },
    rice_with_protein: { dont: ["meat", "eggs", "kimbap"], prefer: ["pasta", "soup", "sandwich_burgers"] },
    soup: { dont: ["porridge", "eggs", "noodles_ramen"], prefer: ["pasta", "rice_with_protein", "meat"] },
  };

  // ---------------------------------------------------------------- dates

  const toDay = (date) => {
    const pad = (n) => String(n).padStart(2, "0");
    return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
  };
  const dayNumber = (day) => {
    const [y, m, d] = day.split("-").map(Number);
    return Date.UTC(y, m - 1, d) / 86400000;
  };
  const daysBetween = (earlier, later) => dayNumber(later) - dayNumber(earlier);
  const addDays = (day, n) => {
    const [y, m, d] = day.split("-").map(Number);
    return toDay(new Date(y, m - 1, d + n));
  };
  // Monday of the week `day` is in.
  const mondayOf = (day) => {
    const [y, m, d] = day.split("-").map(Number);
    const weekday = (new Date(y, m - 1, d).getDay() + 6) % 7;  // Monday 0
    return addDays(day, -weekday);
  };

  // The days before `today` that have an entry, oldest first.
  const pastDays = (history, today) =>
    Object.keys(history).filter((day) => day < today).sort();

  // ---------------------------------------------------------------- picking

  function pickWeighted(items, weight, random) {
    const total = items.reduce((sum, item) => sum + weight(item), 0);
    let r = random() * total;
    for (const item of items) {
      r -= weight(item);
      if (r < 0) return item;
    }
    return items[items.length - 1];
  }
  const pickOne = (items, random) => items[Math.floor(random() * items.length)];

  function timesFollowed(history, today, dish) {
    return pastDays(history, today)
      .filter((day) => history[day].suggestion === dish && history[day].followed === true)
      .length;
  }

  // What the dinner of `day` was, as a dish, or null when unknown or "other".
  function dinnerEaten(entry) {
    if (entry.followed === true) return entry.suggestion;
    if (entry.followed === false && entry.ate && entry.ate !== "other") return entry.ate;
    return null;
  }

  // The group of that dinner: from the dish, or the category alone when I
  // skipped the dish. Null when unknown or "other".
  function groupEaten(entry) {
    const dish = dinnerEaten(entry);
    if (dish) return GROUP_OF[dish];
    if (entry.followed === false && entry.ateGroup) return entry.ateGroup;
    return null;
  }

  // Why `dish` may not be suggested today, or null (rules.md, "Repeating
  // suggestions", and kimbap at most once a week).
  function blocked(history, today, dish) {
    const days = pastDays(history, today);
    for (const day of days) {
      const entry = history[day];
      const gap = daysBetween(day, today);
      // Followed or not, suggested less than 3 days ago: not again yet.
      // ("after 3 days" from Monday means from Thursday.)
      if (entry.suggestion === dish && gap < 3) return "suggested recently";
      // Eaten instead of the suggestion: not that day nor the 2 days after.
      if (entry.followed === false && entry.ate === dish && gap < 3) return "eaten recently";
      // Only the category given (Skip): the whole category, for the same days.
      if (entry.followed === false && !entry.ate && entry.ateGroup === GROUP_OF[dish] && gap < 3) {
        return "category eaten recently";
      }
      // Kimbap: at most once a week for dinner.
      if (GROUP_OF[dish] === "kimbap" && GROUP_OF[entry.suggestion] === "kimbap" && gap < 7) {
        return "kimbap this week";
      }
    }
    // Not followed 3 times in a row: a week off, from the third time.
    const answered = days.filter((day) => history[day].suggestion === dish &&
                                          history[day].followed !== null &&
                                          history[day].followed !== undefined);
    const lastThree = answered.slice(-3);
    if (lastThree.length === 3 && lastThree.every((day) => history[day].followed === false)) {
      if (daysBetween(lastThree[2], today) < 7) return "not followed 3 times";
    }
    return null;
  }

  const allDishes = () => GROUPS.flatMap((group) => DISHES[group]);

  // ---------------------------------------------------------------- daily

  // The dinner suggestion for today, after a lunch of group `lunch` (or
  // "other"). `notToday`: at most 2 groups I don't want for dinner today.
  // Returns { dish, group, why }.
  function suggestDinner(history, today, lunch, random = Math.random, notToday = []) {
    const wanted = (dish) => !notToday.includes(GROUP_OF[dish]);
    // If my "not today" groups leave nothing at all, they are ignored.
    if (!allDishes().some(wanted) ||
        (lunch !== "other" && !allDishes().some((d) => wanted(d) && !AFTER[lunch].dont.includes(GROUP_OF[d])))) {
      notToday = [];
    }
    const open = allDishes().filter((dish) => wanted(dish) && !blocked(history, today, dish));
    const weight = (dish) => (timesFollowed(history, today, dish) > 0 ? 2 : 1);

    if (lunch === "other") return afterOther(history, today, open, random, allDishes().filter(wanted));

    const rule = AFTER[lunch];
    const allowed = open.filter((dish) => !rule.dont.includes(GROUP_OF[dish]));
    const preferred = allowed.filter((dish) => rule.prefer.includes(GROUP_OF[dish]) ||
                                                 rule.prefer.includes(dish));
    let dish;
    let why;
    if (preferred.length) {
      dish = pickWeighted(preferred, weight, random);
      why = "preferred after this lunch";
    } else if (allowed.length) {
      dish = pickWeighted(allowed, weight, random);
      why = "allowed after this lunch (no preferred dish left)";
    } else {
      // Every allowed dish was suggested or eaten recently: ignore that.
      const fallback = allDishes().filter((d) => wanted(d) && !rule.dont.includes(GROUP_OF[d]));
      dish = pickWeighted(fallback, weight, random);
      why = "every allowed dish was recent";
    }
    return { dish, group: GROUP_OF[dish], why };
  }

  // After an "other" lunch: a group different from the last 2 lunches and
  // the last 2 dinners, and in it the dish followed most. With no history,
  // at random.
  function afterOther(history, today, open, random, everything = allDishes()) {
    const days = pastDays(history, today);
    const recent = new Set();
    days.filter((day) => history[day].lunch && history[day].lunch.chosen !== "other")
      .slice(-2).forEach((day) => recent.add(history[day].lunch.chosen));
    days.filter((day) => groupEaten(history[day]))
      .slice(-2).forEach((day) => recent.add(groupEaten(history[day])));

    let pool = open.filter((dish) => !recent.has(GROUP_OF[dish]));
    if (!pool.length) pool = open.length ? open : everything;
    const followed = pool.map((dish) => [dish, timesFollowed(history, today, dish)]);
    const most = Math.max(...followed.map(([, n]) => n));
    if (most > 0) {
      const best = followed.filter(([, n]) => n === most).map(([dish]) => dish);
      const dish = pickOne(best, random);
      return { dish, group: GROUP_OF[dish], why: "the dish followed most, in a group not eaten lately" };
    }
    const dish = pickOne(pool, random);
    return { dish, group: GROUP_OF[dish], why: "at random, in a group not eaten lately" };
  }

  // ---------------------------------------------------------------- Friday

  // The report for the week of `today`, Monday up to today.
  function weeklyReport(history, today, random = Math.random) {
    const monday = mondayOf(today);
    const days = Object.keys(history).filter((day) => day >= monday && day <= today).sort();

    const rows = days.map((day) => {
      const entry = history[day];
      const lunch = !entry.lunch ? "" : entry.lunch.chosen === "other"
        ? (entry.lunch.otherText ? `other (${entry.lunch.otherText})` : "other")
        : shownGroup(entry.lunch.chosen);
      const followed = entry.followed === true ? "yes" : entry.followed === false ? "no" : "";
      const ate = entry.followed === true ? entry.suggestion
        : entry.followed === false
          ? (entry.ate || (entry.ateGroup ? shownGroup(entry.ateGroup) : "")) : "";
      return { day, lunch, suggestion: entry.suggestion || "", followed, ate };
    });

    // How often each group was eaten, lunches and dinners, and which dishes.
    const count = {};
    const dishes = {};
    for (const group of GROUPS) { count[group] = 0; dishes[group] = {}; }
    for (const day of days) {
      const entry = history[day];
      if (entry.lunch && entry.lunch.chosen !== "other") count[entry.lunch.chosen] += 1;
      const group = groupEaten(entry);
      if (group) count[group] += 1;
      const dinner = dinnerEaten(entry);
      if (dinner) dishes[group][dinner] = (dishes[group][dinner] || 0) + 1;
    }
    const ranking = GROUPS.filter((group) => count[group] > 0)
      .sort((a, b) => count[b] - count[a] || a.localeCompare(b))
      .slice(0, 3)
      .map((group) => ({ group: shownGroup(group), times: count[group],
                         dishes: Object.keys(dishes[group]) }));

    const answered = days.filter((day) => history[day].suggestion &&
                                          (history[day].followed === true || history[day].followed === false));
    const followedCount = answered.filter((day) => history[day].followed === true).length;

    return { monday, rows, ranking, followed: followedCount, answered: answered.length,
             weekend: weekendSuggestion(history, today, days, count, random) };
  }

  // rules.md, "Weekend suggestions".
  function weekendSuggestion(history, today, days, count, random) {
    // The most and the least followed suggestions of the week are left out.
    const yes = {};
    const no = {};
    for (const day of days) {
      const { suggestion, followed } = history[day];
      if (!suggestion) continue;
      if (followed === true) yes[suggestion] = (yes[suggestion] || 0) + 1;
      if (followed === false) no[suggestion] = (no[suggestion] || 0) + 1;
    }
    const excluded = new Set();
    for (const tally of [yes, no]) {
      const most = Math.max(0, ...Object.values(tally));
      for (const [dish, n] of Object.entries(tally)) if (most > 0 && n === most) excluded.add(dish);
    }

    // The groups eaten least, not noodles/ramen, sandwich/burgers or kimbap
    // (more complete meals at the weekend), that still have a dish left. At
    // most 2 of them, at random among the tied.
    const notWeekend = ["noodles_ramen", "sandwich_burgers", "kimbap"];
    const groups = GROUPS.filter((group) => !notWeekend.includes(group))
      .filter((group) => DISHES[group].some((dish) => !excluded.has(dish)));
    if (groups.length) {
      const least = Math.min(...groups.map((group) => count[group]));
      let tied = groups.filter((group) => count[group] === least);
      const chosen = [];
      while (chosen.length < 2 && tied.length) {
        const group = pickOne(tied, random);
        tied = tied.filter((g) => g !== group);
        chosen.push(group);
      }
      return chosen.map((group) => {
        const dish = pickOne(DISHES[group].filter((d) => !excluded.has(d)), random);
        return { dish, group };
      });
    }

    // Every group excluded: at random, but not what I ate or was suggested
    // the day before.
    const yesterday = history[addDays(today, -1)] || {};
    const notThese = new Set([yesterday.suggestion, dinnerEaten(yesterday)]);
    const dish = pickOne(allDishes().filter((d) => !notThese.has(d)), random);
    return [{ dish, group: GROUP_OF[dish] }];
  }

  Object.assign(exports, {
    DISHES, GROUPS, GROUP_OF, AFTER, shownGroup, toDay, addDays, mondayOf,
    daysBetween, blocked, suggestDinner, weeklyReport,
  });
})(typeof module !== "undefined" ? module.exports : (window.Rules = {}));
