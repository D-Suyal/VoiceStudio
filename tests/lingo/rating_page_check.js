// Drive the rating page like a listener: start, play, rate, reload, save.
// node rating_page_check.js <repo> <pack folder> <results file> <lines in the pack>
// Exit 0: every check passed; 1: a check failed; 3: no browser to run in.
const path = require("path");
const { chromium } = require(path.join(process.argv[2], "node_modules", "playwright"));
const pack = process.argv[3];
const out = process.argv[4];
const total = process.argv[5] || "48";

(async () => {
  let browser = null;
  for (const channel of ["msedge", "chrome", undefined]) {
    try {
      browser = await chromium.launch({ channel, headless: true, args: ["--autoplay-policy=no-user-gesture-required"] });
      break;
    } catch (_) { /* try the next browser */ }
  }
  if (!browser) { console.log("SKIP no browser"); process.exit(3); }
  const context = await browser.newContext({ acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  const url = "file:///" + path.join(pack, "index.html").replace(/\\/g, "/");
  await page.goto(url);
  const check = (cond, msg) => { if (!cond) { console.log("FAIL", msg); process.exitCode = 1; } else console.log("ok  ", msg); };

  check(await page.getByText("Before you start").isVisible(), "start screen shows");
  await page.fill("#listener", "7");
  await page.click("text=Start or continue");
  check(await page.getByText(`line 1 of ${total}`).isVisible(), "first line shows");
  const takes = await page.locator("section.take").count();
  check(takes === 3, `3 recordings on the line (got ${takes})`);
  check(takes > 0 && await page.locator("section.take input[type=radio]:disabled").count() === takes * 10, "ratings locked before listening");
  check(await page.locator("text=Next line").isDisabled(), "next is disabled before answering");

  // Play every take to the end (fast).
  async function playAll() {
    const n = await page.locator("section.take audio").count();
    for (let i = 0; i < n; i++) {
      await page.locator("section.take audio").nth(i).evaluate((a) => new Promise((resolve, reject) => {
        a.addEventListener("ended", () => resolve(), { once: true });
        a.addEventListener("error", () => reject(new Error("audio error " + a.src)), { once: true });
        a.muted = true; a.playbackRate = 4; a.play().catch(reject);
      }));
      // The page redraws the cards when a take ends: wait for this one to unlock,
      // not a fixed time, so a slow machine can't race the next take's play.
      await page.waitForFunction((n) => {
        const card = document.querySelectorAll("section.take")[n];
        return card && !card.classList.contains("locked");
      }, i, { timeout: 15000 });
    }
  }
  async function answerAll(natural, voice) {
    const n = await page.locator("section.take").count();
    for (let i = 0; i < n; i++) {
      const card = page.locator("section.take").nth(i);
      await card.locator("fieldset").nth(0).locator("label").nth(natural - 1).click();
      await card.locator("fieldset").nth(1).locator("label").nth(voice - 1).click();
      await card.locator("select").selectOption({ index: 1 + (i % 8) });
    }
  }
  await playAll();
  check(await page.locator("section.take input[type=radio]:disabled").count() === 0, "ratings unlock after listening");
  await answerAll(4, 3);
  check(await page.locator("text=Next line").isEnabled(), "next enables when all answered");
  const firstText = await page.locator(".line-text").innerText();
  await page.click("text=Next line");
  check(await page.getByText(`line 2 of ${total}`).isVisible(), "moves to line 2");

  // Reload: progress and order survive.
  await page.reload();
  await page.fill("#listener", "7");
  await page.click("text=Start or continue");
  check(await page.getByText(`line 2 of ${total}`).isVisible(), "continues at line 2 after reload");
  await page.click("text=Back");
  check(await page.locator(".line-text").innerText() === firstText, "same line order after reload");
  check(await page.locator("section.take input[type=radio]:checked").count() === takes * 2, "answers kept after reload");

  // Another listener gets another order.
  const other = await context.newPage();
  await other.goto(url);
  await other.fill("#listener", "8");
  await other.click("text=Start or continue");
  // Compare each listener's whole order (lines, and the recordings within each line):
  // with a 3-line pack, the first line alone coincides one time in three.
  const orders = await other.evaluate(() => {
    const read = (n) => {
      const key = Object.keys(localStorage).find((k) => k.endsWith(`-listener-${n}`));
      const state = JSON.parse(localStorage.getItem(key));
      return JSON.stringify([state.order, state.order.map((id) => state.takes[id])]);
    };
    return [read(7), read(8)];
  });
  check(orders[0] !== orders[1], "listener 8 gets a different order than listener 7");
  await other.close();

  // Save results.
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("text=Save results")]);
  await download.saveAs(out);
  check(download.suggestedFilename() === "lingo-ratings-listener-7.json", "results file name");
  check(errors.length === 0, "no page errors " + errors.join(" | "));
  await browser.close();
})().catch((e) => { console.log("FAIL", e.message); process.exit(1); });
