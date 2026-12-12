// Drive the recording page like a speaker, with a fake microphone and folder.
// node recording_page_check.js <repo> <record.html> <out folder> <mode: folder|download|kit|wrongkit>
// kit: the folder holds the page's own kit.json; wrongkit: another teacher's.
// Exit 0: every check passed; 1: a check failed; 3: no browser to run in.
const fs = require("fs");
const path = require("path");
const { chromium } = require(path.join(process.argv[2], "node_modules", "playwright"));
const pagePath = process.argv[3];
const out = process.argv[4];
const mode = process.argv[5] || "folder";

// An in-memory stand-in for the File System Access API (the real picker is a
// native dialog no test can click).
const FAKE_FOLDER = (kitText) => {
  window.__files = {};
  const file = (key, name) => ({
    kind: "file", name,
    async getFile() { return new File([window.__files[key]], name, { type: "audio/wav" }); },
    async createWritable() {
      const parts = [];
      return {
        async write(data) { parts.push(new Uint8Array(data instanceof ArrayBuffer ? data : await new Blob([data]).arrayBuffer())); },
        async close() {
          const total = parts.reduce((n, p) => n + p.length, 0);
          const all = new Uint8Array(total);
          let at = 0;
          for (const p of parts) { all.set(p, at); at += p.length; }
          window.__files[key] = all;
        },
      };
    },
  });
  const folder = (name, prefix) => ({
    kind: "directory", name,
    async queryPermission() { return "granted"; },
    async requestPermission() { return "granted"; },
    async getFileHandle(n, options = {}) {
      const key = prefix + n;
      if (!(key in window.__files)) {
        if (!options.create) throw new DOMException("not found", "NotFoundError");
        window.__files[key] = new Uint8Array(0);
      }
      return file(key, n);
    },
    async getDirectoryHandle(n) { return folder(n, prefix + n + "/"); },
    async *entries() {
      for (const key of Object.keys(window.__files)) {
        const rest = key.slice(prefix.length);
        if (key.startsWith(prefix) && rest && !rest.includes("/")) yield [rest, await this.getFileHandle(rest)];
      }
    },
  });
  window.showDirectoryPicker = async () => {
    window.__files["script.json"] = new Uint8Array([123, 125]);
    if (kitText) window.__files["kit.json"] = new TextEncoder().encode(kitText);
    return folder("teacher1", "");
  };
};

(async () => {
  let browser = null;
  for (const channel of ["msedge", "chrome", undefined]) {
    try {
      browser = await chromium.launch({ channel, headless: true, args: [
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required"] });
      break;
    } catch (_) { /* try the next browser */ }
  }
  if (!browser) { console.log("SKIP no browser"); process.exit(3); }
  const context = await browser.newContext({ acceptDownloads: true, permissions: ["microphone"] });
  const pageKit = path.join(path.dirname(pagePath), "kit.json");
  let kitText = null;
  if (mode === "kit") kitText = fs.readFileSync(pageKit, "utf-8");
  if (mode === "wrongkit") kitText = JSON.stringify({ kit_id: "someone-else-00000000", teacher: "Someone Else" });
  if (mode === "download") await context.addInitScript(() => { delete window.showDirectoryPicker; });
  else await context.addInitScript(FAKE_FOLDER, kitText);
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("dialog", (d) => d.accept());
  const check = (cond, msg) => { if (!cond) { console.log("FAIL", msg); process.exitCode = 1; } else console.log("ok  ", msg); };
  await page.goto("file:///" + pagePath.replace(/\\/g, "/"));

  check(await page.getByText("Before you start").isVisible(), "setup shows");
  check(await page.locator("button.rec").isDisabled(), "record is off until set up");
  const dialogs = [];
  page.on("dialog", (d) => dialogs.push(d.message()));
  if (mode === "wrongkit") {
    await page.getByRole("button", { name: "Choose folder" }).click();
    await page.waitForTimeout(300);
    check(dialogs.some((m) => m.includes("Someone Else")), "another teacher's kit is refused: " + dialogs.join(" | "));
    check(await page.getByRole("button", { name: "Turn on microphone" }).isDisabled(), "nothing records into it");
    check(errors.length === 0, "no page errors " + errors.join(" | "));
    await browser.close();
    return;
  }
  if (mode !== "download") {
    check(await page.getByRole("button", { name: "Turn on microphone" }).isDisabled(), "microphone waits for the folder");
    await page.getByRole("button", { name: "Choose folder" }).click();
  } else {
    check(await page.getByText("can't save into a folder").isVisible(), "download fallback is explained");
  }
  await page.getByRole("button", { name: "Turn on microphone" }).click();
  await page.waitForFunction(() => parseFloat(document.querySelector("#meter span").style.width) > 0, null, { timeout: 10000 });
  check(true, "meter moves with the microphone");
  check(await page.locator("button.rec").isEnabled(), "record is on");
  check(await page.getByText("l001").first().isVisible(), "first line shows");

  async function take(ms) {
    await page.keyboard.press("Space");
    check(await page.locator(".recording").isVisible(), "recording shows");
    await page.waitForTimeout(ms);
    await page.keyboard.press("Space");
    await page.locator(".checks").waitFor();
  }

  // Too short: refused.
  await take(400);
  check(await page.getByText("a line must be").isVisible(), "a short take is refused");
  check(await page.getByRole("button", { name: "Keep and next" }).isDisabled(), "a short take can't be kept");

  // A good take: kept with Enter.
  await take(1600);
  check(await page.locator(".checks .bad").count() === 0, "a 1.6 s take passes: " + await page.locator(".checks").innerText());
  check(await page.locator("#take").count() === 1, "the take can be played back");
  if (mode !== "download") {
    await page.keyboard.press("Enter");
    await page.getByText("Line 2 of").waitFor();
    check(await page.getByText("1 of 3 lines recorded").isVisible(), "progress counts the saved line");
    const bytes = await page.evaluate(() => {
      const data = window.__files["audio/l001.wav"];
      let text = "";
      for (let i = 0; i < data.length; i += 8192) text += String.fromCharCode(...data.subarray(i, i + 8192));
      return btoa(text);
    });
    fs.writeFileSync(path.join(out, "l001.wav"), Buffer.from(bytes, "base64"));

    // Back to line 1: it shows as recorded, and a new take replaces it after a confirm.
    await page.keyboard.press("ArrowLeft");
    await page.getByText("Saved recording").waitFor();
    check(await page.locator(".tag.good").isVisible(), "line 1 shows as recorded");
    const before = await page.evaluate(() => window.__files["audio/l001.wav"].length);
    await take(2200);
    await page.getByRole("button", { name: "Keep and next" }).click();
    await page.getByText("Line 2 of").waitFor();
    const after = await page.evaluate(() => window.__files["audio/l001.wav"].length);
    check(after > before, "re-recording replaces the file");

    // The next unrecorded line, and the position after a reload.
    await page.getByRole("button", { name: "Next not recorded" }).click();
    check(await page.getByText("Line 3 of").isVisible(), "next not recorded skips ahead to line 3");
    await page.reload();
    check(await page.getByText("Line 3 of").isVisible(), "the position survives a reload");
  } else {
    const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Keep and next" }).click()]);
    check(download.suggestedFilename() === "l001.wav", "the take downloads as l001.wav");
    await download.saveAs(path.join(out, "l001.wav"));
  }
  check(errors.length === 0, "no page errors " + errors.join(" | "));
  await browser.close();
})().catch((e) => { console.log("FAIL", e.message); process.exit(1); });
