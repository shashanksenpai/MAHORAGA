// Round flow and navigation check of the arena viewer, driven through the real page (reports/arena4.md).
//   node ~/.claude/skills/browser-automation/browser.mjs http://127.0.0.1:8000/arena \
//        --script scripts/arena_flow_check.mjs --timeout 60000
// Start the server with FIGHTKIT_ARENA_EYES=oracle FIGHTKIT_ARENA_EFFORT=quick so the learning
// step takes seconds. Env: OPP (default kurosawa), OUT (screenshot prefix), HOLD (seconds to sit
// on the report before pressing anything, default 20).
// page.evaluate runs in an isolated world here: page globals are reached through a script tag.
export default async function run(page) {
  const main = async (code) => {
    await page.addScriptTag({ content: `document.documentElement.dataset.ret = JSON.stringify((() => { ${code} })() ?? null);` });
    return JSON.parse(await page.evaluate(() => document.documentElement.dataset.ret));
  };
  const state = () => main("return window.__arena.state();");
  const active = async () => (await (await fetch("http://127.0.0.1:8000/api/arena/active")).json());
  const opp = process.env.OPP || "kurosawa", out = process.env.OUT || "checkpoints/shots/p2flow";
  const hold = +(process.env.HOLD || 20) * 1000;
  const checks = [];
  const check = (name, ok, detail = "") => { checks.push({ name, ok: !!ok, detail: String(detail) }); };
  await page.setViewportSize({ width: 1600, height: 900 });

  // ---- main menu -> selection -> fight
  await page.waitForSelector("#menu:not([hidden])");
  await page.screenshot({ path: `${out}_1_menu.png` });
  let s = await state();
  check("starts on the main menu with nothing running", s.screen === "menu" && s.fight === null && s.loops === 1, JSON.stringify(s));
  await page.click("#toRules");
  await page.screenshot({ path: `${out}_1b_rules.png` });
  await page.click("#toSelect");
  await page.waitForSelector(`.card[data-id="${opp}"]`, { timeout: 60000 });
  await page.screenshot({ path: `${out}_2_select.png` });
  await page.click("#backMenu");
  check("selection goes back to the menu", (await state()).screen === "menu");
  await page.click("#toSelect");
  await page.click(`.card[data-id="${opp}"]`);
  await page.selectOption("#nRounds", "3");
  await page.click("#go");
  await page.waitForFunction(() => !document.getElementById("hud").hidden, null, { timeout: 180000 });
  await page.waitForTimeout(6500); // the two banners, then a few seconds of round 1
  await page.screenshot({ path: `${out}_3_round1.png` });
  s = await state();
  check("round 1 is playing", s.screen === "fight" && s.phase === "fighting" && s.playing && s.round === 1, JSON.stringify(s));

  // ---- pause and resume
  await page.click("#pauseBtn");
  const f0 = (await state()).frame;
  await page.waitForTimeout(1200);
  s = await state();
  check("pause stops the round clock", !s.playing && s.frame === f0, `${f0} -> ${s.frame}`);
  await page.screenshot({ path: `${out}_3b_pause.png` });
  await page.click("#resume");
  await page.waitForTimeout(800);
  s = await state();
  check("resume continues it", s.playing && s.frame > f0, `${f0} -> ${s.frame}`);

  // ---- the clock runs out: the report appears and nothing else happens
  await main("window.__arena.nearEnd();");
  await page.waitForFunction(() => !document.getElementById("report").hidden, null, { timeout: 30000 });
  s = await state();
  check("when the clock runs out the report is shown", s.screen === "report" && s.phase === "report" && !s.playing && s.round === 1, JSON.stringify(s));
  await page.waitForFunction(() => !document.getElementById("next").disabled, null, { timeout: 240000 });
  await page.screenshot({ path: `${out}_4_report1.png`, fullPage: false });
  const t0 = Date.now();
  await page.waitForTimeout(hold);
  s = await state();
  check(`the report is still up ${Math.round((Date.now() - t0) / 1000)} s later and round 2 has not started`, s.screen === "report" && s.round === 1 && !s.playing && !s.nextDisabled, JSON.stringify(s));
  const text = await page.evaluate(() => document.getElementById("report").innerText);
  check("the report has findings, measurements and changes", /KEY FINDINGS/.test(text) && /MEASURED THIS ROUND/.test(text) && /WHAT CHANGES/.test(text) && /Damage taken per minute/.test(text));

  // ---- watch the round again, come back, then start round 2 by hand
  await page.click("#replay");
  await page.waitForTimeout(1500);
  s = await state();
  check("the round can be watched again", s.screen === "fight" && s.phase === "replay" && s.playing);
  await page.click("#menuBtn"); // labelled 'back to the report' during a replay
  s = await state();
  check("and the way back is the report, not the menu", s.screen === "report" && s.round === 1 && s.fight !== null);
  await page.click("#next");
  await page.click("#next").catch(() => {}); // a second click must not start a second round
  await page.waitForFunction(() => !document.getElementById("hud").hidden, null, { timeout: 30000 });
  await page.waitForTimeout(5000);
  s = await state();
  check("round 2 starts only on the button, once", s.screen === "fight" && s.round === 2 && s.playing && s.loops === 1, JSON.stringify(s));
  await page.screenshot({ path: `${out}_5_round2.png` });

  // ---- leave mid-round: confirm, then everything stops
  await page.click("#menuBtn");
  await page.waitForSelector("#confirm:not([hidden])");
  await page.screenshot({ path: `${out}_6_confirm.png` });
  await page.click("#cNo");
  await page.waitForTimeout(500);
  s = await state();
  check("declining keeps the fight going", s.screen === "fight" && s.playing && s.round === 2);
  await page.click("#menuBtn");
  await page.click("#cYes");
  await page.waitForSelector("#menu:not([hidden])");
  await page.waitForTimeout(1500);
  s = await state();
  check("leaving returns to the menu and drops the fight", s.screen === "menu" && s.fight === null && !s.playing && s.round === null && s.bodies === 0 && s.timers === 0, JSON.stringify(s));
  let a = await active();
  check("the server is no longer computing for it", a.computing === 0 && a.fights === 0, JSON.stringify(a));
  const f1 = s.frame;
  await page.waitForTimeout(3000);
  s = await state();
  check("nothing restarts by itself afterwards", s.screen === "menu" && s.fight === null && !s.playing && s.frame === f1 && s.loops === 1, JSON.stringify(s));

  // ---- start again twice in a row: still one loop, one fight
  for (let k = 0; k < 2; k++) {
    await page.click("#toSelect");
    await page.click(`.card[data-id="${opp}"]`);
    await page.click("#go");
    await page.waitForFunction(() => !document.getElementById("hud").hidden, null, { timeout: 180000 });
    await page.waitForTimeout(4500);
    s = await state();
    a = await active();
    check(`fight ${k + 2}: one loop, one fight on the server`, s.screen === "fight" && s.loops === 1 && s.round === 1 && a.fights === 1, `${JSON.stringify(s)} ${JSON.stringify(a)}`);
    await page.keyboard.press("Escape");
    await page.waitForSelector("#pause:not([hidden])");
    await page.click("#pMenu");
    await page.waitForSelector("#confirm:not([hidden])");
    await page.click("#cYes");
    await page.waitForSelector("#menu:not([hidden])");
  }
  await page.waitForTimeout(1500);
  s = await state();
  a = await active();
  const info = await main("return window.__arena.info().gl;");
  check("after three fights: menu, no fight, no timers, nothing computing", s.screen === "menu" && s.fight === null && s.timers === 0 && s.loops === 1 && a.computing === 0, `${JSON.stringify(s)} ${JSON.stringify(a)}`);
  check("no bodies left on the GPU", s.bodies === 0, JSON.stringify(info));
  return { passed: checks.filter((c) => c.ok).length, failed: checks.filter((c) => !c.ok), total: checks.length, checks: checks.map((c) => `${c.ok ? "PASS" : "FAIL"} ${c.name}`), gl: info };
}
