"""
Looks at the character on the home page the way visitors do: on a computer, on a phone, and in a window that is left alone.
It changes nothing and is not counted as a visit. Every check prints one line; photos and overviews go into a folder.

    python check.py http://localhost:8080/ photos             everything, about two minutes
    python check.py http://localhost:8080/ photos phone       only one part: computer, phone or quiet

Needs Playwright for Python with Chromium.
"""

import asyncio
import base64
import re
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080/"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "photos")

HIM = "document.querySelector('canvas[data-testid=\"hero-character\"]')"
SHIRT, FACE = (0.32, 0.78), (0.62, 0.5)  # places on him, as parts of his box
COUNTERS = re.compile(r"track-view|chat-ambar|google-analytics|googletagmanager|clarity\.ms")  # never reached: this is no visit and asks no AI

# before the page starts: no dialogs in the way, a few counters, and a diary of what he does
SETUP = """(() => {
  try { localStorage.setItem("idle_prompt_last_shown", String(Date.now())); localStorage.setItem("cookie_consent_analytics", JSON.stringify({ choice: "denied", at: Date.now() })); } catch {}
  const draw = WebGLRenderingContext.prototype.drawElements, his = (n) => !!n?.parentElement?.closest?.("div")?.querySelector?.('canvas[data-testid="hero-character"]');
  window.__draws = 0; window.__shift = [0, 0]; window.__past = [];
  new MutationObserver((list) => { for (const { target: c, attributeName: a } of list) if (c.dataset.testid === "hero-character") __past.push([performance.now() / 1000, a === "data-mode" ? c.dataset.mode : "mouth " + c.dataset.mouth]); })
    .observe(document, { subtree: true, attributes: true, attributeFilter: ["data-mode", "data-mouth"] });
  WebGLRenderingContext.prototype.drawElements = function (...a) { if (this.canvas.dataset?.testid === "hero-character") window.__draws++; return draw.apply(this, a); };
  new PerformanceObserver((list) => { for (const e of list.getEntries()) if (!e.hadRecentInput) { __shift[0] += e.value; if (e.sources?.some((s) => his(s.node))) __shift[1] += e.value; } }).observe({ type: "layout-shift", buffered: true });
})()"""
# full quality although a test machine has no graphics card
FULL = """(() => {
  const get = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, o) { return get.call(this, type, o ? { ...o, failIfMajorPerformanceCaveat: false } : o); };
})()"""
FRAMES = "() => new Promise((ok) => { let n = 0; const t = performance.now(), f = () => { n++; performance.now() - t < 1000 ? requestAnimationFrame(f) : ok(n); }; requestAnimationFrame(f); })"
STILL = "() => fetch('/character/rig/still.webp').then((r) => r.blob()).then((b) => new Promise((ok) => { const f = new FileReader(); f.onload = () => ok(f.result); f.readAsDataURL(b); }))"

# the part of his head (hair to beard) that lies under the greeting bubble
COVERED = """() => {
  const b = document.querySelector('[data-testid="hero-hi"]')?.getBoundingClientRect(), h = window.__heroCharacterRect(); if (!b) return 0;
  const x0 = h.x + 0.28 * h.width, x1 = h.x + 0.72 * h.width, y0 = h.y + 0.05 * h.height, y1 = h.y + 0.6 * h.height;
  return Math.max(0, Math.min(x1, b.right) - Math.max(x0, b.left)) * Math.max(0, Math.min(y1, b.bottom) - Math.max(y0, b.top)) / ((x1 - x0) * (y1 - y0));
}"""

# how clearly the greeting above the chat button can be seen, 0 to 1
BUTTON = "() => { const b = document.querySelector('[data-testid=\"launcher-hi\"]'); return b ? +getComputedStyle(b).opacity : 0; }"

# free pixels between "Pull my face" and the page's "Scroll" hint, negative if one lies on the other, null without a hint
APART = """() => {
  const find = (text) => [...document.querySelectorAll(".hero-root span")].find((e) => e.textContent.trim().toLowerCase() === text);
  const a = find("pull my face")?.getBoundingClientRect(), b = find("scroll")?.parentElement.getBoundingClientRect();
  return a && b?.height ? Math.round(Math.max(b.top - a.bottom, a.top - b.bottom, b.left - a.right, a.left - b.right)) : null;
}"""

# where his glasses are in a picture: the middle of all dark blue pixels, as parts of the picture
GLASSES = """async (src) => {
  const i = new Image(); i.src = src; await i.decode();
  const w = i.width, h = i.height, g = new OffscreenCanvas(w, h).getContext("2d"); g.drawImage(i, 0, 0);
  const d = g.getImageData(0, 0, w, h).data; let n = 0, x = 0, y = 0;
  for (let v = Math.round(h * 0.18); v < h * 0.56; v++) for (let u = Math.round(w * 0.2); u < w * 0.8; u++) {
    const k = 4 * (v * w + u); if (d[k + 2] - d[k] > 8 && d[k] + d[k + 1] + d[k + 2] < 230) { n++; x += u; y += v; }
  }
  return n > 40 ? [x / n / w, y / n / h] : null;
}"""

rows, photos = [], []


def say(name, ok, detail=""):
    rows.append(bool(ok))
    print(f"{'ok   ' if ok else 'FAIL '} {name}  {detail}".rstrip(), flush=True)


def data_url(data, kind="jpeg"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


class Visitor:
    """one browser window that looks at the page"""

    def __init__(self, page, lens):
        self.page, self.lens, self.log = page, lens, []

    async def until(self, js, seconds):
        """seconds until the expression becomes true, or None"""
        start = time.time()
        while time.time() - start < seconds:
            if await self.page.evaluate(f"() => !!({js})"):
                return round(time.time() - start, 1)
            await asyncio.sleep(0.08)
        return None

    async def forget(self):
        await self.page.evaluate("window.__past = []")

    async def did(self, what, seconds):
        """whether he did it since the last forget(), waiting for it if necessary"""
        return await self.until(f"__past.some((p) => p[1] === '{what}')", seconds) is not None

    async def rests(self, seconds):
        return await self.until(f"{HIM}?.dataset.mode === 'idle'", seconds) is not None

    async def box(self):
        return await self.page.evaluate("() => { const r = window.__heroCharacterRect(); return [r.x, r.y, r.width, r.height]; }")

    async def spot(self, place):
        x, y, w, h = await self.box()
        return x + place[0] * w, y + place[1] * h

    async def scroll(self, y):
        await self.page.evaluate(
            "(y) => { window.__lenis?.scrollTo?.(y, { immediate: true, force: true }); window.scrollTo({ top: y, behavior: 'instant' }); }", y
        )
        before = None
        for _ in range(20):  # until the page stands still
            now = await self.page.evaluate("scrollY")
            if now == before:
                break
            before = now
            await asyncio.sleep(0.15)

    async def photo(self, name, whole=False):
        size = self.page.viewport_size
        x, y, w, h = await self.box()
        x0, y0, x1, y1 = max(0, x - 0.12 * w), max(0, y - 0.03 * h), min(size["width"], x + 1.12 * w), min(size["height"], y + 1.02 * h)
        clip = None if whole else {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}
        photos.append((name, data_url(await self.page.screenshot(path=OUT / f"{name}.jpg", type="jpeg", quality=88, clip=clip))))

    async def bubble(self, name):
        """photo of the greeting bubble, and how much of his head it covers; None if there is no bubble"""
        if await self.until("document.querySelector('[data-testid=\"hero-hi\"]')", 2) is None:
            return None
        await self.photo(name, whole=True)
        return await self.page.evaluate(COVERED)

    async def glasses(self):
        x, y, w, h = await self.box()
        data = await self.page.screenshot(clip={"x": x, "y": max(0, y), "width": w, "height": h})
        return await self.lens.evaluate(GLASSES, data_url(data, "png"))

    async def looks(self, x, y, best):
        """move the cursor there and return how far the glasses go"""
        await self.page.mouse.move(x, y, steps=10)
        seen = [g for g in [await self.glasses() for _ in range(9)] if g]
        return best(seen) if seen else (0, 0)


async def visit(browser, lens, name, full=True, **options):
    """open the page and wait until he moves and the intro is over; None if he never starts"""
    context = await browser.new_context(color_scheme="light", **options)
    await context.add_init_script(SETUP)
    if full:
        await context.add_init_script(FULL)
    await context.route(COUNTERS, lambda route: route.fulfill(status=204, headers={"access-control-allow-origin": "*"}))
    page = await context.new_page()
    me = Visitor(page, lens)
    page.on("console", lambda m: me.log.append(m.text[:200]) if m.type == "error" else None)
    page.on("pageerror", lambda e: me.log.append("uncaught " + (e.stack or str(e))[:300]))
    page.on("response", lambda r: me.log.append(f"{r.status} {r.url[:150]}") if r.status >= 400 else None)
    await page.goto(URL, wait_until="domcontentloaded", timeout=60000)
    started = await me.until(f"{HIM} && getComputedStyle({HIM}).visibility === 'visible' && window.__draws > 0", 60)
    if started is None:
        await page.screenshot(path=OUT / f"{name}-failed.jpg", type="jpeg", quality=80)
        say(f"{name}: he runs", False, "no moving character after 60 s | " + " | ".join(me.log[:6]))
        return None
    intro = await me.until("!window.__heroRevealActive", 30)
    say(f"{name}: he runs", intro is not None, f"after {started} s, intro over {intro} s later, {await page.evaluate(FRAMES)} pictures a second here")
    await asyncio.sleep(0.8)
    return me


async def computer(browser, lens):
    me = await visit(browser, lens, "computer", viewport={"width": 1440, "height": 900})
    if not me:
        return
    page = me.page
    say("nothing sticks out sideways", await page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
    whole, his = await page.evaluate("window.__shift")
    say("he causes no layout shift", his < 0.02, f"{his:.4f}, whole page {whole:.4f}")
    if (apart := await page.evaluate(APART)) is not None:
        say("'Pull my face' and 'Scroll' do not touch", apart > 3, f"{apart} px between them")
    await me.photo("computer", whole=True)

    rest = await lens.evaluate(GLASSES, await page.evaluate(STILL)) or (0.5, 0.35)
    x, y = await me.spot((0.5, 0.32))
    left, right = await me.looks(30, y, lambda s: min(s)), await me.looks(1410, y, lambda s: max(s))
    up, down = await me.looks(x, 4, lambda s: min(s, key=lambda g: g[1])), await me.looks(x, 896, lambda s: max(s, key=lambda g: g[1]))

    def by(a, b):
        return f"{100 * (a - b):+.1f} %"

    sideways, height = left[0] < rest[0] - 0.02 and right[0] > rest[0] + 0.02, up[1] < rest[1] - 0.006 and down[1] > rest[1] + 0.006
    say("follows the cursor left and right", sideways, f"glasses {by(left[0], rest[0])} / {by(right[0], rest[0])} of his width")
    say("follows the cursor up and down", height, f"glasses {by(up[1], rest[1])} / {by(down[1], rest[1])} of his height")
    corner = await me.looks(30, 30, lambda s: min(s))
    await me.photo("up-left")
    say("follows diagonally", corner[0] < rest[0] - 0.015 and corner[1] < rest[1] - 0.003, f"{by(corner[0], rest[0])}, {by(corner[1], rest[1])}")
    await me.looks(1410, 896, lambda s: max(s))
    await me.photo("down-right")
    await page.evaluate("() => { document.documentElement.dispatchEvent(new PointerEvent('pointerleave')); }")
    start, back = time.time(), None
    while time.time() - start < 12 and back is None:
        now = await me.glasses()
        if now and abs(now[0] - rest[0]) < 0.018:
            back = round(time.time() - start, 1)
    say("comes back to rest when the cursor leaves", back is not None, f"after {back} s")

    await me.forget()
    await page.mouse.click(*await me.spot(SHIRT))
    say("click on the shirt: waves", await me.did("wave", 4))
    await asyncio.sleep(1)
    await me.photo("wave")
    say("and stops by himself", await me.rests(15))

    x, y = await me.spot(FACE)
    await me.forget()
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x + 0.3 * (await me.box())[2], y + 20, steps=12)
    pulled = await me.did("tug", 3) and await me.did("mouth o", 4)
    await me.photo("pull")
    await page.mouse.up()
    say("pulling his face: stretches and says O", pulled)
    say("springs back", await me.rests(6))

    launcher = page.locator("button[aria-label='Ask Ambar']")
    chat = await launcher.count() > 0
    await me.forget()
    if chat:  # the real chat; "Hello" gets a prepared answer there, so no AI is asked
        await launcher.click()
        await page.locator("[data-chatbot-shell] textarea").fill("Hello")
        await page.keyboard.press("Enter")
    else:
        await page.evaluate("dispatchEvent(new CustomEvent('ambar-chat-thinking'))")
    thinks = await me.did("think", 6)
    await asyncio.sleep(0.3)
    await me.photo("think")
    if not chat:
        await page.evaluate(
            "dispatchEvent(new CustomEvent('ambar-chat-talking', { detail: { text: 'Hello, how are you? Nice to meet you.', target: 'hero' } }))"
        )
    talks = await me.did("talk", 15)
    await asyncio.sleep(1.2)
    await me.photo("chat", whole=True)
    await asyncio.sleep(0.8)
    mouths = sorted({what[6:] for _, what in await page.evaluate("__past") if what.startswith("mouth")})
    say(f"{'the real chat' if chat else 'chat events'}: he thinks, then talks", thinks and talks and len(mouths) > 3, "mouths " + " ".join(mouths))
    await (page.keyboard.press("Escape") if chat else page.evaluate("dispatchEvent(new CustomEvent('ambar-chat-idle'))"))
    say("chat closed: he is quiet", await me.rests(4))

    await page.evaluate("() => document.documentElement.classList.add('dark')")
    await asyncio.sleep(1.2)
    await me.photo("computer-dark", whole=True)
    await page.evaluate("() => document.documentElement.classList.remove('dark')")

    await me.scroll(2400)
    await asyncio.sleep(0.6)
    before = await page.evaluate("window.__draws")
    await asyncio.sleep(1)
    asleep = await page.evaluate("window.__draws") == before
    await me.scroll(0)
    say("scrolled away: he pauses; back: he runs", asleep and await me.until(f"window.__draws > {before + 3}", 6) is not None)
    return me.log


async def phone(browser, lens):
    me = await visit(browser, lens, "phone", viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
    if not me:
        return
    page = me.page
    await me.photo("phone", whole=True)
    x, y, w, h = await me.box()
    say("he is completely on the screen", x >= 0 and x + w <= 390, f"{w:.0f} px wide, starts {y:.0f} px from the top")
    await me.scroll(max(0, await page.evaluate("scrollY") + y + h / 2 - 422))

    await me.forget()
    await page.touchscreen.tap(*await me.spot(SHIRT))
    say("tap on the shirt: waves", await me.did("wave", 4))
    await asyncio.sleep(1)
    await me.photo("phone-wave")
    await me.rests(15)

    device = await page.context.new_cdp_session(page)

    async def finger(kind, *at):
        await device.send("Input.dispatchTouchEvent", {"type": f"touch{kind}", "touchPoints": [{"x": at[0], "y": at[1]}] if at else []})
        await asyncio.sleep(0.02)

    x, y = await me.spot(FACE)
    await me.forget()
    await finger("Start", x, y)
    for i in range(1, 13):
        await finger("Move", x + i * 6, y)
    pulled = await me.did("tug", 3) and await me.did("mouth o", 4)
    await me.photo("phone-pull")
    await finger("End")
    say("a finger pulls his face: stretches and says O", pulled)
    await me.rests(6)

    await me.scroll(0)
    await page.evaluate("dispatchEvent(new CustomEvent('ambar-hero-hi'))")
    covered = await me.bubble("phone-hi")
    say(
        "he says Hi and the bubble leaves his head free",
        covered is not None and covered < 0.05,
        "no bubble" if covered is None else f"covers {100 * covered:.0f} % of it",
    )
    await me.rests(5)

    x, y = await me.spot((0.5, 0.45))
    y = min(y, 700)
    await finger("Start", x, y)
    for i in range(1, 15):
        await finger("Move", x, y - i * 14)
    await finger("End")
    await asyncio.sleep(0.8)
    say("swiping up on him still scrolls the page", (moved := await page.evaluate("scrollY")) > 90, f"{moved:.0f} px")

    # once through the whole page
    walk, at, widest = [], 0, 0
    while len(walk) < 40:
        await me.scroll(at)
        await asyncio.sleep(0.5)
        walk.append((f"{at} px", data_url(await page.screenshot(type="jpeg", quality=70, scale="css"))))
        widest = max(widest, await page.evaluate("document.documentElement.scrollWidth"))
        end = await page.evaluate("document.documentElement.scrollHeight - innerHeight")
        if at >= end:
            break
        at = min(at + 780, end)
    say("the whole page, top to bottom: nothing sticks out sideways", widest <= 390 and at >= end, f"{end + 844:.0f} px in {len(walk)} screens")
    await sheet(lens, "phone-walk", walk, 420)
    return me.log


async def quiet(browser, lens):
    """nobody touches anything, and he runs in the light mode for machines without a graphics card"""
    me = await visit(browser, lens, "quiet", full=False, viewport={"width": 1280, "height": 720})
    if not me:
        return
    page, start, seen, covered, button = me.page, time.time(), [], None, 0
    greets = await page.locator("button[aria-label='Ask Ambar']").count() > 0  # the chat lets him say Hi every 20 s
    wanted = {"chai", "phone", "talk"} if greets else {"chai", "phone"}
    while time.time() - start < 62 and not wanted <= {what for _, what in seen}:
        await asyncio.sleep(0.1)
        now = [p for p in await page.evaluate("__past") if not p[1].startswith("mouth")]
        for _, what in now[len(seen) :]:
            if what == "talk" and covered is None:
                covered = await me.bubble("quiet-hi")
                button = await page.evaluate(BUTTON)
            elif what in ("chai", "phone"):
                await asyncio.sleep(1.1)
                await me.photo(f"quiet-{what}")
        seen = now
    did = {what for _, what in seen}
    say("left alone: drinks chai, later looks at his phone", {"chai", "phone"} <= did, ", ".join(f"{t:.0f} s {what}" for t, what in seen))
    if greets:
        say("the chat lets him say Hi, with the bubble", "talk" in did and covered is not None)
        say("the bubble leaves his head free", covered is not None and covered < 0.05, f"covers {100 * (covered or 0):.0f} % of it")
        say("nobody else says it: the chat button stays quiet", covered is not None and button < 0.05)
    await page.keyboard.press("Shift")
    say("puts it away when somebody comes", await me.rests(4))
    return me.log


async def sheet(lens, name, pictures, height):
    figures = "".join(f'<figure><img src="{src}"><figcaption>{text}</figcaption></figure>' for text, src in pictures)
    style = (
        f"body{{margin:12px;font:15px sans-serif;display:flex;flex-wrap:wrap;gap:12px;background:#fff}}figure{{margin:0}}img{{height:{height}px;display:block}}"
    )
    await lens.set_content(f"<style>{style}</style>{figures}")
    await lens.screenshot(path=OUT / f"{name}.jpg", type="jpeg", quality=80, full_page=True)


async def start(p):
    """a browser that can draw with WebGL, which takes different switches on different machines"""
    for args in (["--use-angle=swiftshader", "--enable-unsafe-swiftshader"], ["--use-gl=swiftshader"], ["--use-gl=egl"], []):
        browser = await p.chromium.launch(args=[*args, "--ignore-gpu-blocklist"])
        page = await browser.new_page()
        if await page.evaluate("!!document.createElement('canvas').getContext('webgl')"):
            await page.close()
            return browser
        await browser.close()
    print("note  no WebGL on this machine: only his still picture can appear")
    return await p.chromium.launch()


async def main():
    parts = {"computer": computer, "phone": phone, "quiet": quiet}
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await start(p)
        lens = await (await browser.new_context(viewport={"width": 1800, "height": 900})).new_page()
        for name in sys.argv[3:] or parts:
            photos.clear()
            log = []
            try:
                log = await parts[name](browser, lens) or []
            except Exception as error:
                say(f"{name}: the check itself stopped", False, f"{type(error).__name__}: {str(error)[:300]}")
            his = sorted({m for m in log if any(k in m for k in ("/character/", "HeroCharacter", "WebGL", "webgl"))})
            say("no errors from him", not his, " | ".join(his[:5]))
            for other in sorted(set(log) - set(his))[:6]:
                print("note  the page also reported:", other)
            await sheet(lens, f"{name}-photos", photos, 400)
        await browser.close()
    print(f"{sum(rows)} of {len(rows)} checks passed, photos in {OUT}")
    sys.exit(0 if all(rows) else 1)


if __name__ == "__main__":
    asyncio.run(main())
