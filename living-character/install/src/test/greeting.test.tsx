import { act, cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ChatbotWidget from "@/components/ChatbotWidget";
import HeroCharacter from "@/components/hero/HeroCharacter";
import { setHeroVisible } from "@/lib/speakerStore";

// him without his drawing; null while only his still picture can be shown
const hero = vi.hoisted(() => ({ him: null as { mode: string; say: (text: string) => void; finish: () => void } | null }));
vi.mock("@/components/hero/character/stage", () => ({ Stage: class { character = hero.him; setVisible() {} dispose() {} } }));

const wait = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const his = () => screen.queryByTestId("hero-hi") !== null;
const button = () => screen.getByTestId("launcher-hi").getAttribute("aria-hidden") === "false";

describe("Hi, ask me anything", () => {
  let say: ReturnType<typeof vi.fn>, launcher: ReturnType<typeof vi.fn>;
  const open = (him: boolean, visible = true) => {
    hero.him = him ? { mode: "idle", say, finish: () => {} } : null;
    render(<MemoryRouter><HeroCharacter /><ChatbotWidget /></MemoryRouter>);
    act(() => setHeroVisible(visible));
  };

  beforeEach(() => {
    const Observer = class { observe() {} unobserve() {} disconnect() {} };
    vi.stubGlobal("IntersectionObserver", Observer);
    vi.stubGlobal("ResizeObserver", Observer);
    vi.stubGlobal("fetch", () => Promise.reject(new Error("offline")));
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    vi.useFakeTimers();
    say = vi.fn();
    launcher = vi.fn();
    window.addEventListener("ambar-launcher-hi", launcher);
  });
  afterEach(() => {
    cleanup();
    window.removeEventListener("ambar-launcher-hi", launcher);
    setHeroVisible(false);
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("is said once: by him while he is on the screen, and the chat button stays quiet", async () => {
    open(true);
    await wait(19900);
    expect([his(), button()]).toEqual([false, false]);
    await wait(200);
    expect([his(), button()]).toEqual([true, false]);
    expect(say).toHaveBeenCalledWith("Hi");
    expect(launcher).not.toHaveBeenCalled();
    await wait(3100);
    expect([his(), button()]).toEqual([false, false]);
    await wait(17000);
    expect([his(), button()]).toEqual([true, false]);
    expect(say).toHaveBeenCalledTimes(2);
  });

  it.each([["he is only a still picture", false, true], ["he is scrolled away", true, false]])("is said by the chat button when %s", async (_, him, visible) => {
    open(him, visible);
    await wait(20100);
    expect([his(), button()]).toEqual([false, true]);
    expect(launcher).toHaveBeenCalledTimes(1);
    expect(say).not.toHaveBeenCalled();
    await wait(3100);
    expect(button()).toBe(false);
  });
});
