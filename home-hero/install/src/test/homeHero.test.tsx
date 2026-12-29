import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import Hero from "@/site/Hero";
import { INDUSTRIES } from "@/site/hero/Industries";

const motion = (less: boolean) => { window.matchMedia = vi.fn((query: string) => ({ matches: less && query.includes("reduce"), media: query, addEventListener: vi.fn(), removeEventListener: vi.fn(), addListener: vi.fn(), removeListener: vi.fn(), dispatchEvent: vi.fn(), onchange: null })) as unknown as typeof window.matchMedia; };

describe("the home hero", () => {
  beforeEach(() => {
    motion(true);
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    vi.stubGlobal("IntersectionObserver", class { observe() {} unobserve() {} disconnect() {} });
  });

  it("says who he is once, with every industry", () => {
    render(<Hero />);
    expect(screen.getByRole("heading", { level: 1 }).textContent?.replace(/\s+/g, " ").trim()).toBe("12+ years building products that make customers stay.");
    const said = screen.getByText(/^Ambar Utkarsh\. Led products end to end in/);
    for (const name of INDUSTRIES) expect(said.textContent).toContain(name);
    expect(said.textContent).toContain("based in Dublin.");
  });

  it("keeps the drawn name and the changing words away from screen readers", () => {
    const { container } = render(<Hero />);
    expect(container.querySelector(".v-name")).toHaveAttribute("aria-hidden", "true");
    expect(container.querySelector(".v-name")?.textContent).toBe("AMBARUTKARSH");
    expect(container.querySelector(".v-lede")).toHaveAttribute("aria-hidden", "true");
  });

  it("keeps the word the opening lands on", () => {
    const { container } = render(<Hero />);
    expect(container.querySelector(".v-hero .v-stay i")).not.toBeNull();
  });

  it("shows all industries at once when less motion is asked for, one at a time otherwise", () => {
    const { container, unmount } = render(<Hero />);
    expect(container.querySelector(".v-industry[data-still]")?.textContent).toContain("eCommerce and entertainment");
    unmount();
    motion(false);
    const again = render(<Hero />);
    expect(again.container.querySelectorAll('.v-industry [data-is="on"]')).toHaveLength(1);
  });
});
