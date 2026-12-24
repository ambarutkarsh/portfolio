import { useEffect, useRef, useState } from "react";
import { setHeroVisible } from "@/lib/speakerStore";
import { Stage } from "./character/stage";

const LABEL = "Ambar Utkarsh";
const CALM = "(prefers-reduced-motion: reduce)";
const page = () => window as Window & { __heroCharacterRect?: () => DOMRect | null; __heroRevealActive?: boolean };

/**
 * The hero character. This component only connects him to the page (theme, chat events, visibility);
 * drawing, movement and behaviour live in ./character. Without WebGL, or when the visitor prefers
 * reduced motion, the resting picture stays in his place.
 */
export default function HeroCharacter() {
  const hostRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const [reduced, setReduced] = useState(() => typeof window !== "undefined" && window.matchMedia(CALM).matches);
  const [loaded, setLoaded] = useState(false);
  const [moving, setMoving] = useState(false);
  const [tugged, setTugged] = useState(false);
  const [greeting, setGreeting] = useState(false);

  useEffect(() => {
    const query = window.matchMedia(CALM), update = () => setReduced(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  // the intro (HeroReveal) assembles him at this place
  useEffect(() => {
    page().__heroCharacterRect = () => hostRef.current?.getBoundingClientRect() ?? null;
    return () => { delete page().__heroCharacterRect; };
  }, []);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || reduced) return;
    const stage = new Stage(host, {
      label: LABEL,
      onReady: () => { setLoaded(true); setMoving(true); },
      onFail: () => setMoving(false),
      onPulled: () => setTugged(true),
      hold: () => !!page().__heroRevealActive,
    });
    stageRef.current = stage;
    return () => {
      stageRef.current = null;
      stage.dispose();
      setMoving(false);
    };
  }, [reduced]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const watcher = new IntersectionObserver(([entry]) => {
      setHeroVisible(window.location.pathname === "/" && entry.isIntersecting && entry.intersectionRatio >= 0.35);
      stageRef.current?.setVisible(entry.isIntersecting);
    }, { threshold: [0, 0.35, 1] });
    watcher.observe(host);
    return () => {
      watcher.disconnect();
      setHeroVisible(false);
    };
  }, [reduced]);

  // the chat tells him what to do
  useEffect(() => {
    let timer = 0;
    const him = () => stageRef.current?.character ?? null;
    const endGreeting = () => { window.clearTimeout(timer); setGreeting(false); };
    const on: Record<string, (event: Event) => void> = {
      "ambar-chat-thinking": () => { endGreeting(); him()?.think(); },
      "ambar-chat-talking": (event) => {
        const { text, target } = (event as CustomEvent<{ text?: string; target?: "hero" | "mini" } | null>).detail ?? {};
        if (target !== "hero") {
          if (him()?.mode === "talk") him()?.finish();
          return;
        }
        endGreeting();
        him()?.say(String(text ?? ""));
      },
      "ambar-chat-idle": () => { endGreeting(); him()?.finish(); },
      "ambar-hero-hi": (event) => {
        if (!him()) return;                                                   // only a picture: the chat button greets instead
        event.preventDefault();                                               // he does it himself, so the chat button stays quiet
        endGreeting();
        him()?.say("Hi");
        setGreeting(true);
        timer = window.setTimeout(() => setGreeting(false), 3000);
      },
    };
    for (const name in on) window.addEventListener(name, on[name]);
    return () => {
      for (const name in on) window.removeEventListener(name, on[name]);
      window.clearTimeout(timer);
    };
  }, []);

  return (
    <div className="relative flex h-full w-full flex-col items-center justify-end" style={{ opacity: "var(--hero-char-opacity, 1)" }}>
      <div ref={hostRef} className="relative aspect-square w-full max-w-[460px] shrink-0 touch-pan-y select-none lg:w-[440px] lg:max-w-none lg:touch-none" style={{ WebkitTouchCallout: "none" }}>
        <div
          aria-hidden="true"
          className={`pointer-events-none absolute -inset-[35%] transition-opacity duration-500 ${loaded ? "opacity-100" : "opacity-0"}`}
          style={{ background: "hsl(var(--foreground) / 0.22)", WebkitMask: "url(/character/rig/shadow.webp) 0 0 / 100% 100%", mask: "url(/character/rig/shadow.webp) 0 0 / 100% 100%" }}
        />
        <img
          src="/character/rig/still.webp"
          alt={moving ? "" : LABEL}
          data-testid={moving ? undefined : "hero-character"}
          draggable={false}
          onLoad={() => setLoaded(true)}
          className={`pointer-events-none absolute inset-0 h-full w-full ${moving ? "invisible" : `transition-opacity duration-500 ${loaded ? "opacity-100" : "opacity-0"}`}`}
        />
        {/* beside his cheek on small screens, above his hair where there is room */}
        {greeting && (
          <span aria-hidden="true" data-testid="hero-hi" className="pointer-events-none absolute bottom-[38%] left-[70%] z-10 w-max origin-bottom-left animate-in rounded-2xl rounded-bl-sm border border-border bg-card/95 px-2.5 py-2 text-xs font-semibold text-foreground shadow-lg backdrop-blur fade-in zoom-in-90 lg:bottom-[98%] lg:left-[54%]">
            <span className="block">Hi! 👋</span> Ask me anything
          </span>
        )}
      </div>
      {/* on large screens the page's scroll hint has its place below */}
      {!reduced && (
        <span
          aria-hidden="true"
          className={`pointer-events-none absolute bottom-3 left-1/2 z-10 -translate-x-1/2 rounded-full border border-border bg-card/85 px-3 py-1 text-[0.7rem] font-semibold text-muted-foreground shadow-sm backdrop-blur transition-opacity duration-500 lg:bottom-20 ${tugged ? "opacity-0" : "opacity-100"}`}
        >
          Pull my face
        </span>
      )}
    </div>
  );
}
