import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import { calm } from "../motion";
import { Grains } from "./grains";

/** `slide`: 0 the name stands, 1 it has slipped away */
export type NameplateHandle = { slide: (to: number) => void };

/** His name in large letters behind him. It is written out for screen readers in Hero.tsx. */
const Nameplate = forwardRef<NameplateHandle, { dark: boolean }>(function Nameplate({ dark }, handle) {
  const host = useRef<HTMLDivElement>(null), first = useRef<HTMLSpanElement>(null), last = useRef<HTMLSpanElement>(null), grains = useRef<Grains | null>(null), slip = useRef(0);
  useImperativeHandle(handle, () => ({
    slide: (to) => {
      slip.current = to;
      grains.current?.slide(to);
      host.current!.style.opacity = grains.current?.running ? "" : String(1 - Math.min(1, to * 1.6));
    },
  }), []);

  useEffect(() => {
    if (calm() || !document.fonts) return;
    let off = false, id = 0;
    // the dust settles while the opening lifts off the page; on every other visit the name simply stands there
    const gather = () => { id = window.setTimeout(() => grains.current?.gather(), 300); }, now = () => grains.current?.gather();
    window.addEventListener("v-leaving", gather, { once: true });
    window.addEventListener("v-entered", now, { once: true });
    void document.fonts.load('900 100px "Schibsted Grotesk"').then(() => {
      if (off) return;
      try { grains.current = new Grains(host.current!, [first.current!, last.current!], document.documentElement.dataset.entering === "stay" && !id); } catch { return; }      // the plain letters stay
      grains.current.slide(slip.current);
    }).catch(() => undefined);
    return () => { off = true; window.clearTimeout(id); window.removeEventListener("v-leaving", gather); window.removeEventListener("v-entered", now); grains.current?.dispose(); grains.current = null; };
  }, []);
  useEffect(() => { grains.current?.recolour(); }, [dark]);

  return <div className="v-name" ref={host} aria-hidden="true"><span ref={first}>AMBAR</span><span ref={last}>UTKARSH</span></div>;
});
export default Nameplate;
