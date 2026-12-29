import { useEffect, useState } from "react";
import { useMedia, CALM } from "../motion";

export const INDUSTRIES = ["insurtech", "fintech", "B2B SaaS", "eCommerce", "entertainment"];
/** how long each one stays, in milliseconds */
const HOLD = 2600;

/** One industry after another in the same place. All of them at once for people who ask for less motion. */
export default function Industries({ on }: { on: boolean }) {
  const still = useMedia(CALM), [at, setAt] = useState(0), n = INDUSTRIES.length;
  useEffect(() => {
    if (!on || still) return;
    const id = window.setInterval(() => { if (!document.hidden) setAt((k) => k + 1); }, HOLD);
    return () => window.clearInterval(id);
  }, [on, still]);
  if (still) return <b className="v-industry" data-still="true">{INDUSTRIES.slice(0, -1).join(", ")} and {INDUSTRIES[n - 1]},</b>;
  return <b className="v-industry">{"\u200b"}{INDUSTRIES.map((name, i) => <span key={name} data-is={i === at % n ? "on" : at > 0 && i === (at - 1) % n ? "off" : undefined}>{name},</span>)}</b>;
}
