/** The skyline inside the word, west to east: the Samuel Beckett Bridge, the Ha'penny Bridge, the Custom House, the Spire, the Poolbeg chimneys, a Georgian terrace. */
const LINES: [number, string][] = [
  [5, "M20 92C22 60 34 34 66 20 M86 98Q121 62 158 98"],
  [4, "M2 92H84"],
  [2, "M86 86Q121 50 158 86"],
  [1.3, "M64.0 21.0L80.0 92 M59.4 26.6L74.6 92 M54.8 32.2L69.2 92 M50.2 37.8L63.8 92 M45.6 43.4L58.4 92 M41.0 49.0L53.0 92 M36.4 54.6L47.6 92 M31.8 60.2L42.2 92 M27.2 65.8L36.8 92 M92 80.5V92.5 M99 75.3V87.3 M106 71.6V83.6 M113 69.1V81.1 M120 68.1V80.1 M127 68.3V80.3 M134 70.0V82.0 M141 73.0V85.0 M148 77.4V89.4 M155 83.1V95.1"],
];
const SOLID = "M178 84V66H208V84Z M180 66Q193 34 206 66Z M238 118L243 4L248 118Z M0 100h90v18h-90Z M86 104h72v14h-72Z M160 84h68v34h-68Z M191 34h4v18h-4Z M229 98h30v20h-30Z M268 50h8v68h-8Z M281 58h8v60h-8Z M296 66h66v52h-66Z M302 58h7v10h-7Z M330 58h7v10h-7Z M350 58h7v10h-7Z M362 96h90v22h-90Z";
const Skyline = ({ tone, shift = 0 }: { tone: string; shift?: number }) => <g className={tone} transform={shift ? `translate(${shift} ${shift})` : undefined}><path d={SOLID} />{LINES.map(([w, d]) => <path key={w} d={d} fill="none" stroke="currentColor" strokeWidth={w} />)}</g>;

/** "Dublin." with the city pressed into its letters: the same skyline three times, a lit edge and a shaded edge under the face. */
export default function Dublin() {
  return (
    <svg className="v-dublin" viewBox="0 -7 452 126" aria-hidden="true">
      <defs>
        <clipPath id="v-dublin-cut"><text x="-5" y="106" fontWeight="900" fontSize="134" letterSpacing="-5.5">Dublin.</text></clipPath>
        <linearGradient id="v-dublin-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" className="v-dublin-high" /><stop offset="1" className="v-dublin-low" /></linearGradient>
      </defs>
      <g clipPath="url(#v-dublin-cut)"><rect y="-7" width="452" height="126" fill="url(#v-dublin-sky)" /><Skyline tone="v-dublin-lit" shift={-1.3} /><Skyline tone="v-dublin-shade" shift={1.2} /><Skyline tone="v-dublin-city" /></g>
    </svg>
  );
}
