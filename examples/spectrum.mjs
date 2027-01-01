// Run `npm run demo` from the repository root.

import { signal } from "scipy-typescript";

const fs = 512;
const samples = Float64Array.from({ length: 4 * fs }, (_, i) => {
  const angle = (2 * Math.PI * i) / fs;
  return 2 * Math.sin(40 * angle) + 0.5 * Math.cos(92 * angle);
});
const [frequencies, power] = signal.welch(samples, {
  fs,
  nperseg: fs,
  scaling: "spectrum",
});
const [peaks] = signal.find_peaks(power, { prominence: 0.05 });
const tones = peaks.map((i) => ({
  hz: frequencies[i],
  amplitude: Math.sqrt(2 * power[i]),
}));
if (tones.length !== 2 || tones[0].hz !== 40 || tones[1].hz !== 92)
  throw Error("Unexpected tone frequencies");
console.log(tones);
