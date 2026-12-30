import { check, count, positive, range } from "../core.js";
function windowSamples(n: number, sym: boolean, fn: (u: number) => number) {
  count(n, "length", 0);
  if (n < 2) return n ? [1] : [];
  return range(n).map((i) => fn(i / (sym ? n - 1 : n)));
}
export function boxcar(n: number) {
  return range(count(n, "length", 0)).map(() => 1);
}
export function hann(n: number, sym = true) {
  return windowSamples(n, sym, (u) => 0.5 - 0.5 * Math.cos(2 * Math.PI * u));
}
export function hamming(n: number, sym = true) {
  return windowSamples(n, sym, (u) => 0.54 - 0.46 * Math.cos(2 * Math.PI * u));
}
export function blackman(n: number, sym = true) {
  return windowSamples(
    n,
    sym,
    (u) =>
      0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u),
  );
}
export function bartlett(n: number, sym = true) {
  return windowSamples(n, sym, (u) => 1 - Math.abs(2 * u - 1));
}
export function gaussian(n: number, std: number, sym = true) {
  positive(std, "std");
  return windowSamples(n, sym, (u) =>
    Math.exp(-0.5 * (((u - 0.5) * (sym ? n - 1 : n)) / std) ** 2),
  );
}
export function tukey(n: number, alpha = 0.5, sym = true) {
  if (alpha <= 0) return boxcar(n);
  if (alpha >= 1) return hann(n, sym);
  return windowSamples(
    n,
    sym,
    (u) =>
      0.5 -
      0.5 * Math.cos(Math.PI * Math.min(1, (2 * Math.min(u, 1 - u)) / alpha)),
  );
}
export type WindowName =
  "boxcar" | "hann" | "hamming" | "blackman" | "bartlett" | "tukey";
export function get_window(name: WindowName, n: number, fftbins = true) {
  const windows = { boxcar, hann, hamming, blackman, bartlett };
  if (name === "tukey") return tukey(n, 0.5, !fftbins);
  check(Object.hasOwn(windows, name), "Unknown window");
  return windows[name](n, !fftbins);
}
