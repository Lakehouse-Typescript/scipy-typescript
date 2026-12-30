import { check, count, finite, range, vector, type Vector } from "../core.js";

type Condition = number | readonly [number | null, number | null];
export interface PeakOptions {
  height?: Condition;
  threshold?: Condition;
  distance?: number;
  prominence?: Condition;
  width?: Condition;
  wlen?: number;
  rel_height?: number;
  plateau_size?: Condition;
}
export interface PeakProperties {
  peak_heights?: number[];
  left_thresholds?: number[];
  right_thresholds?: number[];
  prominences?: number[];
  left_bases?: number[];
  right_bases?: number[];
  widths?: number[];
  width_heights?: number[];
  left_ips?: number[];
  right_ips?: number[];
  plateau_sizes?: number[];
  left_edges?: number[];
  right_edges?: number[];
}
function limits(c?: Condition) {
  if (c === undefined) return [-Infinity, Infinity];
  if (typeof c === "number") return [c, Infinity];
  return [c[0] ?? -Infinity, c[1] ?? Infinity];
}
function within(c: Condition | undefined, value: number, high = value) {
  const [lo, hi] = limits(c);
  return value >= lo && high <= hi;
}
function prominence(a: number[], p: number, radius: number) {
  count(p, "peak index", 0);
  check(p < a.length, "Peak index outside signal");
  let left = p,
    right = p;
  for (let j = p - 1; j >= Math.max(0, p - radius) && a[j] <= a[p]; j--)
    if (a[j] < a[left]) left = j;
  for (
    let j = p + 1;
    j <= Math.min(a.length - 1, p + radius) && a[j] <= a[p];
    j++
  )
    if (a[j] < a[right]) right = j;
  return { value: a[p] - Math.max(a[left], a[right]), left, right };
}
function width(
  a: number[],
  p: number,
  { value, left, right }: ReturnType<typeof prominence>,
  rel: number,
) {
  const height = a[p] - rel * value;
  let i = p,
    j = p;
  while (i > left && a[i] > height) i--;
  while (j < right && a[j] > height) j++;
  const u = i + (a[i] < height ? (height - a[i]) / (a[i + 1] - a[i]) : 0);
  const v = j - (a[j] < height ? (height - a[j]) / (a[j - 1] - a[j]) : 0);
  return { value: v - u, height, u, v };
}
function windowRadius(wlen?: number) {
  if (wlen === undefined) return Infinity;
  check(finite(wlen) > 1, "Window length must exceed one");
  return Math.floor(Math.ceil(wlen) / 2);
}
export function peak_prominences(
  x: Vector,
  peaks: Vector,
  wlen?: number,
): [number[], number[], number[]] {
  const a = vector(x),
    radius = windowRadius(wlen),
    props = Array.from(peaks, (p) => prominence(a, p, radius));
  return [
    props.map((p) => p.value),
    props.map((p) => p.left),
    props.map((p) => p.right),
  ];
}
export function peak_widths(
  x: Vector,
  peaks: Vector,
  { rel_height = 0.5, wlen }: { rel_height?: number; wlen?: number } = {},
): [number[], number[], number[], number[]] {
  check(finite(rel_height) >= 0, "Invalid relative height");
  const a = vector(x),
    radius = windowRadius(wlen),
    props = Array.from(peaks, (p) =>
      width(a, p, prominence(a, p, radius), rel_height),
    );
  return [
    props.map((p) => p.value),
    props.map((p) => p.height),
    props.map((p) => p.u),
    props.map((p) => p.v),
  ];
}
export function find_peaks(
  x: Vector,
  options: PeakOptions = {},
): [peaks: number[], properties: PeakProperties] {
  const {
    height,
    threshold,
    distance = 1,
    prominence: prom,
    width: wid,
    rel_height = 0.5,
    wlen,
    plateau_size,
  } = options;
  check(
    finite(distance) >= 1 && finite(rel_height) >= 0,
    "Invalid distance or relative height",
  );
  const a = vector(x, "signal", 0),
    radius = windowRadius(wlen),
    peaks: number[] = [],
    props: PeakProperties = {};
  const candidates: { p: number; left: number; right: number }[] = [];
  for (let i = 1; i < a.length - 1; i++) {
    if (a[i] <= a[i - 1]) continue;
    const left = i;
    while (i + 1 < a.length && a[i + 1] === a[left]) i++;
    if (i === a.length - 1 || a[i] <= a[i + 1]) continue;
    const p = Math.floor((left + i) / 2),
      u = a[p] - a[p - 1],
      v = a[p] - a[p + 1];
    if (
      within(plateau_size, i - left + 1) &&
      within(height, a[p]) &&
      within(threshold, Math.min(u, v), Math.max(u, v))
    )
      candidates.push({ p, left, right: i });
  }
  const keep = candidates.map(() => true);
  if (distance > 1) {
    const priority = range(candidates.length).sort(
      (i, j) => a[candidates[j].p] - a[candidates[i].p] || j - i,
    );
    for (const k of priority)
      if (keep[k]) {
        for (const dir of [-1, 1])
          for (
            let j = k + dir;
            j >= 0 &&
            j < candidates.length &&
            Math.abs(candidates[j].p - candidates[k].p) < distance;
            j += dir
          )
            keep[j] = false;
      }
  }
  if (height !== undefined) props.peak_heights = [];
  if (plateau_size !== undefined)
    Object.assign(props, {
      plateau_sizes: [],
      left_edges: [],
      right_edges: [],
    });
  if (threshold !== undefined)
    Object.assign(props, { left_thresholds: [], right_thresholds: [] });
  if (prom !== undefined || wid !== undefined)
    Object.assign(props, { prominences: [], left_bases: [], right_bases: [] });
  if (wid !== undefined)
    Object.assign(props, {
      widths: [],
      width_heights: [],
      left_ips: [],
      right_ips: [],
    });
  candidates.forEach(({ p, left, right }, i) => {
    if (!keep[i]) return;
    if (props.prominences) {
      const base = prominence(a, p, radius);
      if (!within(prom, base.value)) return;
      if (props.widths) {
        const w = width(a, p, base, rel_height);
        if (!within(wid, w.value)) return;
        props.widths.push(w.value);
        props.width_heights!.push(w.height);
        props.left_ips!.push(w.u);
        props.right_ips!.push(w.v);
      }
      props.prominences.push(base.value);
      props.left_bases!.push(base.left);
      props.right_bases!.push(base.right);
    }
    peaks.push(p);
    props.peak_heights?.push(a[p]);
    props.plateau_sizes?.push(right - left + 1);
    props.left_edges?.push(left);
    props.right_edges?.push(right);
    props.left_thresholds?.push(a[p] - a[p - 1]);
    props.right_thresholds?.push(a[p] - a[p + 1]);
  });
  return [peaks, props];
}
