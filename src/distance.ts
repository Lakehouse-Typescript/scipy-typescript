import {
  check,
  clamp,
  dot,
  grid,
  matrix,
  maxabs,
  norm2,
  euclideanNorm,
  same,
  sum,
  vector,
  type Matrix,
  type Vector,
} from "./core.js";
import { rel_entr } from "./special.js";

export type Metric =
  | "euclidean"
  | "sqeuclidean"
  | "cityblock"
  | "chebyshev"
  | "minkowski"
  | "cosine"
  | "correlation"
  | "canberra"
  | "braycurtis"
  | "hamming"
  | "jaccard"
  | "jensenshannon";
export type Distance = (a: number[], b: number[]) => number;

// vector() and matrix() own these copies, so a row can be prepared once for every pair.
function normalize(row: number[], center: boolean) {
  const max = maxabs(row);
  if (max === 0) {
    row.fill(NaN);
    return;
  }
  const scale = 2 ** Math.min(1023, Math.floor(Math.log2(max)));
  const origin = center ? row[0] / scale : 0;
  for (let i = 0; i < row.length; i++) row[i] = row[i] / scale - origin;
  if (center) {
    const mean = sum(row) / row.length;
    for (let i = 0; i < row.length; i++) row[i] -= mean;
  }
  const norm = norm2(row);
  for (let i = 0; i < row.length; i++) row[i] /= norm;
}
function metricFn(
  metric: Metric | Distance,
  p = 2,
  ...inputs: number[][][]
): Distance {
  if (typeof metric === "function") return metric;
  switch (metric) {
    case "euclidean":
      return euclideanNorm;
    case "sqeuclidean":
      return (a, b) => sum(a.map((v, i) => (v - b[i]) ** 2));
    case "cityblock":
      return (a, b) => sum(a.map((v, i) => Math.abs(v - b[i])));
    case "chebyshev":
      return (a, b) => maxabs(a.map((v, i) => v - b[i]));
    case "minkowski":
      check(p > 0, "Minkowski order must be positive");
      if (p === 2) return euclideanNorm;
      if (p === Infinity) return metricFn("chebyshev");
      return (a, b) => {
        const d = a.map((v, i) => Math.abs(v - b[i])),
          scale = maxabs(d);
        if (scale === Infinity) return Infinity;
        return scale
          ? scale * sum(d.map((t) => (t / scale) ** p)) ** (1 / p)
          : 0;
      };
    case "cosine":
    case "correlation":
      for (const rows of inputs)
        for (const row of rows) normalize(row, metric === "correlation");
      return (a, b) => clamp(1 - dot(a, b), 0, 2);
    case "canberra":
      return (a, b) =>
        sum(
          a.map((v, i) => {
            const w = b[i], total = Math.abs(v) + Math.abs(w);
            if (total === Infinity)
              return Math.abs(v / 2 - w / 2) / (Math.abs(v / 2) + Math.abs(w / 2));
            return Math.abs(v - w) / (total || 1);
          }),
        );
    case "braycurtis":
      return (a, b) => {
        const numerator = sum(a.map((v, i) => Math.abs(v - b[i]))),
          denominator = sum(a.map((v, i) => Math.abs(v + b[i])));
        if (Number.isFinite(numerator) && Number.isFinite(denominator))
          return numerator / denominator;
        // A common power of two cancels from the ratio, even at the largest magnitudes.
        const scale = 2 ** Math.ceil(Math.log2(2 * a.length));
        return (
          sum(a.map((v, i) => Math.abs(v / scale - b[i] / scale))) /
          sum(a.map((v, i) => Math.abs(v / scale + b[i] / scale)))
        );
      };
    case "hamming":
      return (a, b) => a.reduce((s, v, i) => s + +(v !== b[i]), 0) / a.length;
    case "jaccard":
      return (a, b) =>
        a.reduce((s, v, i) => s + +(!!v !== !!b[i]), 0) /
        (a.filter((v, i) => v || b[i]).length || 1);
    case "jensenshannon":
      return (a, b) => jensenshannon(a, b);
    default:
      throw new RangeError("Unknown distance metric");
  }
}
function distance(metric: Metric) {
  return (x: Vector, y: Vector, p?: number) => {
    same(x.length, y.length);
    const a = vector(x),
      b = vector(y);
    return metricFn(metric, p, [a, b])(a, b);
  };
}
export const euclidean = distance("euclidean"),
  sqeuclidean = distance("sqeuclidean"),
  cityblock = distance("cityblock"),
  chebyshev = distance("chebyshev"),
  minkowski = distance("minkowski"),
  cosine = distance("cosine"),
  correlation = distance("correlation"),
  canberra = distance("canberra"),
  braycurtis = distance("braycurtis"),
  hamming = distance("hamming"),
  jaccard = distance("jaccard");
export function jensenshannon(x: Vector, y: Vector, base = Math.E) {
  const a = vector(x),
    b = vector(y);
  same(a.length, b.length);
  check(base > 1, "Expected log base greater than one");
  const u = sum(a),
    v = sum(b);
  const div = sum(
    a.map((t, i) => {
      const p = t / u,
        q = b[i] / v,
        m = (p + q) / 2;
      return rel_entr(p, m) + rel_entr(q, m);
    }),
  );
  return Math.sqrt(Math.max(0, div / (2 * Math.log(base))));
}
export function cdist(
  x: Matrix,
  y: Matrix,
  metric: Metric | Distance = "euclidean",
  { p = 2 } = {},
) {
  const a = matrix(x),
    b = matrix(y),
    fn = metricFn(metric, p, a, b);
  same(a[0].length, b[0].length);
  return a.map((row) => b.map((col) => fn(row, col)));
}
export function pdist(
  x: Matrix,
  metric: Metric | Distance = "euclidean",
  { p = 2 } = {},
) {
  const a = matrix(x),
    fn = metricFn(metric, p, a),
    out: number[] = [];
  for (let i = 0; i < a.length; i++)
    for (let j = i + 1; j < a.length; j++) out.push(fn(a[i], a[j]));
  return out;
}
export function squareform(x: Matrix): number[];
export function squareform(x: Vector): number[][];
export function squareform(x: Vector | Matrix) {
  if (x.length && typeof x[0] !== "number") {
    const a = matrix(x as Matrix),
      out: number[] = [];
    same(a.length, a[0].length);
    for (let i = 0; i < a.length; i++) {
      check(a[i][i] === 0, "Expected zeros on diagonal");
      for (let j = i + 1; j < a.length; j++) {
        check(a[i][j] === a[j][i], "Expected symmetric distances");
        out.push(a[i][j]);
      }
    }
    return out;
  }
  const v = vector(x as Vector, "distances", 0),
    n = (1 + Math.sqrt(1 + 8 * v.length)) / 2;
  check(Number.isInteger(n), "Invalid condensed length");
  const a = grid(n, n);
  let k = 0;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) a[i][j] = a[j][i] = v[k++];
  return a;
}
export function directed_hausdorff(
  u: Matrix,
  v: Matrix,
): [number, number, number] {
  const a = matrix(u),
    b = matrix(v);
  same(a[0].length, b[0].length);
  const fn = metricFn("euclidean");
  let best = -1,
    ii = -1,
    jj = -1;
  for (let i = 0; i < a.length; i++) {
    let min = Infinity,
      k = -1;
    for (let j = 0; j < b.length; j++) {
      const d = fn(a[i], b[j]);
      if (k < 0 || d < min) {
        min = d;
        k = j;
      }
      if (min <= best) break;
    }
    if (min > best) {
      best = min;
      ii = i;
      jj = k;
    }
  }
  return [best, ii, jj];
}
