import {
  check,
  clamp,
  count,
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
import { asMatrix, matrixRows, type MatrixInput } from "./arrays.js";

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

// Prepare each private row once for all pairwise comparisons.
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
      return histogramDistance();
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
// For t = |p-q|/(p+q), a bin contributes (p+q) times the square of
// this factor. The even series avoids cancellation between the log terms
// for nearly identical histograms.
function binFactor(t: number) {
  if (t === 1) return Math.sqrt(Math.LN2 / 2);
  if (t < 0.01) {
    const u = t * t;
    return (t / 2) * Math.sqrt(1 + u * (1 / 6 + u * (1 / 15 + u / 28)));
  }
  return Math.sqrt((1 + t) * Math.log1p(t) + (1 - t) * Math.log1p(-t)) / 2;
}

// The metric owns a cache for one scan. Weak keys let streamed candidate rows
// go out of scope as soon as the current set of comparisons finishes.
function histogramDistance(): Distance {
  const totals = new WeakMap<
    number[],
    { scale: number; total: number; root: number }
  >();
  function weights(row: number[]) {
    let value = totals.get(row);
    if (!value) {
      let total = sum(row),
        scale = 1;
      if (!Number.isFinite(total)) {
        scale = 2 ** Math.ceil(Math.log2(row.length));
        total = sum(row.map((v) => v / scale));
      }
      value = {
        scale,
        total,
        root: Math.sqrt(Math.abs(total)) * Math.sqrt(scale),
      };
      totals.set(row, value);
    }
    return value;
  }
  let terms: Float64Array;
  return (a, b) => {
    const u = weights(a),
      v = weights(b);
    if (!u.total || !v.total) return NaN;
    terms ??= new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) {
      const p = a[i] / u.scale / u.total,
        q = b[i] / v.scale / v.total;
      if (p < 0 || q < 0) return Infinity;
      const mass = p + q;
      if (mass >= 2 ** -1022) {
        terms[i] = Math.sqrt(mass) * binFactor(Math.abs(p - q) / mass);
      } else if (a[i] === 0 && b[i] === 0) {
        terms[i] = 0;
      } else {
        // A probability can underflow while its square root still fits.
        const x = Math.sqrt(Math.abs(a[i])) / u.root;
        const y = Math.sqrt(Math.abs(b[i])) / v.root;
        const r = Math.min(x, y) / Math.max(x, y);
        terms[i] = Math.hypot(x, y) * binFactor((1 - r * r) / (1 + r * r));
      }
    }
    return Math.min(Math.sqrt(Math.LN2), norm2(terms));
  };
}
export function jensenshannon(x: Vector, y: Vector, base = Math.E) {
  const a = vector(x),
    b = vector(y);
  same(a.length, b.length);
  check(base > 1, "Expected log base greater than one");
  return histogramDistance()(a, b) / Math.sqrt(Math.log(base));
}
export function cdist(
  x: MatrixInput,
  y: MatrixInput,
  metric: Metric | Distance = "euclidean",
  { p = 2 } = {},
) {
  const a = asMatrix(x),
    b = asMatrix(y),
    fn = metricFn(metric, p, a, b);
  same(a[0].length, b[0].length);
  return a.map((row) => b.map((col) => fn(row, col)));
}
interface Neighbor {
  distance: number;
  index: number;
}

// Stable order for equal distances, including infinities and undefined angles.
function compareNeighbors(a: Neighbor, b: Neighbor) {
  return (
    +Number.isNaN(a.distance) - +Number.isNaN(b.distance) ||
    a.distance - b.distance ||
    a.index - b.index
  );
}

// A max-heap keeps the worst retained result at the root.
function retainNearest(
  heap: Neighbor[],
  k: number,
  distance: number,
  index: number,
) {
  if (heap.length < k) {
    const item = { distance, index };
    let i = heap.length;
    while (i > 0) {
      const parent = Math.floor((i - 1) / 2);
      if (compareNeighbors(heap[parent], item) >= 0) break;
      heap[i] = heap[parent];
      i = parent;
    }
    heap[i] = item;
  } else if (
    distance < heap[0].distance ||
    (Number.isNaN(heap[0].distance) && !Number.isNaN(distance))
  ) {
    // Subsequent equal distances always have a larger source index.
    const item = heap[0];
    item.distance = distance;
    item.index = index;
    let i = 0;
    while (2 * i + 1 < k) {
      let next = 2 * i + 1;
      if (next + 1 < k && compareNeighbors(heap[next + 1], heap[next]) > 0)
        next++;
      if (compareNeighbors(item, heap[next]) >= 0) break;
      heap[i] = heap[next];
      i = next;
    }
    heap[i] = item;
  }
}

/** Exact nearest rows, holding at most k candidates per query. */
export function cdist_topk(
  x: MatrixInput,
  y: MatrixInput,
  k: number,
  metric: Metric | Distance = "euclidean",
  { p = 2 } = {},
) {
  count(k, "k");
  const queries = asMatrix(x),
    candidates = matrixRows(y);
  same(queries[0].length, candidates.columns);
  const fn = metricFn(metric, p, queries);
  const heaps = queries.map(() => [] as Neighbor[]);
  for (let index = 0; index < candidates.rows; index++) {
    const row = candidates.read(index);
    if (metric === "cosine" || metric === "correlation")
      normalize(row, metric === "correlation");
    for (let q = 0; q < queries.length; q++) {
      const heap = heaps[q];
      const distance = fn(queries[q], row);
      retainNearest(heap, k, distance, index);
    }
  }
  for (const heap of heaps) heap.sort(compareNeighbors);
  return {
    distances: heaps.map((heap) => heap.map((item) => item.distance)),
    indices: heaps.map((heap) => heap.map((item) => item.index)),
  };
}

export function pdist(
  x: MatrixInput,
  metric: Metric | Distance = "euclidean",
  { p = 2 } = {},
) {
  const a = asMatrix(x),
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
