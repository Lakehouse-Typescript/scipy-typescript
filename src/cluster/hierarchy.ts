import {
  check,
  count,
  grid,
  lowerBound,
  matrix,
  range,
  same,
  vector,
  zeros,
  type Matrix,
  type Vector,
} from "../core.js";
import { pdist, squareform, type Metric } from "../distance.js";
export type LinkageMethod =
  | "single"
  | "complete"
  | "average"
  | "weighted"
  | "ward"
  | "centroid"
  | "median";

// Leaves m..2m-1 are implicit in the condensed array. Internal nodes store
// the index of the closest pair, breaking ties in the original row order.
function distanceTree(distances: number[]) {
  const m = distances.length;
  const winners = new Uint32Array(m);
  function winner(node: number) {
    return node < m ? winners[node] : node - m;
  }
  function choose(node: number) {
    const i = winner(2 * node);
    const j = winner(2 * node + 1);
    if (distances[i] === distances[j]) {
      return Math.min(i, j);
    }
    return distances[i] < distances[j] ? i : j;
  }
  for (let node = m - 1; node > 0; node--) {
    winners[node] = choose(node);
  }
  return {
    closest: () => winner(1),
    set(index: number, value: number) {
      if (Object.is(distances[index], value)) {
        return;
      }
      distances[index] = value;
      let node = Math.floor((m + index) / 2);
      while (node > 0) {
        const next = choose(node);
        // An unchanged winner can still have a new distance.
        if (next === winners[node] && next !== index) {
          break;
        }
        winners[node] = next;
        node = Math.floor(node / 2);
      }
    },
  };
}

function mergedDistance(
  method: LinkageMethod,
  x: number,
  y: number,
  best: number,
  u: number,
  v: number,
  w: number,
) {
  const total = u + v;
  switch (method) {
    case "single":
      return Math.min(x, y);
    case "complete":
      return Math.max(x, y);
    case "weighted":
      return Number.isFinite(x + y) ? (x + y) / 2 : x / 2 + y / 2;
    case "average": {
      const sum = u * x + v * y;
      return Number.isFinite(sum) ? sum / total : x + (y - x) * (v / total);
    }
  }
  function squared(a: number, b: number, d: number) {
    if (method === "ward") {
      return ((w + u) * a * a + (w + v) * b * b - w * d * d) / (total + w);
    }
    if (method === "centroid") {
      return (
        (u * a * a + v * b * b) / total - (u * v * d * d) / (total * total)
      );
    }
    return (a * a + b * b) / 2 - (d * d) / 4;
  }
  const d2 = squared(x, y, best);
  if (d2 >= 2 ** -1022 && Number.isFinite(d2)) {
    return Math.sqrt(d2);
  }
  // Squaring can overflow or lose precision even when the height fits.
  // The merged pair is the closest, so best <= both x and y.
  const scale = Math.max(x, y);
  if (scale === 0 || !Number.isFinite(scale)) {
    return scale;
  }
  return scale * Math.sqrt(squared(x / scale, y / scale, best / scale));
}

/** Lance–Williams updates reuse one of the two merged rows at each step. */
export function linkage(
  y: Matrix | Vector,
  method: LinkageMethod = "single",
  metric: Metric = "euclidean",
) {
  check(
    [
      "single",
      "complete",
      "average",
      "weighted",
      "ward",
      "centroid",
      "median",
    ].includes(method),
    "Invalid linkage method",
  );
  const obs = typeof y[0] !== "number";
  if (obs && ["ward", "centroid", "median"].includes(method)) {
    check(metric === "euclidean", "Method requires Euclidean distances");
  }
  const distances = obs ? pdist(y as Matrix, metric) : vector(y as Vector);
  check(
    distances.length > 0 &&
      distances.every((v) => v >= 0 && Number.isFinite(v)),
    "Expected finite nonnegative distances for at least two observations",
  );
  const n = (1 + Math.sqrt(1 + 8 * distances.length)) / 2;
  check(Number.isInteger(n), "Invalid condensed length");
  const pairs = distanceTree(distances);
  const ids = range(n),
    sizes = zeros(n).fill(1),
    out: number[][] = [];
  const starts = ids.map((i) => (i * (2 * n - i - 1)) / 2);
  function index(i: number, j: number) {
    return i < j ? starts[i] + j - i - 1 : starts[j] + i - j - 1;
  }
  const active = new Set(ids);
  const overflow = new Map<number, number>();
  while (active.size > 1) {
    const k = pairs.closest();
    const best = distances[k];
    check(Number.isFinite(best), "Invalid cluster distance");
    const a = lowerBound(starts, k + 1) - 1;
    const b = a + 1 + (k - starts[a]);
    const u = sizes[a],
      v = sizes[b],
      total = u + v;
    out.push([Math.min(ids[a], ids[b]), Math.max(ids[a], ids[b]), best, total]);
    active.delete(b);
    pairs.set(k, Infinity);
    for (const i of active) {
      if (i === a) {
        continue;
      }
      const ia = index(i, a);
      const ib = index(i, b);
      let next = mergedDistance(
        method,
        distances[ia],
        distances[ib],
        best,
        u,
        v,
        sizes[i],
      );
      if (method === "ward" && next === Infinity) {
        // A later merge can reduce an oversized Ward distance. Keep only
        // those pairs in scaled units so tiny distances retain precision.
        // Ward distances grow by at most sqrt(n) over the largest input.
        const factor = 2 ** Math.ceil(Math.log2(n) / 2);
        const scaled = mergedDistance(
          method,
          overflow.get(ia) ?? distances[ia] / factor,
          overflow.get(ib) ?? distances[ib] / factor,
          best / factor,
          u,
          v,
          sizes[i],
        );
        overflow.delete(ib);
        next = scaled * factor;
        if (next === Infinity) {
          overflow.set(ia, scaled);
        } else {
          overflow.delete(ia);
        }
      }
      pairs.set(ib, Infinity);
      pairs.set(ia, next);
    }
    sizes[a] = total;
    ids[a] = n + out.length - 1;
  }
  return out;
}
function tree(z: Matrix) {
  const a = matrix(z),
    n = a.length + 1,
    used = new Set<number>(),
    sizes = zeros(2 * n - 1).fill(1),
    heights = zeros(2 * n - 1);
  same(a[0].length, 4, "Expected four linkage columns");
  a.forEach(([u, v, d, m], i) => {
    for (const j of [u, v]) {
      check(
        count(j, "cluster id", 0) < n + i && !used.has(j),
        "Invalid linkage tree",
      );
      used.add(j);
    }
    sizes[n + i] = sizes[u] + sizes[v];
    check(d >= 0 && m === sizes[n + i], "Invalid merge height or size");
    heights[n + i] = Math.max(heights[u], heights[v], d);
  });
  return { a, n, heights };
}
export function leaves_list(z: Matrix) {
  const { n, a } = tree(z),
    stack = [2 * n - 2],
    out: number[] = [];
  while (stack.length) {
    const j = stack.pop()!;
    if (j < n) out.push(j);
    else stack.push(a[j - n][1], a[j - n][0]);
  }
  return out;
}
export function fcluster(
  z: Matrix,
  t: number,
  criterion: "distance" | "maxclust" = "distance",
) {
  const { a, n, heights } = tree(z);
  check(
    criterion === "distance" || criterion === "maxclust",
    "Unknown clustering criterion",
  );
  const threshold =
    criterion === "distance"
      ? t
      : count(t, "t") >= n
        ? -Infinity
        : heights.slice(n).sort((x, y) => x - y)[n - t - 1];
  const labels = zeros(n);
  let label = 0;
  const stack: [number, number][] = [[2 * n - 2, 0]];
  while (stack.length) {
    let [i, group] = stack.pop()!;
    if (!group && (i < n || heights[i] <= threshold)) group = ++label;
    if (i < n) labels[i] = group;
    else {
      const [u, v] = a[i - n];
      if (u < n && v >= n) stack.push([u, group], [v, group]);
      else stack.push([v, group], [u, group]);
    }
  }
  return labels;
}
export function cophenet(z: Matrix) {
  const { n, a } = tree(z),
    d = grid(n, n),
    groups = range(n).map((i) => [i]);
  for (const [u, v, h] of a) {
    for (const i of groups[u]) for (const j of groups[v]) d[i][j] = d[j][i] = h;
    groups.push(groups[u].concat(groups[v]));
    groups[u] = [];
    groups[v] = [];
  }
  return squareform(d);
}
export const single = (y: Matrix | Vector) => linkage(y, "single");
export const complete = (y: Matrix | Vector) => linkage(y, "complete");
export const average = (y: Matrix | Vector) => linkage(y, "average");
export const ward = (y: Matrix | Vector) => linkage(y, "ward");
