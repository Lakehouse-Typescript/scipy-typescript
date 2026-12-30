import {
  check,
  count,
  grid,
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
  if (obs && ["ward", "centroid", "median"].includes(method))
    check(metric === "euclidean", "Method requires Euclidean distances");
  const distances = obs ? pdist(y as Matrix, metric) : vector(y as Vector);
  check(
    distances.length > 0 &&
      distances.every((v) => v >= 0 && Number.isFinite(v)),
    "Expected finite nonnegative distances for at least two observations",
  );
  const d = squareform(distances),
    n = d.length,
    ids = range(n),
    sizes = zeros(n).fill(1),
    out: number[][] = [];
  const active = new Set(ids);
  while (active.size > 1) {
    let a = -1,
      b = -1,
      best = Infinity;
    for (const i of active)
      for (const j of active)
        if (j > i && d[i][j] < best) {
          a = i;
          b = j;
          best = d[i][j];
        }
    check(a >= 0, "Invalid cluster distance");
    const u = sizes[a],
      v = sizes[b],
      total = u + v;
    out.push([Math.min(ids[a], ids[b]), Math.max(ids[a], ids[b]), best, total]);
    active.delete(b);
    for (const i of active)
      if (i !== a) {
        const x = d[i][a],
          y = d[i][b],
          w = sizes[i];
        let next: number;
        switch (method) {
          case "single":
            next = Math.min(x, y);
            break;
          case "complete":
            next = Math.max(x, y);
            break;
          case "weighted":
            next = (x + y) / 2;
            break;
          case "average":
            next = (u * x + v * y) / total;
            break;
          case "ward":
            next = Math.sqrt(
              Math.max(
                0,
                ((w + u) * x * x + (w + v) * y * y - w * best * best) /
                  (total + w),
              ),
            );
            break;
          case "centroid":
            next = Math.sqrt(
              Math.max(
                0,
                (u * x * x + v * y * y) / total -
                  (u * v * best * best) / (total * total),
              ),
            );
            break;
          case "median":
            next = Math.sqrt(
              Math.max(0, (x * x + y * y) / 2 - (best * best) / 4),
            );
            break;
        }
        d[i][a] = d[a][i] = next;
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
