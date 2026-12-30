import { check, count, range, same, zeros } from "../core.js";
import { CSRMatrix } from "../sparse.js";
function graph(a: CSRMatrix, directed: boolean) {
  same(a.shape[0], a.shape[1], "Expected a square graph");
  const edges = range(a.shape[0]).map(() => new Map<number, number>());
  for (const [i, j, v] of a.entries()) {
    if (directed) edges[i].set(j, v);
    else {
      const w = Math.min(v, edges[i].get(j) ?? Infinity);
      edges[i].set(j, w);
      edges[j].set(i, w);
    }
  }
  return edges;
}
export function connected_components(a: CSRMatrix): [number, number[]] {
  const edges = graph(a, false),
    labels = zeros(edges.length).fill(-1);
  let count = 0;
  for (let i = 0; i < edges.length; i++) {
    if (labels[i] >= 0) continue;
    const stack = [i];
    labels[i] = count;
    while (stack.length) {
      for (const j of edges[stack.pop()!].keys())
        if (labels[j] < 0) {
          labels[j] = count;
          stack.push(j);
        }
    }
    count++;
  }
  return [count, labels];
}
export function laplacian(
  a: CSRMatrix,
  { normed = false, use_out_degree = false } = {},
) {
  const edges = graph(a, true),
    degree = zeros(edges.length);
  for (const [i, j, v] of a.entries())
    if (i !== j) degree[use_out_degree ? i : j] += v;
  const entries: [number, number, number][] = [];
  const scale = degree.map((v) => Math.sqrt(v || 1));
  edges.forEach((row, i) => {
    entries.push([i, i, normed ? +(degree[i] !== 0) : degree[i]]);
    for (const [j, v] of row)
      if (i !== j)
        entries.push([i, j, normed ? -v / (scale[i] * scale[j]) : -v]);
  });
  return new CSRMatrix(a.shape, entries);
}
type DijkstraOptions = {
  directed?: boolean;
  unweighted?: boolean;
  limit?: number;
};
export function dijkstra(
  a: CSRMatrix,
  opts: DijkstraOptions & { indices: number },
): number[];
export function dijkstra(
  a: CSRMatrix,
  opts?: DijkstraOptions & { indices?: readonly number[] },
): number[][];
export function dijkstra(
  a: CSRMatrix,
  {
    indices,
    directed = true,
    unweighted = false,
    limit = Infinity,
  }: DijkstraOptions & { indices?: number | readonly number[] } = {},
) {
  const edges = graph(a, directed);
  check(
    limit >= 0 && (unweighted || a.data.every((x) => x >= 0)),
    "Dijkstra requires nonnegative distances",
  );
  function solve(source: number) {
    check(count(source, "source", 0) < edges.length, "Invalid source");
    const d = zeros(edges.length).fill(Infinity),
      heap: [number, number][] = [[0, source]];
    d[source] = 0;
    while (heap.length) {
      const [dist, u] = heap[0],
        last = heap.pop()!;
      if (heap.length) {
        let i = 0;
        while (i * 2 + 1 < heap.length) {
          let child = i * 2 + 1;
          if (child + 1 < heap.length && heap[child + 1][0] < heap[child][0])
            child++;
          if (heap[child][0] >= last[0]) break;
          heap[i] = heap[child];
          i = child;
        }
        heap[i] = last;
      }
      if (dist !== d[u]) continue;
      for (const [v, w] of edges[u]) {
        const alt = dist + (unweighted ? 1 : w);
        if (alt >= d[v] || alt > limit) continue;
        d[v] = alt;
        let k = heap.length;
        while (k > 0 && heap[(k - 1) >> 1][0] > alt) {
          heap[k] = heap[(k - 1) >> 1];
          k = (k - 1) >> 1;
        }
        heap[k] = [alt, v];
      }
    }
    return d;
  }
  return typeof indices === "number"
    ? solve(indices)
    : (indices ?? range(edges.length)).map(solve);
}
