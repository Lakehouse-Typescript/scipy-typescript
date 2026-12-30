import {
  check,
  count,
  grid,
  matrix,
  norm2,
  euclideanNorm,
  range,
  same,
  sum,
  zeros,
  type Matrix,
} from "../core.js";
export function whiten(obs: Matrix) {
  const x = matrix(obs);
  const scales = x[0].map((_, j) => {
    const mean = sum(x.map((r) => r[j])) / x.length;
    return norm2(x.map((r) => r[j] - mean)) / Math.sqrt(x.length) || 1;
  });
  return x.map((r) => r.map((v, j) => v / scales[j]));
}
export function vq(
  obs: Matrix,
  code_book: Matrix,
): [codes: number[], distances: number[]] {
  const data = matrix(obs),
    centers = matrix(code_book);
  same(data[0].length, centers[0].length);
  const codes = zeros(data.length),
    distances = zeros(data.length).fill(Infinity);
  data.forEach((row, i) =>
    centers.forEach((center, j) => {
      const d = euclideanNorm(row, center);
      if (d < distances[i]) {
        distances[i] = d;
        codes[i] = j;
      }
    }),
  );
  return [codes, distances];
}
export function kmeans2(
  obs: Matrix,
  k: number | Matrix,
  {
    iter = 10,
    seed = 0,
    missing = "keep",
  }: { iter?: number; seed?: number; missing?: "keep" | "raise" } = {},
): [centroids: number[][], labels: number[]] {
  const data = matrix(obs);
  count(iter, "iter");
  count(seed, "seed", 0);
  const random = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  let centers: number[][];
  if (typeof k === "number") {
    check(count(k, "k") <= data.length, "More clusters than observations");
    centers = [data[Math.floor(random() * data.length)]];
    while (centers.length < k) {
      const [, d] = vq(data, centers),
        weights = d.map((v) => v * v);
      let r = random() * sum(weights);
      const j = weights.findIndex((w) => (r -= w) < 0);
      centers.push(data[j < 0 ? centers.length : j]);
    }
  } else centers = matrix(k);
  let labels: number[] = [];
  for (let pass = 0; pass < iter; pass++) {
    const [next] = vq(data, centers);
    if (labels.length && next.every((x, i) => x === labels[i])) break;
    labels = next;
    const totals = grid(centers.length, data[0].length),
      sizes = zeros(centers.length);
    data.forEach((row, i) => {
      const j = labels[i];
      sizes[j]++;
      row.forEach((v, k) => (totals[j][k] += v));
    });
    centers = range(centers.length).map((i) => {
      check(sizes[i] || missing === "keep", "Empty cluster");
      return sizes[i] ? totals[i].map((v) => v / sizes[i]) : centers[i];
    });
  }
  return [centers, labels];
}
