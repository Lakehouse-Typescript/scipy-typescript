import {
  fft,
  sparse,
  interpolate,
  integrate,
  linalg,
  optimize,
  signal,
  spatial,
  stats,
  type Vector,
  type Matrix,
  type MatrixInput,
  type MatrixBuffer,
} from "../src/index.js";
const x: Vector = new Float32Array([1, 2]);
const a: Matrix = [[1, 0], Float64Array.of(0, 1)] as const;
const v: number[] = linalg.solve(a, x);
const z: number[][] = linalg.solve(a, a);
const m: sparse.CSRMatrix = sparse.csr_matrix(z);
const transformed: fft.Complex[] = fft.fft(v);
const restored: number[] = fft.irfft(transformed, 2);
const interpolated: number[] = new interpolate.CubicSpline(x, v).evaluate(
  restored,
);
const value: number = interpolate.interp1d(x, interpolated)(1);
const [d, id]: [number, number] = new spatial.KDTree(a).query(x);
const [distances, ids]: [number[], number[]] = new spatial.KDTree(a).query(
  x,
  2,
);
const view: MatrixInput = { shape: [1, 2], get: (_, j) => x[j] };
const packed: MatrixBuffer = {
  shape: [2, 2],
  data: Float32Array.of(1, 2, 3, 4),
};
const cross: number[][] = spatial.distance.cdist(view, packed);
const pairs: number[] = spatial.distance.pdist(packed);
const nearest: { indices: number[][]; distances: number[][] } =
  spatial.distance.cdist_topk(a, view, 1, "minkowski", { p: 3 });
const peaks: signal.PeakProperties = signal.find_peaks([0, d, 0])[1];
const [solution, info]: [number[], number] = sparse.linalg.cg(m, x);
const event: integrate.OdeEvent = (_, y) => y[0];
const result = integrate.solve_ivp((_, y) => y.map((t) => -t), [0, 2], x, {
  events: event,
});
const fit = optimize.minimize(([x, y]) => x * x + y * y, [1, 2], {
  method: "BFGS",
});
export const check = [
  value,
  distances,
  ids,
  id,
  peaks.widths,
  cross,
  pairs,
  nearest,
  solution,
  info,
  result.sol?.(1),
  fit.x,
  stats.describe(x),
];
// @ts-expect-error The solver accepts numeric vectors.
linalg.solve(a, ["a", "b"]);
// @ts-expect-error Unknown method names are caught at compile time.
optimize.minimize(([x]) => Math.sin(x), [1], { method: "unknown" });
// @ts-expect-error A vector has one dimension.
fft.rfft(a);

const chosen: [number[], number[]] = optimize.linear_sum_assignment(view);
const best: [number[], number[]] = optimize.linear_sum_assignment(packed, {
  maximize: true,
});
void chosen;
void best;
