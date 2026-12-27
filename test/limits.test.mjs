import test from "node:test";
import assert from "node:assert/strict";
import {
  differentiate,
  integrate,
  linalg,
  optimize,
  spatial,
  sparse,
} from "scipy-typescript";
import { close, range } from "./helpers.mjs";

test("large distance components preserve ratios and out-of-range distances", () => {
  const d = spatial.distance, max = Number.MAX_VALUE;
  const a = [max, max], b = [-max, -max];
  assert.equal(d.canberra(a, b), 2);
  close(d.canberra([max], [max / 2]), 1 / 3);
  close(d.braycurtis(a, [max / 2, max / 2]), 1 / 3);
  close(d.cdist([a], [[max, -max]], "braycurtis"), [[1]]);
  assert.equal(d.braycurtis(a, b), Infinity);
  assert.ok(Number.isNaN(d.braycurtis([0], [0])));
  for (const metric of ["euclidean", "sqeuclidean", "minkowski", "cityblock"])
    assert.deepEqual(d.pdist([a, b], metric), [Infinity]);
  assert.deepEqual(d.directed_hausdorff([a], [b]), [Infinity, 0, 0]);
});

test("a trial outside the logarithm domain triggers BFGS backtracking", () => {
  const result = optimize.minimize(([x]) => (x - 1) ** 2 - Math.log(x), [4]);
  assert.ok(result.success);
  close(result.x, [(1 + Math.sqrt(3)) / 2], 1e-6);
  assert.throws(() => optimize.minimize(([x]) => Math.log(x), [-1]));
  const stall = optimize.minimize(([x]) => x * x, [1], { jac: () => [-2] });
  assert.equal(stall.success, false);
  assert.match(stall.message, /stalled/);
  const plateau = optimize.minimize(() => 1, [1, 2], { method: "Nelder-Mead" });
  assert.ok(plateau.success);
});
test("small steps report floating point resolution limits", () => {
  const diff = differentiate.derivative(Math.sin, 1e18);
  assert.equal(diff.status, -1);
  assert.equal(diff.success, false);
  const ode = integrate.solve_ivp(() => [1], [1e18, 1e18 + 1024], [0], {
    first_step: 1,
  });
  assert.equal(ode.status, -1);
  assert.equal(ode.success, false);
  close(linalg.norm([]), 0);
  close(linalg.norm(Float64Array.of()), 0);
});
test("large Minkowski exponents preserve neighbor distances and order", () => {
  const samples = [
    [10000, 20000],
    [10000, 10000],
  ];
  const tree = new spatial.KDTree(samples);
  close(tree.query([0, 0], 2, { p: 100 }), [
    [10000 * 2 ** 0.01, 20000],
    [1, 0],
  ]);
  close(
    spatial.distance.pdist(
      [
        [0, 1],
        [1, 0],
      ],
      "jensenshannon",
    ),
    [Math.sqrt(Math.LN2)],
  );
});
test("Dijkstra heap updates agree with independent all-pairs relaxation", () => {
  const n = 17;
  const a = range(n).map((i) =>
    range(n).map((j) =>
      i === j || (i + j) % 4 === 0 ? 0 : ((7 * i + 13 * j) % 31) + 1,
    ),
  );
  const d = a.map((r, i) => r.map((v, j) => (i === j ? 0 : v || Infinity)));
  for (let k = 0; k < n; k++)
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++)
        d[i][j] = Math.min(d[i][j], d[i][k] + d[k][j]);
  close(sparse.csgraph.dijkstra(sparse.csr_matrix(a)), d);
});
