import assert from "node:assert/strict";
import test from "node:test";
import { spatial } from "scipy-typescript";
import { range } from "./helpers.mjs";

test("KDTree keeps the lowest indices when tied points arrive in reverse order", () => {
  const tree = new spatial.KDTree(range(4096).map(() => [1, 1]));
  const k = 2048;
  assert.deepEqual(tree.query([1, 1]), [0, 0]);
  assert.deepEqual(tree.query([1, 1], k), [Array(k).fill(0), range(k)]);
});

test("KDTree sorts large results by distance then index across Minkowski orders", () => {
  const points = range(513).map((i) => [i % 7, (i * 3) % 17, i % 5]);
  const tree = new spatial.KDTree(points);
  const x = [2, 4, 1];
  for (const p of [1, 1.5, 2, 3, 100, Infinity]) {
    const distances = spatial.distance_matrix([x], points, p)[0];
    const expected = range(points.length).sort(
      (i, j) => distances[i] - distances[j] || i - j,
    );
    for (const k of [127, 256, points.length]) {
      const indices = expected.slice(0, k);
      assert.deepEqual(tree.query(x, k, { p }), [
        indices.map((i) => distances[i]),
        indices,
      ]);
    }
  }
});

test("KDTree uses a strict query bound, inclusive radius and missing neighbor sentinels", () => {
  const tree = new spatial.KDTree([[0], [1], [-1], [2]]);
  for (const p of [1, 2, 3, Infinity]) {
    assert.deepEqual(tree.query([0], 1, { p, distance_upper_bound: 0 }), [
      Infinity,
      tree.n,
    ]);
    assert.deepEqual(tree.query([0], 5, { p, distance_upper_bound: 2 }), [
      [0, 1, 1, Infinity, Infinity],
      [0, 1, 2, tree.n, tree.n],
    ]);
    assert.deepEqual(tree.query_ball_point([0], 1, { p }), [0, 1, 2]);
  }
});
