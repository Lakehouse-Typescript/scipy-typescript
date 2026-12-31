import assert from "node:assert/strict";
import test from "node:test";
import { cluster } from "scipy-typescript";
import { close } from "./helpers.mjs";

const { linkage } = cluster.hierarchy;

test("linkage breaks ties in condensed order even after reusing a row", () => {
  const distances = new Float64Array(10).fill(1);
  assert.deepEqual(linkage(distances), [
    [0, 1, 1, 2],
    [2, 5, 1, 3],
    [3, 6, 1, 4],
    [4, 7, 1, 5],
  ]);
  assert.deepEqual(distances, new Float64Array(10).fill(1));
  // After merging 1 and 2, both (0, 1) and (0, 3) have distance 4.
  assert.deepEqual(linkage([5, 3, 4, 1, 1, 8], "average"), [
    [1, 2, 1, 2],
    [0, 4, 4, 3],
    [3, 5, 13 / 3, 4],
  ]);
});

test("linkage handles a single pair, duplicate points and decreasing heights", () => {
  assert.deepEqual(linkage([7]), [[0, 1, 7, 2]]);
  assert.deepEqual(linkage([[1], [1], [2], [2]], "complete"), [
    [0, 1, 0, 2],
    [2, 3, 0, 2],
    [4, 5, 1, 4],
  ]);
  for (const method of ["centroid", "median"]) {
    close(linkage([1, 1, 1], method), [
      [0, 1, 1, 2],
      [2, 3, Math.sqrt(3) / 2, 3],
    ]);
  }
  for (const invalid of [[1, 2], [1, -1, 2], [Infinity], [NaN]]) {
    assert.throws(() => linkage(invalid), RangeError);
  }
});

test("linkage preserves merge heights across scales", () => {
  for (const scale of [1e-200, 1, 1e200, 5e307]) {
    const points = [[0], [scale], [-2 * scale]];
    for (const [method, height] of Object.entries({
      single: 2,
      complete: 3,
      average: 2.5,
      weighted: 2.5,
      ward: 5 / Math.sqrt(3),
      centroid: 2.5,
      median: 2.5,
    })) {
      const z = linkage(points, method);
      close(
        z.map(([a, b, d, n]) => [a, b, d / scale, n]),
        [
          [0, 1, 1, 2],
          [2, 3, height, 3],
        ],
      );
    }
  }
});

test("Ward can merge through a temporary distance above Number.MAX_VALUE", () => {
  const p = 0.9 * Number.MAX_VALUE;
  // The distance from the first merged cluster to p is 2p / sqrt(3).
  // The next merge brings that distance back into range.
  const z = linkage([[0], [0], [p / 2], [p]], "ward");
  close(
    z.map(([a, b, d, n]) => [a, b, d / p, n]),
    [
      [0, 1, 0, 2],
      [2, 3, 0.5, 2],
      [4, 5, (3 * Math.SQRT2) / 4, 4],
    ],
  );
  assert.throws(() => linkage([[0], [0], [p]], "ward"), RangeError);
});
