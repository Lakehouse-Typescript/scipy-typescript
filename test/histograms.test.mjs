import test from "node:test";
import assert from "node:assert/strict";
import { spatial } from "scipy-typescript";
import { close } from "./helpers.mjs";

const d = spatial.distance;

test("Jensen-Shannon resolves small differences and normalizes histogram counts", () => {
  // References use 100-digit decimal arithmetic on the actual binary inputs.
  for (const [a, b, expected] of [
    [[1, 1], [1 + 1e-8, 1 - 1e-8], 3.535533904071789e-9],
    [[1, 1], [1 + 1e-7, 1 - 1e-7], 3.535533906034409e-8],
    [[1, 1], [1.125, 0.875], 0.04429546348102703],
    [[1, 7, 0, 2], [2, 3, 9, 7], 0.5072589836578016],
    [[1, 0], [1, Number.MIN_VALUE], 1.3085492146388467e-162],
    [[1e308, 1e-290], [1, 0], 5.887050112577374e-300],
  ]) {
    close(d.jensenshannon(a, b) / expected, 1, 1e-13);
    close(d.jensenshannon(b, a) / expected, 1, 1e-13);
    close(d.jensenshannon(a, b, 2) / expected, 1 / Math.sqrt(Math.LN2), 1e-13);
  }
  const max = Number.MAX_VALUE;
  assert.equal(d.jensenshannon([max, max], [1, 1]), 0);
  assert.equal(d.jensenshannon([max, max, 0], [0, 0, 1], 2), 1);
  assert.ok(Number.isNaN(d.jensenshannon([0, 0], [1, 0])));
  assert.equal(d.jensenshannon([-1, 2], [1, 0]), Infinity);
  assert.throws(() => d.jensenshannon([1], [1], 1));
  assert.throws(() => d.jensenshannon([1, 2], [1]));
});

test("histogram scans preserve close-neighbor order and caller data", () => {
  const rows = [
    Float64Array.of(1e308, 1e308),
    Float64Array.of(1 + 1e-8, 1 - 1e-8),
    Float64Array.of(1, 1),
    Float64Array.of(1 + 1e-7, 1 - 1e-7),
  ];
  const original = structuredClone(rows);
  const metric = "jensenshannon";
  const matrix = d.cdist(rows, rows, metric);
  assert.deepEqual(d.squareform(d.pdist(rows, metric)), matrix);
  assert.equal(matrix[0][2], 0);
  close(matrix[0][1] / 3.535533904071789e-9, 1, 1e-13);
  assert.ok(matrix[0][1] < matrix[0][3]);
  for (let i = 0; i < rows.length; i++)
    for (let j = 0; j < rows.length; j++)
      assert.equal(matrix[i][j], d.jensenshannon(rows[i], rows[j]));
  assert.deepEqual(rows, original);
});
