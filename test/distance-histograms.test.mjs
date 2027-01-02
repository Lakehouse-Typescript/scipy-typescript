import assert from "node:assert/strict";
import test from "node:test";
import { cdist, jensenshannon } from "../dist/distance.js";

test("negative normalized bins remain invalid even when they round to -0", () => {
  for (const sign of [1, -1]) {
    const bad = [-sign * 1e-300, sign * 1e300];
    assert.equal(jensenshannon(bad, [0, 1]), Infinity);
    assert.deepEqual(cdist([[0, 1]], [bad], "jensenshannon"), [[Infinity]]);
  }
  assert.ok(jensenshannon([1e-300, 1e300], [0, 1]) > 0);
  assert.equal(jensenshannon([-0, 1], [0, 1]), 0);
  assert.ok(Number.isNaN(jensenshannon([0, 0], [1, 0])));
});

test("shared empty bins reset between histogram comparisons", () => {
  const rows = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const distances = cdist(rows, rows, "jensenshannon");
  for (let i = 0; i < rows.length; i++) {
    for (let j = 0; j < rows.length; j++) {
      const expected = i === j ? 0 : Math.sqrt(Math.LN2);
      assert.ok(Math.abs(distances[i][j] - expected) < 1e-15);
    }
  }
});

test("Jaccard counts nonzero membership and handles an empty union", () => {
  const rows = [[0, 0, 0], [-2, 0, 3], [1, 1, 0]];
  assert.deepEqual(cdist(rows, rows, "jaccard"), [
    [0, 1, 1],
    [1, 0, 2 / 3],
    [1, 2 / 3, 0],
  ]);
});
