import test from "node:test";
import assert from "node:assert/strict";
import { mode } from "../dist/stats.js";

test("mode ties choose the smallest number regardless of NaN position", () => {
  for (const x of [[2, NaN, 1], [1, NaN, 2], [NaN, 2, 1]]) {
    assert.deepEqual(mode(x), { mode: 1, count: 1 });
  }
  assert.deepEqual(mode([3, 3, 1, 1]), { mode: 1, count: 2 });
});

test("mode counts NaNs together and respects explicit policies", () => {
  const x = Float64Array.of(NaN, 2, NaN);
  assert.deepEqual(mode(x), { mode: NaN, count: 2 });
  assert.deepEqual(mode(x, { nan_policy: "omit" }), { mode: 2, count: 1 });
  assert.throws(() => mode(x, { nan_policy: "raise" }), /NaN/);
  assert.deepEqual(mode([]), { mode: NaN, count: 0 });
});
