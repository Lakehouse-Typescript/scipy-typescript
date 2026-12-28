import assert from "node:assert/strict";
import test from "node:test";
import sci, { asMatrix, asVector, scipy, linalg } from "scipy-typescript";

test("matrix views are visited once in row order and validate every value", () => {
  let next = 0;
  const view = {
    shape: [257, 3],
    get(i, j) {
      assert.equal(i * 3 + j, next++);
      return 256 - i + j / 2;
    },
  };
  const values = asMatrix(view);
  assert.equal(next, 257 * 3);
  assert.deepEqual(values[256], [0, 0.5, 1]);
  assert.throws(
    () => asMatrix({ shape: [2, 2], get: (i, j) => (i && j ? NaN : 1) }),
    /finite/,
  );
});
test("named exports and the default namespace share one implementation", () => {
  assert.equal(sci, scipy);
  assert.equal(sci.linalg, linalg);
});
test("array adapters read logical coordinates from strided views and copy inputs", () => {
  const storage = Float64Array.of(1, 2, 3, 4, 5, 6);
  const matrix = asMatrix({
    shape: [3, 2],
    get: (i, j) => storage[3 * j + 2 - i],
  });
  const values = asVector({ shape: [3], get: (i) => storage[5 - i * 2] });
  assert.deepEqual(matrix, [
    [3, 6],
    [2, 5],
    [1, 4],
  ]);
  assert.deepEqual(values, [6, 4, 2]);
  assert.deepEqual(asVector(storage), [1, 2, 3, 4, 5, 6]);
  const rows = asMatrix([storage]);
  storage.fill(0);
  assert.equal(rows[0][0], 1);
  assert.throws(() => asMatrix({ shape: [5], get: () => 0 }));
  assert.throws(() => asVector({ shape: [1, 2], get: () => 0 }));
});
