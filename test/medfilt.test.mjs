import assert from "node:assert/strict";
import test from "node:test";
import { medfilt } from "scipy-typescript/signal";

function sortedMedians(x, size) {
  const radius = Math.floor(size / 2);
  return Array.from(x, (_, i) => {
    const window = Array.from(
      { length: size },
      (_, j) => x[i + j - radius] ?? 0,
    );
    return window.sort((a, b) => a - b)[radius];
  });
}

test("medfilt matches sorted windows across ties, reversals and padding", () => {
  const ramp = Array.from({ length: 64 }, (_, i) => i - 21);
  for (const x of [
    ramp,
    ramp.toReversed(),
    Float64Array.from(ramp, (i) => Math.sin(17 * i)),
    Int16Array.from(ramp, (i) => (i * i) % 7),
    [0, -0, -0, 0, 2, -1, 0, -0, 1, -0, 0],
    [Number.MAX_VALUE, -Number.MAX_VALUE, Number.MIN_VALUE, -1, 1],
    [-7],
  ]) {
    const original = x.slice();
    for (const size of [1, 3, 5, 7, 9, 15, 33, 63, 65, 127, 129]) {
      assert.deepEqual(medfilt(x, size), sortedMedians(x, size));
    }
    assert.deepEqual(x, original);
    assert.notEqual(medfilt(x, 1), x);
  }
});

test("medfilt handles windows dominated by padding without allocating them", () => {
  const x = [4, 1, 2, 8, 3];
  assert.deepEqual(medfilt(x, 9), [1, 1, 1, 1, 1]);
  for (const size of [11, 2 ** 32 + 1, Number.MAX_SAFE_INTEGER]) {
    assert.deepEqual(medfilt(x, size), [0, 0, 0, 0, 0]);
    assert.deepEqual(medfilt([-1, -0, 1], size), [0, -0, 0]);
  }
});

test("medfilt still validates inputs on identity and oversized windows", () => {
  for (const size of [0, -1, 2, 1.5, Infinity, 2 ** 53]) {
    assert.throws(() => medfilt([1], size), RangeError);
  }
  for (const size of [1, Number.MAX_SAFE_INTEGER]) {
    assert.throws(() => medfilt([], size), /at least/);
    assert.throws(() => medfilt([NaN], size), /finite/);
  }
});
