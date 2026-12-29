import test from "node:test";
import assert from "node:assert/strict";
import { integrate } from "scipy-typescript";
import { close } from "./helpers.mjs";

const rules = [
  [integrate.trapezoid, integrate.cumulative_trapezoid],
  [integrate.simpson, integrate.cumulative_simpson],
];

test("a recorded velocity column recovers position in a reusable output view", () => {
  const n = 101;
  const buffer = new Float64Array(3 * n + 2).fill(-1);
  const x = buffer.subarray(1, n + 1);
  const velocity = buffer.subarray(n + 1, 2 * n + 1);
  const out = buffer.subarray(2 * n + 1, -1);
  for (let i = 0; i < n; i++) {
    x[i] = i * 0.002;
    velocity[i] = -9.81 * x[i];
  }
  const before = buffer.slice(0, 2 * n + 1);
  for (const [total, cumulative] of rules) {
    out.fill(NaN);
    assert.equal(cumulative(velocity, { x, initial: 1, out }), out);
    close(
      Array.from(out),
      Array.from(x, (t) => 1 - 4.905 * t * t),
      1e-14,
    );
    close(total(velocity, x), out[n - 1] - 1);
    assert.deepEqual(buffer.slice(0, 2 * n + 1), before);
    assert.equal(buffer.at(-1), -1);
  }
});

test("output can overlap either input, including shifted mixed-width views", () => {
  for (const [, cumulative] of rules) {
    const values = Float64Array.of(2, 4, 6, 8, -1);
    const out = values.subarray(1);
    cumulative(values.subarray(0, -1), { initial: 0, out });
    assert.deepEqual(Array.from(values), [2, 0, 3, 8, 15]);

    const integral = new Float64Array(3);
    const x = new Float32Array(integral.buffer, 4, 4);
    x.set([0, 1, 3, 6]);
    assert.equal(cumulative([2, 2, 2, 2], { x, out: integral }), integral);
    assert.deepEqual(Array.from(integral), [2, 6, 12]);
  }
});

test("constant motion survives unequal intervals, extreme units and a large initial position", () => {
  for (const [total, cumulative] of rules) {
    assert.equal(total([1, 1, 1], [-1, 0, 1e-20]), 1);
    assert.deepEqual(cumulative([1, 1, 1], [-1, 0, 1e-20]), [1, 1]);
    close(total([1e308, 1e308, 1e308], { dx: 1e-308 }), 2);
    close(total([1e-308, 1e-308, 1e-308, 1e-308], { dx: 1e308 }), 3);
    const initial = 2 ** 53;
    assert.deepEqual(cumulative([1, 1, 1], { initial }), [
      initial,
      initial,
      initial + 2,
    ]);
  }
});

test("Simpson scales extreme differences and time step ratios", () => {
  const x = [-1, 0, 1e-310];
  close(integrate.cumulative_simpson(x, x), [-0.5, -0.5]);
  close(integrate.simpson([1e308, -1e308, 1e308], { dx: 1e-308 }), -2 / 3);
});

test("cumulative Simpson uses signed uniform steps and a two-point trapezoid", () => {
  const { cumulative_simpson } = integrate;
  close(cumulative_simpson([0, 1, 4, 9], { dx: -1 }), [-1 / 3, -8 / 3, -9]);
  close(cumulative_simpson([0, 1, 4], { dx: 0 }), [0, 0]);
  close(cumulative_simpson([1, 2], [2, 0]), [-3]);
  assert.throws(() => cumulative_simpson([1, 2, 3], [2, 1, 0]), /increasing/);
});

test("validate samples and output before writing, including one-point records", () => {
  for (const [, cumulative] of rules) {
    const out = Float64Array.of(7, 8);
    assert.throws(() => cumulative([2, 3, NaN], { out }), /finite/);
    assert.throws(() => cumulative([2, 3, 4], { x: [0, 1], out }), /length/);
    assert.throws(
      () => cumulative([2, 3], { initial: Infinity, out }),
      /finite/,
    );
    assert.throws(() => cumulative([2, 3, 4], { initial: 0, out }), /length/);
    assert.throws(
      () => cumulative([2, 3, 4], { out: new Float32Array(2) }),
      /Float64Array/,
    );
    assert.deepEqual(Array.from(out), [7, 8]);
    const empty = new Float64Array();
    assert.equal(cumulative([3], { out: empty }), empty);
    assert.deepEqual(cumulative([3], { initial: 7 }), [7]);
  }
  const out = Float64Array.of(1, 2, 3);
  assert.throws(
    () =>
      integrate.cumulative_simpson([1, 2, 3], {
        x: [0, 1, 1],
        initial: 0,
        out,
      }),
    /increasing/,
  );
  assert.deepEqual(Array.from(out), [1, 2, 3]);
});
