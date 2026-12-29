import test from "node:test";
import assert from "node:assert/strict";
import { integrate, interpolate } from "scipy-typescript";
import { close } from "./helpers.mjs";

test("RK45 advances from large time origins in either direction", () => {
  for (const t0 of [1_700_000_000_000, 2 ** 42, -(2 ** 42)]) {
    for (const sign of [1, -1]) {
      const times = [t0, t0 + sign * 25, t0 + sign * 50];
      const result = integrate.solve_ivp(() => [1], [t0, times[2]], [0], {
        t_eval: times,
        dense_output: true,
      });
      assert.equal(result.status, 0);
      assert.deepEqual(result.t, times);
      close(result.y[0], [0, sign * 25, sign * 50]);
      close(result.sol(t0 + sign * 2.5), [sign * 2.5]);
    }
  }
});

test("RK45 resolves terminal events and a final interval smaller than its starting step", () => {
  const start = 2 ** 42;
  const hit = Object.assign((t) => t - (start + 16), { terminal: true });
  const result = integrate.solve_ivp(() => [2], [start, start + 64], [0], {
    events: hit,
    dense_output: true,
  });
  assert.equal(result.status, 1);
  assert.deepEqual(result.t_events, [[start + 16]]);
  close(result.y_events, [[[32]]]);
  close(result.sol(start + 16), [32]);
  assert.throws(() => result.sol(start + 17));
  for (const step of [2 ** -10, -(2 ** -11)]) {
    const short = integrate.solve_ivp(() => [1], [start, start + step], [0]);
    assert.equal(short.status, 0);
    assert.deepEqual(short.t, [start, start + step]);
    close(short.y[0], [0, step]);
  }
});

test("RK45 reports an unrepresentable step and a rejected minimum step", () => {
  const start = 2 ** 42;
  const tooSmall = integrate.solve_ivp(() => [1], [start, start + 1], [0], {
    max_step: 1e-6,
  });
  assert.equal(tooSmall.status, -1);
  assert.deepEqual(tooSmall.t, [start]);
  const steep = integrate.solve_ivp(
    (_, [y]) => [1e5 * y],
    [start, start + 1],
    [1],
    {
      first_step: 2 ** -7,
      rtol: 1e-10,
    },
  );
  assert.equal(steep.status, -1);
  assert.ok(steep.nfev < 30);
});

test("linear interpolation retains finite midpoints across extreme spans and slopes", () => {
  const large = 1e308;
  for (const x of [
    [-large, large],
    [0, 1],
    [0, 2 ** -1023],
  ]) {
    const f = interpolate.interp1d(x, [-large, large]);
    assert.equal(f((x[0] + x[1]) / 2), 0);
    assert.deepEqual(f(x), [-large, large]);
  }
  const f = interpolate.interp1d([-large, large], [0, 8]);
  close(f([-large / 2, 0, large / 2]), [2, 4, 6]);
  const small = interpolate.interp1d([0, large], [0, 1e-200]);
  assert.equal(small(large / 2), 5e-201);
  const subnormalSlope = interpolate.interp1d([0, large], [0, 3e-16]);
  assert.equal(subnormalSlope(large / 2), 1.5e-16);
});

test("regular grids retain both endpoints and midpoints of a wide coordinate range", () => {
  const x = [-1e308, 1e308];
  const samples = [
    [-1e308, 0],
    [0, 0],
    [5e307, 0.5],
    [1e308, 1],
  ];
  for (const method of ["nearest", "linear"]) {
    const grid = new interpolate.RegularGridInterpolator(
      [x, [0, 1]],
      [
        [1, 2],
        [5, 6],
      ],
      { method },
    );
    close(
      grid.evaluate(samples),
      method === "linear" ? [1, 3, 4.5, 6] : [1, 1, 5, 6],
    );
  }
});

test("single-row, single-column and point grids honor bounds and extrapolation", () => {
  for (const method of ["linear", "nearest"]) {
    for (const transpose of [false, true]) {
      const points = transpose ? [[3, 1], [7]] : [[7], [3, 1]];
      const values = transpose ? [[30], [10]] : [[30, 10]];
      const at = (u, v) => (transpose ? [v, u] : [u, v]);
      const grid = (options) =>
        new interpolate.RegularGridInterpolator(points, values, {
          method,
          ...options,
        });
      const inside = at(7, 2);
      const expected = method === "linear" ? 20 : 10;
      close(grid().evaluate([inside]), [expected]);
      assert.throws(() => grid().evaluate([at(8, 2)]));
      close(
        grid({ bounds_error: false, fill_value: -1 }).evaluate([
          inside,
          at(8, 2),
        ]),
        [expected, -1],
      );
      close(
        grid({ bounds_error: false, fill_value: null }).evaluate([
          at(8, 2),
          at(7, 5),
        ]),
        [expected, method === "linear" ? 50 : 30],
      );
    }
    const point = new interpolate.RegularGridInterpolator([[1], [2]], [[42]], {
      method,
      bounds_error: false,
      fill_value: null,
    });
    close(
      point.evaluate([
        [1, 2],
        [-1, 5],
      ]),
      [42, 42],
    );
  }
});
