import test from "node:test";
import assert from "node:assert/strict";
import {
  optimize as o,
  differentiate as d,
  integrate as i,
  interpolate as it,
} from "scipy-typescript";
import { close, range } from "./helpers.mjs";

test("bracketing, secant and Newton find roots and report convergence", () => {
  const f = (x) => x * x - 2,
    r = Math.SQRT2;
  close(o.brentq(f, 0, 2), r);
  close(o.bisect(f, 2, 0), r);
  close(o.newton(f, 2, { fprime: (x) => 2 * x }), r);
  close(o.newton(f, 2), r);
  close(o.newton(f, -2, { x1: -1 }), -r);
  close(
    o.brentq((x) => x, 0, 1),
    0,
  );
  close(
    o.brentq((x) => x, 1, 0),
    0,
  );
  const res = o.root_scalar(f, { bracket: [0, 2], maxiter: 1 });
  assert.equal(res.converged, false);
  assert.equal(res.iterations, 1);
  assert.equal(
    o.root_scalar(() => 1, { method: "newton", x0: 0, fprime: () => 0 }).flag,
    "zero derivative",
  );
  assert.equal(o.root_scalar(() => 1, { x0: 0 }).flag, "zero secant slope");
  for (const fn of [
    () => o.brentq(f, 2, 3),
    () => o.bisect(f, 0, 2, { maxiter: 1 }),
    () => o.newton(f, 1, { x1: 1 }),
    () => o.brentq(() => Infinity, 1, 2),
    () => o.root_scalar(f, {}),
  ])
    assert.throws(fn);
});
test("bounded and bracketed scalar minimization, BFGS and simplex", () => {
  for (const target of [-30, 0.25, 20])
    close(o.minimize_scalar((x) => (x - target) ** 2).x, target, 1e-7);
  close(o.minimize_scalar((x) => (x - 5) ** 2, { bounds: [1, 3] }).x, 3, 1e-7);
  assert.throws(() => o.minimize_scalar(Math.sin, { bounds: [2, 1] }));
  for (const opts of [{}, { jac: o.rosen_der }, { method: "Nelder-Mead" }]) {
    const fit = o.minimize(o.rosen, [-1.2, 1], opts);
    assert.ok(fit.success);
    close(fit.x, [1, 1], 1e-6);
    assert.ok(fit.fun < 1e-10);
  }
  assert.equal(o.minimize(o.rosen, [-1.2, 1], { maxiter: 1 }).success, false);
  assert.equal(
    o.minimize(o.rosen, [-1.2, 1], { maxiter: 1, method: "Nelder-Mead" })
      .success,
    false,
  );
});
test("least-squares, projected bounds and zero residual checks", () => {
  const fit = o.least_squares(([x, y]) => [x - 5, y + 2], [0, 0], {
    bounds: [
      [-1, -1],
      [2, 3],
    ],
  });
  close(fit.x, [2, -1]);
  close(fit.cost, 5);
  assert.ok(fit.success);
  const solved = o.root(([x, y]) => [x * x + y - 5, x - y - 1], [1, 1]);
  close(solved.x, [2, 1], 1e-8);
  assert.ok(solved.success);
  assert.equal(o.root(() => [2], [1]).success, false);
  assert.equal(
    o.least_squares(([x]) => [x - 1], [0], { max_nfev: 1 }).success,
    false,
  );
  assert.throws(() => o.least_squares((x) => x, [4], { bounds: [0, 1] }));
  assert.throws(() => o.least_squares((x) => x, [1], { jac: () => [[1, 2]] }));
  assert.throws(() => o.root(() => [1, 2], [1]));
});
test("nonlinear and weighted curve fits return covariance estimates", () => {
  const x = range(10),
    f = (t, a, b, c) => a * Math.exp(-b * t) + c;
  const [params, cov] = o.curve_fit(
    f,
    x,
    x.map((t) => f(t, 2.5, 1.3, 0.5)),
  );
  close(params, [2.5, 1.3, 0.5], 1e-8);
  assert.ok(cov.every((r) => r.every((v) => Math.abs(v) < 1e-16)));
  const line = (x, a, b) => a * x + b;
  const [p, c] = o.curve_fit(line, [-1, 0, 1], [-1, 1, 3], {
    sigma: [1, 1, 1],
    absolute_sigma: true,
  });
  close(p, [2, 1], 1e-8);
  close(
    c,
    [
      [0.5, 0],
      [0, 1 / 3],
    ],
    1e-8,
  );
  assert.throws(() => o.curve_fit(line, x, x, { max_nfev: 1 }));
});
test("finite differences are accurate at interior and one-sided boundaries", () => {
  close(d.derivative(Math.exp, 0.25).df, Math.exp(0.25), 1e-8);
  close(
    d.derivative((x) => (x < 0 ? NaN : Math.sin(x)), 0, { step_direction: 1 })
      .df,
    1,
    1e-8,
  );
  assert.equal(d.derivative(Math.sqrt, 0).status, -3);
  close(
    d.gradient(([x, y]) => x * x + y * y, [3, 2]),
    [6, 4],
  );
  close(
    d.jacobian(([x, y]) => [x * y, x - y], [2, 3]).df,
    [
      [3, 2],
      [1, -1],
    ],
    1e-9,
  );
  close(
    d.hessian(([x, y]) => x * x + x * y + 2 * y * y, [1, 2]).df,
    [
      [2, 1],
      [1, 4],
    ],
    1e-7,
  );
  assert.throws(() => d.derivative(Math.cos, 1, { step_factor: 1 }));
});
test("quadrature over finite, reversed, infinite, singular and split domains", () => {
  close(i.quad(Math.sin, Math.PI, 0)[0], -2);
  close(i.quad(Math.exp, -Infinity, 0)[0], 1);
  close(i.quad((x) => Math.exp(-x), 0, Infinity)[0], 1);
  close(
    i.quad((x) => Math.exp(-x * x), -Infinity, Infinity)[0],
    Math.sqrt(Math.PI),
  );
  close(i.quad((x) => 1 / Math.sqrt(x), 0, 1)[0], 2, 1e-8);
  close(
    i.quad((x) => (x < 0.123 ? 2 : 3), 0, 1, { points: [0.123, 0.123] })[0],
    3 - 0.123,
  );
  close(
    i.dblquad(
      (y, x) => x * y,
      0,
      1,
      0,
      (x) => x,
    )[0],
    1 / 8,
  );
  close(
    i.quad((x) => x, 1, 1),
    [0, 0],
  );
  assert.throws(() => i.quad((x) => 1 / Math.sqrt(x), 0, 1, { limit: 1 }));
  assert.throws(() => i.quad(() => NaN, 0, 1));
  assert.throws(() => i.quad(Math.exp, -Infinity, 0, { points: [-1] }));
});
test("sample integration uses coordinates, orientation and odd trailing intervals", () => {
  const x = [0, 0.1, 1, 1.5, 2.3, 5],
    y = x.map((v) => v * v);
  close(
    i.cumulative_simpson(y, { x, initial: 0 }),
    x.map((t) => t ** 3 / 3),
  );
  close(i.simpson(y, x), 125 / 3);
  close(i.trapezoid([1, 2, 3], { dx: 2 }), 8);
  close(i.trapezoid([1, 2, 3], [2, 1, 0]), -4);
  close(i.simpson([2, 4], { dx: 2 }), 6);
  close(i.cumulative_trapezoid([1, 2, 3], { initial: 0 }), [0, 1.5, 4]);
  close(i.cumulative_trapezoid([1, 2, 3]), [1.5, 4]);
  assert.throws(() => i.cumulative_simpson([1, 2, 3], [1, 1, 2]));
});
test("RK45 finds directional events and interpolates at requested times", () => {
  const rising = Object.assign((_, [v]) => v - 0.5, { direction: 1 });
  const hit = Object.assign((_, [v]) => v - 0.5, {
    direction: -1,
    terminal: true,
  });
  const r = i.solve_ivp((_, [v]) => [-v], [0, 5], [1], {
    events: [rising, hit],
    rtol: 1e-10,
    atol: 1e-12,
    t_eval: [0, 0.15, 0.3, 0.45, 0.6, 0.75],
    dense_output: true,
  });
  assert.equal(r.status, 1);
  assert.equal(r.success, true);
  assert.deepEqual(r.t, [0, 0.15, 0.3, 0.45, 0.6]);
  close(r.t_events, [[], [Math.LN2]], 1e-10);
  close(r.y_events, [[], [[0.5]]], 1e-10);
  close(
    r.y[0],
    r.t.map((t) => Math.exp(-t)),
    1e-10,
  );
  close(r.sol(0.5), [Math.exp(-0.5)], 1e-10);
  close(r.sol(0), [1]);
  assert.throws(() => r.sol(1));
});
test("RK45 reverse time, zero interval, rejected steps and shape validation", () => {
  const r = i.solve_ivp((_, [x, y]) => [y, -x], [Math.PI, 0], [-1, 0], {
    first_step: 3,
    atol: [1e-12, 1e-12],
    rtol: 1e-10,
  });
  close(r.t.at(-1), 0);
  close(
    r.y.map((row) => row.at(-1)),
    [1, 0],
    1e-9,
  );
  const stationary = i.solve_ivp(() => [0], [1, 1], [4], {
    dense_output: true,
  });
  close(stationary.sol(1), [4]);
  close(stationary.y, [[4]]);
  assert.equal(
    i.solve_ivp(() => [1], [0, 3], [0], { max_steps: 1 }).success,
    false,
  );
  assert.throws(() =>
    i.solve_ivp(() => [1], [0, 3], [0], { t_eval: [1, 0.5] }),
  );
  assert.throws(() => i.solve_ivp(() => [1, 2], [0, 3], [0]));
  assert.throws(() => i.solve_ivp(() => [1], [0, 3], [0], { atol: [1, 2] }));
});
test("1-D interpolators sort samples, respect boundaries and accept typed queries", () => {
  const f = it.interp1d([2, 0, 1], [4, 0, 1], {
    bounds_error: false,
    fill_value: [-1, 9],
  });
  close(f(Float64Array.of(-0.1, 0.5, 1.5, 2.5)), [-1, 0.5, 2.5, 9]);
  close(f(1), 1);
  for (const [kind, y] of [
    ["nearest", 0],
    ["previous", 0],
    ["next", 1],
  ])
    close(it.interp1d([0, 1], [0, 1], { kind })(0.5), y);
  close(it.interp1d([0, 1], [0, 1], { fill_value: "extrapolate" })(2), 2);
  assert.throws(() => it.interp1d([0, 1], [0, 1])(-1));
  assert.throws(() => it.interp1d([0, 0], [1, 2]));
});
test("splines reproduce cubic polynomials, endpoints and integrals", () => {
  const x = [-1, 0, 0.2, 2, 4],
    y = x.map((t) => t ** 3);
  for (const s of [
    new it.CubicSpline(x, y),
    new it.CubicSpline(x, y, { bc_type: [3, 48] }),
    new it.CubicHermiteSpline(
      x,
      y,
      x.map((v) => 3 * v * v),
    ),
  ]) {
    close(s.evaluate(x), y);
    close(s.evaluate(1.4), 1.4 ** 3);
    close(
      s.derivative()(x),
      x.map((v) => 3 * v * v),
    );
    close(
      s.evaluate(x, 2),
      x.map((v) => 6 * v),
    );
    close(s.evaluate(1, 3), 6);
    close(s.evaluate(1, 4), 0);
    close(s.integrate(4, -1), -255 / 4);
  }
  close(new it.CubicSpline([0, 1, 2], [0, 1, 4]).evaluate(1.5), 2.25);
  close(new it.CubicSpline([0, 2], [1, 5]).evaluate(1), 3);
  close(
    new it.CubicSpline([0, 2], [1, 5], { bc_type: "clamped" }).derivative()([
      0, 2,
    ]),
    [0, 0],
  );
  close(new it.PchipInterpolator([0, 2], [1, 5]).evaluate(1), 3);
  const s = new it.Akima1DInterpolator([0, 1, 2], [0, 1, 2], {
    method: "makima",
  });
  assert.ok(Number.isNaN(s.evaluate(-1)));
  assert.ok(Number.isNaN(s.integrate(0, 3)));
  close(s.evaluate(0.5), 0.5);
});
test("regular grids interpolate in decreasing coordinates and handle extrapolation", () => {
  const grid = [
      [1, 0],
      [3, 2, 1],
    ],
    values = [
      [4, 3, 2],
      [3, 2, 1],
    ];
  close(
    new it.RegularGridInterpolator(grid, values).evaluate([[0.5, 1.5]]),
    [2],
  );
  close(
    new it.RegularGridInterpolator(grid, values, {
      bounds_error: false,
      fill_value: null,
    }).evaluate([[3, 0]]),
    [3],
  );
  close(
    new it.RegularGridInterpolator(grid, values, {
      method: "nearest",
    }).evaluate([[0.1, 2.2]]),
    [2],
  );
  assert.throws(() =>
    new it.RegularGridInterpolator(grid, values).evaluate([[2, 3]]),
  );
});
test("bracket midpoints stay finite across the range of double precision", () => {
  assert.equal(
    o.brentq((x) => x, -1e308, 1e308),
    0,
  );
  assert.equal(
    o.bisect((x) => x, 1e308, -1e308),
    0,
  );
});
test("rectangular assignment agrees with exhaustive minimization and maximization", () => {
  function extreme(rows, available, maximize) {
    if (!rows.length) return 0;
    const scores = available.map(
      (i) =>
        rows[0][i] +
        extreme(
          rows.slice(1),
          available.filter((j) => j !== i),
          maximize,
        ),
    );
    return maximize ? Math.max(...scores) : Math.min(...scores);
  }
  for (const n of [1, 2, 3, 4])
    for (const m of [n, n + 1])
      for (const maximize of [true, false]) {
        const input = range(n).map((i) =>
          range(m).map((j) => Math.cos((i + 1) * (j + 2))),
        );
        const expected = extreme(input, range(m), maximize);
        for (const a of [
          input,
          range(m).map((i) => input.map((row) => row[i])),
        ]) {
          const [rows, cols] = o.linear_sum_assignment(a, { maximize });
          assert.equal(new Set(rows).size, n);
          assert.equal(new Set(cols).size, n);
          assert.ok(rows.every((v, i) => !i || v > rows[i - 1]));
          close(
            rows.reduce((s, i, k) => s + a[i][cols[k]], 0),
            expected,
          );
        }
      }
  close(
    o.linear_sum_assignment([
      [1, 1],
      [1, 1],
    ]),
    [
      [0, 1],
      [0, 1],
    ],
  );
});
