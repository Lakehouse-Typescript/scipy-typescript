import {
  check,
  checkedOutput,
  count,
  finite,
  grid,
  positive,
  range,
  transpose,
  vector,
  type ScalarFunction,
  type Vector,
  type VectorFunction,
} from "./core.js";

export interface DerivativeOptions {
  initial_step?: number;
  maxiter?: number;
  step_factor?: number;
  rtol?: number;
  atol?: number;
  step_direction?: -1 | 0 | 1;
}
/** Fourth-order differences with Richardson extrapolation and a roundoff guard. */
export function derivative(
  f: ScalarFunction,
  x: number,
  {
    initial_step = 0.5,
    maxiter = 10,
    step_factor = 2,
    rtol = 1e-8,
    atol = 1e-12,
    step_direction = 0,
  }: DerivativeOptions = {},
) {
  finite(x);
  count(maxiter, "maxiter");
  positive(initial_step, "initial_step");
  check(
    finite(step_factor) > 1 && finite(rtol) >= 0 && finite(atol) >= 0,
    "Invalid differentiation options",
  );
  check([-1, 0, 1].includes(step_direction), "Invalid step direction");
  const cache = new Map<number, number>();
  function value(t: number) {
    if (!cache.has(t)) cache.set(t, f(t));
    return cache.get(t)!;
  }
  const central = (h: number) =>
    (8 * (value(x + h) - value(x - h)) -
      (value(x + 2 * h) - value(x - 2 * h))) /
    (12 * h);
  const forward = (h: number) =>
    (48 * (value(x + h) - value(x)) -
      36 * (value(x + 2 * h) - value(x)) +
      16 * (value(x + 3 * h) - value(x)) -
      3 * (value(x + 4 * h) - value(x))) /
    (12 * h);
  let h = initial_step,
    best = NaN,
    error = Infinity,
    last = NaN,
    prev = NaN,
    status = -2,
    nit = 0;
  for (let i = 0; i <= maxiter; i++) {
    if (x + h === x || x - h === x) {
      status = -1;
      break;
    }
    const d = step_direction ? forward(h * step_direction) : central(h);
    if (!Number.isFinite(d)) {
      status = -3;
      break;
    }
    if (i > 0) {
      nit = i;
      const estimate = d + (d - last) / (step_factor ** 4 - 1);
      const delta = Math.abs(estimate - (i === 1 ? d : prev));
      if (delta < error) {
        error = delta;
        best = estimate;
      }
      if (delta <= atol + rtol * Math.abs(estimate)) {
        status = 0;
        best = estimate;
        error = delta;
        break;
      }
      if (delta > 10 * error && i > 2) {
        status = -1;
        break;
      }
      prev = estimate;
    }
    last = d;
    h /= step_factor;
  }
  return {
    df: best,
    error,
    nit,
    nfev: cache.size,
    success: status === 0,
    status,
    x,
  };
}
export type Objective = (x: number[]) => number;
function shifted(x: number[], i: number, h: number) {
  const y = x.slice();
  y[i] += h;
  return y;
}
export function gradient(
  f: Objective,
  x: Vector,
  options: DerivativeOptions = {},
) {
  const a = vector(x);
  return a.map(
    (v, i) => derivative((t) => f(shifted(a, i, t - v)), v, options).df,
  );
}
/** Central differences with step size scaled per input coordinate. */
export function jacobian(
  f: VectorFunction,
  x: Vector,
  { step = Math.cbrt(Number.EPSILON) } = {},
) {
  const a = vector(x),
    m = vector(f(a.slice())).length;
  positive(step, "step");
  const df = transpose(
    a.map((v, i) => {
      const h = step * Math.max(1, Math.abs(v)),
        lo = shifted(a, i, -h),
        hi = shifted(a, i, h),
        d = hi[i] - lo[i];
      check(d > 0, "Step is below floating point resolution");
      const u = checkedOutput(f(hi), m),
        w = checkedOutput(f(lo), m);
      return u.map((t, j) => (t - w[j]) / d);
    }),
  );
  return { df, nfev: 1 + 2 * a.length };
}
export function hessian(
  f: Objective,
  x: Vector,
  { step = Number.EPSILON ** 0.25 } = {},
) {
  const a = vector(x),
    n = a.length,
    y = finite(f(a.slice())),
    df = grid(n, n);
  positive(step, "step");
  let nfev = 1;
  for (const i of range(n)) {
    const h = step * Math.max(1, Math.abs(a[i]));
    const hi = shifted(a, i, h),
      lo = shifted(a, i, -h);
    df[i][i] =
      (finite(f(hi.slice())) - y + (finite(f(lo.slice())) - y)) / (h * h);
    nfev += 2;
    for (let j = 0; j < i; j++) {
      const k = step * Math.max(1, Math.abs(a[j]));
      const diff = (b: number[]) =>
        finite(f(shifted(b, j, k))) - finite(f(shifted(b, j, -k)));
      df[i][j] = df[j][i] = (diff(hi) - diff(lo)) / (4 * h * k);
      nfev += 4;
    }
  }
  return { df, nfev };
}
