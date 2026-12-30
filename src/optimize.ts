import { matrixRows, type MatrixInput } from "./arrays.js";
import {
  check,
  checkedOutput,
  clamp,
  count,
  dot,
  eye,
  finite,
  grid,
  matrix,
  maxabs,
  norm2,
  positive,
  same,
  transpose,
  vector,
  zeros,
  type Matrix,
  type ScalarFunction,
  type Vector,
  type VectorFunction,
} from "./core.js";
import { lstsq, matmul, pinv } from "./linalg.js";
import { type Objective } from "./differentiate.js";
export * from "./roots.js";

interface IterationOptions {
  tol?: number;
  maxiter?: number;
}
export interface ScalarOptions extends IterationOptions {
  bounds?: readonly [number, number];
  bracket?: readonly [number, number];
}
export function minimize_scalar(
  fun: ScalarFunction,
  { bounds, bracket, tol = 1e-9, maxiter = 500 }: ScalarOptions = {},
) {
  positive(tol, "tol");
  count(maxiter, "maxiter");
  check(!(bounds && bracket), "Choose bounds or a starting bracket");
  let nfev = 0;
  const evaluate = (x: number) => {
    nfev++;
    return finite(fun(x), "objective");
  };
  let [a, b] = bounds ?? bracket ?? [0, 1];
  check(finite(a) !== finite(b), "Endpoints must differ");
  if (!bounds) {
    let fa = evaluate(a),
      fb = evaluate(b);
    if (fa < fb) {
      [a, b] = [b, a];
      [fa, fb] = [fb, fa];
    }
    for (let i = 0; i < 100; i++) {
      const c = b + 1.618033988749895 * (b - a),
        fc = evaluate(c);
      if (fc >= fb) {
        b = c;
        break;
      }
      a = b;
      b = c;
      fb = fc;
      if (i === 99) throw new Error("Could not bracket a minimum");
    }
    if (a > b) [a, b] = [b, a];
  }
  check(a < b, "Bounds must be increasing");
  const golden = (3 - Math.sqrt(5)) / 2;
  let x = a + golden * (b - a),
    w = x,
    v = x,
    fx = evaluate(x),
    fw = fx,
    fv = fx,
    d = 0,
    e = 0,
    nit = 0;
  for (; nit < maxiter; nit++) {
    const mid = (a + b) / 2,
      eps = tol / 3 + Math.sqrt(Number.EPSILON) * Math.abs(x);
    if (Math.abs(x - mid) <= 2 * eps - (b - a) / 2) break;
    let parabolic = false;
    if (Math.abs(e) > eps) {
      const r = (x - w) * (fx - fv),
        s = (x - v) * (fx - fw);
      let p = (x - v) * s - (x - w) * r,
        q = 2 * (s - r);
      if (q > 0) p = -p;
      else q = -q;
      const last = e;
      e = d;
      if (
        Math.abs(p) < Math.abs((q * last) / 2) &&
        p > q * (a - x) &&
        p < q * (b - x)
      ) {
        parabolic = true;
        d = p / q;
        if (x + d - a < 2 * eps || b - x - d < 2 * eps)
          d = x < mid ? eps : -eps;
      }
    }
    if (!parabolic) {
      e = x < mid ? b - x : a - x;
      d = golden * e;
    }
    const u = x + (d < 0 ? -1 : 1) * Math.max(eps, Math.abs(d)),
      fu = evaluate(u);
    if (fu <= fx) {
      if (u < x) b = x;
      else a = x;
      v = w;
      fv = fw;
      w = x;
      fw = fx;
      x = u;
      fx = fu;
    } else {
      if (u < x) a = u;
      else b = u;
      if (fu <= fw || w === x) {
        v = w;
        fv = fw;
        w = u;
        fw = fu;
      } else if (fu <= fv || v === x || v === w) {
        v = u;
        fv = fu;
      }
    }
  }
  return {
    x,
    fun: fx,
    nit,
    nfev,
    success: nit < maxiter,
    message: nit < maxiter ? "Converged" : "Iteration limit",
  };
}
export interface MinimizeOptions extends IterationOptions {
  method?: "BFGS" | "Nelder-Mead";
  jac?: VectorFunction;
}
function simplex(f: Objective, x0: number[], tol: number, maxiter: number) {
  const n = x0.length;
  const point = (x: number[]) => ({ x, fun: f(x) });
  let vertices = [
    point(x0),
    ...x0.map((v, i) => {
      const r = x0.slice();
      r[i] = v === 0 ? 0.00025 : 1.05 * v;
      return point(r);
    }),
  ];
  const order = () => vertices.sort((u, v) => u.fun - v.fun);
  let nit = 0;
  for (; nit < maxiter; nit++) {
    order();
    const best = vertices[0],
      worst = vertices[n];
    if (
      vertices.every(
        (p) =>
          Math.abs(p.fun - best.fun) <= tol &&
          p.x.every((t, i) => Math.abs(t - best.x[i]) <= tol),
      )
    )
      break;
    const center = zeros(n);
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) center[i] += vertices[j].x[i] / n;
    const trial = (s: number) =>
      point(center.map((v, i) => v + s * (v - worst.x[i])));
    const reflected = trial(1);
    if (reflected.fun < best.fun) {
      const expanded = trial(2);
      vertices[n] = expanded.fun < reflected.fun ? expanded : reflected;
    } else if (reflected.fun < vertices[n - 1].fun) vertices[n] = reflected;
    else {
      const contracted = trial(reflected.fun < worst.fun ? 0.5 : -0.5);
      if (contracted.fun < Math.min(worst.fun, reflected.fun))
        vertices[n] = contracted;
      else
        vertices = vertices.map((p, i) =>
          i === 0 ? p : point(p.x.map((v, j) => (v + best.x[j]) / 2)),
        );
    }
  }
  order();
  return {
    ...vertices[0],
    nit,
    success: nit < maxiter,
    message: nit < maxiter ? "Converged" : "Iteration limit",
  };
}
export function minimize(
  fun: Objective,
  x0: Vector,
  { method = "BFGS", jac, tol = 1e-6, maxiter = 1000 }: MinimizeOptions = {},
) {
  let x = vector(x0),
    nfev = 0,
    njev = 0;
  const n = x.length;
  positive(tol, "tol");
  count(maxiter, "maxiter");
  const evaluate = (v: number[]) => {
    nfev++;
    return fun(v.slice());
  };
  const f = (v: number[]) => finite(evaluate(v), "objective");
  if (method === "Nelder-Mead")
    return { ...simplex(f, x, tol, maxiter), nfev, njev };
  check(method === "BFGS", "Unknown optimizer");
  const grad = (v: number[]) => {
    njev++;
    if (jac) return checkedOutput(jac(v.slice()), n);
    return v.map((t, i) => {
      const h = Math.cbrt(Number.EPSILON) * Math.max(1, Math.abs(t)),
        u = v.slice(),
        w = v.slice();
      u[i] += h;
      w[i] -= h;
      return (f(u) - f(w)) / (u[i] - w[i]);
    });
  };
  let fx = f(x),
    g = grad(x),
    h = eye(n),
    nit = 0,
    message = "Iteration limit";
  for (; nit < maxiter && maxabs(g) > tol; nit++) {
    let d = h.map((r) => -dot(r, g));
    if (!(dot(d, g) < 0)) {
      h = eye(n);
      d = g.map((t) => -t);
    }
    const descent = dot(g, d);
    let alpha = 1,
      next = x,
      fy = fx,
      accepted = false;
    for (let i = 0; i < 60; i++) {
      next = x.map((v, j) => v + alpha * d[j]);
      if (next.every((v, j) => v === x[j])) break;
      // A trial step may leave the objective's domain. Backtrack to a finite point.
      fy = evaluate(next);
      if (Number.isFinite(fy) && fy <= fx + 1e-4 * alpha * descent) {
        accepted = true;
        break;
      }
      alpha /= 2;
    }
    if (!accepted) {
      message = "Line search stalled";
      break;
    }
    const gNext = grad(next),
      s = next.map((v, i) => v - x[i]),
      y = gNext.map((v, i) => v - g[i]),
      sy = dot(s, y);
    if (sy > Number.EPSILON * norm2(s) * norm2(y)) {
      const hy = h.map((r) => dot(r, y)),
        scale = (1 + dot(y, hy) / sy) / sy;
      h = grid(
        n,
        n,
        (i, j) =>
          h[i][j] + scale * s[i] * s[j] - (hy[i] * s[j] + hy[j] * s[i]) / sy,
      );
    }
    x = next;
    fx = fy;
    g = gNext;
  }
  const success = maxabs(g) <= tol;
  return {
    x,
    fun: fx,
    jac: g,
    nit,
    nfev,
    njev,
    success,
    message: success ? "Converged" : message,
  };
}
export interface LeastSquaresOptions {
  jac?: (x: number[]) => Matrix;
  ftol?: number;
  gtol?: number;
  xtol?: number;
  max_nfev?: number;
  bounds?: readonly [Vector | number, Vector | number];
}
function bound(x: Vector | number, n: number) {
  if (typeof x === "number") return zeros(n).fill(x);
  same(n, x.length);
  return Array.from(x);
}
/** Damped Gauss–Newton with projected bounds and a scaled augmented least-squares solve. */
export function least_squares(
  fun: VectorFunction,
  x0: Vector,
  options: LeastSquaresOptions = {},
) {
  const {
    jac,
    ftol = 1e-8,
    gtol = 1e-8,
    xtol = 1e-8,
    max_nfev = 1000,
    bounds = [-Infinity, Infinity],
  } = options;
  count(max_nfev, "max_nfev");
  positive(ftol, "ftol");
  positive(gtol, "gtol");
  positive(xtol, "xtol");
  let x = vector(x0),
    nfev = 0,
    njev = 0;
  const n = x.length,
    lo = bound(bounds[0], n),
    hi = bound(bounds[1], n);
  x.forEach((v, i) =>
    check(
      lo[i] < hi[i] && lo[i] <= v && v <= hi[i],
      "Infeasible starting point or bounds",
    ),
  );
  const evaluate = (v: number[]) => {
    nfev++;
    return vector(fun(v.slice()), "residuals");
  };
  let residual = evaluate(x),
    cost = 0.5 * dot(residual, residual),
    lambda = 1e-3,
    status = 0;
  const m = residual.length;
  const derivative = () => {
    njev++;
    if (jac) {
      const j = matrix(jac(x.slice()), "Jacobian");
      same(j.length, m);
      same(j[0].length, n);
      return j;
    }
    return transpose(
      x.map((v, i) => {
        const h = Math.cbrt(Number.EPSILON) * Math.max(1, Math.abs(v)),
          a = x.slice(),
          b = x.slice();
        a[i] = Math.max(lo[i], v - h);
        b[i] = Math.min(hi[i], v + h);
        const ra = a[i] === v ? residual : checkedOutput(fun(a.slice()), m);
        const rb = b[i] === v ? residual : checkedOutput(fun(b.slice()), m);
        return ra.map((w, k) => (rb[k] - w) / (b[i] - a[i]));
      }),
    );
  };
  let j = derivative(),
    optimality = Infinity,
    grad = zeros(n);
  while (true) {
    const jt = transpose(j);
    grad = jt.map((row) => dot(row, residual));
    const active = grad.map(
      (v, i) => (x[i] === lo[i] && v > 0) || (x[i] === hi[i] && v < 0),
    );
    optimality = maxabs(grad.map((v, i) => (active[i] ? 0 : v)));
    if (optimality <= gtol) {
      status = 1;
      break;
    }
    if (status || nfev >= max_nfev) break;
    const scale = jt.map((row) => norm2(row) || 1);
    const aug = j.map((row) => row.map((v, i) => (active[i] ? 0 : v)));
    aug.push(
      ...grid(n, n, (i, k) => (i === k ? Math.sqrt(lambda) * scale[i] : 0)),
    );
    const [step] = lstsq(aug, [...residual.map((v) => -v), ...zeros(n)]);
    const next = x.map((v, i) => clamp(v + step[i], lo[i], hi[i]));
    const s = next.map((v, i) => v - x[i]),
      r = evaluate(next);
    same(m, r.length, "Residual size changed");
    const trial = 0.5 * dot(r, r),
      reduction = cost - trial;
    const predicted =
      -dot(grad, s) - 0.5 * norm2(j.map((row) => dot(row, s))) ** 2;
    const ratio = predicted > 0 ? reduction / predicted : 0;
    if (ratio < 0.25) lambda = Math.min(1e30, lambda * 4);
    else if (ratio > 0.75) lambda = Math.max(1e-15, lambda / 3);
    if (reduction > 0) {
      if (reduction <= ftol * cost && ratio > 0.25) status = 2;
      if (norm2(s) <= xtol * (xtol + norm2(x))) status = 3;
      x = next;
      residual = r;
      cost = trial;
      j = derivative();
    } else if (norm2(s) <= xtol * (xtol + norm2(x))) {
      status = 3;
      break;
    }
  }
  return {
    x,
    cost,
    fun: residual,
    jac: j,
    grad,
    optimality,
    nfev,
    njev,
    status,
    success: status > 0,
    message: [
      "Evaluation limit",
      "Gradient tolerance",
      "Cost tolerance",
      "Step tolerance",
    ][status],
  };
}
export function root(
  fun: VectorFunction,
  x0: Vector,
  {
    tol = 1e-8,
    maxiter = 500,
    jac,
  }: IterationOptions & { jac?: (x: number[]) => Matrix } = {},
) {
  const r = least_squares((x) => checkedOutput(fun(x), x0.length), x0, {
    jac,
    xtol: tol * 0.1,
    ftol: tol * 0.1,
    gtol: tol ** 2,
    max_nfev: maxiter,
  });
  const success = maxabs(r.fun) <= tol;
  return {
    x: r.x,
    fun: r.fun,
    nfev: r.nfev,
    success,
    message: success ? "Converged" : "Residual exceeds tolerance",
  };
}
export interface CurveFitOptions extends Omit<LeastSquaresOptions, "jac"> {
  p0?: Vector;
  sigma?: Vector;
  absolute_sigma?: boolean;
}
export function curve_fit(
  f: (x: number, ...params: number[]) => number,
  xdata: Vector,
  ydata: Vector,
  options: CurveFitOptions = {},
): [popt: number[], pcov: number[][]] {
  const x = vector(xdata),
    y = vector(ydata),
    {
      p0 = zeros(Math.max(1, f.length - 1)).fill(1),
      sigma,
      absolute_sigma = false,
      ...solver
    } = options;
  same(x.length, y.length);
  const sd = sigma ? vector(sigma) : x.map(() => 1);
  same(sd.length, x.length);
  sd.forEach((s) => positive(s, "sigma"));
  const fit = least_squares(
    (p) => x.map((v, i) => (f(v, ...p) - y[i]) / sd[i]),
    p0,
    solver,
  );
  if (!fit.success) throw new Error(fit.message);
  const inverse = pinv(fit.jac),
    cov = matmul(inverse, transpose(inverse));
  const dof = x.length - p0.length;
  const factor = absolute_sigma ? 1 : dof > 0 ? (2 * fit.cost) / dof : Infinity;
  return [
    fit.x,
    cov.map((r) =>
      r.map((v) => (Number.isFinite(factor) ? v * factor : Infinity)),
    ),
  ];
}
export function rosen(x: Vector) {
  const a = vector(x);
  return a
    .slice(1)
    .reduce((s, v, i) => s + 100 * (v - a[i] ** 2) ** 2 + (1 - a[i]) ** 2, 0);
}
export function rosen_der(x: Vector) {
  const a = vector(x);
  return a.map(
    (v, i) =>
      (i > 0 ? 200 * (v - a[i - 1] ** 2) : 0) +
      (i < a.length - 1 ? 400 * v * (v * v - a[i + 1]) + 2 * (v - 1) : 0),
  );
}

/** Match every entry of the shorter axis. Positive infinity excludes a pair
 * for minimization, and negative infinity excludes it for maximization. */
export function linear_sum_assignment(
  cost_matrix: MatrixInput,
  { maximize = false } = {},
): [row_ind: number[], col_ind: number[]] {
  const sign = maximize ? -1 : 1;
  const input = matrixRows(cost_matrix, {
    allowEmpty: true,
    value(x) {
      check(
        typeof x === "number" && sign * x > -Infinity,
        "Cost matrix contains invalid numeric entries",
      );
      return sign * x;
    },
  });
  const swapped = input.rows > input.columns;
  const n = Math.min(input.rows, input.columns);
  const m = Math.max(input.rows, input.columns);
  if (n === 0) {
    // Ragged row arrays must still fail even when the first row is empty.
    if (Array.isArray(cost_matrix))
      for (let i = 0; i < input.rows; ++i) input.read(i);
    return [[], []];
  }
  const cost = new Float64Array(n * m);
  for (let i = 0; i < input.rows; ++i) {
    const values = input.read(i);
    if (swapped) {
      for (let j = 0; j < n; ++j) cost[j * m + i] = values[j];
    } else cost.set(values, i * m);
  }
  return assign(cost, n, m, swapped);
}

/** Shortest augmenting paths with one-based indices and a dummy column zero. */
function assign(
  cost: Float64Array,
  n: number,
  m: number,
  swapped: boolean,
): [number[], number[]] {
  const u = new Float64Array(n + 1),
    v = new Float64Array(m + 1);
  const row = new Uint32Array(m + 1),
    previous = new Uint32Array(m + 1);
  const used = new Uint8Array(m + 1),
    best = new Float64Array(m + 1);
  for (let i = 1; i <= n; i++) {
    row[0] = i;
    used.fill(0);
    best.fill(Infinity);
    let j = 0;
    do {
      used[j] = 1;
      const r = row[j],
        at = (r - 1) * m;
      let delta = Infinity,
        next = 0;
      for (let k = 1; k <= m; k++) {
        if (used[k]) continue;
        const value = cost[at + k - 1];
        if (value !== Infinity) {
          const reduced = value - u[r] - v[k];
          check(
            Number.isFinite(reduced),
            "Assignment costs exceed numerical range",
          );
          if (reduced < best[k]) {
            best[k] = reduced;
            previous[k] = j;
          }
        }
        // An equally cheap free column completes the path immediately.
        if (
          best[k] < delta ||
          (best[k] === delta && row[next] !== 0 && row[k] === 0)
        ) {
          delta = best[k];
          next = k;
        }
      }
      check(Number.isFinite(delta), "Cost matrix is infeasible");
      for (let k = 0; k <= m; k++) {
        if (used[k]) {
          u[row[k]] += delta;
          v[k] -= delta;
        } else best[k] -= delta;
      }
      j = next;
    } while (row[j] !== 0);
    do {
      const k = previous[j];
      row[j] = row[k];
      j = k;
    } while (j !== 0);
  }
  const rows = new Array<number>(n),
    columns = new Array<number>(n);
  for (let j = 1, index = 0; j <= m; ++j) {
    if (!row[j]) continue;
    const i = swapped ? index++ : row[j] - 1;
    rows[i] = swapped ? j - 1 : i;
    columns[i] = swapped ? row[j] - 1 : j - 1;
  }
  return [rows, columns];
}
