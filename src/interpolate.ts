import {
  check,
  clamp,
  count,
  finite,
  increasing,
  lowerBound,
  matrix,
  range,
  same,
  vector,
  zeros,
  type Matrix,
  type Vector,
} from "./core.js";

function knots(x: Vector, y: Vector) {
  const a = vector(x, "x", 2),
    b = vector(y, "y", 2);
  same(a.length, b.length);
  increasing(a);
  const h = a.slice(1).map((v, i) => v - a[i]),
    m = h.map((d, i) => (b[i + 1] - b[i]) / d);
  return { x: a, y: b, h, m, n: a.length };
}
export interface Interpolator {
  (point: number): number;
  (points: Vector): number[];
}
function mapInput(fn: (v: number) => number): Interpolator {
  function evaluate(point: number): number;
  function evaluate(points: Vector): number[];
  function evaluate(arg: number | Vector) {
    return typeof arg === "number" ? fn(arg) : Array.from(arg, fn);
  }
  return evaluate;
}
function fraction(t: number, lo: number, hi: number) {
  // Opposite finite endpoints can have an infinite difference.
  const span = hi - lo,
    offset = t - lo;
  return Number.isFinite(span) && Number.isFinite(offset)
    ? offset / span
    : (t / 2 - lo / 2) / (hi / 2 - lo / 2);
}
type LinearOptions = {
  kind?: "linear" | "nearest" | "previous" | "next" | "cubic";
  bounds_error?: boolean;
  fill_value?: number | "extrapolate" | readonly [number, number];
  assume_sorted?: boolean;
};
export function interp1d(
  x: Vector,
  y: Vector,
  {
    kind = "linear",
    fill_value = NaN,
    bounds_error = fill_value !== "extrapolate",
    assume_sorted = false,
  }: LinearOptions = {},
): Interpolator {
  same(x.length, y.length);
  check(
    ["linear", "nearest", "previous", "next", "cubic"].includes(kind),
    "Unsupported interpolation kind",
  );
  check(
    !(bounds_error && fill_value === "extrapolate"),
    "Choose bounds checking or extrapolation",
  );
  const order = range(x.length);
  if (!assume_sorted) order.sort((i, j) => x[i] - x[j]);
  const k = knots(
    order.map((i) => x[i]),
    order.map((i) => y[i]),
  );
  const spline = kind === "cubic" ? new CubicSpline(k.x, k.y) : null;
  return mapInput((t) => {
    if (Number.isNaN(t)) return NaN;
    const outside = t < k.x[0] || t > k.x[k.n - 1];
    if (outside) {
      check(!bounds_error, "Point outside interpolation domain");
      if (fill_value !== "extrapolate")
        return typeof fill_value === "number"
          ? fill_value
          : fill_value[+(t > k.x[k.n - 1])];
    }
    if (spline) return spline.evaluate(t);
    const i = lowerBound(k.x, t);
    if (t === k.x[i]) return k.y[i];
    if (kind === "previous") return k.y[i - 1] ?? NaN;
    if (kind === "next") return k.y[i] ?? NaN;
    const j = clamp(i - 1, 0, k.n - 2);
    if (kind === "nearest")
      return k.y[t - k.x[j] <= k.x[j + 1] - t ? j : j + 1];
    const lo = k.y[j],
      hi = k.y[j + 1];
    if (lo === hi) return lo;
    const value = lo + (t - k.x[j]) * k.m[j];
    // A subnormal slope loses significant digits before multiplication.
    if (Math.abs(k.m[j]) >= 2 ** -1022 && Number.isFinite(value)) return value;
    const w = fraction(t, k.x[j], k.x[j + 1]);
    return (1 - w) * lo + w * hi;
  });
}

type Knots = ReturnType<typeof knots>;
type SplineOptions = { extrapolate?: boolean };
export class CubicHermiteSpline {
  readonly x: readonly number[];
  /** Coefficients in descending power order, with one column per interval. */
  readonly c: readonly (readonly number[])[];
  readonly extrapolate: boolean;
  constructor(
    x: Vector,
    y: Vector,
    dydx: Vector,
    { extrapolate = true }: SplineOptions = {},
  ) {
    const k = knots(x, y),
      d = vector(dydx, "dydx");
    same(k.n, d.length);
    this.x = k.x;
    this.extrapolate = extrapolate;
    this.c = [
      k.m.map((m, i) => (d[i] + d[i + 1] - 2 * m) / k.h[i] ** 2),
      k.m.map((m, i) => (3 * m - 2 * d[i] - d[i + 1]) / k.h[i]),
      d.slice(0, -1),
      k.y.slice(0, -1),
    ];
  }
  private index(t: number) {
    const j = lowerBound(this.x, t);
    return clamp(t === this.x[j] ? j : j - 1, 0, this.x.length - 2);
  }
  evaluate(t: number, nu?: number): number;
  evaluate(t: Vector, nu?: number): number[];
  evaluate(t: number | Vector, nu = 0): number | number[] {
    count(nu, "derivative order", 0);
    if (typeof t !== "number")
      return Array.from(t, (x) => this.evaluate(x, nu));
    if (
      Number.isNaN(t) ||
      (!this.extrapolate && (t < this.x[0] || t > this.x[this.x.length - 1]))
    )
      return NaN;
    const i = this.index(t),
      u = t - this.x[i],
      [a, b, c, d] = this.c;
    if (nu === 0) return ((a[i] * u + b[i]) * u + c[i]) * u + d[i];
    if (nu === 1) return (3 * a[i] * u + 2 * b[i]) * u + c[i];
    if (nu === 2) return 6 * a[i] * u + 2 * b[i];
    return nu === 3 ? 6 * a[i] : 0;
  }
  derivative(nu = 1) {
    count(nu, "nu", 0);
    return mapInput((t) => this.evaluate(t, nu));
  }
  integrate(lo: number, hi: number): number {
    finite(lo);
    finite(hi);
    if (hi < lo) return -this.integrate(hi, lo);
    if (!this.extrapolate && (lo < this.x[0] || hi > this.x[this.x.length - 1]))
      return NaN;
    let total = 0;
    const [a, b, c, d] = this.c,
      last = this.index(hi);
    for (let j = this.index(lo); j <= last; j++) {
      const primitive = (u: number) =>
        u * (d[j] + u * (c[j] / 2 + u * (b[j] / 3 + (u * a[j]) / 4)));
      const end = j === last ? hi : this.x[j + 1];
      total += primitive(end - this.x[j]) - primitive(lo - this.x[j]);
      lo = end;
    }
    return total;
  }
}
type Boundary =
  "natural" | "clamped" | "not-a-knot" | readonly [number, number];
function splineSlopes({ n, h, m }: Knots, bc: Boundary) {
  const notAKnot = bc === "not-a-knot";
  check(
    notAKnot ||
      bc === "natural" ||
      bc === "clamped" ||
      (Array.isArray(bc) && bc.length === 2),
    "Invalid boundary condition",
  );
  if (notAKnot && n === 2) return [m[0], m[0]];
  if (notAKnot && n === 3) {
    const q = (m[1] - m[0]) / (h[0] + h[1]);
    return [m[0] - q * h[0], m[0] + q * h[0], m[1] + q * h[1]];
  }
  const lower = zeros(n),
    diag = zeros(n),
    upper = zeros(n),
    rhs = zeros(n);
  for (let i = 1; i < n - 1; i++) {
    lower[i] = h[i];
    diag[i] = 2 * (h[i - 1] + h[i]);
    upper[i] = h[i - 1];
    rhs[i] = 3 * (h[i] * m[i - 1] + h[i - 1] * m[i]);
  }
  const k = n - 2;
  if (bc === "natural") {
    diag[0] = diag[n - 1] = 2;
    upper[0] = lower[n - 1] = 1;
    rhs[0] = 3 * m[0];
    rhs[n - 1] = 3 * m[k];
  } else if (notAKnot) {
    const l = h[0] + h[1],
      r = h[k] + h[k - 1];
    diag[0] = h[1];
    upper[0] = l;
    rhs[0] = ((h[0] + 2 * l) * h[1] * m[0] + h[0] ** 2 * m[1]) / l;
    diag[n - 1] = h[k - 1];
    lower[n - 1] = r;
    rhs[n - 1] = ((h[k] + 2 * r) * h[k - 1] * m[k] + h[k] ** 2 * m[k - 1]) / r;
  } else {
    diag[0] = diag[n - 1] = 1;
    if (bc !== "clamped") {
      rhs[0] = finite(bc[0]);
      rhs[n - 1] = finite(bc[1]);
    }
  }
  for (let i = 1; i < n; i++) {
    const factor = lower[i] / diag[i - 1];
    diag[i] -= factor * upper[i - 1];
    rhs[i] -= factor * rhs[i - 1];
  }
  for (let i = n - 1; i >= 0; i--)
    rhs[i] = (rhs[i] - upper[i] * (rhs[i + 1] ?? 0)) / diag[i];
  return rhs;
}
export class CubicSpline extends CubicHermiteSpline {
  constructor(
    x: Vector,
    y: Vector,
    {
      bc_type = "not-a-knot",
      extrapolate = true,
    }: SplineOptions & { bc_type?: Boundary } = {},
  ) {
    super(x, y, splineSlopes(knots(x, y), bc_type), { extrapolate });
  }
}
function pchip({ n, h, m }: Knots) {
  if (n === 2) return [m[0], m[0]];
  function end(a: number, b: number, u: number, v: number) {
    const s = ((2 * a + b) * u - a * v) / (a + b);
    if (Math.sign(s) !== Math.sign(u)) return 0;
    return Math.sign(u) !== Math.sign(v) && Math.abs(s) > 3 * Math.abs(u)
      ? 3 * u
      : s;
  }
  const k = n - 2,
    d = zeros(n);
  d[0] = end(h[0], h[1], m[0], m[1]);
  d[n - 1] = end(h[k], h[k - 1], m[k], m[k - 1]);
  for (let i = 1; i < n - 1; i++) {
    const u = m[i - 1],
      v = m[i];
    if (u === 0 || v === 0 || Math.sign(u) !== Math.sign(v)) continue;
    const a = 2 * h[i] + h[i - 1],
      b = 2 * h[i - 1] + h[i];
    d[i] = (a + b) / (a / u + b / v);
  }
  return d;
}
export class PchipInterpolator extends CubicHermiteSpline {
  constructor(x: Vector, y: Vector, options: SplineOptions = {}) {
    super(x, y, pchip(knots(x, y)), options);
  }
}
function akima({ m, n }: Knots, modified: boolean) {
  if (n === 2) return [m[0], m[0]];
  const j = m.length - 1;
  const r = [
    3 * m[0] - 2 * m[1],
    2 * m[0] - m[1],
    ...m,
    2 * m[j] - m[j - 1],
    3 * m[j] - 2 * m[j - 1],
  ];
  const w = r
    .slice(1)
    .map(
      (v, i) => Math.abs(v - r[i]) + (modified ? Math.abs(v + r[i]) / 2 : 0),
    );
  const total = range(n).map((i) => w[i] + w[i + 2]),
    threshold = 1e-9 * total.reduce((a, b) => Math.max(a, b));
  return total.map((v, i) =>
    v > threshold
      ? (w[i + 2] * r[i + 1] + w[i] * r[i + 2]) / v
      : (r[i] + r[i + 3]) / 2,
  );
}
export class Akima1DInterpolator extends CubicHermiteSpline {
  constructor(
    x: Vector,
    y: Vector,
    {
      method = "akima",
      extrapolate = false,
    }: SplineOptions & { method?: "akima" | "makima" } = {},
  ) {
    check(method === "akima" || method === "makima", "Unknown Akima method");
    super(x, y, akima(knots(x, y), method === "makima"), { extrapolate });
  }
}
function gridInterval(axis: number[], t: number) {
  if (axis.length === 1) return { lo: 0, hi: 0, weight: 0 };
  const lo = clamp(lowerBound(axis, t) - 1, 0, axis.length - 2);
  return { lo, hi: lo + 1, weight: fraction(t, axis[lo], axis[lo + 1]) };
}

export class RegularGridInterpolator {
  private readonly x: number[];
  private readonly y: number[];
  private readonly z: number[][];
  constructor(
    points: readonly [Vector, Vector],
    values: Matrix,
    private readonly options: {
      method?: "linear" | "nearest";
      bounds_error?: boolean;
      fill_value?: number | null;
    } = {},
  ) {
    this.x = vector(points[0], "x");
    this.y = vector(points[1], "y");
    this.z = matrix(values);
    same(this.x.length, this.z.length);
    same(this.y.length, this.z[0].length);
    if (this.x[0] > this.x[1]) {
      this.x.reverse();
      this.z.reverse();
    }
    if (this.y[0] > this.y[1]) {
      this.y.reverse();
      this.z.forEach((row) => row.reverse());
    }
    increasing(this.x);
    increasing(this.y);
    check(
      !options.method ||
        options.method === "linear" ||
        options.method === "nearest",
      "Invalid interpolation method",
    );
  }
  evaluate(points: Matrix) {
    const {
      x,
      y,
      z,
      options: { method = "linear", bounds_error = true, fill_value = NaN },
    } = this;
    return points.map((point) => {
      const [u, v] = vector(point);
      same(point.length, 2);
      if (u < x[0] || v < y[0] || u > x[x.length - 1] || v > y[y.length - 1]) {
        check(!bounds_error, "Point outside grid");
        if (fill_value !== null) return fill_value;
      }
      const a = gridInterval(x, u),
        b = gridInterval(y, v);
      if (method === "nearest")
        return z[a.weight > 0.5 ? a.hi : a.lo][b.weight > 0.5 ? b.hi : b.lo];
      const between = (r: number[]) =>
        (1 - b.weight) * r[b.lo] + b.weight * r[b.hi];
      return (1 - a.weight) * between(z[a.lo]) + a.weight * between(z[a.hi]);
    });
  }
}
