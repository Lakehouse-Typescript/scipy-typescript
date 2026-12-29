import {
  check,
  count,
  finite,
  increasing,
  same,
  sum,
  vector,
  type ScalarFunction,
  type Vector,
} from "./core.js";
export {
  solve_ivp,
  type OdeFunction,
  type OdeOptions,
  type OdeEvent,
} from "./ivp.js";

export interface SampleOptions {
  x?: Vector;
  dx?: number;
}
type Spacing = Vector | SampleOptions;
type CumulativeOptions = Spacing & { initial?: number; out?: Float64Array };

function column(v: Vector, name: string, out?: Vector) {
  check(
    v != null && Number.isSafeInteger(v.length) && v.length > 0,
    name + " must contain at least 1 values",
  );
  // A recorder can place multiple columns in one buffer. Copy just the
  // overlapping inputs so that even a shifted in-place write is safe.
  if (
    ArrayBuffer.isView(v) &&
    ArrayBuffer.isView(out) &&
    v.buffer === out.buffer &&
    v.byteOffset < out.byteOffset + out.byteLength &&
    out.byteOffset < v.byteOffset + v.byteLength
  )
    return vector(v, name);
  for (let i = 0; i < v.length; i++) {
    if (!Number.isFinite(v[i])) throw new RangeError(name + " must be finite");
  }
  return v;
}

function sampled(
  values: Vector,
  options: Spacing,
  quadratic: boolean,
  output?: number[] | Float64Array,
  initial?: number,
) {
  const y = column(values, "y", output);
  const spacing = "length" in options ? { x: options } : options;
  const x =
    spacing.x === undefined ? undefined : column(spacing.x, "x", output);
  const dx = x || spacing.dx === undefined ? 1 : finite(spacing.dx, "dx");
  if (x) same(y.length, x.length);
  const parabolic = quadratic && y.length >= 3;
  if (parabolic && output && x) increasing(x);

  let total = initial === undefined ? 0 : finite(initial),
    correction = 0,
    offset = 0;
  if (output && initial !== undefined) output[offset++] = initial;
  for (let i = 0; i < y.length - 1; i++) {
    const width = x ? x[i + 1] - x[i] : dx;
    const reverse = i % 2 !== 0 || i === y.length - 2;
    const a = y[reverse ? i + 1 : i],
      b = y[reverse ? i : i + 1];
    const pair = a + b;
    let mean = Number.isFinite(pair) ? pair / 2 : a / 2 + b / 2;
    if (parabolic) {
      const c = y[reverse ? i - 1 : i + 2];
      let ratio = 1,
        fraction = 0.5,
        k = dx;
      if (x) {
        k = reverse ? x[i] - x[i - 1] : x[i + 2] - x[i + 1];
        check(
          width !== 0 && k !== 0 && width + k !== 0,
          "Simpson samples need distinct coordinates",
        );
        ratio = width / k;
        fraction =
          Math.abs(width) > Math.abs(k)
            ? 1 / (1 + k / width)
            : ratio / (1 + ratio);
      }
      // Integrate the quadratic as a trapezoid plus a curvature correction.
      // Differencing first preserves a constant signal on uneven time grids.
      const delta = b - c;
      const slope = Number.isFinite(ratio)
        ? delta * ratio
        : (delta / k) * width;
      const bend = b - a + slope;
      // If the differences overflow, apply the quadrature weight first.
      mean += Number.isFinite(bend)
        ? (fraction / 6) * bend
        : fraction * (b / 6 - a / 6 + (b / 6 - c / 6) * ratio);
    }
    const area = width * mean;
    const next = total + area;
    if (Number.isFinite(next))
      correction +=
        Math.abs(total) >= Math.abs(area)
          ? total - next + area
          : area - next + total;
    total = next;
    if (output) output[offset++] = total + correction;
  }
  return total + correction;
}

function cumulative(
  values: Vector,
  options: CumulativeOptions,
  quadratic: boolean,
) {
  const { initial, out } = options;
  const n = count(values.length, "y length") - (initial === undefined ? 1 : 0);
  if (out !== undefined) {
    check(out instanceof Float64Array, "out must be a Float64Array");
    same(n, out.length, "Unexpected output length");
  }
  const result = out ?? new Array<number>(n);
  sampled(values, options, quadratic, result, initial);
  return result;
}

export function trapezoid(values: Vector, options: Spacing = {}) {
  return sampled(values, options, false);
}
export function cumulative_trapezoid<T extends Float64Array>(
  values: Vector,
  options: CumulativeOptions & { out: T },
): T;
export function cumulative_trapezoid(
  values: Vector,
  options?: CumulativeOptions & { out?: undefined },
): number[];
export function cumulative_trapezoid(
  values: Vector,
  options?: CumulativeOptions,
): number[] | Float64Array;
export function cumulative_trapezoid(
  values: Vector,
  options: CumulativeOptions = {},
) {
  return cumulative(values, options, false);
}
export function simpson(values: Vector, options: Spacing = {}) {
  return sampled(values, options, true);
}
export function cumulative_simpson<T extends Float64Array>(
  values: Vector,
  options: CumulativeOptions & { out: T },
): T;
export function cumulative_simpson(
  values: Vector,
  options?: CumulativeOptions & { out?: undefined },
): number[];
export function cumulative_simpson(
  values: Vector,
  options?: CumulativeOptions,
): number[] | Float64Array;
export function cumulative_simpson(
  values: Vector,
  options: CumulativeOptions = {},
) {
  return cumulative(values, options, true);
}

const nodes = [
  0.9914553711208126, 0.9491079123427585, 0.8648644233597691,
  0.7415311855993945, 0.5860872354676911, 0.4058451513773972,
  0.20778495500789847, 0,
];
const wk = [
  0.022935322010529224, 0.06309209262997855, 0.10479001032225018,
  0.14065325971552592, 0.1690047266392679, 0.19035057806478542,
  0.20443294007529889, 0.20948214108472783,
];
const wg = [
  0.1294849661688697, 0.27970539148927664, 0.3818300505051189,
  0.4179591836734694,
];
function panel(f: ScalarFunction, a: number, b: number) {
  const mid = a / 2 + b / 2,
    h = b / 2 - a / 2,
    fc = finite(f(mid), "integrand");
  let gauss = fc * wg[3],
    kronrod = fc * wk[7],
    abs = Math.abs(kronrod);
  const l: number[] = [],
    r: number[] = [];
  for (let i = 0; i < 7; i++) {
    const d = h * nodes[i],
      x = finite(f(mid - d), "integrand"),
      y = finite(f(mid + d), "integrand");
    l.push(x);
    r.push(y);
    kronrod += wk[i] * (x + y);
    abs += wk[i] * (Math.abs(x) + Math.abs(y));
    if (i % 2 === 1) gauss += wg[(i - 1) / 2] * (x + y);
  }
  const mean = kronrod / 2;
  let dev = wk[7] * Math.abs(fc - mean);
  for (let i = 0; i < 7; i++)
    dev += wk[i] * (Math.abs(l[i] - mean) + Math.abs(r[i] - mean));
  let err = Math.abs(kronrod - gauss);
  if (dev !== 0 && err !== 0)
    err = dev * Math.min(1, ((200 * err) / dev) ** 1.5);
  return {
    a,
    b,
    value: finite(h * kronrod, "quadrature result"),
    error: h * Math.max(err, 50 * Number.EPSILON * abs),
  };
}
export interface QuadOptions {
  epsabs?: number;
  epsrel?: number;
  limit?: number;
  points?: Vector;
}
/** Adaptive 7/15 Gauss–Kronrod integration, refining the largest estimated error. */
export function quad(
  fn: ScalarFunction,
  a: number,
  b: number,
  {
    epsabs = 1.49e-8,
    epsrel = 1.49e-8,
    limit = 100,
    points = [],
  }: QuadOptions = {},
): [value: number, error: number] {
  count(limit, "limit");
  check(
    finite(epsabs) >= 0 &&
      finite(epsrel) >= 0 &&
      (epsabs > 0 || epsrel >= 50 * Number.EPSILON),
    "Invalid quadrature tolerances",
  );
  check(
    typeof a === "number" &&
      typeof b === "number" &&
      !Number.isNaN(a) &&
      !Number.isNaN(b),
    "Invalid integration bounds",
  );
  if (a === b) {
    finite(a);
    return [0, 0];
  }
  const sign = a > b ? -1 : 1;
  if (sign < 0) [a, b] = [b, a];
  let f = fn;
  if (!Number.isFinite(a) || !Number.isFinite(b)) {
    check(!points.length, "Specify breakpoints on finite intervals");
    const start = a,
      end = b;
    f = (t) => {
      const x = t / (1 - t);
      const y =
        start === -Infinity
          ? end === Infinity
            ? fn(x) + fn(-x)
            : fn(end - x)
          : fn(start + x);
      return y / (1 - t) ** 2;
    };
    a = 0;
    b = 1;
  }
  const cuts = [
    a,
    ...new Set(
      vector(points, "points", 0)
        .filter((x) => x > a && x < b)
        .sort((u, v) => u - v),
    ),
    b,
  ];
  check(cuts.length - 1 <= limit, "Too many breakpoints");
  const panels = cuts.slice(1).map((x, i) => panel(f, cuts[i], x));
  while (true) {
    const value = sum(panels.map((p) => p.value)),
      err = sum(panels.map((p) => p.error));
    if (err <= Math.max(epsabs, epsrel * Math.abs(value)))
      return [sign * value, err];
    if (panels.length >= limit)
      throw new Error("Quadrature subdivision limit reached");
    let k = 0;
    for (let i = 1; i < panels.length; i++)
      if (panels[i].error > panels[k].error) k = i;
    const p = panels[k],
      mid = p.a / 2 + p.b / 2;
    check(
      mid !== p.a && mid !== p.b,
      "Quadrature reached floating point resolution",
    );
    panels[k] = panel(f, p.a, mid);
    panels.push(panel(f, mid, p.b));
  }
}
export function dblquad(
  fn: (y: number, x: number) => number,
  a: number,
  b: number,
  g: number | ScalarFunction,
  h: number | ScalarFunction,
  options: Omit<QuadOptions, "points"> = {},
): [number, number] {
  let err = 0;
  const [value, outer] = quad(
    (x) => {
      const [v, e] = quad(
        (y) => fn(y, x),
        typeof g === "number" ? g : g(x),
        typeof h === "number" ? h : h(x),
        options,
      );
      err = Math.max(e, err);
      return v;
    },
    a,
    b,
    options,
  );
  return [value, Math.max(outer, err)];
}
