import {
  check,
  count,
  finite,
  increasing,
  range,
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
function samples(values: Vector, options: Spacing) {
  const y = vector(values, "y");
  const { x, dx = 1 } = "length" in options ? { x: options } : options;
  const points =
    x === undefined
      ? range(y.length).map((i) => i * finite(dx, "dx"))
      : vector(x, "x");
  same(y.length, points.length);
  return { y, x: points };
}
function trapezoids(y: number[], x: number[]) {
  return y.slice(1).map((v, i) => ((x[i + 1] - x[i]) * (v + y[i])) / 2);
}
function cumulative(parts: number[], initial?: number) {
  let value = initial === undefined ? 0 : finite(initial);
  const out = parts.map((x) => (value += x));
  if (initial !== undefined) out.unshift(initial);
  return out;
}
export function trapezoid(values: Vector, options: Spacing = {}) {
  const { x, y } = samples(values, options);
  return sum(trapezoids(y, x));
}
export function cumulative_trapezoid(
  values: Vector,
  options: Spacing & { initial?: number } = {},
) {
  const { x, y } = samples(values, options);
  return cumulative(trapezoids(y, x), options.initial);
}
function simpsonParts(y: number[], x: number[]) {
  if (y.length < 3) return trapezoids(y, x);
  const parts: number[] = [];
  for (let i = 0; i < y.length - 1; i++) {
    const reverse = i % 2 !== 0 || i === y.length - 2;
    const a = reverse ? i + 1 : i,
      b = reverse ? i : i + 1,
      c = reverse ? i - 1 : i + 2;
    const h = x[b] - x[a],
      k = x[c] - x[b];
    check(
      h !== 0 && k !== 0 && h + k !== 0,
      "Simpson samples need distinct coordinates",
    );
    const r = h / (h + k),
      s = (r * h) / k;
    parts.push(
      ((x[i + 1] - x[i]) / 6) *
        ((3 - r) * y[a] + (3 + r + s) * y[b] - s * y[c]),
    );
  }
  return parts;
}
export function simpson(values: Vector, options: Spacing = {}) {
  const { x, y } = samples(values, options);
  return sum(simpsonParts(y, x));
}
export function cumulative_simpson(
  values: Vector,
  options: Spacing & { initial?: number } = {},
) {
  const { x, y } = samples(values, options);
  increasing(x);
  return cumulative(simpsonParts(y, x), options.initial);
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
