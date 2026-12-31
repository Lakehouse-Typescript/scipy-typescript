/** One-dimensional real input, including typed arrays. */
export type Vector = ArrayLike<number>;
export type Matrix = readonly Vector[];
export type ScalarFunction = (x: number) => number;
export type VectorFunction = (x: number[]) => Vector;

export function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new RangeError(message);
}
export function finite(x: number, name = "value") {
  check(Number.isFinite(x), name + " must be finite");
  return x;
}
export function count(n: number, name: string, min = 1) {
  check(
    Number.isSafeInteger(n) && n >= min,
    name + " must be an integer >= " + min,
  );
  return n;
}
export function positive(n: number, name: string) {
  check(finite(n, name) > 0, name + " must be positive");
  return n;
}
export function vector(x: Vector, name = "input", min = 1): number[] {
  check(
    x != null && Number.isSafeInteger(x.length) && x.length >= min,
    name + " must contain at least " + min + " values",
  );
  return Array.from(x, (v) => finite(v, name));
}
export function matrix(x: Matrix, name = "matrix"): number[][] {
  check(Array.isArray(x) && x.length, name + " must have at least one row");
  return Array.from(x, (row) => {
    const r = vector(row, name);
    check(r.length === x[0].length, name + " must be rectangular");
    return r;
  });
}
export function square(x: Matrix) {
  const a = matrix(x);
  same(a.length, a[0].length, "Expected a square matrix");
  return a;
}
export function same(a: number, b: number, msg = "Input lengths must match") {
  check(a === b, msg);
}
export function range(n: number) {
  return Array.from({ length: n }, (_, i) => i);
}
export function zeros(n: number) {
  return Array<number>(n).fill(0);
}
export function grid(
  m: number,
  n: number,
  fn?: (i: number, j: number) => number,
) {
  return Array.from({ length: m }, (_, i) =>
    fn ? Array.from({ length: n }, (_, j) => fn(i, j)) : zeros(n),
  );
}
export function eye(n: number) {
  return grid(n, n, (i, j) => +(i === j));
}
export function transpose(a: Matrix) {
  return grid(a[0].length, a.length, (i, j) => a[j][i]);
}
export function dot(a: Vector, b: Vector) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
export function sum(x: Vector) {
  let s = 0,
    c = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i],
      next = s + v;
    if (Number.isFinite(next))
      c += Math.abs(s) >= Math.abs(v) ? s - next + v : v - next + s;
    s = next;
  }
  return s + c;
}
export function norm2(x: Vector) {
  return euclideanNorm(x);
}
// Compensate like sum(), without allocating a row of squared differences.
export function squaredDistance(x: Vector, y: Vector) {
  let total = 0,
    correction = 0;
  for (let i = 0; i < x.length; i++) {
    const delta = x[i] - y[i];
    const term = delta * delta;
    const next = total + term;
    if (!Number.isFinite(next)) {
      return next;
    }
    correction += total >= term ? total - next + term : term - next + total;
    total = next;
  }
  return total + correction;
}
// Avoid rounding exact squared distances at a search radius by dividing
// coordinates only when the sum of squares risks underflow or overflow.
export function euclideanNorm(x: Vector, origin?: Vector) {
  if (origin) {
    const squared = squaredDistance(x, origin);
    if (squared >= 2 ** -1022 * x.length && squared < Infinity) {
      return Math.sqrt(squared);
    }
  }
  let scale = 0,
    ssq = 1;
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(origin ? x[i] - origin[i] : x[i]);
    if (a > scale) {
      ssq = 1 + ssq * (scale / a) ** 2;
      scale = a;
    } else if (a !== 0 && a !== Infinity) ssq += (a / scale) ** 2;
  }
  return scale * Math.sqrt(ssq);
}
export function maxabs(x: Vector) {
  let m = 0;
  for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i]));
  return m;
}
export function lowerBound(x: Vector, v: number) {
  let lo = 0,
    hi = x.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (x[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
export function increasing(x: Vector, name = "x") {
  for (let i = 1; i < x.length; i++)
    check(x[i] > x[i - 1], name + " must be strictly increasing");
}
export function clamp(n: number, a: number, b: number) {
  return Math.min(b, Math.max(a, n));
}
export function checkedOutput(x: Vector, n: number) {
  const y = vector(x, "function output");
  same(y.length, n, "Unexpected function output size");
  return y;
}
