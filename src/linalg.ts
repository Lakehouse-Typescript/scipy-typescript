import {
  check,
  count,
  dot,
  eye,
  finite,
  grid,
  matrix,
  maxabs,
  norm2,
  range,
  same,
  square,
  sum,
  transpose,
  vector,
  zeros,
  type Vector,
  type Matrix,
} from "./core.js";

export class LinAlgError extends Error {
  override name = "LinAlgError";
}
function nonzero(p: number) {
  if (p === 0) throw new LinAlgError("Singular matrix");
}
export function norm(x: Vector | Matrix, ord?: number | "fro"): number {
  if (!x.length || typeof x[0] === "number") {
    const a = vector(x as Vector, "x", 0);
    if (ord === undefined || ord === 2) return norm2(a);
    if (ord === Infinity) return maxabs(a);
    if (ord === -Infinity)
      return a.reduce((v, t) => Math.min(v, Math.abs(t)), Infinity);
    if (ord === 0) return a.filter(Boolean).length;
    check(
      typeof ord === "number" && Number.isFinite(ord),
      "Invalid vector norm",
    );
    const scale = ord > 0 ? maxabs(a) : norm(a, -Infinity);
    return scale === 0
      ? 0
      : scale * sum(a.map((v) => (Math.abs(v) / scale) ** ord)) ** (1 / ord);
  }
  let a = matrix(x as Matrix);
  if (ord === undefined || ord === "fro") return norm2(a.map(norm2));
  if (Math.abs(ord) === 2) {
    const s = svdvals(a);
    return s[ord === 2 ? 0 : s.length - 1];
  }
  if (Math.abs(ord) === 1) a = transpose(a);
  else check(Math.abs(ord) === Infinity, "Invalid matrix norm");
  const f = ord > 0 ? Math.max : Math.min;
  return a.reduce((v, r) => f(v, sum(r.map(Math.abs))), ord > 0 ? 0 : Infinity);
}

export function matmul(a: Matrix, b: Matrix): number[][] {
  const left = matrix(a),
    right = transpose(matrix(b));
  same(left[0].length, b.length, "Incompatible matrix dimensions");
  return left.map((row) => right.map((col) => dot(row, col)));
}
export function matvec(a: Matrix, x: Vector) {
  const m = matrix(a),
    v = vector(x);
  same(m[0].length, v.length);
  return m.map((row) => dot(row, v));
}
type LU = [lu: number[][], piv: number[]];
function factor(a: number[][]): LU {
  const n = a.length,
    piv = range(n);
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++)
      if (Math.abs(a[i][k]) > Math.abs(a[p][k])) p = i;
    piv[k] = p;
    [a[p], a[k]] = [a[k], a[p]];
    if (a[k][k] === 0) continue;
    for (let i = k + 1; i < n; i++) {
      const v = (a[i][k] /= a[k][k]);
      for (let j = k + 1; j < n; j++) a[i][j] -= v * a[k][j];
    }
  }
  return [a, piv];
}
export function lu_factor(a: Matrix): LU {
  return factor(square(a));
}
function substitute(a: Matrix, x: number[], lower: boolean, unit: boolean) {
  for (let t = 0; t < a.length; t++) {
    const i = lower ? t : a.length - t - 1;
    let v = x[i];
    for (let j = lower ? 0 : i + 1; j < (lower ? i : a.length); j++)
      v -= a[i][j] * x[j];
    if (!unit) {
      nonzero(a[i][i]);
      v /= a[i][i];
    }
    x[i] = v;
  }
  return x;
}
export function solve_triangular(
  a: Matrix,
  b: Vector,
  { lower = false, unit_diagonal = false, trans = false } = {},
) {
  const m = square(a);
  same(m.length, b.length);
  return substitute(
    trans ? transpose(m) : m,
    vector(b),
    trans ? !lower : lower,
    unit_diagonal,
  );
}
function solveLU([a, p]: LU, b: Vector) {
  const x = vector(b, "b");
  same(a.length, x.length);
  for (let i = 0; i < p.length; i++) {
    const j = p[i];
    [x[i], x[j]] = [x[j], x[i]];
  }
  return substitute(a, substitute(a, x, true, true), false, false);
}
export function lu_solve([lu, piv]: readonly [Matrix, Vector], b: Vector) {
  const a = square(lu),
    p = vector(piv);
  same(a.length, p.length);
  p.forEach((j, i) =>
    check(Number.isInteger(j) && j >= i && j < a.length, "Invalid pivot"),
  );
  return solveLU([a, p], b);
}
export function solve(a: Matrix, b: Vector): number[];
export function solve(a: Matrix, b: Matrix): number[][];
export function solve(a: Matrix, b: Vector | Matrix) {
  const f = lu_factor(a);
  if (typeof b[0] === "number") return solveLU(f, b as Vector);
  return transpose(
    transpose(matrix(b as Matrix, "b")).map((c) => solveLU(f, c)),
  );
}
export function inv(a: Matrix) {
  return solve(a, eye(a.length));
}
export function det(a: Matrix) {
  const [u, p] = lu_factor(a);
  // Keep intermediate pivot products in range even when the scales cancel late.
  let mantissa = 1,
    exponent = 0;
  for (let i = 0; i < p.length; i++) {
    const pivot = u[i][i];
    if (pivot === 0) return 0;
    const power = Math.min(1023, Math.floor(Math.log2(Math.abs(pivot))));
    mantissa *= (pivot / 2 ** power) * (p[i] === i ? 1 : -1);
    exponent += power;
    if (Math.abs(mantissa) >= 2) {
      mantissa /= 2;
      exponent++;
    }
  }
  return exponent < -1022
    ? mantissa * 2 ** (exponent + 1022) * 2 ** -1022
    : mantissa * 2 ** exponent;
}
export function lu(a: Matrix): [p: number[][], l: number[][], u: number[][]] {
  const [f, piv] = lu_factor(a),
    n = f.length,
    p = eye(n);
  for (let i = n - 1; i >= 0; i--) {
    const j = piv[i];
    [p[j], p[i]] = [p[i], p[j]];
  }
  return [
    p,
    grid(n, n, (i, j) => (i > j ? f[i][j] : +(i === j))),
    grid(n, n, (i, j) => (i <= j ? f[i][j] : 0)),
  ];
}
export function cholesky(a: Matrix, { lower = false } = {}) {
  const m = square(a),
    l = grid(m.length, m.length);
  for (let i = 0; i < m.length; i++)
    for (let j = 0; j <= i; j++) {
      let x = lower ? m[i][j] : m[j][i];
      for (let k = 0; k < j; k++) x -= l[i][k] * l[j][k];
      if (i === j && !(x > 0))
        throw new LinAlgError("Expected a positive definite matrix");
      l[i][j] = i === j ? Math.sqrt(x) : x / l[j][j];
    }
  return lower ? l : transpose(l);
}
export function cho_solve([a, lower]: readonly [Matrix, boolean], b: Vector) {
  const x = solve_triangular(a, b, { lower, trans: !lower });
  return solve_triangular(a, x, { lower, trans: lower });
}

/** Householder QR. Economic mode keeps just min(m,n) columns of Q. */
export function qr(
  a: Matrix,
  { mode = "full" }: { mode?: "full" | "economic" } = {},
): [q: number[][], r: number[][]] {
  const r = matrix(a),
    m = r.length,
    n = r[0].length,
    k = Math.min(m, n),
    reflectors: number[][] = [];
  check(mode === "full" || mode === "economic", "Unknown QR mode");
  for (let j = 0; j < k; j++) {
    const v = r.slice(j).map((row) => row[j]),
      scale = norm2(v);
    reflectors.push(v);
    if (!scale) continue;
    const sign = v[0] >= 0 ? 1 : -1;
    for (let i = 0; i < v.length; i++) v[i] /= scale;
    v[0] += sign;
    const d = norm2(v);
    for (let i = 0; i < v.length; i++) v[i] /= d;
    reflect(r, v, j, j + 1);
    r[j][j] = -sign * scale;
    for (let i = j + 1; i < m; i++) r[i][j] = 0;
  }
  const cols = mode === "full" ? m : k;
  const q = grid(m, cols, (i, j) => +(i === j));
  for (let j = k - 1; j >= 0; j--) reflect(q, reflectors[j], j, j);
  return [q, r.slice(0, cols)];
}
function reflect(a: number[][], v: number[], start: number, col: number) {
  for (let j = col; j < a[0].length; j++) {
    let d = 0;
    for (let i = 0; i < v.length; i++) d += v[i] * a[start + i][j];
    for (let i = 0; i < v.length; i++) a[start + i][j] -= 2 * v[i] * d;
  }
}
function rotate(a: number[], b: number[], c: number, s: number) {
  for (let i = 0; i < a.length; i++) {
    const u = a[i],
      v = b[i];
    a[i] = c * u - s * v;
    b[i] = s * u + c * v;
  }
}
function rotation(tau: number) {
  const t = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.hypot(1, tau)),
    c = 1 / Math.hypot(1, t);
  return [c, t * c, t];
}
export function eigh(
  a: Matrix,
  { lower = true } = {},
): [values: number[], vectors: number[][]] {
  const m = square(a),
    n = m.length,
    v = eye(n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < i; j++)
      if (lower) m[j][i] = m[i][j];
      else m[i][j] = m[j][i];
  for (let sweep = 0; sweep < 100; sweep++) {
    let changed = false;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        const d = m[i][j],
          x = m[i][i],
          y = m[j][j];
        if (
          Math.abs(d) <=
          Number.EPSILON * Math.sqrt(Math.abs(x)) * Math.sqrt(Math.abs(y))
        )
          continue;
        const [c, s, t] = rotation((y / 2 - x / 2) / d);
        changed = true;
        rotate(v[i], v[j], c, s);
        for (let k = 0; k < n; k++)
          if (k !== i && k !== j) {
            const u = m[i][k],
              w = m[j][k];
            m[k][i] = m[i][k] = c * u - s * w;
            m[k][j] = m[j][k] = s * u + c * w;
          }
        m[i][i] = x - t * d;
        m[j][j] = y + t * d;
        m[i][j] = m[j][i] = 0;
      }
    if (!changed) {
      const order = range(n).sort((i, j) => m[i][i] - m[j][j]);
      return [order.map((i) => m[i][i]), transpose(order.map((i) => v[i]))];
    }
  }
  throw new LinAlgError("Eigenvalue iteration did not converge");
}
export function eigvalsh(a: Matrix, options?: { lower?: boolean }) {
  return eigh(a, options)[0];
}

type SVD = [u: number[][], s: number[], vh: number[][]];
/** One-sided Jacobi iteration orthogonalizes columns without forming AᵀA. */
export function svd(a: Matrix, { full_matrices = true } = {}): SVD {
  const x = matrix(a);
  if (x.length < x[0].length) {
    const [u, s, vh] = tallSvd(transpose(x), full_matrices);
    return [transpose(vh), s, transpose(u)];
  }
  return tallSvd(x, full_matrices);
}
function tallSvd(a: number[][], full: boolean): SVD {
  const b = transpose(a),
    m = a.length,
    n = b.length,
    v = eye(n);
  const largest = maxabs(b.map(maxabs));
  const scale =
    largest !== 0 && (largest < 1e-100 || largest > 1e100) ? largest : 1;
  if (scale !== 1)
    for (const col of b) for (let i = 0; i < m; i++) col[i] /= scale;
  // A subnormal column no longer carries enough relative precision for a rotation.
  const minNormal = Number.MIN_VALUE / Number.EPSILON;
  for (let sweep = 0; sweep < 100; sweep++) {
    let changed = false;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        const x = norm2(b[i]),
          y = norm2(b[j]);
        if (x < minNormal || y < minNormal) continue;
        let corr = 0;
        for (let k = 0; k < m; k++) corr += (b[i][k] / x) * (b[j][k] / y);
        if (Math.abs(corr) <= Number.EPSILON * Math.max(m, 4)) continue;
        // Form the tangent with a bounded norm ratio, even for highly unequal columns.
        const r = Math.min(x, y) / Math.max(x, y),
          gap = (1 - r) * (1 + r),
          off = 2 * corr * r;
        const t =
          gap === 0
            ? 1
            : ((x < y ? 1 : -1) * off) / (gap + Math.hypot(gap, off));
        const c = 1 / Math.hypot(1, t),
          s = t * c;
        if (!s) {
          b[x < y ? i : j].fill(0);
          continue;
        }
        rotate(b[i], b[j], c, s);
        rotate(v[i], v[j], c, s);
        changed = true;
      }
    if (!changed) break;
    if (sweep === 99) throw new LinAlgError("SVD did not converge");
  }
  const lengths = b.map((col) => {
      const d = norm2(col);
      return d < minNormal ? 0 : d;
    }),
    order = range(n).sort((i, j) => lengths[j] - lengths[i]),
    singular = order.map((i) => lengths[i] * scale);
  const u: number[][] = [];
  for (const i of order)
    if (lengths[i] > 0) u.push(b[i].map((t) => t / lengths[i]));
  // Complete the left basis for zero singular values and full rectangular outputs.
  for (let k = 0; u.length < (full ? m : n) && k < m; k++) {
    const col = zeros(m);
    col[k] = 1;
    for (let pass = 0; pass < 2; pass++)
      for (const basis of u) {
        const d = dot(col, basis);
        for (let j = 0; j < m; j++) col[j] -= d * basis[j];
      }
    const d = norm2(col);
    if (d > Math.sqrt(Number.EPSILON)) u.push(col.map((t) => t / d));
  }
  return [transpose(u), singular, order.map((i) => v[i])];
}
export function svdvals(a: Matrix) {
  return svd(a, { full_matrices: false })[1];
}
function inverseFactors(a: Matrix, rtol?: number, atol = 0) {
  const [u, s, vh] = svd(a, { full_matrices: false });
  const relative = rtol ?? Number.EPSILON * Math.max(a.length, a[0].length);
  check(
    finite(atol) >= 0 && finite(relative) >= 0,
    "Tolerances must be nonnegative",
  );
  const cutoff = atol + relative * s[0],
    rank = s.filter((t) => t > cutoff).length;
  return { u, s, vh, rank };
}
export function pinv(
  a: Matrix,
  { rtol, atol = 0 }: { rtol?: number; atol?: number } = {},
) {
  const { u, s, vh, rank } = inverseFactors(a, rtol, atol);
  return grid(vh[0].length, u.length, (i, j) => {
    let t = 0;
    for (let k = 0; k < rank; k++) t += (vh[k][i] * u[j][k]) / s[k];
    return t;
  });
}
export function lstsq(
  a: Matrix,
  b: Vector,
  { cond }: { cond?: number } = {},
): [x: number[], residuals: number[], rank: number, s: number[]] {
  const v = vector(b);
  same(v.length, a.length);
  const { u, s, vh, rank } = inverseFactors(a, cond),
    x = zeros(vh[0].length);
  for (let k = 0; k < rank; k++) {
    let c = 0;
    for (let i = 0; i < v.length; i++) c += u[i][k] * v[i];
    for (let j = 0; j < x.length; j++) x[j] += vh[k][j] * (c / s[k]);
  }
  const residuals =
    v.length > x.length && rank === x.length
      ? [norm2(a.map((r, i) => dot(r, x) - v[i])) ** 2]
      : [];
  return [x, residuals, rank, s];
}
export function orth(a: Matrix, rcond?: number) {
  const { u, rank } = inverseFactors(a, rcond);
  return u.map((r) => r.slice(0, rank));
}
export function null_space(a: Matrix, rcond?: number) {
  const [, s, vh] = svd(a);
  const tol =
    (rcond ?? Number.EPSILON * Math.max(a.length, a[0].length)) * s[0];
  check(finite(tol) >= 0, "rcond must be nonnegative");
  return transpose(vh).map((row) => row.slice(s.filter((t) => t > tol).length));
}
export function toeplitz(c: Vector, r: Vector = c) {
  const col = vector(c),
    row = vector(r);
  return grid(col.length, row.length, (i, j) =>
    i >= j ? col[i - j] : row[j - i],
  );
}
export function hilbert(n: number) {
  return grid(count(n, "n"), n, (i, j) => 1 / (i + j + 1));
}
export function block_diag(...blocks: Matrix[]) {
  const matrices = blocks.map((b) => matrix(b));
  const out = grid(
    sum(matrices.map((m) => m.length)),
    sum(matrices.map((m) => m[0].length)),
  );
  let row = 0,
    col = 0;
  for (const b of matrices) {
    for (const r of b) {
      r.forEach((v, j) => (out[row][col + j] = v));
      row++;
    }
    col += b[0].length;
  }
  return out;
}

/** Real square matrix exponential via scaling and squaring with a [13/13] Padé approximant. */
export function expm(input: Matrix): number[][] {
  const a = square(input),
    n = a.length;
  if (a.every((row, i) => row.every((v, j) => i === j || v === 0)))
    return grid(n, n, (i, j) => (i === j ? Math.exp(a[i][i]) : 0));
  const max = maxabs(a.map(maxabs));
  const scaledNorm = norm(
    a.map((row) => row.map((v) => v / max)),
    1,
  );
  const steps = Math.max(
    0,
    Math.ceil(
      Math.log2(max) + Math.log2(scaledNorm) - Math.log2(5.371920351148152),
    ),
  );
  const x = a.map((row) => row.map((v) => v * 2 ** -steps));
  const x2 = matmul(x, x),
    x4 = matmul(x2, x2),
    x6 = matmul(x2, x4);
  const powers = [eye(n), x2, x4, x6];
  const weights = [1];
  for (let i = 1; i <= 13; i++)
    weights.push((weights[i - 1] * (14 - i)) / (i * (27 - i)));
  function polynomial(parity: number) {
    const low = grid(n, n, (i, j) =>
      powers.reduce((v, p, k) => v + p[i][j] * weights[parity + 2 * k], 0),
    );
    const high = grid(
      n,
      n,
      (i, j) =>
        x2[i][j] * weights[8 + parity] +
        x4[i][j] * weights[10 + parity] +
        x6[i][j] * weights[12 + parity],
    );
    const tail = matmul(x6, high);
    return grid(n, n, (i, j) => low[i][j] + tail[i][j]);
  }
  const even = polynomial(0),
    odd = matmul(x, polynomial(1));
  let result = solve(
    grid(n, n, (i, j) => even[i][j] - odd[i][j]),
    grid(n, n, (i, j) => even[i][j] + odd[i][j]),
  );
  for (let k = 0; k < steps; k++) result = matmul(result, result);
  return result;
}
