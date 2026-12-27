import {
  check,
  checkedOutput,
  count,
  dot,
  finite,
  norm2,
  range,
  same,
  vector,
  zeros,
  type Vector,
} from "./core.js";
import type { CSRMatrix, Shape } from "./sparse.js";
import { LinAlgError } from "./linalg.js";

export interface LinearOperator {
  readonly shape: Shape;
  matvec: (x: number[]) => Vector;
}
export interface IterativeOptions {
  x0?: Vector;
  rtol?: number;
  atol?: number;
  maxiter?: number;
  M?: LinearOperator;
  callback?: (x: number[]) => void;
}
function system(a: LinearOperator, b: Vector) {
  const n = a.shape[0];
  same(n, a.shape[1], "Expected a square operator");
  same(n, b.length);
  return vector(b, "b");
}
export function cg(
  a: LinearOperator,
  b: Vector,
  {
    x0,
    rtol = 1e-5,
    atol = 0,
    maxiter = 10 * b.length,
    M,
    callback,
  }: IterativeOptions = {},
): [x: number[], info: number] {
  const target = system(a, b),
    n = target.length,
    x = x0 ? checkedOutput(x0, n) : zeros(n);
  if (M) system(M, target);
  check(finite(rtol) >= 0 && finite(atol) >= 0, "Invalid residual tolerances");
  count(maxiter, "maxiter");
  const tolerance = Math.max(atol, rtol * norm2(target));
  const ax = checkedOutput(a.matvec(x.slice()), n);
  const r = target.map((v, i) => v - ax[i]);
  if (norm2(r) <= tolerance) return [x, 0];
  const p = zeros(n);
  let last = 1;
  for (let k = 0; k < maxiter; k++) {
    const z = M ? checkedOutput(M.matvec(r.slice()), n) : r;
    const rho = dot(r, z);
    for (let i = 0; i < n; i++) p[i] = z[i] + (rho / last) * p[i];
    const ap = checkedOutput(a.matvec(p.slice()), n),
      den = dot(p, ap);
    if (!(den > 0 && rho > 0)) return [x, -1];
    const step = rho / den;
    for (let i = 0; i < n; i++) {
      x[i] += step * p[i];
      r[i] -= step * ap[i];
    }
    callback?.(x.slice());
    if (norm2(r) <= tolerance) return [x, 0];
    last = rho;
  }
  return [x, maxiter];
}
/** Sparse Gaussian elimination with partial pivoting and a live column index. */
export function spsolve(a: CSRMatrix, b: Vector) {
  const rhs = system(a, b),
    n = rhs.length;
  const rows = range(n).map(() => new Map<number, number>()),
    cols = range(n).map(() => new Set<number>());
  for (const [i, j, v] of a.entries()) {
    rows[i].set(j, v);
    cols[j].add(i);
  }
  const pivots: number[] = [];
  for (let j = 0; j < n; j++) {
    let p = -1,
      best = 0;
    for (const i of cols[j]) {
      const v = Math.abs(rows[i].get(j)!);
      if (v > best) {
        best = v;
        p = i;
      }
    }
    if (p < 0) throw new LinAlgError("Singular sparse matrix");
    pivots.push(p);
    const row = rows[p],
      pivot = row.get(j)!;
    for (const k of row.keys()) cols[k].delete(p);
    for (const i of cols[j]) {
      const factor = rows[i].get(j)! / pivot;
      rows[i].delete(j);
      rhs[i] -= rhs[p] * factor;
      for (const [k, v] of row)
        if (k !== j) {
          const value = (rows[i].get(k) ?? 0) - factor * v;
          if (value === 0) {
            rows[i].delete(k);
            cols[k].delete(i);
          } else {
            rows[i].set(k, value);
            cols[k].add(i);
          }
        }
    }
    cols[j].clear();
  }
  const x = zeros(n);
  for (let j = n - 1; j >= 0; j--) {
    const i = pivots[j];
    let value = rhs[i];
    for (const [k, v] of rows[i]) if (k !== j) value -= v * x[k];
    x[j] = value / rows[i].get(j)!;
  }
  return x;
}
export function norm(a: CSRMatrix) {
  return norm2(a.data);
}
