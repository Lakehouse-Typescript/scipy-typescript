import {
  check,
  count,
  finite,
  grid,
  matrix,
  range,
  same,
  vector,
  zeros,
  type Matrix,
  type Vector,
} from "./core.js";
export * as linalg from "./sparse/sparse-linalg.js";
export * as csgraph from "./sparse/csgraph.js";
export type Shape = readonly [number, number];
type Entry = readonly [row: number, column: number, value: number];
function dimension(shape: Shape) {
  count(shape[0], "rows", 0);
  count(shape[1], "columns", 0);
}
function index(i: number, n: number) {
  check(Number.isSafeInteger(i) && i >= 0 && i < n, "Index out of bounds");
  return i;
}
function* denseEntries(a: number[][]): Iterable<Entry> {
  for (let i = 0; i < a.length; i++)
    for (let j = 0; j < a[0].length; j++)
      if (a[i][j] !== 0) yield [i, j, a[i][j]];
}
/** Canonical row storage. Duplicate entries add and explicit zeros are removed. */
export class CSRMatrix {
  readonly shape: Shape;
  readonly data: readonly number[];
  readonly indices: readonly number[];
  readonly indptr: readonly number[];
  constructor(shape: Shape, entries: Iterable<Entry>) {
    dimension(shape);
    const [m, n] = shape;
    this.shape = [m, n];
    const rows = new Map<number, Map<number, number>>();
    for (const [i, j, v] of entries) {
      index(i, m);
      index(j, n);
      finite(v);
      if (!v) continue;
      let row = rows.get(i);
      if (!row) {
        row = new Map();
        rows.set(i, row);
      }
      row.set(j, finite((row.get(j) ?? 0) + v));
    }
    const data: number[] = [],
      indices: number[] = [],
      indptr = [0];
    for (let i = 0; i < m; i++) {
      const row = rows.get(i);
      if (row)
        for (const [j, v] of Array.from(row).sort((a, b) => a[0] - b[0]))
          if (v) {
            indices.push(j);
            data.push(v);
          }
      indptr.push(data.length);
    }
    this.data = data;
    this.indices = indices;
    this.indptr = indptr;
  }
  static fromDense(input: Matrix) {
    const a = matrix(input);
    return new CSRMatrix([a.length, a[0].length], denseEntries(a));
  }
  static fromCOO(data: Vector, rows: Vector, columns: Vector, shape: Shape) {
    same(data.length, rows.length);
    same(data.length, columns.length);
    return new CSRMatrix(
      shape,
      Array.from(data, (v, k): Entry => [rows[k], columns[k], v]),
    );
  }
  get nnz() {
    return this.data.length;
  }
  get T() {
    return this.transpose();
  }
  get(i: number, j: number) {
    index(i, this.shape[0]);
    index(j, this.shape[1]);
    let lo = this.indptr[i],
      hi = this.indptr[i + 1];
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (this.indices[mid] < j) lo = mid + 1;
      else hi = mid;
    }
    return lo < this.indptr[i + 1] && this.indices[lo] === j
      ? this.data[lo]
      : 0;
  }
  *entries(): IterableIterator<Entry> {
    for (let i = 0; i < this.shape[0]; i++)
      for (let k = this.indptr[i]; k < this.indptr[i + 1]; k++)
        yield [i, this.indices[k], this.data[k]];
  }
  toarray() {
    const a = grid(...this.shape);
    for (const [i, j, v] of this.entries()) a[i][j] = v;
    return a;
  }
  transpose() {
    return new CSRMatrix(
      [this.shape[1], this.shape[0]],
      Array.from(this.entries(), ([i, j, v]): Entry => [j, i, v]),
    );
  }
  diagonal(k = 0) {
    count(Math.abs(k), "offset", 0);
    const r = Math.max(0, -k),
      c = Math.max(0, k);
    return range(
      Math.max(0, Math.min(this.shape[0] - r, this.shape[1] - c)),
    ).map((i) => this.get(i + r, i + c));
  }
  matvec(x: Vector) {
    same(x.length, this.shape[1]);
    const v = vector(x, "x", 0),
      out = zeros(this.shape[0]);
    for (let i = 0; i < out.length; i++)
      for (let k = this.indptr[i]; k < this.indptr[i + 1]; k++)
        out[i] += this.data[k] * v[this.indices[k]];
    return out;
  }
  dot(x: Vector): number[];
  dot(x: CSRMatrix): CSRMatrix;
  dot(x: Vector | CSRMatrix) {
    if (!(x instanceof CSRMatrix)) return this.matvec(x);
    same(this.shape[1], x.shape[0]);
    const entries: Entry[] = [];
    for (let i = 0; i < this.shape[0]; i++) {
      const row = new Map<number, number>();
      for (let k = this.indptr[i]; k < this.indptr[i + 1]; k++) {
        const r = this.indices[k];
        for (let h = x.indptr[r]; h < x.indptr[r + 1]; h++) {
          const j = x.indices[h];
          row.set(j, (row.get(j) ?? 0) + this.data[k] * x.data[h]);
        }
      }
      for (const [j, v] of row) if (v) entries.push([i, j, v]);
    }
    return new CSRMatrix([this.shape[0], x.shape[1]], entries);
  }
  add(b: CSRMatrix) {
    same(this.shape[0], b.shape[0]);
    same(this.shape[1], b.shape[1]);
    return new CSRMatrix(this.shape, [...this.entries(), ...b.entries()]);
  }
  multiply(scale: number) {
    finite(scale);
    return new CSRMatrix(
      this.shape,
      Array.from(this.entries(), ([i, j, v]): Entry => [i, j, v * scale]),
    );
  }
}
export function csr_matrix(input: Matrix | CSRMatrix) {
  return input instanceof CSRMatrix ? input : CSRMatrix.fromDense(input);
}
export const csr_array = csr_matrix;
export function coo_matrix(
  data: Vector,
  rows: Vector,
  columns: Vector,
  shape: Shape,
) {
  return CSRMatrix.fromCOO(data, rows, columns, shape);
}
export function issparse(x: unknown): x is CSRMatrix {
  return x instanceof CSRMatrix;
}
export function eye(m: number, n = m, k = 0) {
  dimension([m, n]);
  count(Math.abs(k), "offset", 0);
  const entries: Entry[] = [];
  for (let i = Math.max(0, -k); i < Math.min(m, n - k); i++)
    entries.push([i, i + k, 1]);
  return new CSRMatrix([m, n], entries);
}
export function identity(n: number) {
  return eye(n);
}
export function diags(
  diagonals: Vector | Matrix,
  offsets: number | Vector = 0,
  shape?: Shape,
) {
  const ds =
    typeof diagonals[0] === "number"
      ? [diagonals as Vector]
      : (diagonals as Matrix);
  const keys = typeof offsets === "number" ? [offsets] : vector(offsets);
  same(keys.length, ds.length);
  check(
    keys.length > 0 && new Set(keys).size === keys.length,
    "Expected distinct diagonal offsets",
  );
  const size = ds[0].length + Math.abs(keys[0]),
    [m, n] = shape ?? [size, size];
  dimension([m, n]);
  const entries: Entry[] = [];
  keys.forEach((k, i) => {
    count(Math.abs(k), "offset", 0);
    const r = Math.max(0, -k),
      c = Math.max(0, k),
      length = Math.min(m - r, n - c),
      d = ds[i];
    check(
      length >= 0 && (d.length === 1 || d.length >= length),
      "Diagonal has incompatible length",
    );
    for (let j = 0; j < length; j++)
      entries.push([r + j, c + j, d.length === 1 ? d[0] : d[j]]);
  });
  return new CSRMatrix([m, n], entries);
}
export function kron(a: CSRMatrix, b: CSRMatrix) {
  const entries: Entry[] = [];
  for (const [i, j, v] of a.entries())
    for (const [r, c, w] of b.entries())
      entries.push([i * b.shape[0] + r, j * b.shape[1] + c, v * w]);
  return new CSRMatrix(
    [a.shape[0] * b.shape[0], a.shape[1] * b.shape[1]],
    entries,
  );
}
