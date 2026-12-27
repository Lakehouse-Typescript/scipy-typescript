import { check, count, finite, grid, matrix, type Matrix } from "./core.js";
import { CSRMatrix } from "./sparse.js";
type Storage = "coordinate" | "array";
type Field = "real" | "integer" | "pattern";
type Symmetry = "general" | "symmetric" | "skew-symmetric";
type Info = [
  rows: number,
  cols: number,
  entries: number,
  format: Storage,
  field: Field,
  symmetry: Symmetry,
];
function header(source: string): { info: Info; lines: string[] } {
  const lines = source
    .trim()
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(
      (s) =>
        s &&
        (!s.startsWith("%") || s.toLowerCase().startsWith("%%matrixmarket")),
    );
  const [banner, object, storage, field, symmetry, ...extra] = (
    lines.shift() ?? ""
  )
    .toLowerCase()
    .split(/\s+/);
  check(
    banner === "%%matrixmarket" && object === "matrix" && !extra.length,
    "Invalid Matrix Market header",
  );
  check(
    storage === "coordinate" || storage === "array",
    "Unsupported storage format",
  );
  check(
    field === "real" ||
      field === "integer" ||
      (field === "pattern" && storage === "coordinate"),
    "Unsupported numeric field",
  );
  check(
    symmetry === "general" ||
      symmetry === "symmetric" ||
      symmetry === "skew-symmetric",
    "Unsupported symmetry",
  );
  const dims = (lines.shift() ?? "").split(/\s+/).map(Number);
  check(
    dims.length === (storage === "array" ? 2 : 3),
    "Invalid dimension line",
  );
  const [m, n, k = m * n] = dims;
  count(m, "rows", 0);
  count(n, "columns", 0);
  count(k, "entries", 0);
  check(m === n || symmetry === "general", "Symmetric matrices must be square");
  return { info: [m, n, k, storage, field, symmetry], lines };
}
export function mminfo(source: string): Info {
  return header(source).info;
}
export function mmread(source: string): number[][] | CSRMatrix {
  const {
    info: [m, n, k, storage, field, symmetry],
    lines,
  } = header(source);
  const mirror = symmetry === "skew-symmetric" ? -1 : 1;
  function parse(s: string) {
    const v = finite(Number(s.replace(/[dD]/, "e")), "entry");
    check(
      field !== "integer" || Number.isSafeInteger(v),
      "Expected a safe integer",
    );
    return v;
  }
  if (storage === "coordinate") {
    check(lines.length === k, "Coordinate count differs from header");
    const entries: [number, number, number][] = [];
    for (const line of lines) {
      const parts = line.split(/\s+/);
      check(
        parts.length === (field === "pattern" ? 2 : 3),
        "Invalid coordinate entry",
      );
      const i = Number(parts[0]) - 1,
        j = Number(parts[1]) - 1,
        v = field === "pattern" ? 1 : parse(parts[2]);
      check(
        symmetry === "general" || i > j || (i === j && mirror === 1),
        "Expected lower triangular entries",
      );
      entries.push([i, j, v]);
      if (symmetry !== "general" && i !== j) entries.push([j, i, mirror * v]);
    }
    return new CSRMatrix([m, n], entries);
  }
  const values = lines.flatMap((line) => line.split(/\s+/));
  const expected = symmetry === "general" ? m * n : (m * (m + mirror)) / 2;
  check(values.length === expected, "Array size differs from header");
  const a = grid(m, n);
  let pos = 0;
  for (let j = 0; j < n; j++)
    for (let i = symmetry === "general" ? 0 : j + +(mirror < 0); i < m; i++) {
      const v = parse(values[pos++]);
      a[i][j] = v;
      if (symmetry !== "general" && i !== j) a[j][i] = mirror * v;
    }
  return a;
}
/** Serialize Matrix Market text. Dense arrays use column-major order on disk. */
export function mmwrite(input: Matrix | CSRMatrix) {
  const lines: string[] = [];
  if (input instanceof CSRMatrix) {
    lines.push(
      "%%MatrixMarket matrix coordinate real general",
      input.shape.join(" ") + " " + input.nnz,
    );
    for (const [i, j, v] of input.entries())
      lines.push([i + 1, j + 1, v].join(" "));
  } else {
    const a = matrix(input);
    lines.push(
      "%%MatrixMarket matrix array real general",
      a.length + " " + a[0].length,
    );
    for (let j = 0; j < a[0].length; j++)
      for (const row of a) lines.push(String(row[j]));
  }
  return lines.join("\n") + "\n";
}
