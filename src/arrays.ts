import {
  check,
  count,
  finite,
  same,
  vector,
  type Matrix,
  type Vector,
} from "./core.js";

/** Structural interface for strided views, including numpy-typescript NDArray. */
export interface ArrayView {
  readonly shape: readonly number[];
  get(...indices: number[]): number;
}
export function asVector(input: Vector | ArrayView): number[] {
  if (!("shape" in input)) return vector(input, "input", 0);
  check(input.shape.length === 1, "Expected a one-dimensional array");
  const length = count(input.shape[0], "length", 0);
  return Array.from({ length }, (_, i) => finite(input.get(i)));
}
/** Row and column strides and the offset count elements of data. */
export interface MatrixBuffer {
  readonly shape: readonly number[];
  readonly data:
    | Float32Array
    | Float64Array
    | Int8Array
    | Uint8Array
    | Int16Array
    | Uint16Array
    | Int32Array
    | Uint32Array;
  readonly strides?: readonly number[];
  readonly offset?: number;
}
export type MatrixInput = Matrix | ArrayView | MatrixBuffer;

// Each read owns its row, allowing angular distances to normalize in place.
export function matrixRows(
  input: MatrixInput,
  options: { allowEmpty?: boolean; value?: (x: number) => number } = {},
) {
  const min = options.allowEmpty ? 0 : 1;
  const value = options.value ?? finite;
  check(input !== null && typeof input === "object", "Expected a matrix");
  if (!("shape" in input)) {
    check(
      Array.isArray(input) && input.length,
      "matrix must have at least one row",
    );
    const columns = count(input[0]?.length, "columns", min);
    return {
      rows: input.length,
      columns,
      read(i: number) {
        const source = input[i];
        same(source?.length, columns, "matrix must be rectangular");
        const row = new Array<number>(columns);
        for (let j = 0; j < columns; j++) row[j] = value(source[j]);
        return row;
      },
    };
  }
  const { shape } = input;
  check(
    Array.isArray(shape) && shape.length === 2,
    "Expected a two-dimensional array",
  );
  const rows = count(shape[0], "rows", min);
  const columns = count(shape[1], "columns", min);
  if ("get" in input) {
    check(typeof input.get === "function", "Expected a coordinate reader");
    return {
      rows,
      columns,
      read(i: number) {
        const row = new Array<number>(columns);
        for (let j = 0; j < columns; j++) row[j] = value(input.get(i, j));
        return row;
      },
    };
  }
  const { data, strides = [columns, 1], offset = 0 } = input;
  check(
    ArrayBuffer.isView(data) && typeof data.length === "number",
    "Expected a numeric typed array",
  );
  check(
    Array.isArray(strides) &&
      strides.length === 2 &&
      Number.isSafeInteger(strides[0]) &&
      Number.isSafeInteger(strides[1]),
    "Expected two integer strides",
  );
  count(offset, "offset", 0);
  const [step, lane] = strides;
  const empty = rows === 0 || columns === 0;
  const lastRow = empty ? 0 : (rows - 1) * step;
  const lastColumn = empty ? 0 : (columns - 1) * lane;
  check(
    Number.isSafeInteger(lastRow) &&
      Number.isSafeInteger(lastColumn) &&
      offset + Math.min(0, lastRow) + Math.min(0, lastColumn) >= 0 &&
      offset + Math.max(0, lastRow) + Math.max(0, lastColumn) <=
        data.length - (empty ? 0 : 1),
    "Matrix view exceeds its storage",
  );
  return {
    rows,
    columns,
    read(i: number) {
      const row = new Array<number>(columns);
      for (let j = 0, k = offset + i * step; j < columns; j++, k += lane)
        row[j] = value(data[k]);
      return row;
    },
  };
}

export function asMatrix(input: MatrixInput): number[][] {
  const view = matrixRows(input);
  const result = new Array<number[]>(view.rows);
  for (let i = 0; i < view.rows; i++) result[i] = view.read(i);
  return result;
}
