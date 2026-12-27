import {
  check,
  count,
  finite,
  grid,
  matrix,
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
export function asMatrix(input: Matrix | ArrayView): number[][] {
  if (!("shape" in input)) return matrix(input);
  check(input.shape.length === 2, "Expected a two-dimensional array");
  return grid(
    count(input.shape[0], "rows"),
    count(input.shape[1], "columns"),
    (i, j) => finite(input.get(i, j)),
  );
}
