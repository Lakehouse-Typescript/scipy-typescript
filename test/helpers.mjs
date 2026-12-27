import assert from "node:assert/strict";
export function close(actual, expected, tol = 1e-11) {
  if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual), "Expected array");
    assert.equal(actual.length, expected.length);
    expected.forEach((v, i) => close(actual[i], v, tol));
  } else if (typeof expected === "object") {
    for (const [k, v] of Object.entries(expected)) close(actual[k], v, tol);
  } else {
    assert.ok(
      actual === expected ||
        (Number.isFinite(actual) &&
          Math.abs(actual - expected) <= tol * (1 + Math.abs(expected))),
      actual + " != " + expected,
    );
  }
}
export const range = (n) => Array.from({ length: n }, (_, i) => i);
export const transpose = (a) => a[0].map((_, i) => a.map((r) => r[i]));
export const eye = (n) => range(n).map((i) => range(n).map((j) => +(i === j)));
