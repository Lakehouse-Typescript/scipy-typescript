import { check, euclideanNorm, sum, type Vector } from "../core.js";

export function chebyshevNorm(a: Vector, b: Vector) {
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    max = Math.max(max, Math.abs(a[i] - b[i]));
  }
  return max;
}

// All rows in one scan have already been validated and share a dimension.
export function minkowskiMetric(p: number) {
  check(p > 0, "Minkowski order must be positive");
  if (p === 2) {
    return euclideanNorm;
  }
  if (p === Infinity) {
    return chebyshevNorm;
  }
  let terms: Float64Array;
  return (a: Vector, b: Vector) => {
    terms ??= new Float64Array(a.length);
    let scale = 0;
    for (let i = 0; i < a.length; i++) {
      terms[i] = Math.abs(a[i] - b[i]);
      scale = Math.max(scale, terms[i]);
    }
    if (scale === 0 || scale === Infinity) {
      return scale;
    }
    // Scaling can round an exact Manhattan distance across a radius bound.
    if (p === 1) {
      return sum(terms);
    }
    for (let i = 0; i < a.length; i++) {
      terms[i] = (terms[i] / scale) ** p;
    }
    return scale * sum(terms) ** (1 / p);
  };
}
