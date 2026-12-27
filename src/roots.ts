import { check, count, finite, positive, type ScalarFunction } from "./core.js";
export interface RootOptions {
  xtol?: number;
  rtol?: number;
  maxiter?: number;
}
export interface RootResult {
  root: number;
  converged: boolean;
  iterations: number;
  function_calls: number;
  flag: string;
  method: string;
}
export interface ScalarRootOptions extends RootOptions {
  method?: "brentq" | "bisect" | "newton" | "secant";
  bracket?: readonly [number, number];
  x0?: number;
  x1?: number;
  fprime?: ScalarFunction;
}
export function root_scalar(
  fn: ScalarFunction,
  options: ScalarRootOptions = {},
): RootResult {
  const {
    bracket,
    x0,
    x1,
    fprime,
    method = bracket ? "brentq" : fprime ? "newton" : "secant",
    xtol = 2e-12,
    rtol = 4 * Number.EPSILON,
    maxiter = 100,
  } = options;
  positive(xtol, "xtol");
  check(finite(rtol) >= 0, "rtol must be nonnegative");
  count(maxiter, "maxiter", 0);
  let function_calls = 0;
  const f = (x: number) => {
    function_calls++;
    return finite(fn(x), "f(x)");
  };
  const result = (root: number, iterations: number, flag = "converged") => ({
    root,
    iterations,
    flag,
    converged: flag === "converged",
    function_calls,
    method,
  });
  if (method === "newton" || method === "secant") {
    check(x0 !== undefined, "An initial guess x0 is required");
    let a = finite(x0),
      fa = f(a);
    if (fa === 0) return result(a, 0);
    let b = a,
      fb = fa;
    if (method === "secant") {
      b =
        x1 === undefined
          ? a + (a >= 0 ? 1 : -1) * 1e-4 * (1 + Math.abs(a))
          : finite(x1);
      check(a !== b, "Secant points must differ");
      fb = f(b);
      if (fb === 0) return result(b, 0);
    }
    for (let i = 1; i <= maxiter; i++) {
      let step: number;
      if (method === "newton") {
        check(fprime, "Newton iteration requires fprime");
        function_calls++;
        const derivative = finite(fprime(b), "fprime(x)");
        if (!derivative) return result(b, i, "zero derivative");
        step = fb / derivative;
      } else {
        if (fb === fa) return result(b, i, "zero secant slope");
        step = (fb / (fb - fa)) * (b - a);
      }
      a = b;
      fa = fb;
      b = finite(b - step, "iterate");
      if (Math.abs(step) <= xtol + rtol * Math.abs(b)) return result(b, i);
      fb = f(b);
      if (fb === 0) return result(b, i);
    }
    return result(b, maxiter, "iteration limit");
  }
  check(method === "bisect" || method === "brentq", "Unknown root solver");
  check(bracket?.length === 2, "A two-point bracket is required");
  let a = finite(bracket[0]),
    b = finite(bracket[1]),
    fa = f(a),
    fb = f(b);
  if (fa === 0) return result(a, 0);
  if (fb === 0) return result(b, 0);
  check(fa < 0 !== fb < 0, "Function values must have opposite signs");
  let c = a,
    fc = fa,
    d = b - a,
    e = d;
  for (let i = 1; i <= maxiter; i++) {
    if (fb < 0 === fc < 0) {
      c = a;
      fc = fa;
      d = e = b - a;
    }
    if (Math.abs(fc) < Math.abs(fb)) {
      a = b;
      b = c;
      c = a;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    const tol = (xtol + rtol * Math.abs(b)) / 2,
      mid = c / 2 - b / 2;
    if (fb === 0 || Math.abs(mid) <= tol) return result(b, i - 1);
    if (
      method === "brentq" &&
      Math.abs(e) >= tol &&
      Math.abs(fa) > Math.abs(fb)
    ) {
      const s = fb / fa;
      let p: number, q: number;
      if (a === c) {
        p = 2 * mid * s;
        q = 1 - s;
      } else {
        const u = fa / fc,
          r = fb / fc;
        p = s * (2 * mid * u * (u - r) - (b - a) * (r - 1));
        q = (u - 1) * (r - 1) * (s - 1);
      }
      if (p > 0) q = -q;
      else p = -p;
      if (2 * p < Math.min(3 * mid * q - Math.abs(tol * q), Math.abs(e * q))) {
        e = d;
        d = p / q;
      } else d = e = mid;
    } else d = e = mid;
    a = b;
    fa = fb;
    b += Math.abs(d) > tol ? d : Math.sign(mid) * tol;
    fb = f(b);
    if (fb === 0) return result(b, i);
  }
  return result(b, maxiter, "iteration limit");
}
function unwrap(result: RootResult) {
  if (!result.converged)
    throw new Error(result.method + " failed: " + result.flag);
  return result.root;
}
export function brentq(
  f: ScalarFunction,
  a: number,
  b: number,
  options: RootOptions = {},
) {
  return unwrap(
    root_scalar(f, { ...options, method: "brentq", bracket: [a, b] }),
  );
}
export function bisect(
  f: ScalarFunction,
  a: number,
  b: number,
  options: RootOptions = {},
) {
  return unwrap(
    root_scalar(f, { ...options, method: "bisect", bracket: [a, b] }),
  );
}
export function newton(
  f: ScalarFunction,
  x0: number,
  options: RootOptions & { fprime?: ScalarFunction; x1?: number } = {},
) {
  return unwrap(
    root_scalar(f, {
      ...options,
      method: options.fprime ? "newton" : "secant",
      x0,
    }),
  );
}
