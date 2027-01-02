import { check, count, sum, vector, type Vector } from "./core.js";

const logSqrt2Pi = 0.5 * Math.log(2 * Math.PI);
const tiny = 1e-300;
function sinpi(x: number) {
  return Math.sin(Math.PI * (x - Math.round(x))) * (Math.round(x) % 2 ? -1 : 1);
}
function correction(x: number) {
  const t = 1 / (x * x);
  return (
    (1 / 12 +
      t *
        (-1 / 360 +
          t *
            (1 / 1260 +
              t *
                (-1 / 1680 +
                  t * (1 / 1188 + t * (-691 / 360360 + t / 156)))))) /
    x
  );
}
/** Natural log of the absolute gamma function for real inputs. */
export function gammaln(x: number): number {
  if (!Number.isFinite(x)) return x;
  if (x <= 0 && Number.isInteger(x)) return Infinity;
  if (x < 0.5)
    return Math.log(Math.PI) - Math.log(Math.abs(sinpi(x))) - gammaln(1 - x);
  if (x === 1 || x === 2) return 0;
  let shift = 0;
  while (x < 10) {
    shift += Math.log(x);
    x++;
  }
  return (x - 0.5) * Math.log(x) - x + logSqrt2Pi + correction(x) - shift;
}
export function gammasgn(x: number) {
  if (x === 0) return Math.sign(1 / x);
  if (x > 0) return 1;
  return Number.isInteger(x) ? NaN : Math.sign(sinpi(x));
}
export function gamma(x: number) {
  if (x > 0 && Number.isInteger(x) && x <= 171) {
    let result = 1;
    for (let i = 2; i < x; i++) result *= i;
    return result;
  }
  return gammasgn(x) * Math.exp(gammaln(x));
}
export function rgamma(x: number) {
  return x <= 0 && Number.isInteger(x)
    ? 0
    : gammasgn(x) * Math.exp(-gammaln(x));
}
export function digamma(x: number): number {
  if (x === 0) return -1 / x;
  if (x < 0)
    return Number.isInteger(x)
      ? NaN
      : digamma(1 - x) - Math.PI / Math.tan(Math.PI * (x - Math.round(x)));
  let r = 0;
  while (x < 12) {
    r -= 1 / x;
    x++;
  }
  const t = 1 / (x * x);
  return (
    r +
    Math.log(x) -
    0.5 / x -
    t *
      (1 / 12 -
        t *
          (1 / 120 -
            t * (1 / 252 - t * (1 / 240 - t * (1 / 132 - (t * 691) / 32760)))))
  );
}
export const psi = digamma;
export function betaln(a: number, b: number): number {
  if (!(a > 0 && b > 0)) return NaN;
  if (a > b) return betaln(b, a);
  if (b < 10) return gammaln(a) + gammaln(b) - gammaln(a + b);
  // Cancel common Stirling terms before taking differences for unequal shapes.
  const logRatio = Math.log1p(a / b);
  const rest = -(b - 0.5) * logRatio + correction(b) - correction(a + b);
  if (a < 10) return gammaln(a) + a - a * (Math.log(b) + logRatio) + rest;
  return (
    logSqrt2Pi -
    0.5 * Math.log(a) +
    a * (Math.log(a / b) - logRatio) +
    correction(a) +
    rest
  );
}
export function beta(a: number, b: number) {
  return Math.exp(betaln(a, b));
}
function guard(x: number) {
  return Math.abs(x) < tiny ? (x < 0 ? -tiny : tiny) : x;
}
function gammaFraction(a: number, x: number) {
  let b = x + 1 - a,
    c = 1 / tiny,
    d = 1 / guard(b),
    h = d;
  for (let i = 1; i <= 100000; i++) {
    const an = i * (a - i);
    b += 2;
    d = 1 / guard(b + an * d);
    c = guard(b + an / c);
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < 4 * Number.EPSILON) return h;
  }
  return NaN;
}
// Expansion of log Gamma(1+a) about zero. Direct subtraction loses tiny upper tails.
function logGamma1p(a: number) {
  if (a > 0.1) return gammaln(1 + a);
  const zeta = [
    1.6449340668482264, 1.2020569031595943, 1.0823232337111381,
    1.03692775514337, 1.0173430619844491, 1.008349277381923, 1.0040773561979444,
    1.0020083928260822, 1.000994575127818, 1.0004941886041194,
    1.000246086553308, 1.0001227133475785, 1.0000612481350587,
    1.000030588236307, 1.0000152822594086, 1.0000076371976379,
    1.000003817293265,
  ];
  let poly = 0;
  for (let i = zeta.length - 1; i >= 0; i--)
    poly = zeta[i] / (i + 2) - a * poly;
  return a * (-0.5772156649015329 + a * poly);
}
function regularGamma(a: number, x: number, upper: boolean) {
  if (!(a > 0 && x >= 0)) return NaN;
  if (x === Infinity) return +!upper;
  if (!x) return +upper;
  if (a <= 0.1 && x <= 1 && upper) {
    let term = 1,
      series = 0;
    for (let j = 1; j <= 40; j++) {
      term *= -x / j;
      series += term / (a + j);
      if (Math.abs(term) < Number.EPSILON * Math.abs(series)) break;
    }
    const log = a * Math.log(x) - logGamma1p(a);
    return -Math.expm1(log) - Math.exp(log) * a * series;
  }
  const delta = (x - a) / a;
  const logScale =
    a >= 10 && Math.abs(delta) < 0.5
      ? a * (Math.log1p(delta) - delta) +
        0.5 * Math.log(a) -
        logSqrt2Pi -
        correction(a)
      : a * Math.log(x) - x - gammaln(a);
  if (x < a + 1) {
    let term = 1,
      total = term;
    for (let i = 1; i <= 100000; i++) {
      term *= x / (a + i);
      total += term;
      if (term <= total * Number.EPSILON) {
        const logP = logScale + Math.log(total) - Math.log(a);
        return upper
          ? Math.max(0, -Math.expm1(logP))
          : Math.min(1, Math.exp(logP));
      }
    }
    return NaN;
  }
  const q = Math.exp(logScale + Math.log(gammaFraction(a, x)));
  return upper ? q : 1 - q;
}
export function gammainc(a: number, x: number) {
  return regularGamma(a, x, false);
}
export function gammaincc(a: number, x: number) {
  return regularGamma(a, x, true);
}
function betaFraction(a: number, b: number, x: number) {
  let c = 1,
    d = 1 / guard(1 - ((a + b) * x) / (a + 1)),
    h = d;
  for (let i = 1; i <= 10000; i++) {
    const k = a + 2 * i;
    for (const coeff of [
      (i * (b - i) * x) / ((k - 1) * k),
      (-(a + i) * (a + b + i) * x) / (k * (k + 1)),
    ]) {
      d = 1 / guard(1 + coeff * d);
      c = guard(1 + coeff / c);
      h *= d * c;
    }
    if (Math.abs(d * c - 1) < 8 * Number.EPSILON) return h;
  }
  return NaN;
}
// With a small first shape the lower tail can round to one. Expand the
// incomplete beta integral and retain its logarithm for the complement.
function smallShapeLogBetaCDF(a: number, b: number, x: number) {
  let term = 1,
    series = 0;
  for (let j = 1; j < 128; j++) {
    term *= ((j - b) * x) / j;
    const add = term / (a + j);
    series += add;
    if (Math.abs(add) <= Number.EPSILON * Math.abs(series)) break;
  }
  // Integrating psi over the short interval avoids subtracting two log-gammas.
  const start = b < 1 ? b + 1 : b,
    mid = start + a / 2,
    d = (a * Math.sqrt(3 / 5)) / 2;
  const increment =
    a *
      ((5 / 18) * (digamma(mid - d) + digamma(mid + d)) +
        (4 / 9) * digamma(mid)) -
    (b < 1 ? Math.log1p(a / b) : 0);
  return a * Math.log(x) + Math.log1p(a * series) - logGamma1p(a) + increment;
}
function regularBeta(a: number, b: number, x: number, upper: boolean) {
  if (!(a > 0 && b > 0 && x >= 0 && x <= 1)) return NaN;
  if (x === 0 || x === 1) return upper ? 1 - x : x;
  if (x === 0.5 && a === b) return 0.5;
  const flip = x > (a + 1) / (a + b + 2);
  const u = flip ? b : a,
    v = flip ? a : b,
    t = flip ? 1 - x : x;
  const logP =
    u <= 0.01
      ? smallShapeLogBetaCDF(u, v, t)
      : a * Math.log(x) +
        b * Math.log1p(-x) -
        betaln(a, b) +
        Math.log(betaFraction(u, v, t) / u);
  return flip === upper
    ? Math.min(1, Math.exp(logP))
    : Math.max(0, -Math.expm1(logP));
}
export function betainc(a: number, b: number, x: number) {
  return regularBeta(a, b, x, false);
}
export function betaincc(a: number, b: number, x: number) {
  return regularBeta(a, b, x, true);
}
export function erf(x: number) {
  if (Math.abs(x) < 1e-8) return (2 * x) / Math.sqrt(Math.PI);
  return Math.sign(x) * gammainc(0.5, x * x);
}
export function erfc(x: number): number {
  return x < 0 ? 2 - erfc(-x) : gammaincc(0.5, x * x);
}
export function erfcx(x: number) {
  if (x < 1.5) return Math.exp(x * x) * erfc(x);
  if (x > 1e50) return 1 / (Math.sqrt(Math.PI) * x);
  return (x * gammaFraction(0.5, x * x)) / Math.sqrt(Math.PI);
}
export function ndtr(x: number) {
  return 0.5 * erfc(-x / Math.SQRT2);
}
export function log_ndtr(x: number) {
  if (x >= 0) return Math.log1p(-0.5 * erfc(x / Math.SQRT2));
  return Math.log(0.5 * erfcx(-x / Math.SQRT2)) - (x * x) / 2;
}
/** Invert the lower normal tail in log space, including subnormal probabilities. */
export function ndtri_exp(y: number): number {
  if (!(y <= 0)) return NaN;
  if (y === -Infinity) return -Infinity;
  if (y === 0) return Infinity;
  if (y > -Math.LN2) return -ndtri_exp(Math.log(-Math.expm1(y)));
  if (y === -Math.LN2) return 0;
  let x = -Math.SQRT2 * Math.sqrt(-y);
  if (x < -1e9) return x;
  for (let i = 0; i < 12; i++) {
    const step =
      (log_ndtr(x) - y) * erfcx(-x / Math.SQRT2) * Math.sqrt(Math.PI / 2);
    x -= step;
    if (Math.abs(step) <= Number.EPSILON * Math.max(1, -x)) break;
  }
  return x;
}
export function ndtri(p: number) {
  return p > 0.5 ? -ndtri_exp(Math.log1p(-p)) : ndtri_exp(Math.log(p));
}
export function erfinv(x: number) {
  if (Math.abs(x) < 1e-7)
    return (Math.sqrt(Math.PI) / 2) * x * (1 + (Math.PI * x * x) / 12);
  return (-Math.sign(x) * ndtri((1 - Math.abs(x)) / 2)) / Math.SQRT2;
}
export function erfcinv(x: number) {
  return -ndtri(x / 2) / Math.SQRT2;
}
export function expit(x: number) {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}
export function logit(p: number) {
  return Math.log(p) - Math.log1p(-p);
}
export function log_expit(x: number) {
  return Math.min(x, 0) - Math.log1p(Math.exp(-Math.abs(x)));
}
export function xlogy(x: number, y: number) {
  return x === 0 && !Number.isNaN(y) ? 0 : x * Math.log(y);
}
export function xlog1py(x: number, y: number) {
  return x === 0 && !Number.isNaN(y) ? 0 : x * Math.log1p(y);
}
export function entr(x: number) {
  return x < 0 ? -Infinity : -xlogy(x, x);
}
export function rel_entr(x: number, y: number) {
  if (Number.isNaN(x) || Number.isNaN(y)) return NaN;
  if (x === 0 && y >= 0) return 0;
  if (x <= 0 || y <= 0) return Infinity;
  return (
    x *
    (Math.abs(x - y) < y / 2
      ? Math.log1p((x - y) / y)
      : Math.log(x) - Math.log(y))
  );
}
export function kl_div(x: number, y: number) {
  return rel_entr(x, y) - x + y;
}
// Keep one maximum out of the compensated sum. Its shifted exponential
// is exactly 1, so log1p can retain contributions smaller than one ulp.
function logTail(x: Vector, m: number) {
  let skipped = false,
    total = 0,
    correction = 0;
  for (let i = 0; i < x.length; i++) {
    const value = x[i];
    if (!skipped && value === m) {
      skipped = true;
      continue;
    }
    const term = Math.exp(value - m);
    const next = total + term;
    correction += total >= term ? total - next + term : term - next + total;
    total = next;
  }
  return Math.log1p(total + correction);
}
export function logsumexp(x: Vector) {
  const a = Array.isArray(x) || ArrayBuffer.isView(x) ? x : Array.from(x);
  let m = -Infinity;
  for (let i = 0; i < a.length; i++) m = Math.max(m, a[i]);
  return Number.isFinite(m) ? m + logTail(a, m) : m;
}
export function softmax(x: Vector) {
  const a = vector(x),
    m = a.reduce((s, v) => Math.max(s, v));
  for (let i = 0; i < a.length; i++) a[i] = Math.exp(a[i] - m);
  const d = sum(a);
  for (let i = 0; i < a.length; i++) a[i] /= d;
  return a;
}
export function log_softmax(x: Vector) {
  const a = vector(x),
    m = a.reduce((s, v) => Math.max(s, v)),
    d = logTail(a, m);
  for (let i = 0; i < a.length; i++) a[i] = a[i] - m - d;
  return a;
}
export function factorial(n: number) {
  return n < 0 ? 0 : gamma(n + 1);
}
export function comb(n: number, k: number) {
  if (n < 0 || k < 0 || k > n) return 0;
  if (!Number.isSafeInteger(k) || !Number.isSafeInteger(n))
    return Math.exp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1));
  let v = 1;
  for (let i = 1; i <= Math.min(k, n - k); i++) {
    v *= (n - i + 1) / i;
    if (!Number.isFinite(v)) break;
  }
  return v <= Number.MAX_SAFE_INTEGER ? Math.round(v) : v;
}
export function perm(n: number, k: number) {
  if (n < 0 || k < 0 || k > n) return 0;
  let v = 1;
  count(k, "k", 0);
  for (let i = 0; i < k; i++) {
    v *= n - i;
    if (!Number.isFinite(v)) break;
  }
  return v;
}
export function multigammaln(a: number, d: number) {
  count(d, "d");
  check(a > (d - 1) / 2, "a must exceed (d-1)/2");
  let v = ((d * (d - 1)) / 4) * Math.log(Math.PI);
  for (let j = 0; j < d; j++) v += gammaln(a - j / 2);
  return v;
}
