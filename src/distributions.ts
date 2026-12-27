import {
  betainc,
  betaincc,
  betaln,
  erfc,
  gammainc,
  gammaincc,
  gammaln,
  log_ndtr,
  ndtr,
  ndtri,
  xlog1py,
  xlogy,
} from "./special.js";

const logScale = 0.5 * Math.log(2 * Math.PI);
function standardized(x: number, loc: number, scale: number) {
  return scale > 0 ? (x - loc) / scale : NaN;
}
export const norm = {
  pdf: (x: number, loc = 0, scale = 1) =>
    Math.exp(-0.5 * standardized(x, loc, scale) ** 2 - logScale) / scale,
  logpdf: (x: number, loc = 0, scale = 1) =>
    -0.5 * standardized(x, loc, scale) ** 2 - logScale - Math.log(scale),
  cdf: (x: number, loc = 0, scale = 1) => ndtr(standardized(x, loc, scale)),
  sf: (x: number, loc = 0, scale = 1) => ndtr(-standardized(x, loc, scale)),
  logcdf: (x: number, loc = 0, scale = 1) =>
    log_ndtr(standardized(x, loc, scale)),
  logsf: (x: number, loc = 0, scale = 1) =>
    log_ndtr(-standardized(x, loc, scale)),
  ppf: (p: number, loc = 0, scale = 1) =>
    scale > 0 ? loc + scale * ndtri(p) : NaN,
  isf: (p: number, loc = 0, scale = 1) =>
    scale > 0 ? loc - scale * ndtri(p) : NaN,
};
function validP(p: number) {
  return p >= 0 && p <= 1;
}
// Search the smaller tail directly so inversion works when 1-p rounds to 1.
function quantile(
  p: number,
  cdf: (x: number) => number,
  sf: (x: number) => number,
  end = Infinity,
  upper = false,
) {
  if (!validP(p)) return NaN;
  if (p === 0 || p === 1) return (p === 1) !== upper ? end : 0;
  if (p > 0.5) {
    p = 1 - p;
    upper = !upper;
  }
  const below = (x: number) => (upper ? sf(x) > p : cdf(x) < p);
  let lo = 0,
    hi = 1;
  if (end === Infinity)
    while (below(hi)) {
      lo = hi;
      hi *= 2;
      if (hi === Infinity) return Infinity;
    }
  for (let i = 0; i < 1100; i++) {
    const mid = lo + (hi - lo) / 2;
    if (mid === lo || mid === hi) break;
    if (below(mid)) lo = mid;
    else hi = mid;
  }
  return lo + (hi - lo) / 2;
}
function tTail(x: number, df: number) {
  if (!(df > 0)) return NaN;
  if (df === Infinity) return 0.5 * erfc(x / Math.SQRT2);
  const y = (x * x) / df;
  if (y > 1e150) {
    const a = df / 2;
    return Math.exp(
      a * (Math.log(df) - 2 * Math.log(x)) -
        Math.log(a) -
        betaln(a, 0.5) -
        Math.LN2,
    );
  }
  if (y < 1) return 0.5 - 0.5 * betainc(0.5, df / 2, y / (1 + y));
  return 0.5 * betainc(df / 2, 0.5, 1 / (1 + y));
}
function tQuantile(p: number, df: number) {
  if (!(df > 0 && validP(p))) return NaN;
  if (p === 0.5) return 0;
  const x = quantile(
    Math.min(p, 1 - p),
    (z) => 1 - tTail(z, df),
    (z) => tTail(z, df),
    Infinity,
    true,
  );
  return p < 0.5 ? -x : x;
}
function tLogPdf(x: number, df: number) {
  if (df === Infinity) return norm.logpdf(x);
  const logRatio =
    Math.abs(x) > 1e154
      ? 2 * Math.log(Math.abs(x)) - Math.log(df)
      : Math.log1p((x * x) / df);
  return -0.5 * Math.log(df) - betaln(df / 2, 0.5) - ((df + 1) / 2) * logRatio;
}
export const t = {
  logpdf: tLogPdf,
  pdf: (x: number, df: number) => Math.exp(tLogPdf(x, df)),
  cdf: (x: number, df: number) => (x < 0 ? tTail(-x, df) : 1 - tTail(x, df)),
  sf: (x: number, df: number) => (x < 0 ? 1 - tTail(-x, df) : tTail(x, df)),
  ppf: tQuantile,
  isf: (p: number, df: number) => -tQuantile(p, df),
};
function gammaLogpdf(x: number, a: number, loc = 0, scale = 1) {
  if (!(a > 0 && scale > 0)) return NaN;
  const z = standardized(x, loc, scale);
  return z < 0 || z === Infinity
    ? -Infinity
    : xlogy(a - 1, z) - z - gammaln(a) - Math.log(scale);
}
function gammaQuantile(p: number, a: number, upper: boolean) {
  if (!(a > 0)) return NaN;
  return quantile(
    p,
    (x) => gammainc(a, x),
    (x) => gammaincc(a, x),
    Infinity,
    upper,
  );
}
export const gamma = {
  logpdf: gammaLogpdf,
  pdf: (x: number, a: number, loc = 0, scale = 1) =>
    Math.exp(gammaLogpdf(x, a, loc, scale)),
  cdf: (x: number, a: number, loc = 0, scale = 1) =>
    gammainc(a, Math.max(0, standardized(x, loc, scale))),
  sf: (x: number, a: number, loc = 0, scale = 1) =>
    gammaincc(a, Math.max(0, standardized(x, loc, scale))),
  ppf: (p: number, a: number, loc = 0, scale = 1) =>
    scale > 0 ? loc + scale * gammaQuantile(p, a, false) : NaN,
  isf: (p: number, a: number, loc = 0, scale = 1) =>
    scale > 0 ? loc + scale * gammaQuantile(p, a, true) : NaN,
};
export const chi2 = {
  logpdf: (x: number, df: number) => gamma.logpdf(x, df / 2, 0, 2),
  pdf: (x: number, df: number) => gamma.pdf(x, df / 2, 0, 2),
  cdf: (x: number, df: number) => gamma.cdf(x, df / 2, 0, 2),
  sf: (x: number, df: number) => gamma.sf(x, df / 2, 0, 2),
  ppf: (p: number, df: number) => 2 * gammaQuantile(p, df / 2, false),
  isf: (p: number, df: number) => 2 * gammaQuantile(p, df / 2, true),
};
function betaLogpdf(x: number, a: number, b: number) {
  if (!(a > 0 && b > 0)) return NaN;
  return x < 0 || x > 1
    ? -Infinity
    : xlogy(a - 1, x) + xlog1py(b - 1, -x) - betaln(a, b);
}
function betaQuantile(p: number, a: number, b: number, upper: boolean) {
  if (!(a > 0 && b > 0)) return NaN;
  return quantile(
    p,
    (x) => betainc(a, b, x),
    (x) => betaincc(a, b, x),
    1,
    upper,
  );
}
export const beta = {
  logpdf: betaLogpdf,
  pdf: (x: number, a: number, b: number) => Math.exp(betaLogpdf(x, a, b)),
  cdf: (x: number, a: number, b: number) =>
    betainc(a, b, Math.max(0, Math.min(x, 1))),
  sf: (x: number, a: number, b: number) =>
    betaincc(a, b, Math.max(0, Math.min(x, 1))),
  ppf: (p: number, a: number, b: number) => betaQuantile(p, a, b, false),
  isf: (p: number, a: number, b: number) => betaQuantile(p, a, b, true),
};
function fTail(x: number, d1: number, d2: number, upper: boolean) {
  const z = Math.max(0, x) * (d1 / d2);
  if (z > 1) return (upper ? betainc : betaincc)(d2 / 2, d1 / 2, 1 / (1 + z));
  return (upper ? betaincc : betainc)(d1 / 2, d2 / 2, z / (1 + z));
}
export const f = {
  cdf: (x: number, d1: number, d2: number) => fTail(x, d1, d2, false),
  sf: (x: number, d1: number, d2: number) => fTail(x, d1, d2, true),
  pdf: (x: number, d1: number, d2: number) =>
    x < 0 || x === Infinity
      ? 0
      : Math.exp(
          xlogy(d1 / 2 - 1, x) +
            (d1 / 2) * Math.log(d1 / d2) -
            ((d1 + d2) / 2) * Math.log1p((d1 * x) / d2) -
            betaln(d1 / 2, d2 / 2),
        ),
  ppf: (p: number, d1: number, d2: number) =>
    d1 > 0 && d2 > 0
      ? quantile(
          p,
          (x) => fTail(x, d1, d2, false),
          (x) => fTail(x, d1, d2, true),
        )
      : NaN,
};
export const expon = {
  pdf: (x: number, loc = 0, scale = 1) =>
    scale <= 0 ? NaN : x < loc ? 0 : Math.exp(-(x - loc) / scale) / scale,
  cdf: (x: number, loc = 0, scale = 1) =>
    -Math.expm1(-Math.max(0, standardized(x, loc, scale))),
  sf: (x: number, loc = 0, scale = 1) =>
    Math.exp(-Math.max(0, standardized(x, loc, scale))),
  ppf: (p: number, loc = 0, scale = 1) =>
    scale > 0 && validP(p) ? loc - scale * Math.log1p(-p) : NaN,
  isf: (p: number, loc = 0, scale = 1) =>
    scale > 0 && validP(p) ? loc - scale * Math.log(p) : NaN,
};
export const uniform = {
  pdf: (x: number, loc = 0, scale = 1) =>
    scale > 0 && !Number.isNaN(x)
      ? x < loc || x > loc + scale
        ? 0
        : 1 / scale
      : NaN,
  cdf: (x: number, loc = 0, scale = 1) =>
    Math.min(1, Math.max(0, standardized(x, loc, scale))),
  sf: (x: number, loc = 0, scale = 1) =>
    Math.min(1, Math.max(0, standardized(loc + scale, x, scale))),
  ppf: (p: number, loc = 0, scale = 1) =>
    scale > 0 && validP(p) ? loc + scale * p : NaN,
};
function discreteQuantile(p: number, cdf: (k: number) => number, end: number) {
  if (!validP(p)) return NaN;
  if (p === 0) return -1;
  if (p === 1) return end;
  let lo = -1,
    hi = Number.isFinite(end) ? end : 1;
  while (cdf(hi) < p) {
    hi *= 2;
    if (hi > Number.MAX_SAFE_INTEGER) return NaN;
  }
  while (hi - lo > 1) {
    const mid = Math.floor(lo + (hi - lo) / 2);
    if (cdf(mid) < p) lo = mid;
    else hi = mid;
  }
  return hi;
}
function poissonLogpmf(k: number, mu: number) {
  if (!(mu >= 0) || Number.isNaN(k)) return NaN;
  return k >= 0 && Number.isInteger(k)
    ? xlogy(k, mu) - mu - gammaln(k + 1)
    : -Infinity;
}
function poissonTail(k: number, mu: number, upper = false) {
  if (!(mu >= 0)) return NaN;
  if (k < 0) return +upper;
  if (k === Infinity) return +!upper;
  return (upper ? gammainc : gammaincc)(Math.floor(k) + 1, mu);
}
export const poisson = {
  logpmf: poissonLogpmf,
  pmf: (k: number, mu: number) => Math.exp(poissonLogpmf(k, mu)),
  cdf: (k: number, mu: number) => poissonTail(k, mu),
  sf: (k: number, mu: number) => poissonTail(k, mu, true),
  ppf: (p: number, mu: number) =>
    mu >= 0 ? discreteQuantile(p, (k) => poissonTail(k, mu), Infinity) : NaN,
};
function binomValid(n: number, p: number) {
  return Number.isSafeInteger(n) && n >= 0 && validP(p);
}
function binomLogpmf(k: number, n: number, p: number) {
  if (!binomValid(n, p) || Number.isNaN(k)) return NaN;
  if (k < 0 || k > n || !Number.isInteger(k)) return -Infinity;
  const logComb =
    k === 0 || k === n ? 0 : -Math.log(n + 1) - betaln(k + 1, n - k + 1);
  return logComb + xlogy(k, p) + xlog1py(n - k, -p);
}
function binomTail(k: number, n: number, p: number, upper = false) {
  if (!binomValid(n, p)) return NaN;
  if (k < 0) return +upper;
  if (k >= n) return +!upper;
  k = Math.floor(k);
  return (upper ? betainc : betaincc)(k + 1, n - k, p);
}
export const binom = {
  logpmf: binomLogpmf,
  pmf: (k: number, n: number, p: number) => Math.exp(binomLogpmf(k, n, p)),
  cdf: (k: number, n: number, p: number) => binomTail(k, n, p),
  sf: (k: number, n: number, p: number) => binomTail(k, n, p, true),
  ppf: (q: number, n: number, p: number) =>
    binomValid(n, p) ? discreteQuantile(q, (k) => binomTail(k, n, p), n) : NaN,
};
