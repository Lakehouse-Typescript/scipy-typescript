import {
  check,
  clamp,
  dot,
  finite,
  matrix,
  maxabs,
  norm2,
  range,
  same,
  sum,
  vector,
  zeros,
  type Matrix,
  type Vector,
} from "./core.js";
import { betainc, entr, ndtr, rel_entr } from "./special.js";
import { t, f, chi2 } from "./distributions.js";
export * from "./distributions.js";

export type NanPolicy = "omit" | "raise" | "propagate";
export type Alternative = "less" | "greater" | "two-sided";
type SampleOptions = { nan_policy?: NanPolicy };
type TestOptions = SampleOptions & { alternative?: Alternative };
function sample(x: Vector, policy: NanPolicy = "propagate") {
  const a = Array.from(x);
  check(["omit", "raise", "propagate"].includes(policy), "Invalid nan_policy");
  if (policy === "raise") check(!a.some(Number.isNaN), "Sample contains NaN");
  return policy === "omit" ? a.filter((v) => !Number.isNaN(v)) : a;
}
function paired(x: Vector, y: Vector, policy: NanPolicy = "propagate") {
  same(x.length, y.length);
  if (policy !== "omit") return [sample(x, policy), sample(y, policy)];
  const a: number[] = [], b: number[] = [];
  for (let i = 0; i < x.length; i++) {
    const u = x[i], v = y[i];
    if (Number.isNaN(u) || Number.isNaN(v)) continue;
    a.push(u);
    b.push(v);
  }
  return [a, b];
}
function avg(x: Vector) {
  const total = sum(x);
  if (Number.isFinite(total)) return total / x.length;
  const scale = maxabs(x);
  return (sum(Array.from(x, (v) => v / scale)) / x.length) * scale;
}
function sampleMean(a: number[]) {
  return a.length && a.every((v) => v === a[0]) ? a[0] : avg(a);
}
function moments(a: number[], ddof = 1) {
  const mean = sampleMean(a);
  const d = a.map((x) => x - mean),
    s = norm2(d),
    n = a.length;
  return {
    mean,
    d,
    s,
    n,
    variance: n > ddof ? (s / Math.sqrt(n - ddof)) ** 2 : NaN,
  };
}
export function describe(
  x: Vector,
  {
    ddof = 1,
    bias = true,
    nan_policy,
  }: SampleOptions & { ddof?: number; bias?: boolean } = {},
) {
  const a = sample(x, nan_policy);
  check(a.length > 0, "Expected observations");
  const minmax: [number, number] = [
    a.reduce((v, x) => Math.min(v, x)),
    a.reduce((v, x) => Math.max(v, x)),
  ];
  const mean = sampleMean(a);
  const { d, s, n, scale } = centeredSample(a);
  const variance = n > ddof ? ((s / Math.sqrt(n - ddof)) * scale) ** 2 : NaN;
  const z = d.map((v) => (v / s) * Math.sqrt(n));
  let skewness = avg(z.map((v) => v ** 3)),
    kurtosis = avg(z.map((v) => v ** 4)) - 3;
  if (!bias) {
    if (n > 2) skewness *= Math.sqrt(n * (n - 1)) / (n - 2);
    if (n > 3)
      kurtosis = ((n - 1) * ((n + 1) * kurtosis + 6)) / ((n - 2) * (n - 3));
  }
  return { nobs: n, minmax, mean, variance, skewness, kurtosis };
}
export function skew(x: Vector, options?: SampleOptions & { bias?: boolean }) {
  return describe(x, options).skewness;
}
export function kurtosis(
  x: Vector,
  {
    fisher = true,
    ...options
  }: SampleOptions & { bias?: boolean; fisher?: boolean } = {},
) {
  return describe(x, options).kurtosis + (fisher ? 0 : 3);
}
// Reuse the private sample buffer for deviations. Center about an observed
// value so adjacent floats retain their spread even if the midpoint rounds.
function centeredSample(a: number[]) {
  const size = maxabs(a), n = a.length;
  let scale = 1;
  if (size > 0 && Number.isFinite(size) && (size > 1e150 || size < 1e-150))
    scale = 2 ** Math.min(1023, Math.floor(Math.log2(size)));
  const origin = a[0] / scale;
  for (let i = 0; i < n; i++) a[i] = a[i] / scale - origin;
  const offset = sum(a) / n;
  for (let i = 0; i < n; i++) a[i] -= offset;
  return { d: a, s: norm2(a), n, scale, origin, offset };
}
export function sem(
  x: Vector,
  { ddof = 1, nan_policy }: SampleOptions & { ddof?: number } = {},
) {
  const { s, n, scale } = centeredSample(sample(x, nan_policy));
  return n > ddof ? (s / Math.sqrt((n - ddof) * n)) * scale : NaN;
}
export function zscore(
  x: Vector,
  { ddof = 0, nan_policy }: SampleOptions & { ddof?: number } = {},
) {
  const { origin, offset, s, n, scale } = centeredSample(sample(x, nan_policy));
  const std = n > ddof ? s / Math.sqrt(n - ddof) : NaN;
  return Array.from(x, (v) => (v / scale - origin - offset) / std);
}
export function gmean(x: Vector, options: SampleOptions = {}) {
  const a = sample(x, options.nan_policy);
  if (a.includes(0) && a.every((v) => v >= 0)) return 0;
  return Math.exp(avg(a.map(Math.log)));
}
export function hmean(x: Vector, options: SampleOptions = {}) {
  const a = sample(x, options.nan_policy);
  if (a.some((v) => v < 0 || Number.isNaN(v))) return NaN;
  return a.includes(0) ? 0 : 1 / avg(a.map((v) => 1 / v));
}
function sorted(a: number[]) {
  return a.sort((x, y) => x - y);
}
function percentile(a: number[], q: number) {
  check(q >= 0 && q <= 1, "Quantile outside [0, 1]");
  if (a.some(Number.isNaN)) return NaN;
  const p = q * (a.length - 1),
    i = Math.floor(p),
    t = p - i;
  return a[i] * (1 - t) + a[Math.ceil(p)] * t;
}
export function iqr(
  x: Vector,
  {
    rng = [25, 75],
    nan_policy,
  }: SampleOptions & { rng?: readonly [number, number] } = {},
) {
  const a = sorted(sample(x, nan_policy));
  return Math.abs(percentile(a, rng[0] / 100) - percentile(a, rng[1] / 100));
}
export function median_abs_deviation(
  x: Vector,
  { scale = 1, nan_policy }: SampleOptions & { scale?: number | "normal" } = {},
) {
  const a = sorted(sample(x, nan_policy)),
    med = percentile(a, 0.5);
  return (
    percentile(sorted(a.map((v) => Math.abs(v - med))), 0.5) /
    (scale === "normal" ? 0.6744897501960817 : scale)
  );
}
export function trim_mean(x: Vector, proportiontocut: number) {
  check(
    proportiontocut >= 0 && proportiontocut <= 0.5,
    "Expected trimming proportion in [0, 0.5]",
  );
  const a = sorted(Array.from(x)),
    n = Math.floor(proportiontocut * a.length);
  return avg(a.slice(n, a.length - n));
}
export function rankdata(
  x: Vector,
  {
    method = "average",
    nan_policy,
  }: SampleOptions & {
    method?: "average" | "min" | "max" | "dense" | "ordinal";
  } = {},
) {
  check(
    ["average", "min", "max", "dense", "ordinal"].includes(method),
    "Invalid ranking method",
  );
  const a = Array.from(x),
    out = zeros(x.length).fill(NaN);
  if (sample(a, nan_policy).some(Number.isNaN)) return out;
  const order = range(a.length)
    .filter((i) => !Number.isNaN(a[i]))
    .sort((i, j) => a[i] - a[j]);
  let dense = 0;
  for (let i = 0; i < order.length;) {
    let j = i + 1;
    while (j < order.length && a[order[i]] === a[order[j]]) j++;
    dense++;
    for (let k = i; k < j; k++)
      out[order[k]] =
        method === "ordinal"
          ? k + 1
          : method === "dense"
            ? dense
            : method === "min"
              ? i + 1
              : method === "max"
                ? j
                : (i + 1 + j) / 2;
    i = j;
  }
  return out;
}
export function mode(x: Vector, options: SampleOptions = {}) {
  const a = sorted(sample(x, options.nan_policy)),
    freq = new Map<number, number>();
  for (const v of a) freq.set(v, (freq.get(v) ?? 0) + 1);
  let mode = NaN,
    count = 0;
  for (const [v, n] of freq)
    if (n > count) {
      count = n;
      mode = v;
    }
  return { mode, count };
}
export function entropy(pk: Vector, qk?: Vector, { base = Math.E } = {}) {
  check(base > 0 && base !== 1, "Invalid logarithm base");
  const p = vector(pk),
    s = sum(p);
  let terms: number[];
  if (qk) {
    const q = vector(qk),
      r = sum(q);
    same(p.length, q.length);
    terms = p.map((v, i) => rel_entr(v / s, q[i] / r));
  } else terms = p.map((v) => entr(v / s));
  return (
    (terms.some((v) => !Number.isFinite(v))
      ? terms.reduce((x, y) => x + y, 0)
      : sum(terms)) / Math.log(base)
  );
}
function probability(
  stat: number,
  df: number,
  alternative: Alternative = "two-sided",
) {
  check(
    ["less", "greater", "two-sided"].includes(alternative),
    "Unknown alternative",
  );
  if (alternative === "greater") return t.sf(stat, df);
  if (alternative === "less") return t.cdf(stat, df);
  return Math.min(1, 2 * t.sf(Math.abs(stat), df));
}
function tResult(statistic: number, df: number, alternative?: Alternative) {
  return { statistic, pvalue: probability(statistic, df, alternative), df };
}
export function ttest_1samp(
  x: Vector,
  popmean: number,
  { alternative, nan_policy }: TestOptions = {},
) {
  const { mean, n, variance } = moments(sample(x, nan_policy));
  return tResult(
    (mean - popmean) / Math.sqrt(variance / n),
    n - 1,
    alternative,
  );
}
export function ttest_rel(x: Vector, y: Vector, options: TestOptions = {}) {
  same(x.length, y.length);
  return ttest_1samp(
    Array.from(x, (v, i) => v - y[i]),
    0,
    options,
  );
}
export function ttest_ind(
  x: Vector,
  y: Vector,
  {
    equal_var = true,
    alternative,
    nan_policy,
  }: TestOptions & { equal_var?: boolean } = {},
) {
  const a = moments(sample(x, nan_policy)),
    b = moments(sample(y, nan_policy));
  const vx = a.variance / a.n,
    vy = b.variance / b.n;
  let df = a.n + b.n - 2,
    se: number;
  if (equal_var)
    se = Math.sqrt(((a.s * a.s + b.s * b.s) / df) * (1 / a.n + 1 / b.n));
  else {
    se = Math.sqrt(vx + vy);
    df = (vx + vy) ** 2 / ((vx * vx) / (a.n - 1) + (vy * vy) / (b.n - 1));
    if (Number.isNaN(df)) df = 1;
  }
  return tResult((a.mean - b.mean) / se, df, alternative);
}
function correlation(x: number[], y: number[]) {
  const a = centeredSample(x), b = centeredSample(y);
  let r = 0;
  for (let i = 0; i < a.n; i++) r += (a.d[i] / a.s) * (b.d[i] / b.s);
  return clamp(r, -1, 1);
}
export function pearsonr(
  x: Vector,
  y: Vector,
  { alternative = "two-sided", nan_policy }: TestOptions = {},
) {
  const [a, b] = paired(x, y, nan_policy),
    n = a.length;
  check(n >= 2, "At least two paired observations required");
  check(
    ["less", "greater", "two-sided"].includes(alternative),
    "Unknown alternative",
  );
  let statistic = correlation(a, b);
  if (n === 2) statistic = Math.round(statistic);
  const shape = (n - 2) / 2;
  const z =
    alternative === "less"
      ? -statistic
      : alternative === "greater"
        ? statistic
        : Math.abs(statistic);
  const pvalue = Number.isNaN(z)
    ? NaN
    : n === 2
      ? alternative === "two-sided"
        ? 1
        : 0.5
      : Math.min(
          1,
          (alternative === "two-sided" ? 2 : 1) *
            betainc(shape, shape, (1 - z) / 2),
        );
  return { statistic, pvalue };
}
export function spearmanr(
  x: Vector,
  y: Vector,
  { alternative, nan_policy }: TestOptions = {},
) {
  const [a, b] = paired(x, y, nan_policy);
  const r = correlation(rankdata(a), rankdata(b)),
    df = a.length - 2;
  return {
    statistic: r,
    pvalue: probability(
      r * Math.sqrt(df / ((1 - r) * (1 + r))),
      df,
      alternative,
    ),
  };
}
export function linregress(
  x: Vector,
  y: Vector,
  { alternative, nan_policy }: TestOptions = {},
) {
  const [u, v] = paired(x, y, nan_policy),
    a = moments(u),
    b = moments(v);
  check(a.n >= 2 && a.s !== 0, "Regression requires two distinct x values");
  const sx = maxabs(a.d),
    sy = maxabs(b.d);
  const dx = a.d.map((v) => v / sx),
    dy = b.d.map((v) => v / sy);
  const xy = dot(dx, dy),
    xx = dot(dx, dx),
    yy = dot(dy, dy);
  const rvalue = clamp(xy / Math.sqrt(xx * yy), -1, 1);
  const slope = sy === 0 ? 0 : (xy / xx) * (sy / sx),
    intercept = b.mean - slope * a.mean,
    df = a.n - 2;
  const stderr =
    df === 0 ? 0 : (b.s / a.s) * Math.sqrt((1 - rvalue * rvalue) / df);
  const pvalue =
    df === 0
      ? +(b.s === 0)
      : probability(
          rvalue *
            Math.sqrt(df / ((1 - rvalue + 1e-20) * (1 + rvalue + 1e-20))),
          df,
          alternative,
        );
  return {
    slope,
    intercept,
    rvalue,
    pvalue,
    stderr,
    intercept_stderr: stderr * Math.hypot(a.mean, a.s / Math.sqrt(a.n)),
  };
}
export function f_oneway(...samples: Vector[]) {
  check(samples.length >= 2, "Expected at least two groups");
  const groups = samples.map((x) => moments(vector(x)));
  const n = sum(groups.map((g) => g.n)),
    mean = sum(groups.map((g) => g.n * g.mean)) / n,
    k = groups.length;
  const between = sum(groups.map((g) => g.n * (g.mean - mean) ** 2)),
    within = sum(groups.map((g) => g.s ** 2));
  const statistic = between / (k - 1) / (within / (n - k));
  return { statistic, pvalue: f.sf(statistic, k - 1, n - k) };
}
export function chisquare(f_obs: Vector, f_exp?: Vector, { ddof = 0 } = {}) {
  const obs = vector(f_obs),
    expected = f_exp ? vector(f_exp) : zeros(obs.length).fill(avg(obs));
  same(obs.length, expected.length);
  check(
    obs.every((x) => x >= 0) && expected.every((x) => x > 0),
    "Expected positive frequencies and nonnegative observations",
  );
  check(
    Math.abs(sum(obs) - sum(expected)) <= 1.5e-8 * sum(expected),
    "Frequency totals must agree",
  );
  const statistic = sum(
    obs.map((v, i) => (v - expected[i]) ** 2 / expected[i]),
  );
  return { statistic, pvalue: chi2.sf(statistic, obs.length - 1 - ddof) };
}
export function chi2_contingency(observed: Matrix, { correction = true } = {}) {
  const a = matrix(observed),
    rows = a.map(sum),
    total = sum(rows),
    cols = a[0].map((_, j) => sum(a.map((r) => r[j])));
  check(
    total > 0 && a.every((r) => r.every((v) => v >= 0)),
    "Expected nonnegative counts and a positive total",
  );
  const dof = (a.length - 1) * (cols.length - 1),
    expected = rows.map((r) => cols.map((c) => (r * c) / total));
  const statistic = sum(
    a.map((r, i) =>
      sum(
        r.map((v, j) => {
          const e = expected[i][j];
          check(e > 0, "Empty row or column");
          return (
            Math.max(
              0,
              Math.abs(v - e) - (correction && dof === 1 ? 0.5 : 0),
            ) **
              2 /
            e
          );
        }),
      ),
    ),
  );
  return {
    statistic,
    pvalue: dof ? chi2.sf(statistic, dof) : 1,
    dof,
    expected_freq: expected,
  };
}
export function gaussian_kde(
  dataset: Vector,
  { bw_method = "scott" }: { bw_method?: number | "scott" | "silverman" } = {},
) {
  const data = vector(dataset, "dataset", 2);
  const factor =
    typeof bw_method === "number"
      ? bw_method
      : (data.length * (bw_method === "silverman" ? 0.75 : 1)) ** -0.2;
  const h = finite(factor) * Math.sqrt(moments(data).variance);
  check(h > 0, "Kernel bandwidth must be positive");
  const pdf = (x: number) =>
    sum(data.map((v) => Math.exp(-0.5 * ((x - v) / h) ** 2))) /
    (data.length * h * Math.sqrt(2 * Math.PI));
  return { factor, pdf, evaluate: (points: Vector) => Array.from(points, pdf) };
}

// Coefficients of the Gaussian binomial count rank allocations at each U.
function exactRankTail(m: number, n: number, k: number): number {
  if (k < 0) return 0;
  if (k >= m * n) return 1;
  if (k > (m * n) / 2) return 1 - exactRankTail(m, n, m * n - 1 - k);
  const counts = Array<bigint>(k + 1).fill(0n);
  counts[0] = 1n;
  let total = 1n;
  for (let i = 1; i <= m; i++) {
    for (let j = i; j <= k; j++) counts[j] += counts[j - i];
    for (let j = k; j >= n + i; j--) counts[j] -= counts[j - n - i];
    total = (total * BigInt(n + i)) / BigInt(i);
  }
  const tail = counts.reduce((a, b) => a + b, 0n);
  const shift = Math.max(0, total.toString(2).length - 1000);
  return Number(tail >> BigInt(shift)) / Number(total >> BigInt(shift));
}
export interface MannWhitneyOptions extends TestOptions {
  method?: "auto" | "exact" | "asymptotic";
  use_continuity?: boolean;
}
export function mannwhitneyu(
  x: Vector,
  y: Vector,
  {
    alternative = "two-sided",
    method = "auto",
    use_continuity = true,
    nan_policy,
  }: MannWhitneyOptions = {},
) {
  const a = sample(x, nan_policy),
    b = sample(y, nan_policy),
    m = a.length,
    n = b.length;
  check(
    ["auto", "exact", "asymptotic"].includes(method),
    "Unknown Mann–Whitney method",
  );
  check(
    ["two-sided", "less", "greater"].includes(alternative),
    "Invalid alternative",
  );
  if (!m || !n || a.some(Number.isNaN) || b.some(Number.isNaN))
    return { statistic: NaN, pvalue: NaN };
  const all = a.concat(b),
    ranks = rankdata(all);
  const statistic = sum(ranks.slice(0, m)) - (m * (m + 1)) / 2;
  const freq = new Map<number, number>();
  for (const v of all) freq.set(v, (freq.get(v) ?? 0) + 1);
  const ties = sum(Array.from(freq.values(), (v) => v ** 3 - v));
  const u =
    alternative === "less"
      ? m * n - statistic
      : alternative === "greater"
        ? statistic
        : Math.max(statistic, m * n - statistic);
  const exact =
    method === "exact" || (method === "auto" && !ties && Math.min(m, n) <= 8);
  let tail: number;
  if (exact)
    tail = exactRankTail(Math.min(m, n), Math.max(m, n), m * n - Math.floor(u));
  else {
    const size = m + n,
      sd = Math.sqrt(((m * n) / 12) * (size + 1 - ties / (size * (size - 1))));
    tail =
      sd === 0
        ? NaN
        : ndtr(((m * n) / 2 - u + (use_continuity ? 0.5 : 0)) / sd);
  }
  return {
    statistic,
    pvalue: Math.min(1, tail * (alternative === "two-sided" ? 2 : 1)),
  };
}
