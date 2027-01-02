import test from "node:test";
import assert from "node:assert/strict";
import { stats as s, special as sp } from "scipy-typescript";
import { close } from "./helpers.mjs";

test("special functions preserve small tails, poles and signs", () => {
  close(sp.gamma(-0.5), -2 * Math.sqrt(Math.PI));
  assert.equal(sp.gamma(-0), -Infinity);
  assert.equal(sp.gamma(0), Infinity);
  assert.ok(Number.isNaN(sp.gamma(-1)));
  assert.equal(sp.rgamma(-2), 0);
  close(sp.digamma(1), -0.5772156649015329);
  close(sp.digamma(-0.5), 0.03648997397857651);
  close(sp.betainc(10, 10, 0.49), 0.4648028363233397);
  close(sp.betainc(100, 100, 0.49), 0.3887733080667469);
  close(sp.gammaincc(1e-300, 1e-300) / 1e-298, 6.901983122333121);
  close(sp.gammainc(1e6, 1e6), 0.5001329807608725, 1e-12);
  close(sp.beta(0.5, 0.5), Math.PI);
  close(
    sp.multigammaln(3, 2),
    0.5 * Math.log(Math.PI) + sp.gammaln(3) + sp.gammaln(2.5),
  );
  assert.ok(Number.isNaN(sp.betainc(1, -1, 0.5)));
  assert.ok(Number.isNaN(sp.gammaincc(2, -1)));
  assert.throws(() => sp.multigammaln(0.5, 3));
});
test("normal CDF and inverse remain stable far from the mean", () => {
  close(sp.ndtri(1e-300), -37.0470962993612);
  close(s.norm.sf(10) / 1e-24, 7.61985302416047);
  close(s.norm.logsf(100), -5005.524208694205);
  close(s.norm.isf(1e-300), 37.0470962993612);
  for (const p of [Number.MIN_VALUE, 1e-300, 1e-20, 1e-3, 0.3, 0.7, 1 - 1e-12])
    close(s.norm.cdf(s.norm.ppf(p)) / p, 1, 1e-12);
  for (const z of [-3, -0.3, 0, 1e-12, 1, 2]) {
    close(sp.erfinv(sp.erf(z)), z);
    close(sp.erfcinv(sp.erfc(z)), z);
    close(sp.erfcx(z), Math.exp(z * z) * sp.erfc(z));
  }
  assert.equal(sp.ndtri(0), -Infinity);
  assert.equal(sp.ndtri(1), Infinity);
  assert.ok(Number.isNaN(sp.ndtri(-1)));
  assert.equal(sp.ndtri_exp(-Infinity), -Infinity);
  close(sp.ndtri_exp(-1e25), -Math.sqrt(2e25));
});
test("log-domain primitives and combinatorics", () => {
  close(sp.logsumexp([1000, 1000]), 1000 + Math.LN2);
  close(sp.softmax([1e9, 1e9]), [0.5, 0.5]);
  close(sp.log_softmax([1e9, 1e9]), [-Math.LN2, -Math.LN2]);
  assert.equal(sp.logsumexp([]), -Infinity);
  close(sp.logit(sp.expit(-30)), -30);
  close(sp.log_expit(-1000), -1000);
  close(sp.kl_div(1, 2), 1 - Math.LN2);
  assert.equal(sp.entr(-1), -Infinity);
  assert.equal(sp.rel_entr(1, 0), Infinity);
  assert.equal(sp.xlogy(0, 0), 0);
  assert.equal(sp.xlog1py(0, -1), 0);
  close(
    [
      sp.factorial(0),
      sp.factorial(5),
      sp.perm(6, 2),
      sp.comb(52, 5),
      sp.comb(2, 3),
    ],
    [1, 120, 30, 2598960, 0],
  );
});
test("continuous distributions invert central and tail probabilities", () => {
  for (const [dist, args] of [
    [s.norm, [3, 2]],
    [s.t, [3]],
    [s.chi2, [6]],
    [s.gamma, [0.5, 3, 2]],
    [s.beta, [2, 4]],
    [s.f, [5, 9]],
    [s.expon, [2, 5]],
    [s.uniform, [-1, 4]],
  ]) {
    for (const p of [0.01, 0.15, 0.5, 0.975, 0.99]) {
      const x = dist.ppf(p, ...args);
      close(dist.cdf(x, ...args), p);
      close(dist.sf(x, ...args), 1 - p);
      if (dist.isf) close(dist.isf(1 - p, ...args), x);
      if (dist.logpdf)
        close(Math.exp(dist.logpdf(x, ...args)), dist.pdf(x, ...args));
      assert.ok(dist.pdf(x, ...args) > 0);
    }
  }
  close(s.t.isf(1e-10, 3), 2225.769284683093);
  close(s.t.sf(2, Infinity), s.norm.sf(2));
  close(s.chi2.pdf(0, 2), 0.5);
  close(s.expon.pdf(-1), 0);
  close(s.gamma.pdf(0, 1), 1);
  close(s.beta.pdf(0, 1, 4), 4);
  close(s.f.pdf(0, 2, 10), 1);
  assert.equal(s.t.ppf(1, 3), Infinity);
  assert.equal(s.beta.ppf(1, 2, 3), 1);
  assert.equal(s.chi2.isf(1, 2), 0);
  assert.ok(Number.isNaN(s.norm.pdf(1, 0, 0)));
  assert.ok(Number.isNaN(s.gamma.ppf(2, 1)));
});
test("discrete quantiles return the first bin reaching the target", () => {
  for (const [dist, args] of [
    [s.binom, [50, 0.4]],
    [s.poisson, [3]],
  ]) {
    for (const p of [0.00001, 0.05, 0.5, 0.9, 0.999]) {
      const k = dist.ppf(p, ...args);
      assert.ok(dist.cdf(k - 1, ...args) < p && dist.cdf(k, ...args) >= p);
      close(
        dist.pmf(k, ...args),
        dist.cdf(k, ...args) - dist.cdf(k - 1, ...args),
      );
      close(dist.cdf(k, ...args) + dist.sf(k, ...args), 1);
      close(Math.exp(dist.logpmf(k, ...args)), dist.pmf(k, ...args));
    }
    assert.equal(dist.ppf(0, ...args), -1);
    assert.equal(dist.pmf(0.5, ...args), 0);
  }
  assert.equal(s.binom.pmf(2, 2, 1), 1);
  assert.equal(s.binom.pmf(0, 5, 0), 1);
  assert.equal(s.poisson.pmf(0, 0), 1);
  assert.equal(s.poisson.ppf(1, 2), Infinity);
  assert.equal(s.binom.ppf(1, 10, 0.2), 10);
  assert.ok(Number.isNaN(s.binom.pmf(1, 2, 1.1)));
});
test("standard errors and z-scores keep their scale across finite inputs", () => {
  for (const scale of [1e-200, 1e200, 1e308, Number.MIN_VALUE, Number.MAX_VALUE]) {
    const pair = Float64Array.of(-scale, scale);
    close(s.zscore(pair), [-1, 1]);
    close(s.sem(pair) / scale, 1);
    const z = s.zscore([-scale, NaN, scale], { nan_policy: "omit" });
    close([z[0], z[2]], [-1, 1]);
    assert.ok(Number.isNaN(z[1]));
    assert.deepEqual([...pair], [-scale, scale]);
  }
  assert.ok(Number.isNaN(s.sem([1])));
  assert.ok(s.zscore([1, 2], { ddof: 2 }).every(Number.isNaN));
  assert.ok(s.zscore([1, 1]).every(Number.isNaN));
  assert.throws(() => s.zscore([1, NaN], {nan_policy: "raise"}));
});
test("correlations and standardized moments preserve extreme and adjacent values", () => {
  for (const magnitude of [Number.MAX_VALUE, 2 * Number.MIN_VALUE]) {
    const x = Float64Array.of(magnitude, 0, -magnitude);
    close(s.pearsonr(x, [1, 0, -1]).statistic, 1);
    close(s.pearsonr(x, [-1, 0, 1]).statistic, -1);
    close(s.describe(x), { mean: 0, skewness: 0, kurtosis: -1.5 });
    assert.deepEqual([...x], [magnitude, 0, -magnitude]);
  }
  const pair = [Number.MAX_VALUE, Number.MAX_VALUE - 2 ** 971];
  close(s.zscore(pair), [1, -1]);
  close(s.sem(pair) / 2 ** 970, 1);
  close(s.describe([1, 1 + Number.EPSILON]).variance / 2 ** -105, 1);
});
test("pairwise omission keeps rows aligned across both vectors", () => {
  const x = [1, 10, NaN, 2, 3], y = [3, NaN, 10, 6, 9];
  close(s.pearsonr(x, y, {nan_policy: "omit"}).statistic, 1);
  assert.throws(() => s.pearsonr(x, y, {nan_policy: "raise"}), /NaN/);
  assert.ok(Number.isNaN(s.pearsonr(x, y).statistic));
});
test("descriptive statistics, tie methods and missing-value policies", () => {
  const a = Float64Array.of(1, 2, 3, 4);
  close(s.describe(a), {
    mean: 2.5,
    variance: 5 / 3,
    nobs: 4,
    minmax: [1, 4],
    skewness: 0,
    kurtosis: -1.36,
  });
  close(s.kurtosis(a, { fisher: false }), 1.64);
  close(s.skew(a), 0);
  close(s.zscore([1, 2, 3], { ddof: 1 }), [-1, 0, 1]);
  close(s.iqr(a), 1.5);
  close(s.median_abs_deviation(a), 1);
  close(s.trim_mean([0, 1, 2, 3, 100], 0.2), 2);
  close(s.sem([1, 2, 3, NaN], { nan_policy: "omit" }), 1 / Math.sqrt(3));
  close(s.gmean([1, 2, 4]), 2);
  close(s.hmean([1, 2, 4]), 12 / 7);
  close(s.hmean([1, 0]), 0);
  close(s.gmean([0, 1]), 0);
  close(s.mode([2, 3, 2, 3]), { count: 2, mode: 2 });
  const ties = [1, 4, 1, 0];
  for (const [method, ranks] of Object.entries({
    average: [2.5, 4, 2.5, 1],
    ordinal: [2, 4, 3, 1],
    dense: [2, 3, 2, 1],
    min: [2, 4, 2, 1],
    max: [3, 4, 3, 1],
  }))
    close(s.rankdata(ties, { method }), ranks);
  assert.deepEqual(s.rankdata([2, NaN, 0], { nan_policy: "omit" }), [
    2,
    NaN,
    1,
  ]);
  assert.ok(s.rankdata([1, NaN]).every(Number.isNaN));
  assert.throws(() => s.describe([0, NaN], { nan_policy: "raise" }));
  assert.ok(Number.isNaN(s.describe([1, NaN]).mean));
  assert.ok(Number.isNaN(s.skew([2, 2, 2])));
  close(s.entropy([1, 1], undefined, { base: 2 }), 1);
  assert.equal(s.entropy([1, 1], [0, 1]), Infinity);
});
test("paired, one-sided, Welch, ANOVA and contingency tests", () => {
  const a = [1, 2, 3],
    b = [2, 5, 8];
  close(s.ttest_ind(a, b, { equal_var: false }), {
    statistic: -1.6431676725154982,
    pvalue: 0.2192845070387712,
    df: 2.439024390243903,
  });
  close(s.ttest_1samp(a, 1), { pvalue: 0.22540333075851665, df: 2 });
  close(
    s.ttest_ind(a, b, { alternative: "greater" }).pvalue +
      s.ttest_ind(a, b, { alternative: "less" }).pvalue,
    1,
  );
  close(s.ttest_rel(a, b), s.ttest_1samp([-1, -3, -5], 0));
  close(s.f_oneway(a, b, [3, 4, 9]), {
    statistic: 1.4918032786885245,
    pvalue: 0.2979213180765146,
  });
  close(
    s.chi2_contingency([
      [10, 4],
      [5, 9],
    ]),
    { statistic: 2.2974358974358973, pvalue: 0.12958776670514455, dof: 1 },
  );
  close(s.chisquare([9, 3, 8]), {
    statistic: 3.1,
    pvalue: 0.21224797382674304,
  });
  assert.throws(() => s.chisquare([2, 3], [1, 1]));
  assert.throws(() =>
    s.chi2_contingency([
      [0, 1],
      [0, 2],
    ]),
  );
});
test("t-tests and ANOVA preserve significance across changes of units", () => {
  const x = [1, 2, 3, 4], y = [5, 6, 7, 9, 10], z = [3, 1, 4, 2];
  const welch = { equal_var: false };
  close(s.ttest_ind(x, y, welch), {
    statistic: -4.336679433823689,
    pvalue: 0.003761593777448825,
    df: 6.713660218465857,
  });
  for (const factor of [Number.MIN_VALUE, 1e-200, 1e150, 1e200, 2 ** 1020]) {
    const scaled = (data) => Float64Array.from(data, (v) => v * factor);
    const a = scaled(x), b = scaled(y), c = scaled(z);
    close(s.ttest_1samp(a, factor), s.ttest_1samp(x, 1));
    close(s.ttest_rel(a, c), s.ttest_rel(x, z));
    close(s.ttest_ind(a, b), s.ttest_ind(x, y));
    close(s.ttest_ind(a, b, welch), s.ttest_ind(x, y, welch));
    close(s.f_oneway(a, b, c), s.f_oneway(x, y, z));
    assert.deepEqual(a, scaled(x));
    assert.deepEqual(b, scaled(y));
  }
});
test("small differences survive translations beyond the safe integer range", () => {
  const base = 1e16;
  const x = [0, 2, 4, 6], y = [2, 4, 6, 8, 10];
  const a = x.map((v) => base + v), b = y.map((v) => base + v);
  close(s.ttest_1samp(a, base), s.ttest_1samp(x, 0));
  for (const equal_var of [true, false]) {
    close(s.ttest_ind(a, b, { equal_var }), s.ttest_ind(x, y, { equal_var }));
  }
  close(s.f_oneway(a, b), s.f_oneway(x, y));
  close(s.linregress(a, x), {
    slope: 1, intercept: -base, rvalue: 1, stderr: 0, intercept_stderr: 0,
  });
  close(s.linregress(a, a.map((v) => v + 2)), { slope: 1, intercept: 2 });
  const pair = [1, 1 + Number.EPSILON];
  close(s.ttest_1samp(pair, 1), { statistic: 1, pvalue: 0.5 });
});
test("paired differences can exceed the finite range before scaling", () => {
  const m = Number.MAX_VALUE;
  const x = [m, m, -m, NaN], y = [-m, -m, m, 1];
  close(s.ttest_rel(x, y, { nan_policy: "omit", alternative: "greater" }), {
    statistic: 0.5, pvalue: 1 / 3, df: 2,
  });
  assert.ok(Number.isNaN(s.ttest_rel(x, y).statistic));
  assert.throws(() => s.ttest_rel(x, y, { nan_policy: "raise" }), /NaN/);
  close(s.ttest_1samp([-0.75, 0.75], 1e308).statistic / 1e308, -4 / 3);
});
test("independent regression scales preserve coefficients and errors in their units", () => {
  const x = [-2, -1, 0, 1, 2], y = [2, 0, 5, 6, 9];
  const fit = s.linregress(x, y);
  for (const [sx, sy] of [[1e-200, 1e100], [1e200, 1e-100], [1e200, 1e200]]) {
    const a = Float64Array.from(x, (v) => v * sx);
    const b = Float64Array.from(y, (v) => v * sy);
    const result = s.linregress(a, b);
    close(result.slope / (sy / sx), fit.slope);
    close(result.stderr / (sy / sx), fit.stderr);
    close(result.intercept / sy, fit.intercept);
    close(result.intercept_stderr / sy, fit.intercept_stderr);
    close(result, { rvalue: fit.rvalue, pvalue: fit.pvalue });
    assert.deepEqual(a, Float64Array.from(x, (v) => v * sx));
    assert.deepEqual(b, Float64Array.from(y, (v) => v * sy));
  }
  for (const m of [Number.MAX_VALUE, Number.MIN_VALUE]) {
    close(s.linregress([-m, 0, m], [m, 0, -m]), {
      slope: -1, intercept: 0, stderr: 0, rvalue: -1,
    });
  }
  const delta = 2 ** -30;
  const near = s.linregress([-1, 0, 1], [-1, delta, 1]);
  close(near.stderr / delta, 1 / Math.sqrt(3));
  close(near.pvalue / delta, 2 / (Math.PI * Math.sqrt(3)));
});
test("regression handles exact lines, ties and missing pairs", () => {
  close(s.linregress([1, 2, 3, NaN], [1, 2, 3, 4], { nan_policy: "omit" }), {
    slope: 1,
    intercept: 0,
    rvalue: 1,
    stderr: 0,
  });
  close(s.linregress([1, 2], [3, 1]), { slope: -2, intercept: 5, pvalue: 0 });
  close(s.pearsonr([1, 2], [0, 5]), { statistic: 1, pvalue: 1 });
  assert.ok(Number.isNaN(s.pearsonr([1, 1, 1], [2, 3, 4]).pvalue));
  close(s.spearmanr([1, 2, 3, 4, 5], [2, 4, 2, 6, 7]), {
    statistic: 0.8207826816681233,
    pvalue: 0.08858700531354384,
  });
  assert.throws(() => s.linregress([2, 2], [1, 2]));
  assert.throws(() => s.gaussian_kde([1, 1, 1]));
  const kde = s.gaussian_kde([-1, 0, 1], { bw_method: "silverman" });
  close(kde.pdf(-0.2), kde.pdf(0.2));
});
test("constant decimal samples and tiny complementary tails retain their scale", () => {
  const x = [0.1, 0.1, 0.1];
  assert.equal(s.describe(x).variance, 0);
  assert.ok(Number.isNaN(s.pearsonr(x, [1, 2, 3]).pvalue));
  assert.throws(() => s.linregress(x, [1, 2, 3]));
  close(s.describe([1e308, 1.2e308]).mean / 1e308, 1.1);
  for (const a of [1e-20, 1e-100, 1e-300]) {
    close(sp.betaincc(a, 3, 0.1) / a, 0.9975850929940457);
    close(sp.betaincc(a, 3, 1e-20) / a, 44.55170185988091);
    close(sp.betainc(4, a, 0.75) / a, 0.2144193611198906);
    close(s.t.sf(1 / a, 1) / a, 1 / Math.PI);
  }
});
test("Mann–Whitney exact allocation counts match enumerated rank sums", () => {
  const a = [1, 2, 3],
    b = [4, 5, 6];
  close(s.mannwhitneyu(a, b), { statistic: 0, pvalue: 0.1 });
  close(s.mannwhitneyu(a, b, { alternative: "less" }).pvalue, 0.05);
  close(s.mannwhitneyu(a, b, { alternative: "greater" }).pvalue, 1);
  close(
    s.mannwhitneyu(a, b, { method: "asymptotic" }).pvalue,
    0.08085559837005224,
  );
  close(s.mannwhitneyu(a, [1, 2, 2, 3]), { statistic: 6, pvalue: 1 });
  assert.ok(Number.isNaN(s.mannwhitneyu([1], [1]).pvalue));
  assert.ok(Number.isNaN(s.mannwhitneyu([NaN], a).statistic));
  const values = [1, 2, 3, 4, 5, 6, 7],
    cases = [];
  for (const i of values)
    for (const j of values)
      for (const k of values) if (i < j && j < k) cases.push([i, j, k]);
  const u = (row) => row.reduce((v, t) => v + t, 0) - 6;
  for (const left of cases) {
    const right = values.filter((v) => !left.includes(v));
    const result = s.mannwhitneyu(left, right, {
      method: "exact",
      alternative: "less",
    });
    close(result, {
      statistic: u(left),
      pvalue: cases.filter((row) => u(row) <= u(left)).length / cases.length,
    });
  }
});

test("trim_mean propagates NaN regardless of position and keeps signed infinities", () => {
  for (let i = 0; i < 5; i++) {
    const a = [1, 2, 3, 4];
    a.splice(i, 0, NaN);
    assert.ok(Number.isNaN(s.trim_mean(a, 0.2)));
  }
  const x = Float64Array.of(3, Infinity, 1, -Infinity, 2);
  const original = x.slice();
  assert.equal(s.trim_mean(x, 0.2), 2);
  assert.deepEqual(x, original);
  assert.ok(Number.isNaN(s.trim_mean(x, 0)));
  assert.equal(s.trim_mean([1, Infinity], 0), Infinity);
  assert.equal(s.trim_mean([-Infinity, 1], 0), -Infinity);
  assert.equal(s.trim_mean([Number.MAX_VALUE, Number.MAX_VALUE], 0), Number.MAX_VALUE);
  assert.ok(Number.isNaN(s.trim_mean([1, 2], 0.5)));
});

test("log normalizers retain tails below one ulp of the leading term", () => {
  const tail = Math.log1p(Math.exp(-40));
  const x = new Float64Array([-40, 0]);
  assert.equal(sp.logsumexp(x), tail);
  assert.deepEqual(sp.log_softmax(x), [-40, -tail]);
  assert.deepEqual(sp.log_softmax([40, 0]), [-tail, -40]);
  assert.equal(sp.logsumexp([0, 0, -Infinity]), Math.LN2);
  assert.equal(sp.logsumexp([-Infinity]), -Infinity);
  assert.equal(sp.logsumexp([Infinity, 1]), Infinity);
  assert.ok(Number.isNaN(sp.logsumexp([Infinity, NaN])));
  sp.softmax(x);
  assert.deepEqual([...x], [-40, 0]);
});
