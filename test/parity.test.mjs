import test from "node:test";
import assert from "node:assert/strict";
import { compare, fixture } from "../reference/compare.mjs";
test("recorded SciPy comparisons check numeric values, result fields and array shapes", () => {
  const r = compare(fixture());
  assert.equal(r.checks, 200);
  assert.ok(r.values > 2500);
});
test("the comparator detects truncated arrays, missing fields and nonfinite values", () => {
  const cases = fixture();
  const out = cases.cases[0].expected;
  out["linalg.solve"].pop();
  out["stats.linregress"].slope = NaN;
  delete out["stats.describe"].nobs;
  assert.throws(() => compare(cases), /3 of 200 checks failed/);
});
