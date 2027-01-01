// Run `npm run demo` from the repository root.

import { optimize, integrate } from "scipy-typescript";

const time = [0, 0.5, 1, 1.5, 2, 3, 4];
const readings = [5.01, 3.66, 2.79, 2.2, 1.83, 1.36, 1.18];
const model = (t, amplitude, rate, baseline) =>
  baseline + amplitude * Math.exp(-rate * t);
const [parameters, covariance] = optimize.curve_fit(model, time, readings, {
  p0: [4, 1, 1],
  bounds: [0, Infinity],
});
const [amplitude, rate, baseline] = parameters;
const halfLife = Math.log(2) / rate;
const [area] = integrate.quad(
  (t) => model(t, ...parameters) - baseline,
  0,
  Infinity,
);
if (Math.abs(area - amplitude / rate) > 1e-7)
  throw Error("Integral disagrees with the fitted model");
console.log({
  amplitude,
  rate,
  baseline,
  rateStdError: Math.sqrt(covariance[1][1]),
  halfLife,
  area,
});
