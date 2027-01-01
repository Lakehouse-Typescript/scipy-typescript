export type { Vector, Matrix, ScalarFunction, VectorFunction } from "./core.js";
export * as errors from "./error-catalog.js";
export * as linalg from "./linalg.js";
export * as special from "./special.js";
export * as stats from "./stats.js";
export * as optimize from "./optimize.js";
export * as integrate from "./integrate.js";
export * as differentiate from "./differentiate.js";
export * as interpolate from "./interpolate.js";
export * as fft from "./fft.js";
export * as signal from "./signal.js";
export * as constants from "./constants.js";
export * as sparse from "./sparse.js";
export * as spatial from "./spatial.js";
export * as cluster from "./cluster.js";
export * as ndimage from "./ndimage.js";
export * as io from "./io.js";
export {
  asMatrix,
  asVector,
  type ArrayView,
  type MatrixInput,
  type MatrixBuffer,
} from "./arrays.js";
export type { NanPolicy, Alternative, MannWhitneyOptions } from "./stats.js";
export type { MinimizeOptions, LeastSquaresOptions, CurveFitOptions } from "./optimize.js";
export type { QuadOptions } from "./integrate.js";
export type { DerivativeOptions } from "./differentiate.js";
export type { FFTOptions } from "./fft.js";
export type { WelchOptions, SpectrumOptions } from "./signal.js";
export type { FilterOptions, MorphologyOptions } from "./ndimage.js";
