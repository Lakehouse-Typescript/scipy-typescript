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
