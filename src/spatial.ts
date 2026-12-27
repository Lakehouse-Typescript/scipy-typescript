import {
  check,
  count,
  matrix,
  euclideanNorm,
  range,
  same,
  vector,
  type Matrix,
  type Vector,
} from "./core.js";
import { cdist, minkowski } from "./distance.js";
export * as distance from "./distance.js";

interface TreeNode {
  index: number;
  axis: number;
  left?: TreeNode;
  right?: TreeNode;
}
type QueryOptions = { p?: number; distance_upper_bound?: number };
export class KDTree {
  readonly n: number;
  readonly m: number;
  readonly data: readonly (readonly number[])[];
  private readonly tree: TreeNode;
  constructor(points: Matrix) {
    const data = matrix(points);
    this.data = data;
    this.n = data.length;
    this.m = data[0].length;
    const build = (indices: number[], depth: number): TreeNode => {
      const axis = depth % this.m,
        mid = indices.length >> 1;
      indices.sort((i, j) => data[i][axis] - data[j][axis] || i - j);
      const node: TreeNode = { axis, index: indices[mid] };
      if (mid > 0) node.left = build(indices.slice(0, mid), depth + 1);
      if (mid + 1 < indices.length)
        node.right = build(indices.slice(mid + 1), depth + 1);
      return node;
    };
    this.tree = build(range(this.n), 0);
  }
  private visit(
    x: Vector,
    p: number,
    radius: () => number,
    accept: (distance: number, i: number) => void,
  ) {
    const q = vector(x);
    same(q.length, this.m);
    check(p >= 1, "Expected p >= 1");
    const search = (node?: TreeNode) => {
      if (!node) return;
      const { axis, index, left, right } = node,
        point = this.data[index],
        delta = q[axis] - point[axis];
      search(delta < 0 ? left : right);
      if (Math.abs(delta) > radius()) return;
      const d = p === 2 ? euclideanNorm(q, point) : minkowski(q, point, p);
      if (d <= radius()) accept(d, index);
      search(delta < 0 ? right : left);
    };
    search(this.tree);
  }
  query(x: Vector, k?: 1, options?: QueryOptions): [number, number];
  query<K extends number>(
    x: Vector,
    k: K,
    options?: QueryOptions,
  ): number extends K
    ? [number[], number[]] | [number, number]
    : K extends 1
      ? [number, number]
      : [number[], number[]];
  query(
    x: Vector,
    k = 1,
    { p = 2, distance_upper_bound = Infinity }: QueryOptions = {},
  ): [number[], number[]] | [number, number] {
    count(k, "k");
    check(distance_upper_bound >= 0, "Invalid distance bound");
    const d: number[] = [],
      ids: number[] = [];
    this.visit(
      x,
      p,
      () => (d.length < k ? distance_upper_bound : d[k - 1]),
      (v, i) => {
        if (v >= distance_upper_bound) return;
        let j = d.length;
        while (j > 0 && (d[j - 1] > v || (d[j - 1] === v && ids[j - 1] > i)))
          j--;
        if (j >= k) return;
        d.splice(j, 0, v);
        ids.splice(j, 0, i);
        if (d.length > k) {
          d.pop();
          ids.pop();
        }
      },
    );
    while (d.length < k) {
      d.push(Infinity);
      ids.push(this.n);
    }
    return k === 1 ? [d[0], ids[0]] : [d, ids];
  }
  query_ball_point(x: Vector, r: number, { p = 2 } = {}) {
    check(r >= 0, "Radius must be nonnegative");
    const ids: number[] = [];
    this.visit(
      x,
      p,
      () => r,
      (_, i) => ids.push(i),
    );
    return ids.sort((a, b) => a - b);
  }
  query_pairs(r: number, options?: { p?: number }) {
    const pairs: [number, number][] = [];
    this.data.forEach((x, i) => {
      for (const j of this.query_ball_point(x, r, options))
        if (j > i) pairs.push([i, j]);
    });
    return pairs;
  }
}
export { KDTree as cKDTree };
export function distance_matrix(x: Matrix, y: Matrix, p = 2) {
  return cdist(x, y, "minkowski", { p });
}
/** Planar hull in counterclockwise order. SciPy calls the perimeter area and the enclosed area volume. */
export class ConvexHull {
  readonly points: number[][];
  readonly vertices: number[];
  readonly simplices: number[][];
  readonly area: number;
  readonly volume: number;
  constructor(points: Matrix) {
    const a = matrix(points);
    check(
      a[0].length === 2 && a.length >= 3,
      "Expected at least three planar points",
    );
    const order = range(a.length).sort(
      (i, j) => a[i][0] - a[j][0] || a[i][1] - a[j][1],
    );
    const cross = (i: number, j: number, k: number) =>
      (a[j][0] - a[i][0]) * (a[k][1] - a[i][1]) -
      (a[j][1] - a[i][1]) * (a[k][0] - a[i][0]);
    const half = (indices: number[]) => {
      const hull: number[] = [];
      for (const i of indices) {
        while (
          hull.length >= 2 &&
          cross(hull[hull.length - 2], hull[hull.length - 1], i) <= 0
        )
          hull.pop();
        hull.push(i);
      }
      return hull.slice(0, -1);
    };
    this.points = a;
    const h = (this.vertices = half(order).concat(half(order.reverse())));
    check(h.length >= 3, "Expected noncollinear points");
    this.simplices = h.map((v, i) => [v, h[(i + 1) % h.length]]);
    this.area = this.simplices.reduce(
      (s, [i, j]) => s + Math.hypot(a[i][0] - a[j][0], a[i][1] - a[j][1]),
      0,
    );
    this.volume =
      this.simplices.reduce((s, [i, j]) => s + cross(h[0], i, j), 0) / 2;
  }
}
