export interface Neighbor {
  distance: number;
  index: number;
}

// Undefined distances come last. Tree traversal can visit lower indices later.
function compare(distance: number, index: number, other: Neighbor) {
  return (
    +Number.isNaN(distance) - +Number.isNaN(other.distance) ||
    distance - other.distance ||
    index - other.index
  );
}

export function compareNeighbors(a: Neighbor, b: Neighbor) {
  return compare(a.distance, a.index, b);
}

// A max-heap keeps the worst retained result at the root.
export function retainNearest(
  heap: Neighbor[],
  k: number,
  distance: number,
  index: number,
) {
  if (heap.length < k) {
    const item = { distance, index };
    let i = heap.length;
    while (i > 0) {
      const parent = Math.floor((i - 1) / 2);
      if (compareNeighbors(heap[parent], item) >= 0) {
        break;
      }
      heap[i] = heap[parent];
      i = parent;
    }
    heap[i] = item;
  } else if (compare(distance, index, heap[0]) < 0) {
    const item = heap[0];
    item.distance = distance;
    item.index = index;
    let i = 0;
    while (2 * i + 1 < k) {
      let next = 2 * i + 1;
      if (next + 1 < k && compareNeighbors(heap[next + 1], heap[next]) > 0) {
        next++;
      }
      if (compareNeighbors(item, heap[next]) >= 0) {
        break;
      }
      heap[i] = heap[next];
      i = next;
    }
    heap[i] = item;
  }
}
