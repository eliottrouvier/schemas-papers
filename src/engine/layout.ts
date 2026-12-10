import {
  ComputedLayout,
  DiagramEdge,
  DiagramNode,
  PositionedNode,
  RoutedEdge,
} from '../types/diagram';

export interface LayoutOptions {
  openIds: Set<string>;
  showHeads: boolean;
  paperDirection: boolean;
}

const GAP_X = 28;
const GAP_Y = 30;
const GROUP_PAD_X = 26;
const GROUP_TITLE_H = 28;
const GROUP_PAD_TOP = 42;
const GROUP_PAD_BOTTOM = 22;
const ROOT_PAD_X = 48;
const ROOT_PAD_Y = 28;

interface MeasuredTree {
  node: DiagramNode;
  width: number;
  height: number;
  isOpen: boolean;
  children: Array<{
    measured: MeasuredTree;
    relX: number;
    relY: number;
  }>;
}

function getLeafSize(node: DiagramNode, showHeads: boolean): { width: number; height: number } {
  const labelBonus = Math.max(0, node.label.length - 12) * 6.0;
  const subBonus = node.subtitle ? Math.max(0, node.subtitle.length - 14) * 5.0 : 0;
  const extraW = Math.max(labelBonus, subBonus);

  switch (node.kind) {
    case 'io':
      return { width: Math.max(96, 68 + extraW), height: 24 };
    case 'embedding':
      return { width: Math.max(168, 152 + extraW), height: 48 };
    case 'linear-down':
    case 'linear-up': {
      const baseH = showHeads && node.heads ? 86 : 46;
      return { width: Math.max(122, 114 + extraW), height: baseH };
    }
    case 'op-circle':
      return { width: 42, height: 42 };
    case 'ff-hex':
      return { width: Math.max(148, 134 + extraW), height: 54 };
    case 'mask':
      return { width: Math.max(128, 114 + extraW), height: 54 };
    case 'softmax':
      return { width: Math.max(124, 112 + extraW), height: 48 };
    case 'group':
      return { width: Math.max(220, 180 + extraW), height: 40 };
    case 'box':
    default:
      return { width: Math.max(136, 122 + extraW), height: 44 };
  }
}

function measureNode(
  node: DiagramNode,
  openIds: Set<string>,
  showHeads: boolean,
  isRoot: boolean,
  paperDirection: boolean
): MeasuredTree {
  const hasChildren = Boolean(node.children && node.children.length > 0);
  const isOpen = isRoot ? hasChildren : Boolean(hasChildren && openIds.has(node.id));

  if (!isOpen || !node.children || node.children.length === 0) {
    const { width, height } = getLeafSize(node, showHeads);
    return { node, width, height, isOpen: false, children: [] };
  }

  const measuredChildren = node.children.map((child) =>
    measureNode(child, openIds, showHeads, false, paperDirection)
  );

  // Group children by logical row
  const rowMap = new Map<number, MeasuredTree[]>();
  for (const mc of measuredChildren) {
    const list = rowMap.get(mc.node.row) ?? [];
    list.push(mc);
    rowMap.set(mc.node.row, list);
  }
  const sortedRows = Array.from(rowMap.keys()).sort((a, b) => a - b);

  // Compute column centers from integer column slots first so fractional cols (e.g. 0.5) interpolate cleanly
  const colHalfWidth = new Map<number, number>();
  for (const row of sortedRows) {
    const rowItems = rowMap.get(row)!;
    const isSingleOpenGroup = rowItems.length === 1 && rowItems[0].isOpen;
    if (isSingleOpenGroup) continue;
    for (const item of rowItems) {
      if (!Number.isInteger(item.node.col)) continue;
      const half = item.width / 2;
      const prev = colHalfWidth.get(item.node.col) ?? 0;
      if (half > prev) colHalfWidth.set(item.node.col, half);
    }
  }

  // Fallback if all columns are fractional
  if (colHalfWidth.size === 0) {
    for (const mc of measuredChildren) {
      const half = mc.width / 2;
      const prev = colHalfWidth.get(mc.node.col) ?? 0;
      if (half > prev) colHalfWidth.set(mc.node.col, half);
    }
  }

  const sortedCols = Array.from(colHalfWidth.keys()).sort((a, b) => a - b);
  const colCenter = new Map<number, number>();
  let cursor = 0;
  for (let i = 0; i < sortedCols.length; i++) {
    const c = sortedCols[i];
    const half = colHalfWidth.get(c)!;
    if (i === 0) {
      colCenter.set(c, half);
      cursor = half * 2;
    } else {
      const center = cursor + GAP_X + half;
      colCenter.set(c, center);
      cursor = center + half;
    }
  }

  const gridWidth = cursor;

  function resolveColCenter(col: number): number {
    if (colCenter.has(col)) return colCenter.get(col)!;
    if (sortedCols.length === 0) return 0;
    if (col <= sortedCols[0]) return colCenter.get(sortedCols[0])!;
    if (col >= sortedCols[sortedCols.length - 1]) {
      return colCenter.get(sortedCols[sortedCols.length - 1])!;
    }
    for (let i = 0; i < sortedCols.length - 1; i++) {
      const c0 = sortedCols[i];
      const c1 = sortedCols[i + 1];
      if (col > c0 && col < c1) {
        const t = (col - c0) / (c1 - c0);
        return colCenter.get(c0)! * (1 - t) + colCenter.get(c1)! * t;
      }
    }
    return gridWidth / 2;
  }

  // Swap top/bottom padding when flipping vertically so the 28px title bar stays clear
  const padX = isRoot ? ROOT_PAD_X : GROUP_PAD_X;
  const padTop = isRoot ? ROOT_PAD_Y : paperDirection ? GROUP_PAD_BOTTOM : GROUP_PAD_TOP;
  const padBottom = isRoot ? ROOT_PAD_Y : paperDirection ? GROUP_PAD_TOP : GROUP_PAD_BOTTOM;

  let curY = padTop;
  let minLeft = Infinity;
  let maxRight = -Infinity;

  const placed: Array<{ measured: MeasuredTree; relX: number; relY: number }> = [];

  for (const row of sortedRows) {
    const rowItems = rowMap.get(row)!.slice().sort((a, b) => a.node.col - b.node.col);
    const rowHeight = Math.max(...rowItems.map((m) => m.height));

    const rowPositions = rowItems.map((item) => {
      let cx: number;
      if (rowItems.length === 1 && item.isOpen) {
        cx = gridWidth > 0 ? gridWidth / 2 : item.width / 2;
      } else {
        cx = resolveColCenter(item.node.col);
      }
      return { item, x: cx - item.width / 2 };
    });

    // Guarantee zero horizontal overlap within the row
    for (let i = 1; i < rowPositions.length; i++) {
      const prev = rowPositions[i - 1];
      const curr = rowPositions[i];
      const minX = prev.x + prev.item.width + GAP_X;
      if (curr.x < minX) {
        curr.x = minX;
      }
    }

    for (const rp of rowPositions) {
      const yOffset = (rowHeight - rp.item.height) / 2;
      placed.push({
        measured: rp.item,
        relX: rp.x,
        relY: curY + yOffset,
      });
      if (rp.x < minLeft) minLeft = rp.x;
      if (rp.x + rp.item.width > maxRight) maxRight = rp.x + rp.item.width;
    }

    curY += rowHeight + GAP_Y;
  }

  const contentWidth = isFinite(minLeft) ? maxRight - minLeft : 180;
  const headerMinWidth = isRoot ? 260 : Math.max(220, node.label.length * 9 + 64);
  const innerWidth = Math.max(contentWidth, headerMinWidth - padX * 2);
  const shiftX = padX + (innerWidth - contentWidth) / 2 - (isFinite(minLeft) ? minLeft : 0);

  for (const p of placed) {
    p.relX += shiftX;
  }

  const totalWidth = innerWidth + padX * 2;
  const totalHeight = Math.max(curY - GAP_Y + padBottom, 80);

  return {
    node,
    width: totalWidth,
    height: totalHeight,
    isOpen: true,
    children: placed,
  };
}

function flattenMeasured(
  measured: MeasuredTree,
  offsetX: number,
  offsetY: number,
  parentId: string | null,
  depth: number,
  outNodes: PositionedNode[],
  nodeMap: Map<string, PositionedNode>,
  outContainers: Array<{ node: DiagramNode; positioned: PositionedNode }>
): void {
  const positioned: PositionedNode = {
    node: measured.node,
    x: offsetX,
    y: offsetY,
    width: measured.width,
    height: measured.height,
    isOpen: measured.isOpen,
    parentId,
    depth,
  };

  if (depth > 0) {
    outNodes.push(positioned);
  }
  nodeMap.set(measured.node.id, positioned);

  if (measured.isOpen) {
    outContainers.push({ node: measured.node, positioned });
    for (const child of measured.children) {
      flattenMeasured(
        child.measured,
        offsetX + child.relX,
        offsetY + child.relY,
        measured.node.id,
        depth + 1,
        outNodes,
        nodeMap,
        outContainers
      );
    }
  }
}

function routeEdgesForContainer(
  container: DiagramNode,
  containerPos: PositionedNode,
  nodeMap: Map<string, PositionedNode>,
  paperDirection: boolean,
  outEdges: RoutedEdge[]
): void {
  const edges: DiagramEdge[] = container.edges ?? [];
  if (edges.length === 0) return;

  let skipIndex = 0;
  let tieIndex = 0;

  for (const edge of edges) {
    const isFromPort = edge.from === '__in__';
    const isToPort = edge.to === '__out__';
    const fromPos = isFromPort ? containerPos : nodeMap.get(edge.from);
    const toPos = isToPort ? containerPos : nodeMap.get(edge.to);

    if (!fromPos || !toPos) continue;

    if (edge.kind === 'skip') {
      const startX = fromPos.x + fromPos.width / 2;
      const startY = isFromPort
        ? fromPos.y + (paperDirection ? 10 : GROUP_PAD_TOP - 10)
        : fromPos.y + fromPos.height + 10;
      const endX = toPos.x + toPos.width;
      const endY = toPos.y + toPos.height / 2;
      const channelX = containerPos.x + containerPos.width - 12 - skipIndex * 10;
      skipIndex += 1;

      outEdges.push({
        id: edge.id,
        kind: 'skip',
        points: [
          { x: startX, y: startY },
          { x: channelX, y: startY },
          { x: channelX, y: endY },
          { x: endX, y: endY },
        ],
        skipJunction: { x: startX, y: startY },
        label: edge.label,
        labelPos: edge.label ? { x: channelX - 6, y: (startY + endY) / 2 } : undefined,
      });
      continue;
    }

    if (edge.kind === 'tie') {
      const startX = fromPos.x;
      const startY = fromPos.y + fromPos.height / 2;
      const endX = toPos.x;
      const endY = toPos.y + toPos.height / 2;
      const channelX = containerPos.x + 14 + tieIndex * 10;
      tieIndex += 1;

      outEdges.push({
        id: edge.id,
        kind: 'tie',
        points: [
          { x: startX, y: startY },
          { x: channelX, y: startY },
          { x: channelX, y: endY },
          { x: endX, y: endY },
        ],
        label: edge.label,
        labelPos: edge.label ? { x: channelX + 6, y: (startY + endY) / 2 } : undefined,
      });
      continue;
    }

    // Standard data flow edge: stop short of the 28px title bar on the side that holds the title bar
    const x1 = isFromPort ? toPos.x + toPos.width / 2 : fromPos.x + fromPos.width / 2;
    const y1 = isFromPort
      ? fromPos.y + (paperDirection ? 0 : GROUP_TITLE_H)
      : fromPos.y + fromPos.height;
    const x2 = isToPort ? fromPos.x + fromPos.width / 2 : toPos.x + toPos.width / 2;
    const y2 = isToPort
      ? toPos.y + toPos.height - (paperDirection ? GROUP_TITLE_H : 0)
      : toPos.y;

    let points: Array<{ x: number; y: number }>;
    if (Math.abs(x1 - x2) < 2) {
      points = [
        { x: x1, y: y1 },
        { x: x2, y: y2 },
      ];
    } else {
      const midY = y1 + (y2 - y1) * 0.5;
      points = [
        { x: x1, y: y1 },
        { x: x1, y: midY },
        { x: x2, y: midY },
        { x: x2, y: y2 },
      ];
    }

    outEdges.push({
      id: edge.id,
      kind: 'data',
      points,
      toPort: isToPort,
      label: edge.label,
      labelPos: edge.label
        ? { x: (x1 + x2) / 2 + 8, y: (y1 + y2) / 2 }
        : undefined,
    });
  }
}

export function flipLayoutVertically(layout: ComputedLayout): ComputedLayout {
  const H = layout.height;
  const flippedNodes: PositionedNode[] = layout.nodes.map((pn) => ({
    ...pn,
    y: H - pn.y - pn.height,
  }));

  const nodeMap = new Map<string, PositionedNode>();
  for (const pn of flippedNodes) {
    nodeMap.set(pn.node.id, pn);
  }

  const flippedEdges: RoutedEdge[] = layout.edges.map((edge) => ({
    ...edge,
    points: edge.points.map((pt) => ({ x: pt.x, y: H - pt.y })),
    skipJunction: edge.skipJunction
      ? { x: edge.skipJunction.x, y: H - edge.skipJunction.y }
      : undefined,
    labelPos: edge.labelPos
      ? { x: edge.labelPos.x, y: H - edge.labelPos.y }
      : undefined,
  }));

  return {
    width: layout.width,
    height: layout.height,
    nodes: flippedNodes,
    edges: flippedEdges,
    nodeMap,
  };
}

export function computeLayout(root: DiagramNode, options: LayoutOptions): ComputedLayout {
  const measured = measureNode(
    root,
    options.openIds,
    options.showHeads,
    true,
    options.paperDirection
  );
  const nodes: PositionedNode[] = [];
  const nodeMap = new Map<string, PositionedNode>();
  const containers: Array<{ node: DiagramNode; positioned: PositionedNode }> = [];

  flattenMeasured(measured, 0, 0, null, 0, nodes, nodeMap, containers);

  const edges: RoutedEdge[] = [];
  for (const c of containers) {
    routeEdgesForContainer(c.node, c.positioned, nodeMap, options.paperDirection, edges);
  }

  const baseLayout: ComputedLayout = {
    width: measured.width,
    height: measured.height,
    nodes,
    edges,
    nodeMap,
  };

  return options.paperDirection ? flipLayoutVertically(baseLayout) : baseLayout;
}
