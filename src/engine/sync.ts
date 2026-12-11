import { CodeVariant, DiagramNode, ModuleSpec } from '../types/diagram';

export interface NodeIndex {
  byId: Map<string, DiagramNode>;
  parentById: Map<string, string | null>;
  depthById: Map<string, number>;
}

export interface SyncState {
  manualOpenIds: Set<string>;
  autoOpenIds: Set<string>;
  selectedNodeId: string | null;
  selectionSource: 'diagram' | 'code' | null;
  hoveredNodeId: string | null;
}

export function buildNodeIndex(root: DiagramNode): NodeIndex {
  const byId = new Map<string, DiagramNode>();
  const parentById = new Map<string, string | null>();
  const depthById = new Map<string, number>();

  function visit(node: DiagramNode, parentId: string | null, depth: number) {
    byId.set(node.id, node);
    parentById.set(node.id, parentId);
    depthById.set(node.id, depth);
    for (const child of node.children ?? []) {
      visit(child, node.id, depth + 1);
    }
  }

  visit(root, null, 0);
  return { byId, parentById, depthById };
}

export function createInitialSyncState(root: DiagramNode): SyncState {
  const manualOpenIds = new Set<string>();

  function collectDefaults(node: DiagramNode, isRoot: boolean) {
    if (!isRoot && node.collapsible && node.defaultOpen) {
      manualOpenIds.add(node.id);
    }
    for (const child of node.children ?? []) {
      collectDefaults(child, false);
    }
  }

  collectDefaults(root, true);

  return {
    manualOpenIds,
    autoOpenIds: new Set<string>(),
    selectedNodeId: null,
    selectionSource: null,
    hoveredNodeId: null,
  };
}

export function getEffectiveOpenIds(state: SyncState): Set<string> {
  const merged = new Set<string>(state.manualOpenIds);
  for (const id of state.autoOpenIds) {
    merged.add(id);
  }
  return merged;
}

export function getCollapsibleAncestors(nodeId: string, index: NodeIndex): string[] {
  const ancestors: string[] = [];
  let curr = index.parentById.get(nodeId) ?? null;
  while (curr !== null) {
    const node = index.byId.get(curr);
    if (node && node.collapsible && index.parentById.get(curr) !== null) {
      ancestors.push(curr);
    }
    curr = index.parentById.get(curr) ?? null;
  }
  return ancestors;
}

export function getDescendantIds(nodeId: string, index: NodeIndex): string[] {
  const node = index.byId.get(nodeId);
  if (!node) return [];
  const result: string[] = [];

  function walk(n: DiagramNode) {
    for (const child of n.children ?? []) {
      result.push(child.id);
      walk(child);
    }
  }

  walk(node);
  return result;
}

export function getLinesForNode(
  module: ModuleSpec,
  nodeId: string | null,
  variant: CodeVariant
): number[] {
  if (!nodeId) return [];
  const binding = module.bindings.find((b) => b.nodeId === nodeId);
  if (!binding) return [];
  if (variant === 'einsum' && binding.einsumLines) {
    return binding.einsumLines;
  }
  return binding.standardLines;
}

export function getNodeForLine(
  module: ModuleSpec,
  line: number,
  variant: CodeVariant,
  index: NodeIndex
): string | null {
  let bestNodeId: string | null = null;
  let bestDepth = -1;

  for (const binding of module.bindings) {
    const lines =
      variant === 'einsum' && binding.einsumLines
        ? binding.einsumLines
        : binding.standardLines;
    if (lines.includes(line)) {
      const depth = index.depthById.get(binding.nodeId) ?? 0;
      if (depth > bestDepth) {
        bestDepth = depth;
        bestNodeId = binding.nodeId;
      }
    }
  }

  return bestNodeId;
}

export function getVisibleRepresentative(
  nodeId: string,
  openIds: Set<string>,
  index: NodeIndex
): string {
  let curr: string | null = nodeId;
  let visible = nodeId;
  while (curr !== null) {
    const parent: string | null = index.parentById.get(curr) ?? null;
    if (parent !== null) {
      const parentNode = index.byId.get(parent);
      const isRoot = index.parentById.get(parent) === null;
      if (!isRoot && parentNode?.collapsible && !openIds.has(parent)) {
        visible = parent;
      }
    }
    curr = parent;
  }
  return visible;
}

export function selectNodeFromDiagram(state: SyncState, nodeId: string): SyncState {
  return {
    ...state,
    autoOpenIds: new Set<string>(),
    selectedNodeId: nodeId,
    selectionSource: 'diagram',
  };
}

export function selectLineFromCode(
  state: SyncState,
  module: ModuleSpec,
  line: number,
  variant: CodeVariant,
  index: NodeIndex
): SyncState {
  const targetNodeId = getNodeForLine(module, line, variant, index);
  if (!targetNodeId) {
    return {
      ...state,
      autoOpenIds: new Set<string>(),
      selectedNodeId: null,
      selectionSource: null,
    };
  }

  const ancestors = getCollapsibleAncestors(targetNodeId, index);
  const nextAutoOpen = new Set<string>();
  for (const ancId of ancestors) {
    if (!state.manualOpenIds.has(ancId)) {
      nextAutoOpen.add(ancId);
    }
  }

  return {
    ...state,
    autoOpenIds: nextAutoOpen,
    selectedNodeId: targetNodeId,
    selectionSource: 'code',
  };
}

export function toggleNodeOpen(
  state: SyncState,
  nodeId: string,
  index: NodeIndex
): SyncState {
  const node = index.byId.get(nodeId);
  if (!node || !node.collapsible) return state;

  const isCurrentlyOpen =
    state.manualOpenIds.has(nodeId) || state.autoOpenIds.has(nodeId);

  const nextManual = new Set<string>(state.manualOpenIds);
  const nextAuto = new Set<string>(state.autoOpenIds);

  if (isCurrentlyOpen) {
    nextManual.delete(nodeId);
    nextAuto.delete(nodeId);
    for (const desc of getDescendantIds(nodeId, index)) {
      nextManual.delete(desc);
      nextAuto.delete(desc);
    }
  } else {
    nextManual.add(nodeId);
    nextAuto.delete(nodeId);
  }

  return {
    ...state,
    manualOpenIds: nextManual,
    autoOpenIds: nextAuto,
  };
}
