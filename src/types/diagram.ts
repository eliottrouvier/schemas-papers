export type NodeKind =
  | 'io'
  | 'embedding'
  | 'group'
  | 'linear-down'
  | 'linear-up'
  | 'op-circle'
  | 'ff-hex'
  | 'box'
  | 'mask'
  | 'softmax';

export type NodeFamily =
  | 'structure'
  | 'embedding'
  | 'attention'
  | 'output'
  | 'norm'
  | 'ff';

export type CodeVariant = 'standard' | 'einsum';

export type ModuleCategory =
  | 'Attention & Transformer'
  | 'Normalisation & Losses'
  | 'Vision, Finetuning & Algo';

export interface HeadSliceSpec {
  count: number;
  label: string;
}

export interface DiagramEdge {
  id: string;
  from: string;
  to: string;
  kind: 'data' | 'skip' | 'tie';
  label?: string;
}

export interface DiagramNode {
  id: string;
  label: string;
  subtitle?: string;
  kind: NodeKind;
  family: NodeFamily;
  maskStyle?: 'causal' | 'band';
  collapsible?: boolean;
  defaultOpen?: boolean;
  heads?: HeadSliceSpec;
  children?: DiagramNode[];
  edges?: DiagramEdge[];
  row: number;
  col: number;
}

export interface CodeBinding {
  nodeId: string;
  standardLines: number[];
  einsumLines?: number[];
}

export interface ModuleSpec {
  id: string;
  title: string;
  category: ModuleCategory;
  why: string;
  equationLatex: string;
  bottlenecks: string[];
  codeStandard: string;
  codeEinsum?: string;
  root: DiagramNode;
  bindings: CodeBinding[];
}

export interface PositionedNode {
  node: DiagramNode;
  x: number;
  y: number;
  width: number;
  height: number;
  isOpen: boolean;
  parentId: string | null;
  depth: number;
}

export interface RoutedEdge {
  id: string;
  kind: 'data' | 'skip' | 'tie';
  points: Array<{ x: number; y: number }>;
  toPort?: boolean;
  label?: string;
  labelPos?: { x: number; y: number };
  skipJunction?: { x: number; y: number };
}

export interface ComputedLayout {
  width: number;
  height: number;
  nodes: PositionedNode[];
  edges: RoutedEdge[];
  nodeMap: Map<string, PositionedNode>;
}
