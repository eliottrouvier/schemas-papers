import { ModuleSpec } from '../types/diagram';

const codeStandard = `import torch
import torch.nn as nn

class NormalizationSuite(nn.Module):
    def __init__(self, d_model=512, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def layer_norm(self, x):
        # x: (B, T, D) -> réduit sur D (dim=-1)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.gamma + self.beta

    def rms_norm(self, x):
        # x: (B, T, D) -> pas de centrage ni beta
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.gamma

    def batch_norm(self, x):
        # x: (B, T, D) -> réduit sur (B, T) par canal D
        mean = x.mean(dim=(0, 1), keepdim=True)
        var = x.var(dim=(0, 1), unbiased=False, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.gamma + self.beta

    def forward(self, x):
        return self.layer_norm(x), self.rms_norm(x), self.batch_norm(x)`;

const codeEinsum = `import torch
import torch.nn as nn

class NormalizationSuite(nn.Module):
    def __init__(self, d_model=512, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def layer_norm(self, x):
        # x: (B, T, D)
        D = x.size(-1)
        mean = torch.einsum('btd->bt', x).unsqueeze(-1) / D
        centered = x - mean
        var = torch.einsum('btd,btd->bt', centered, centered).unsqueeze(-1) / D
        return (centered / torch.sqrt(var + self.eps)) * self.gamma + self.beta

    def rms_norm(self, x):
        # x: (B, T, D)
        D = x.size(-1)
        ms = torch.einsum('btd,btd->bt', x, x).unsqueeze(-1) / D
        return (x / torch.sqrt(ms + self.eps)) * self.gamma

    def batch_norm(self, x):
        # x: (B, T, D)
        N = x.size(0) * x.size(1)
        mean = torch.einsum('btd->d', x) / N
        centered = x - mean
        var = torch.einsum('btd,btd->d', centered, centered) / N
        return (centered / torch.sqrt(var + self.eps)) * self.gamma + self.beta

    def forward(self, x):
        return self.layer_norm(x), self.rms_norm(x), self.batch_norm(x)`;

export const normsModule: ModuleSpec = {
  id: 'norms',
  title: '7. LayerNorm vs RMSNorm vs BatchNorm',
  category: 'Normalisation & Losses',
  why: "Stabilise les distributions d'activations et accélère la convergence, chaque variante choisissant des axes de normalisation adaptés aux séquences ou aux images.",
  bottlenecks: [
    'Pourquoi BatchNorm fonctionne mal sur les Transformers/NLP (longueurs variables, petits batchs, dépendance entre exemples).',
    'Pourquoi RMSNorm supprime le recentrage (moyenne) et beta pour gagner en vitesse mémoire sans perte de qualité.',
    'Différence de comportement train vs eval dans BatchNorm (running_mean / running_var en inférence).',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'norm_root',
    label: 'NormalizationSuite',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'norm_in', label: 'x (B, T, D)', kind: 'io', family: 'structure', row: 0, col: 1 },
      {
        id: 'ln_group',
        label: 'LayerNorm',
        subtitle: 'axe D',
        kind: 'group',
        family: 'norm',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'ln_stats', label: 'μ, σ² (dim=-1)', subtitle: '(B, T, 1)', kind: 'box', family: 'norm', row: 0, col: 0 },
          { id: 'ln_norm', label: 'Normalize', subtitle: '(x - μ) / √(σ² + ε)', kind: 'box', family: 'norm', row: 1, col: 0 },
          { id: 'ln_affine', label: 'γ · x̂ + β', subtitle: 'scale & shift', kind: 'box', family: 'output', row: 2, col: 0 },
        ],
        edges: [
          { id: 'e_ln_0', from: '__in__', to: 'ln_stats', kind: 'data' },
          { id: 'e_ln_1', from: 'ln_stats', to: 'ln_norm', kind: 'data' },
          { id: 'e_ln_2', from: 'ln_norm', to: 'ln_affine', kind: 'data' },
          { id: 'e_ln_3', from: 'ln_affine', to: '__out__', kind: 'data' },
        ],
      },
      {
        id: 'rms_group',
        label: 'RMSNorm',
        subtitle: 'axe D (sans μ)',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 1,
        children: [
          { id: 'rms_stat', label: 'RMS (dim=-1)', subtitle: '√mean(x²)', kind: 'box', family: 'norm', row: 0, col: 0 },
          { id: 'rms_scale', label: '(x / RMS) · γ', subtitle: 'pas de β', kind: 'box', family: 'output', row: 1, col: 0 },
        ],
        edges: [
          { id: 'e_rms_0', from: '__in__', to: 'rms_stat', kind: 'data' },
          { id: 'e_rms_1', from: 'rms_stat', to: 'rms_scale', kind: 'data' },
          { id: 'e_rms_2', from: 'rms_scale', to: '__out__', kind: 'data' },
        ],
      },
      {
        id: 'bn_group',
        label: 'BatchNorm',
        subtitle: 'axes (B, T)',
        kind: 'group',
        family: 'structure',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 2,
        children: [
          { id: 'bn_stats', label: 'μ, σ² (B, T)', subtitle: '(1, 1, D)', kind: 'box', family: 'norm', row: 0, col: 0 },
          { id: 'bn_norm', label: 'Normalize', subtitle: '(x - μ) / √(σ² + ε)', kind: 'box', family: 'norm', row: 1, col: 0 },
          { id: 'bn_affine', label: 'γ · x̂ + β', subtitle: 'par canal D', kind: 'box', family: 'output', row: 2, col: 0 },
        ],
        edges: [
          { id: 'e_bn_0', from: '__in__', to: 'bn_stats', kind: 'data' },
          { id: 'e_bn_1', from: 'bn_stats', to: 'bn_norm', kind: 'data' },
          { id: 'e_bn_2', from: 'bn_norm', to: 'bn_affine', kind: 'data' },
          { id: 'e_bn_3', from: 'bn_affine', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'norm_out', label: 'y_ln, y_rms, y_bn', kind: 'io', family: 'structure', row: 2, col: 1 },
    ],
    edges: [
      { id: 'e_n_ln', from: 'norm_in', to: 'ln_group', kind: 'data' },
      { id: 'e_n_rms', from: 'norm_in', to: 'rms_group', kind: 'data' },
      { id: 'e_n_bn', from: 'norm_in', to: 'bn_group', kind: 'data' },
      { id: 'e_ln_o', from: 'ln_group', to: 'norm_out', kind: 'data' },
      { id: 'e_rms_o', from: 'rms_group', to: 'norm_out', kind: 'data' },
      { id: 'e_bn_o', from: 'bn_group', to: 'norm_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'norm_in', standardLines: [30], einsumLines: [33] },
    { nodeId: 'ln_group', standardLines: [11, 12], einsumLines: [11, 12] },
    { nodeId: 'ln_stats', standardLines: [13, 14], einsumLines: [13, 14, 15, 16] },
    { nodeId: 'ln_norm', standardLines: [15], einsumLines: [17] },
    { nodeId: 'ln_affine', standardLines: [8, 9, 16], einsumLines: [8, 9, 17] },
    { nodeId: 'rms_group', standardLines: [18, 19], einsumLines: [19, 20] },
    { nodeId: 'rms_stat', standardLines: [20], einsumLines: [21, 22] },
    { nodeId: 'rms_scale', standardLines: [8, 21], einsumLines: [8, 23] },
    { nodeId: 'bn_group', standardLines: [23, 24], einsumLines: [25, 26] },
    { nodeId: 'bn_stats', standardLines: [25, 26], einsumLines: [27, 28, 29, 30] },
    { nodeId: 'bn_norm', standardLines: [27], einsumLines: [31] },
    { nodeId: 'bn_affine', standardLines: [8, 9, 28], einsumLines: [8, 9, 31] },
    { nodeId: 'norm_out', standardLines: [31], einsumLines: [34] },
  ],
};
