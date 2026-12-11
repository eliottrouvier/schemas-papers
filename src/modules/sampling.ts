import { ModuleSpec } from '../types/diagram';

const codeStandard = `import torch
import torch.nn as nn
import torch.nn.functional as F

class NucleusSampler(nn.Module):
    def __init__(self, temperature=0.8, top_k=50, top_p=0.9):
        super().__init__()
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

    def forward(self, logits):
        # logits: (B, V) -> renvoie probabilités filtrées (B, V)
        scaled = logits / self.temperature
        if self.top_k > 0 and self.top_k < scaled.size(-1):
            kth = torch.topk(scaled, self.top_k, dim=-1).values[:, -1:]
            scaled = scaled.masked_fill(scaled < kth, float('-inf'))
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # Shift right pour conserver au moins le token le plus probable
        remove = cum_probs > self.top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
        filtered = torch.empty_like(scaled).scatter(-1, sorted_idx, sorted_logits)
        return F.softmax(filtered, dim=-1)`;

const codeEinsum = `import torch
import torch.nn as nn
import torch.nn.functional as F

class NucleusSampler(nn.Module):
    def __init__(self, temperature=0.8, top_k=50, top_p=0.9):
        super().__init__()
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

    def forward(self, logits):
        # logits: (B, V) -> renvoie probabilités filtrées (B, V)
        scaled = logits / self.temperature
        if self.top_k > 0 and self.top_k < scaled.size(-1):
            kth = torch.topk(scaled, self.top_k, dim=-1).values[:, -1:]
            scaled = scaled.masked_fill(scaled < kth, float('-inf'))
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        V = sorted_probs.size(-1)
        tri = torch.tril(torch.ones(V, V, device=logits.device))
        cum_probs = torch.einsum('ij,bj->bi', tri, sorted_probs)
        remove = cum_probs > self.top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
        filtered = torch.empty_like(scaled).scatter(-1, sorted_idx, sorted_logits)
        return F.softmax(filtered, dim=-1)`;

export const samplingModule: ModuleSpec = {
  id: 'sampling',
  title: '10. Sampling LLM (Temp, Top-k, Top-p)',
  category: 'Normalisation & Losses',
  why: 'Contrôle le compromis entre cohérence déterministe et diversité créative lors du décodage autoregressif token par token.',
  equationLatex: String.raw`p_i = \mathrm{softmax}(z_i / T),\quad \sum_{j \le k} p_{(j)} \ge p_{\mathrm{nuc}}`,
  bottlenecks: [
    'Pourquoi Top-p (Nucleus) s’adapte mieux que Top-k aux distributions tantôt très piquées tantôt plates.',
    'Piège du décalage à droite (shift right) sur le masque cumsum > p afin de ne jamais éliminer le token le plus probable.',
    'Comportement limite : T → 0 converge vers argmax (greedy), T → +inf converge vers une distribution uniforme.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'smp_root',
    label: 'NucleusSampler',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'smp_in', label: 'logits (B, V)', kind: 'io', family: 'structure', row: 0, col: 0 },
      {
        id: 'smp_block',
        label: 'Sampling Pipeline',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'smp_temp', label: '÷ T', kind: 'op-circle', family: 'structure', row: 0, col: 0 },
          { id: 'smp_topk', label: 'Top-k Filter', subtitle: 'masked_fill(-inf)', kind: 'mask', family: 'attention', row: 1, col: 0 },
          { id: 'smp_sort', label: 'Sort + CumSum', subtitle: 'descending', kind: 'box', family: 'structure', row: 2, col: 0 },
          { id: 'smp_topp', label: 'Top-p Mask', subtitle: 'shift right > p', kind: 'mask', family: 'attention', row: 3, col: 0 },
          { id: 'smp_sm', label: 'Softmax', subtitle: 'probs (B, V)', kind: 'softmax', family: 'output', row: 4, col: 0 },
        ],
        edges: [
          { id: 'e_sm_0', from: '__in__', to: 'smp_temp', kind: 'data' },
          { id: 'e_sm_1', from: 'smp_temp', to: 'smp_topk', kind: 'data' },
          { id: 'e_sm_2', from: 'smp_topk', to: 'smp_sort', kind: 'data' },
          { id: 'e_sm_3', from: 'smp_sort', to: 'smp_topp', kind: 'data' },
          { id: 'e_sm_4', from: 'smp_topp', to: 'smp_sm', kind: 'data' },
          { id: 'e_sm_5', from: 'smp_sm', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'smp_out', label: 'probs (B, V)', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_s_in', from: 'smp_in', to: 'smp_block', kind: 'data' },
      { id: 'e_s_out', from: 'smp_block', to: 'smp_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'smp_in', standardLines: [12, 13], einsumLines: [12, 13] },
    { nodeId: 'smp_block', standardLines: [5, 6], einsumLines: [5, 6] },
    { nodeId: 'smp_temp', standardLines: [8, 14], einsumLines: [8, 14] },
    { nodeId: 'smp_topk', standardLines: [9, 15, 16, 17], einsumLines: [9, 15, 16, 17] },
    { nodeId: 'smp_sort', standardLines: [18, 19], einsumLines: [18, 19, 20, 21, 22] },
    { nodeId: 'smp_topp', standardLines: [10, 21, 22, 23, 24, 25], einsumLines: [10, 23, 24, 25, 26, 27] },
    { nodeId: 'smp_sm', standardLines: [26], einsumLines: [28] },
    { nodeId: 'smp_out', standardLines: [26], einsumLines: [28] },
  ],
};
