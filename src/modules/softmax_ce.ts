import { ModuleSpec } from '../types/diagram';

const codeStandard = `import torch
import torch.nn as nn

class StableCrossEntropy(nn.Module):
    def __init__(self, ignore_index=-100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        # logits: (N, V), targets: (N,)
        max_logits = logits.max(dim=-1, keepdim=True).values
        shifted = logits - max_logits                  # Stabilité numérique
        log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
        log_probs = shifted - log_sum_exp              # (N, V)
        valid = targets != self.ignore_index           # (N,)
        safe_targets = targets.clamp(min=0)
        nll = -log_probs[torch.arange(logits.size(0), device=logits.device), safe_targets]
        return nll[valid].mean()`;

const codeEinsum = `import torch
import torch.nn as nn
import torch.nn.functional as F

class StableCrossEntropy(nn.Module):
    def __init__(self, ignore_index=-100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        # logits: (N, V), targets: (N,)
        max_logits = logits.max(dim=-1, keepdim=True).values
        shifted = logits - max_logits
        sum_exp = torch.einsum('nv->n', torch.exp(shifted)).unsqueeze(-1)
        log_probs = shifted - torch.log(sum_exp)       # (N, V)
        valid = targets != self.ignore_index           # (N,)
        one_hot = F.one_hot(targets.clamp(min=0), logits.size(-1)).float()
        nll = -torch.einsum('nv,nv->n', log_probs, one_hot)
        return nll[valid].mean()`;

export const softmaxCeModule: ModuleSpec = {
  id: 'softmax_ce',
  title: '9. Softmax stable & Cross-Entropy',
  category: 'Normalisation & Losses',
  why: "Transforme des logits arbitraires en distribution de probabilité et mesure l'écart à la cible sans risque d'overflow numérique.",
  equationLatex: String.raw`\mathcal{L}=-\frac{1}{|V|}\sum_{i\in V}\!\left(z_{i,y_i}-\log\sum_c e^{z_{i,c}-m_i}-m_i\right)`,
  bottlenecks: [
    'Pourquoi calculer exp(x) directement provoque des NaN/Inf et comment le Log-Sum-Exp trick (x - max(x)) résout le problème.',
    'Pourquoi F.cross_entropy attend des logits bruts et jamais des probabilités (applique log_softmax en interne).',
    'Gestion propre du padding via ignore_index : ne jamais diviser par N total mais par le nombre de tokens valides.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'ce_root',
    label: 'StableCrossEntropy',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'ce_logits', label: 'logits (N, V)', kind: 'io', family: 'structure', row: 0, col: 0 },
      { id: 'ce_targets', label: 'targets (N,)', kind: 'io', family: 'structure', row: 0, col: 1 },
      {
        id: 'ce_block',
        label: 'Log-Sum-Exp & NLL',
        kind: 'group',
        family: 'norm',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'ce_shift', label: 'x - max(x)', subtitle: 'stabilité exp', kind: 'box', family: 'structure', row: 0, col: 0 },
          { id: 'ce_tgt_pass', label: 'targets (y_i)', subtitle: 'clamp(min=0)', kind: 'box', family: 'structure', row: 0, col: 1 },
          { id: 'ce_lse', label: 'Log-Sum-Exp', subtitle: 'log Σ exp(x_i)', kind: 'softmax', family: 'attention', row: 1, col: 0 },
          { id: 'ce_gather', label: 'Select Target', subtitle: '-log_probs[i, y_i]', kind: 'box', family: 'output', row: 2, col: 0.5 },
          { id: 'ce_mask', label: 'Ignore Padding', subtitle: 'mean(valid)', kind: 'mask', family: 'norm', row: 3, col: 0.5 },
        ],
        edges: [
          { id: 'e_ce_0', from: '__in__', to: 'ce_shift', kind: 'data', label: 'logits' },
          { id: 'e_ce_0t', from: '__in__', to: 'ce_tgt_pass', kind: 'data', label: 'targets' },
          { id: 'e_ce_1', from: 'ce_shift', to: 'ce_lse', kind: 'data' },
          { id: 'e_ce_2', from: 'ce_lse', to: 'ce_gather', kind: 'data', label: 'log_probs' },
          { id: 'e_ce_2t', from: 'ce_tgt_pass', to: 'ce_gather', kind: 'data', label: 'y_i' },
          { id: 'e_ce_3', from: 'ce_gather', to: 'ce_mask', kind: 'data' },
          { id: 'e_ce_3t', from: 'ce_tgt_pass', to: 'ce_mask', kind: 'data', label: 'valid' },
          { id: 'e_ce_4', from: 'ce_mask', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'ce_out', label: 'loss (scalar)', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_cl_b', from: 'ce_logits', to: 'ce_block', kind: 'data' },
      { id: 'e_ct_b', from: 'ce_targets', to: 'ce_block', kind: 'data' },
      { id: 'e_cb_o', from: 'ce_block', to: 'ce_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'ce_logits', standardLines: [9, 10], einsumLines: [10, 11] },
    { nodeId: 'ce_targets', standardLines: [9, 10], einsumLines: [10, 11] },
    { nodeId: 'ce_block', standardLines: [4, 5], einsumLines: [5, 6] },
    { nodeId: 'ce_shift', standardLines: [11, 12], einsumLines: [12, 13] },
    { nodeId: 'ce_tgt_pass', standardLines: [15, 16], einsumLines: [16, 17] },
    { nodeId: 'ce_lse', standardLines: [13, 14], einsumLines: [14, 15] },
    { nodeId: 'ce_gather', standardLines: [16, 17], einsumLines: [17, 18] },
    { nodeId: 'ce_mask', standardLines: [7, 15, 18], einsumLines: [8, 16, 19] },
    { nodeId: 'ce_out', standardLines: [18], einsumLines: [19] },
  ],
};
