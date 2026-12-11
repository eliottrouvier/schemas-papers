import { ModuleSpec } from '../types/diagram';

const codeStandard = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        # x: (B, T, D)
        B, T, D = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, T, T)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)                             # (B, H, T, T)
        out = attn @ v                                               # (B, H, T, d_h)
        out = out.transpose(1, 2).contiguous().view(B, T, D)         # (B, T, D)
        return self.w_o(out)`;

const codeEinsum = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        # x: (B, T, D)
        B, T, D = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_head)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_head)
        scores = torch.einsum('bthd,bshd->bhts', q, k) / math.sqrt(self.d_head)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)                             # (B, H, T, T)
        out = torch.einsum('bhts,bshd->bthd', attn, v).reshape(B, T, D)
        return self.w_o(out)`;

export const mhaModule: ModuleSpec = {
  id: 'mha',
  title: '2. Multi-Head Attention (MHA)',
  category: 'Attention & Transformer',
  why: 'Projette les représentations dans plusieurs sous-espaces parallèles afin de capturer simultanément des relations syntaxiques, sémantiques et locales distinctes.',
  equationLatex: String.raw`\mathrm{MHA}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_H)W_O`,
  bottlenecks: [
    "Pourquoi le coût total de calcul reste proche d'une seule tête à dimension D fixe (d_head = D / H).",
    'Pourquoi .contiguous() est requis avant .view() après un transpose (mémoire non contiguë en strides).',
    'Rôle exact de la projection finale W_o pour remixer les informations issues des différentes têtes.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'mha_root',
    label: 'MultiHeadAttention',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'mha_in', label: 'x (B, T, D)', kind: 'io', family: 'structure', row: 0, col: 1 },
      {
        id: 'mha_block',
        label: 'MultiHeadAttention',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 1,
        children: [
          {
            id: 'mha_q',
            label: 'Q',
            subtitle: '512 → 512',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 4, label: '8×64' },
            row: 0,
            col: 0,
          },
          {
            id: 'mha_k',
            label: 'K',
            subtitle: '512 → 512',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 4, label: '8×64' },
            row: 0,
            col: 1,
          },
          {
            id: 'mha_v',
            label: 'V',
            subtitle: '512 → 512',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 4, label: '8×64' },
            row: 0,
            col: 2,
          },
          { id: 'mha_scores', label: 'MatMul ÷√d', subtitle: '(B, H, T, T)', kind: 'box', family: 'structure', row: 1, col: 0 },
          { id: 'mha_mask', label: 'Causal Mask', subtitle: 'tril (-inf)', kind: 'mask', family: 'attention', row: 2, col: 0 },
          { id: 'mha_softmax', label: 'Softmax', subtitle: 'dim=-1', kind: 'softmax', family: 'attention', row: 3, col: 0 },
          { id: 'mha_av', label: 'MatMul + Concat', subtitle: '(B, T, D)', kind: 'box', family: 'structure', row: 4, col: 1 },
          { id: 'mha_wo', label: 'Out', subtitle: '512 → 512', kind: 'linear-up', family: 'output', row: 5, col: 1 },
        ],
        edges: [
          { id: 'e_in_q', from: '__in__', to: 'mha_q', kind: 'data' },
          { id: 'e_in_k', from: '__in__', to: 'mha_k', kind: 'data' },
          { id: 'e_in_v', from: '__in__', to: 'mha_v', kind: 'data' },
          { id: 'e_q_sc', from: 'mha_q', to: 'mha_scores', kind: 'data' },
          { id: 'e_k_sc', from: 'mha_k', to: 'mha_scores', kind: 'data' },
          { id: 'e_sc_mk', from: 'mha_scores', to: 'mha_mask', kind: 'data' },
          { id: 'e_mk_sm', from: 'mha_mask', to: 'mha_softmax', kind: 'data' },
          { id: 'e_sm_av', from: 'mha_softmax', to: 'mha_av', kind: 'data' },
          { id: 'e_v_av', from: 'mha_v', to: 'mha_av', kind: 'data' },
          { id: 'e_av_wo', from: 'mha_av', to: 'mha_wo', kind: 'data' },
          { id: 'e_wo_out', from: 'mha_wo', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'mha_out', label: 'out (B, T, D)', kind: 'io', family: 'structure', row: 2, col: 1 },
    ],
    edges: [
      { id: 'e_x_mha', from: 'mha_in', to: 'mha_block', kind: 'data' },
      { id: 'e_mha_o', from: 'mha_block', to: 'mha_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'mha_in', standardLines: [16, 17, 18], einsumLines: [16, 17, 18] },
    { nodeId: 'mha_block', standardLines: [6, 7], einsumLines: [6, 7] },
    { nodeId: 'mha_q', standardLines: [11, 19], einsumLines: [11, 19] },
    { nodeId: 'mha_k', standardLines: [12, 20], einsumLines: [12, 20] },
    { nodeId: 'mha_v', standardLines: [13, 21], einsumLines: [13, 21] },
    { nodeId: 'mha_scores', standardLines: [22], einsumLines: [22] },
    { nodeId: 'mha_mask', standardLines: [23, 24], einsumLines: [23, 24] },
    { nodeId: 'mha_softmax', standardLines: [25], einsumLines: [25] },
    { nodeId: 'mha_av', standardLines: [26, 27], einsumLines: [26] },
    { nodeId: 'mha_wo', standardLines: [14, 28], einsumLines: [14, 27] },
    { nodeId: 'mha_out', standardLines: [28], einsumLines: [27] },
  ],
};
