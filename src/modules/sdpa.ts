import { ModuleSpec } from '../types/diagram';

const codeStandard = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ScaledDotProductAttention(nn.Module):
    def forward(self, q, k, v, causal=True):
        # q, k, v: (B, T, d_k)
        d_k = q.size(-1)
        scores = q @ k.transpose(-2, -1)             # (B, T, T)
        scores = scores / math.sqrt(d_k)             # (B, T, T)
        if causal:
            T = q.size(-2)
            mask = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool))
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)             # (B, T, T)
        out = attn @ v                               # (B, T, d_k)
        return out`;

const codeEinsum = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ScaledDotProductAttention(nn.Module):
    def forward(self, q, k, v, causal=True):
        # q, k, v: (B, T, d_k)
        d_k = q.size(-1)
        scores = torch.einsum('btd,bsd->bts', q, k)  # (B, T, T)
        scores = scores / math.sqrt(d_k)             # (B, T, T)
        if causal:
            T = q.size(-2)
            mask = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool))
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)             # (B, T, T)
        out = torch.einsum('bts,bsd->btd', attn, v)  # (B, T, d_k)
        return out`;

export const sdpaModule: ModuleSpec = {
  id: 'sdpa',
  title: '1. Scaled Dot-Product Attention',
  category: 'Attention & Transformer',
  why: "Permet à chaque token d'agréger dynamiquement l'information pertinente de toute la séquence en parallèle, sans la récurrence séquentielle des RNN.",
  equationLatex: String.raw`\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V`,
  bottlenecks: [
    'Complexité quadratique O(T^2) en mémoire et calcul sur la matrice de scores.',
    'Pourquoi diviser par sqrt(d_k) : maintient une variance unitaire des produits scalaires et évite la saturation du softmax.',
    "Pourquoi masquer à -inf avant le softmax plutôt qu'à 0 après (pour que les poids futurs valent exactement 0 sans fausser la normalisation).",
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'sdpa_root',
    label: 'ScaledDotProductAttention',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'in_q', label: 'Q (B, T, d_k)', kind: 'io', family: 'structure', row: 0, col: 0 },
      { id: 'in_k', label: 'K (B, T, d_k)', kind: 'io', family: 'structure', row: 0, col: 1 },
      { id: 'in_v', label: 'V (B, T, d_k)', kind: 'io', family: 'structure', row: 0, col: 2 },
      {
        id: 'sdpa_core',
        label: 'Scaled Dot-Product Attention',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 1,
        children: [
          { id: 'qk_matmul', label: 'MatMul', subtitle: 'Q @ K^T', kind: 'box', family: 'structure', row: 0, col: 0 },
          { id: 'v_pass', label: 'V (bypass)', subtitle: '(B, T, d_k)', kind: 'box', family: 'output', row: 0, col: 1 },
          { id: 'scale', label: '÷√d', kind: 'op-circle', family: 'structure', row: 1, col: 0 },
          { id: 'causal_mask', label: 'Causal Mask', subtitle: 'tril (-inf)', kind: 'mask', family: 'attention', row: 2, col: 0 },
          { id: 'softmax', label: 'Softmax', subtitle: 'dim=-1', kind: 'softmax', family: 'attention', row: 3, col: 0 },
          { id: 'av_matmul', label: 'MatMul', subtitle: 'attn @ V', kind: 'box', family: 'structure', row: 4, col: 0.5 },
        ],
        edges: [
          { id: 'e_in_qk', from: '__in__', to: 'qk_matmul', kind: 'data', label: 'Q, K' },
          { id: 'e_in_v', from: '__in__', to: 'v_pass', kind: 'data', label: 'V' },
          { id: 'e_qk_scale', from: 'qk_matmul', to: 'scale', kind: 'data' },
          { id: 'e_scale_mask', from: 'scale', to: 'causal_mask', kind: 'data' },
          { id: 'e_mask_sm', from: 'causal_mask', to: 'softmax', kind: 'data' },
          { id: 'e_sm_av', from: 'softmax', to: 'av_matmul', kind: 'data', label: 'attn' },
          { id: 'e_v_av', from: 'v_pass', to: 'av_matmul', kind: 'data', label: 'V' },
          { id: 'e_av_out', from: 'av_matmul', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'out_sdpa', label: 'out (B, T, d_k)', kind: 'io', family: 'structure', row: 2, col: 1 },
    ],
    edges: [
      { id: 'e_q_core', from: 'in_q', to: 'sdpa_core', kind: 'data' },
      { id: 'e_k_core', from: 'in_k', to: 'sdpa_core', kind: 'data' },
      { id: 'e_v_core', from: 'in_v', to: 'sdpa_core', kind: 'data' },
      { id: 'e_core_out', from: 'sdpa_core', to: 'out_sdpa', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'in_q', standardLines: [7, 8], einsumLines: [7, 8] },
    { nodeId: 'in_k', standardLines: [7, 8], einsumLines: [7, 8] },
    { nodeId: 'in_v', standardLines: [7, 8], einsumLines: [7, 8] },
    { nodeId: 'sdpa_core', standardLines: [6, 7], einsumLines: [6, 7] },
    { nodeId: 'qk_matmul', standardLines: [10], einsumLines: [10] },
    { nodeId: 'v_pass', standardLines: [8, 17], einsumLines: [8, 17] },
    { nodeId: 'scale', standardLines: [9, 11], einsumLines: [9, 11] },
    { nodeId: 'causal_mask', standardLines: [12, 13, 14, 15], einsumLines: [12, 13, 14, 15] },
    { nodeId: 'softmax', standardLines: [16], einsumLines: [16] },
    { nodeId: 'av_matmul', standardLines: [17], einsumLines: [17] },
    { nodeId: 'out_sdpa', standardLines: [18], einsumLines: [18] },
  ],
};
