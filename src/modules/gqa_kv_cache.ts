import { ModuleSpec } from '../types/diagram';

const codeStandard = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GQAttentionKVCache(nn.Module):
    def __init__(self, d_model=512, n_heads=8, n_kv_heads=2):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_cache=None):
        # x: (B, T, D)
        B, T, D = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past, k], dim=2)          # (B, H_kv, T_total, d_h)
            v = torch.cat([v_past, v], dim=2)
        new_cache = (k, v)
        k_exp = k.repeat_interleave(self.n_rep, dim=1) # (B, H_q, T_total, d_h)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)
        scores = (q @ k_exp.transpose(-2, -1)) / math.sqrt(self.d_head)
        if T > 1:
            T_tot = k.size(2)
            mask = torch.tril(torch.ones(T, T_tot, device=x.device, dtype=torch.bool), diagonal=T_tot - T)
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v_exp).transpose(1, 2).contiguous().view(B, T, D)
        return self.w_o(out), new_cache`;

const codeEinsum = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GQAttentionKVCache(nn.Module):
    def __init__(self, d_model=512, n_heads=8, n_kv_heads=2):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_cache=None):
        # x: (B, T, D)
        B, T, D = x.shape
        q = self.w_q(x).view(B, T, self.n_kv_heads, self.n_rep, self.d_head)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.d_head)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.d_head)
        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past.transpose(1, 2), k], dim=1)
            v = torch.cat([v_past.transpose(1, 2), v], dim=1)
        new_cache = (k.transpose(1, 2), v.transpose(1, 2))
        scores = torch.einsum('btgrd,bsgd->bgrts', q, k) / math.sqrt(self.d_head)
        if T > 1:
            T_tot = k.size(1)
            mask = torch.tril(torch.ones(T, T_tot, device=x.device, dtype=torch.bool), diagonal=T_tot - T)
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        out = torch.einsum('bgrts,bsgd->btgrd', attn, v).reshape(B, T, D)
        return self.w_o(out), new_cache`;

export const gqaModule: ModuleSpec = {
  id: 'gqa_kv_cache',
  title: '3. GQA & KV Cache',
  category: 'Attention & Transformer',
  why: "Réduit drastiquement la bande passante mémoire et l'empreinte du KV cache au décodage en partageant les clés/valeurs entre groupes de requêtes.",
  equationLatex: String.raw`K_t = \mathrm{cat}(K_{<t},\, x_t W_K),\quad H_q = r \cdot H_{kv}`,
  bottlenecks: [
    'Pourquoi le décodage autoregressif est memory-bandwidth bound plutôt que compute bound.',
    'Compromis qualité/mémoire entre MHA (H_kv = H_q), GQA (1 < H_kv < H_q) et MQA (H_kv = 1).',
    'Piège prefill vs décodage : le masque causal est nécessaire quand T > 1 (diagonal = T_tot - T), inutile pour T = 1.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'gqa_root',
    label: 'GQAttentionKVCache',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'gqa_in', label: 'x (B, T, D)', kind: 'io', family: 'structure', row: 0, col: 1 },
      {
        id: 'gqa_block',
        label: 'Grouped-Query Attention',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 1,
        children: [
          {
            id: 'gqa_q',
            label: 'Q',
            subtitle: '512 → 512',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 4, label: '8×64' },
            row: 0,
            col: 0,
          },
          {
            id: 'gqa_k',
            label: 'K',
            subtitle: '512 → 128',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 2, label: '2×64' },
            row: 0,
            col: 1,
          },
          {
            id: 'gqa_v',
            label: 'V',
            subtitle: '512 → 128',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 2, label: '2×64' },
            row: 0,
            col: 2,
          },
          { id: 'gqa_cache', label: 'KV Cache Concat', subtitle: 'cat(past, curr)', kind: 'box', family: 'structure', row: 1, col: 1 },
          { id: 'gqa_rep', label: 'Group Broadcast', subtitle: 'n_rep = 4', kind: 'box', family: 'structure', row: 2, col: 1 },
          { id: 'gqa_scores', label: 'MatMul ÷√d', subtitle: 'Q @ K^T', kind: 'box', family: 'structure', row: 3, col: 0 },
          { id: 'gqa_mask', label: 'Causal Mask', subtitle: 'if T > 1', kind: 'mask', family: 'attention', row: 4, col: 0 },
          { id: 'gqa_softmax', label: 'Softmax', subtitle: 'dim=-1', kind: 'softmax', family: 'attention', row: 5, col: 0 },
          { id: 'gqa_av', label: 'MatMul', subtitle: 'attn @ V', kind: 'box', family: 'structure', row: 6, col: 1 },
          { id: 'gqa_wo', label: 'Out', subtitle: '512 → 512', kind: 'linear-up', family: 'output', row: 7, col: 1 },
        ],
        edges: [
          { id: 'e_gi_q', from: '__in__', to: 'gqa_q', kind: 'data' },
          { id: 'e_gi_k', from: '__in__', to: 'gqa_k', kind: 'data' },
          { id: 'e_gi_v', from: '__in__', to: 'gqa_v', kind: 'data' },
          { id: 'e_gk_ca', from: 'gqa_k', to: 'gqa_cache', kind: 'data' },
          { id: 'e_gv_ca', from: 'gqa_v', to: 'gqa_cache', kind: 'data' },
          { id: 'e_ca_rp', from: 'gqa_cache', to: 'gqa_rep', kind: 'data' },
          { id: 'e_gq_sc', from: 'gqa_q', to: 'gqa_scores', kind: 'data', label: 'q' },
          { id: 'e_rp_sc', from: 'gqa_rep', to: 'gqa_scores', kind: 'data', label: 'k_exp' },
          { id: 'e_sc_mk', from: 'gqa_scores', to: 'gqa_mask', kind: 'data' },
          { id: 'e_mk_sm', from: 'gqa_mask', to: 'gqa_softmax', kind: 'data' },
          { id: 'e_sm_av', from: 'gqa_softmax', to: 'gqa_av', kind: 'data', label: 'attn' },
          { id: 'e_rp_av', from: 'gqa_rep', to: 'gqa_av', kind: 'data', label: 'v_exp' },
          { id: 'e_av_wo', from: 'gqa_av', to: 'gqa_wo', kind: 'data' },
          { id: 'e_wo_out', from: 'gqa_wo', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'gqa_out', label: 'out, new_cache', kind: 'io', family: 'structure', row: 2, col: 1 },
    ],
    edges: [
      { id: 'e_g_in', from: 'gqa_in', to: 'gqa_block', kind: 'data' },
      { id: 'e_g_out', from: 'gqa_block', to: 'gqa_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'gqa_in', standardLines: [18, 19, 20], einsumLines: [18, 19, 20] },
    { nodeId: 'gqa_block', standardLines: [6, 7], einsumLines: [6, 7] },
    { nodeId: 'gqa_q', standardLines: [13, 21], einsumLines: [13, 21] },
    { nodeId: 'gqa_k', standardLines: [14, 22], einsumLines: [14, 22] },
    { nodeId: 'gqa_v', standardLines: [15, 23], einsumLines: [15, 23] },
    { nodeId: 'gqa_cache', standardLines: [24, 25, 26, 27, 28], einsumLines: [24, 25, 26, 27, 28] },
    { nodeId: 'gqa_rep', standardLines: [11, 29, 30], einsumLines: [11, 21] },
    { nodeId: 'gqa_scores', standardLines: [31], einsumLines: [29] },
    { nodeId: 'gqa_mask', standardLines: [32, 33, 34, 35], einsumLines: [30, 31, 32, 33] },
    { nodeId: 'gqa_softmax', standardLines: [36], einsumLines: [34] },
    { nodeId: 'gqa_av', standardLines: [37], einsumLines: [35] },
    { nodeId: 'gqa_wo', standardLines: [16, 38], einsumLines: [16, 36] },
    { nodeId: 'gqa_out', standardLines: [38], einsumLines: [36] },
  ],
};
