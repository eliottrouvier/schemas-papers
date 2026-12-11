import { ModuleSpec } from '../types/diagram';

const codeStandard = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SlidingWindowAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8, window_size=128):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_cache=None):
        # x: (B, T, D)
        B, T, D = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past, k], dim=2)          # (B, H, T_tot, d_h)
            v = torch.cat([v_past, v], dim=2)
        T_tot = k.size(2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        # Masque bande causale : 0 <= q_pos - k_pos < W
        q_pos = torch.arange(T_tot - T, T_tot, device=x.device).unsqueeze(1)
        k_pos = torch.arange(T_tot, device=x.device).unsqueeze(0)
        diff = q_pos - k_pos
        band_mask = (diff >= 0) & (diff < self.window_size)
        scores = scores.masked_fill(~band_mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        # Cache borné en O(W) : on ne garde que les W derniers tokens
        new_cache = (k[:, :, -self.window_size:], v[:, :, -self.window_size:])
        return self.w_o(out), new_cache`;

const codeEinsum = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SlidingWindowAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8, window_size=128):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_cache=None):
        # x: (B, T, D)
        B, T, D = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_head)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_head)
        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past.transpose(1, 2), k], dim=1)
            v = torch.cat([v_past.transpose(1, 2), v], dim=1)
        T_tot = k.size(1)
        scores = torch.einsum('bthd,bshd->bhts', q, k) / math.sqrt(self.d_head)
        # Masque bande causale : 0 <= q_pos - k_pos < W
        q_pos = torch.arange(T_tot - T, T_tot, device=x.device).unsqueeze(1)
        k_pos = torch.arange(T_tot, device=x.device).unsqueeze(0)
        diff = q_pos - k_pos
        band_mask = (diff >= 0) & (diff < self.window_size)
        scores = scores.masked_fill(~band_mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        out = torch.einsum('bhts,bshd->bthd', attn, v).reshape(B, T, D)
        # Cache borné en O(W) : on ne garde que les W derniers tokens
        k_c = k[:, -self.window_size:].transpose(1, 2)
        v_c = v[:, -self.window_size:].transpose(1, 2)
        return self.w_o(out), (k_c, v_c)`;

export const swaModule: ModuleSpec = {
  id: 'swa',
  title: '4. Sliding Window Attention (SWA)',
  category: 'Attention & Transformer',
  why: "Restreint chaque token aux W tokens précédents pour ramener l'attention en complexité O(T·W) et borner la mémoire du KV cache en O(W) (Mistral, Gemma 3).",
  equationLatex: String.raw`M_{i,j}=\begin{cases}0 & \text{si } 0 \le i - j < W \\ -\infty & \text{sinon}\end{cases}`,
  bottlenecks: [
    'Champ réceptif effectif : en empilant L couches de fenêtre W, le dernier layer agrège une information jusqu’à L × W tokens en arrière.',
    'KV cache circulaire (rolling buffer) : taille constante O(W) quelle que soit la longueur de génération, contrairement à O(T) en attention globale.',
    'Architecture hybride (Gemma 3) : alterner couches SWA locales et couches d’attention globale pour préserver le rappel longue distance.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'swa_root',
    label: 'SlidingWindowAttention',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'swa_in', label: 'x (B, T, D)', kind: 'io', family: 'structure', row: 0, col: 1 },
      {
        id: 'swa_block',
        label: 'Sliding Window Attention',
        subtitle: 'W = 128',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 1,
        children: [
          {
            id: 'swa_q',
            label: 'Q',
            subtitle: '512 → 512',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 4, label: '8×64' },
            row: 0,
            col: 0,
          },
          {
            id: 'swa_k',
            label: 'K',
            subtitle: '512 → 512',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 4, label: '8×64' },
            row: 0,
            col: 1,
          },
          {
            id: 'swa_v',
            label: 'V',
            subtitle: '512 → 512',
            kind: 'linear-down',
            family: 'output',
            heads: { count: 4, label: '8×64' },
            row: 0,
            col: 2,
          },
          { id: 'swa_cache', label: 'KV Concat + Trim', subtitle: 'max W tokens', kind: 'box', family: 'structure', row: 1, col: 1.5 },
          { id: 'swa_scores', label: 'MatMul ÷√d', subtitle: 'Q @ K^T', kind: 'box', family: 'structure', row: 2, col: 0 },
          { id: 'swa_mask', label: 'Band Mask', subtitle: '0 ≤ i - j < W', kind: 'mask', maskStyle: 'band', family: 'attention', row: 3, col: 0 },
          { id: 'swa_softmax', label: 'Softmax', subtitle: 'dim=-1', kind: 'softmax', family: 'attention', row: 4, col: 0 },
          { id: 'swa_av', label: 'MatMul', subtitle: 'attn @ V', kind: 'box', family: 'structure', row: 5, col: 1 },
          { id: 'swa_wo', label: 'Out', subtitle: '512 → 512', kind: 'linear-up', family: 'output', row: 6, col: 1 },
        ],
        edges: [
          { id: 'e_sw_q', from: '__in__', to: 'swa_q', kind: 'data' },
          { id: 'e_sw_k', from: '__in__', to: 'swa_k', kind: 'data' },
          { id: 'e_sw_v', from: '__in__', to: 'swa_v', kind: 'data' },
          { id: 'e_sw_kc', from: 'swa_k', to: 'swa_cache', kind: 'data' },
          { id: 'e_sw_vc', from: 'swa_v', to: 'swa_cache', kind: 'data' },
          { id: 'e_sw_qs', from: 'swa_q', to: 'swa_scores', kind: 'data', label: 'q' },
          { id: 'e_sw_cs', from: 'swa_cache', to: 'swa_scores', kind: 'data', label: 'k' },
          { id: 'e_sw_sm', from: 'swa_scores', to: 'swa_mask', kind: 'data' },
          { id: 'e_sw_ms', from: 'swa_mask', to: 'swa_softmax', kind: 'data' },
          { id: 'e_sw_sa', from: 'swa_softmax', to: 'swa_av', kind: 'data', label: 'attn' },
          { id: 'e_sw_ca', from: 'swa_cache', to: 'swa_av', kind: 'data', label: 'v' },
          { id: 'e_sw_ao', from: 'swa_av', to: 'swa_wo', kind: 'data' },
          { id: 'e_sw_oo', from: 'swa_wo', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'swa_out', label: 'out, cache[-W:]', kind: 'io', family: 'structure', row: 2, col: 1 },
    ],
    edges: [
      { id: 'e_swa_i', from: 'swa_in', to: 'swa_block', kind: 'data' },
      { id: 'e_swa_o', from: 'swa_block', to: 'swa_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'swa_in', standardLines: [17, 18, 19], einsumLines: [17, 18, 19] },
    { nodeId: 'swa_block', standardLines: [6, 7], einsumLines: [6, 7] },
    { nodeId: 'swa_q', standardLines: [12, 20], einsumLines: [12, 20] },
    { nodeId: 'swa_k', standardLines: [13, 21], einsumLines: [13, 21] },
    { nodeId: 'swa_v', standardLines: [14, 22], einsumLines: [14, 22] },
    { nodeId: 'swa_cache', standardLines: [23, 24, 25, 26, 38], einsumLines: [23, 24, 25, 26, 38, 39] },
    { nodeId: 'swa_scores', standardLines: [27, 28], einsumLines: [27, 28] },
    { nodeId: 'swa_mask', standardLines: [11, 30, 31, 32, 33, 34], einsumLines: [11, 30, 31, 32, 33, 34] },
    { nodeId: 'swa_softmax', standardLines: [35], einsumLines: [35] },
    { nodeId: 'swa_av', standardLines: [36], einsumLines: [36] },
    { nodeId: 'swa_wo', standardLines: [15, 39], einsumLines: [15, 40] },
    { nodeId: 'swa_out', standardLines: [39], einsumLines: [40] },
  ],
};
