import { ModuleSpec } from '../types/diagram';

const codeStandard = `import torch
import torch.nn as nn

class RoPE(nn.Module):
    def __init__(self, d_head=64, max_len=2048, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        pos = torch.arange(max_len).float()
        freqs = torch.outer(pos, inv_freq)            # (max_len, d_head / 2)
        self.register_buffer('cos', freqs.cos())
        self.register_buffer('sin', freqs.sin())

    def apply_rotary(self, x, cos, sin):
        # x: (B, H, T, d_head)
        x1 = x[..., 0::2]                             # (B, H, T, d_head / 2)
        x2 = x[..., 1::2]                             # (B, H, T, d_head / 2)
        rot_1 = x1 * cos - x2 * sin
        rot_2 = x1 * sin + x2 * cos
        return torch.stack([rot_1, rot_2], dim=-1).flatten(-2)

    def forward(self, q, k):
        T = q.size(2)
        cos = self.cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, d_head / 2)
        sin = self.sin[:T].unsqueeze(0).unsqueeze(0)
        return self.apply_rotary(q, cos, sin), self.apply_rotary(k, cos, sin)`;

const codeEinsum = `import torch
import torch.nn as nn

class RoPE(nn.Module):
    def __init__(self, d_head=64, max_len=2048, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        pos = torch.arange(max_len).float()
        freqs = torch.einsum('t,d->td', pos, inv_freq)  # (max_len, d_head / 2)
        cos = freqs.cos()
        sin = freqs.sin()
        # 2x2 rotation matrices per (pos, pair): (max_len, d_head / 2, 2, 2)
        rot = torch.stack([torch.stack([cos, -sin], dim=-1),
                           torch.stack([sin,  cos], dim=-1)], dim=-2)
        self.register_buffer('rot', rot)

    def forward(self, q, k):
        # q, k: (B, H, T, d_head)
        B, H, T, D = q.shape
        r = self.rot[:T]
        q_pairs = q.view(B, H, T, D // 2, 2)
        k_pairs = k.view(B, H, T, D // 2, 2)
        q_rot = torch.einsum('tcij,bhtcj->bhtci', r, q_pairs).reshape(B, H, T, D)
        k_rot = torch.einsum('tcij,bhtcj->bhtci', r, k_pairs).reshape(B, H, T, D)
        return q_rot, k_rot`;

export const ropeModule: ModuleSpec = {
  id: 'rope',
  title: '5. RoPE (Rotary Embedding)',
  category: 'Attention & Transformer',
  why: 'Encode la position relative directement dans le produit scalaire Q · K via une rotation géométrique 2D par paires, sans ajouter de paramètres positionnels appris.',
  equationLatex: String.raw`R_{\theta,m}\begin{pmatrix}x_1\\x_2\end{pmatrix}=\begin{pmatrix}x_1\cos m\theta - x_2\sin m\theta \\ x_1\sin m\theta + x_2\cos m\theta\end{pmatrix}`,
  bottlenecks: [
    "Pourquoi la rotation ne s'applique qu'à Q et K et jamais à V (elle encode la distance relative dans les scores d'attention).",
    "Pourquoi RoPE extrapole mal au-delà de la longueur d'entraînement sans ajustement de la base theta (NTK / YaRN scaling).",
    'Coût du pré-calcul et du stockage en buffer (cos/sin) pour éviter de recalculer les fréquences à chaque pas.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'rope_root',
    label: 'RoPE',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'rope_q_in', label: 'Q (B, H, T, d)', kind: 'io', family: 'structure', row: 0, col: 0 },
      { id: 'rope_k_in', label: 'K (B, H, T, d)', kind: 'io', family: 'structure', row: 0, col: 1 },
      {
        id: 'rope_block',
        label: 'Rotary Positional Embedding',
        subtitle: 'base 10k',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'rope_freqs', label: 'Freqs θ_i', subtitle: 'pos ⊗ inv_freq', kind: 'box', family: 'structure', row: 0, col: 1 },
          { id: 'rope_pairs', label: 'Split Pairs', subtitle: '(x_even, x_odd)', kind: 'box', family: 'structure', row: 1, col: 0 },
          { id: 'rope_trig', label: 'cos / sin', subtitle: '(T, d/2)', kind: 'box', family: 'embedding', row: 1, col: 1 },
          { id: 'rope_rot', label: '2D Rotation', subtitle: 'x1 cos - x2 sin', kind: 'box', family: 'attention', row: 2, col: 0.5 },
          { id: 'rope_merge', label: 'Interleave', subtitle: '(B, H, T, d)', kind: 'box', family: 'structure', row: 3, col: 0.5 },
        ],
        edges: [
          { id: 'e_rf_tr', from: 'rope_freqs', to: 'rope_trig', kind: 'data' },
          { id: 'e_in_pr', from: '__in__', to: 'rope_pairs', kind: 'data' },
          { id: 'e_pr_rt', from: 'rope_pairs', to: 'rope_rot', kind: 'data' },
          { id: 'e_tr_rt', from: 'rope_trig', to: 'rope_rot', kind: 'data' },
          { id: 'e_rt_mg', from: 'rope_rot', to: 'rope_merge', kind: 'data' },
          { id: 'e_mg_out', from: 'rope_merge', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'rope_out', label: 'Q_rot, K_rot', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_rq_b', from: 'rope_q_in', to: 'rope_block', kind: 'data' },
      { id: 'e_rk_b', from: 'rope_k_in', to: 'rope_block', kind: 'data' },
      { id: 'e_rb_o', from: 'rope_block', to: 'rope_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'rope_q_in', standardLines: [21], einsumLines: [17, 18] },
    { nodeId: 'rope_k_in', standardLines: [21], einsumLines: [17, 18] },
    { nodeId: 'rope_block', standardLines: [4, 5], einsumLines: [4, 5] },
    { nodeId: 'rope_freqs', standardLines: [7, 8, 9], einsumLines: [7, 8, 9] },
    { nodeId: 'rope_trig', standardLines: [10, 11, 23, 24], einsumLines: [10, 11, 13, 14, 15, 20] },
    { nodeId: 'rope_pairs', standardLines: [15, 16], einsumLines: [21, 22] },
    { nodeId: 'rope_rot', standardLines: [17, 18], einsumLines: [23, 24] },
    { nodeId: 'rope_merge', standardLines: [19], einsumLines: [23, 24] },
    { nodeId: 'rope_out', standardLines: [25], einsumLines: [25] },
  ],
};
