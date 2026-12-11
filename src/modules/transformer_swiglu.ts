import { ModuleSpec } from '../types/diagram';

const codeStandard = `import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model=512, d_ff=1376):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        # x: (B, T, D)
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=1376):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x):
        # Pre-Norm Causal Residual Block: x (B, T, D)
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, is_causal=True, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x`;

const codeEinsum = `import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model=512, d_ff=1376):
        super().__init__()
        self.w_gate = nn.Parameter(torch.randn(d_ff, d_model) * 0.02)
        self.w_up = nn.Parameter(torch.randn(d_ff, d_model) * 0.02)
        self.w_down = nn.Parameter(torch.randn(d_model, d_ff) * 0.02)

    def forward(self, x):
        # x: (B, T, D)
        gate = F.silu(torch.einsum('btd,fd->btf', x, self.w_gate))
        up = torch.einsum('btd,fd->btf', x, self.w_up)
        return torch.einsum('btf,df->btd', gate * up, self.w_down)

class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=1376):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x):
        # Pre-Norm Causal Residual Block: x (B, T, D)
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, is_causal=True, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x`;

export const transformerSwigluModule: ModuleSpec = {
  id: 'transformer_swiglu',
  title: '6. Bloc Transformer + SwiGLU',
  category: 'Attention & Transformer',
  why: 'Combine routage informationnel entre tokens (Attention) et transformation non linéaire riche par token (SwiGLU) tout en stabilisant le flux de gradient sur des réseaux très profonds.',
  equationLatex: String.raw`\mathrm{SwiGLU}(x)=\big(\mathrm{SiLU}(xW_g)\odot xW_u\big)W_d`,
  bottlenecks: [
    "Pourquoi Pre-Norm stabilise l'entraînement comparé à Post-Norm (le chemin résiduel reste un raccourci d'identité propre pour le gradient).",
    'Pourquoi SwiGLU réduit d_ff à ≈ 8/3 D (3 matrices au lieu de 2) pour conserver le même budget de paramètres que le FFN 4D.',
    'Impact mémoire des activations intermédiaires du FFN (d_ff) lors de la rétropropagation.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'tb_root',
    label: 'TransformerBlock',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'tb_in', label: 'x (B, T, D)', kind: 'io', family: 'structure', row: 0, col: 0 },
      {
        id: 'tb_layer',
        label: 'TransformerBlock',
        subtitle: '× L',
        kind: 'group',
        family: 'structure',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'tb_norm1', label: 'RMS', kind: 'op-circle', family: 'norm', row: 0, col: 0 },
          { id: 'tb_attn', label: 'Causal Attention', subtitle: '8 heads', kind: 'group', family: 'attention', row: 1, col: 0 },
          { id: 'tb_add1', label: '+', kind: 'op-circle', family: 'structure', row: 2, col: 0 },
          { id: 'tb_norm2', label: 'RMS', kind: 'op-circle', family: 'norm', row: 3, col: 0 },
          {
            id: 'tb_swiglu',
            label: 'SwiGLU',
            subtitle: 'd 1376',
            kind: 'group',
            family: 'ff',
            collapsible: true,
            defaultOpen: false,
            row: 4,
            col: 0,
            children: [
              { id: 'sw_gate', label: 'W_gate + SiLU', subtitle: '512 → 1376', kind: 'linear-up', family: 'ff', row: 0, col: 0 },
              { id: 'sw_up', label: 'W_up', subtitle: '512 → 1376', kind: 'linear-up', family: 'ff', row: 0, col: 1 },
              { id: 'sw_mul', label: '×', kind: 'op-circle', family: 'ff', row: 1, col: 0.5 },
              { id: 'sw_down', label: 'W_down', subtitle: '1376 → 512', kind: 'linear-down', family: 'output', row: 2, col: 0.5 },
            ],
            edges: [
              { id: 'e_sw_ig', from: '__in__', to: 'sw_gate', kind: 'data' },
              { id: 'e_sw_iu', from: '__in__', to: 'sw_up', kind: 'data' },
              { id: 'e_sw_gm', from: 'sw_gate', to: 'sw_mul', kind: 'data' },
              { id: 'e_sw_um', from: 'sw_up', to: 'sw_mul', kind: 'data' },
              { id: 'e_sw_md', from: 'sw_mul', to: 'sw_down', kind: 'data' },
              { id: 'e_sw_do', from: 'sw_down', to: '__out__', kind: 'data' },
            ],
          },
          { id: 'tb_add2', label: '+', kind: 'op-circle', family: 'structure', row: 5, col: 0 },
        ],
        edges: [
          { id: 'e_tb_in_n1', from: '__in__', to: 'tb_norm1', kind: 'data' },
          { id: 'e_tb_n1_at', from: 'tb_norm1', to: 'tb_attn', kind: 'data' },
          { id: 'e_tb_at_a1', from: 'tb_attn', to: 'tb_add1', kind: 'data' },
          { id: 'e_tb_skip1', from: '__in__', to: 'tb_add1', kind: 'skip' },
          { id: 'e_tb_a1_n2', from: 'tb_add1', to: 'tb_norm2', kind: 'data' },
          { id: 'e_tb_n2_ff', from: 'tb_norm2', to: 'tb_swiglu', kind: 'data' },
          { id: 'e_tb_ff_a2', from: 'tb_swiglu', to: 'tb_add2', kind: 'data' },
          { id: 'e_tb_skip2', from: 'tb_add1', to: 'tb_add2', kind: 'skip' },
          { id: 'e_tb_a2_o', from: 'tb_add2', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'tb_out', label: 'out (B, T, D)', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_t_in', from: 'tb_in', to: 'tb_layer', kind: 'data' },
      { id: 'e_t_out', from: 'tb_layer', to: 'tb_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'tb_in', standardLines: [24, 25], einsumLines: [26, 27] },
    { nodeId: 'tb_layer', standardLines: [16, 17], einsumLines: [18, 19] },
    { nodeId: 'tb_norm1', standardLines: [19, 28], einsumLines: [21, 30] },
    { nodeId: 'tb_attn', standardLines: [20, 26, 27, 29], einsumLines: [22, 28, 29, 31] },
    { nodeId: 'tb_add1', standardLines: [30], einsumLines: [32] },
    { nodeId: 'tb_norm2', standardLines: [21, 31], einsumLines: [23, 33] },
    { nodeId: 'tb_swiglu', standardLines: [5, 22, 31], einsumLines: [5, 24, 33] },
    { nodeId: 'sw_gate', standardLines: [8, 14], einsumLines: [8, 14] },
    { nodeId: 'sw_up', standardLines: [9, 14], einsumLines: [9, 15] },
    { nodeId: 'sw_mul', standardLines: [14], einsumLines: [16] },
    { nodeId: 'sw_down', standardLines: [10, 14], einsumLines: [10, 16] },
    { nodeId: 'tb_add2', standardLines: [31], einsumLines: [33] },
    { nodeId: 'tb_out', standardLines: [32], einsumLines: [34] },
  ],
};
