import { ModuleSpec } from '../types/diagram';

const codeStandard = `import math
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, in_dim=512, out_dim=512, r=8, alpha=16.0):
        super().__init__()
        self.scaling = alpha / r
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.base.weight.requires_grad_(False)        # Poids pré-entraînés gelés
        self.lora_A = nn.Linear(in_dim, r, bias=False)
        self.lora_B = nn.Linear(r, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)            # Delta W = 0 au pas 0

    def forward(self, x):
        # x: (B, T, in_dim)
        base_out = self.base(x)                       # (B, T, out_dim)
        lora_out = self.lora_B(self.lora_A(x)) * self.scaling
        return base_out + lora_out`;

const codeEinsum = `import math
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, in_dim=512, out_dim=512, r=8, alpha=16.0):
        super().__init__()
        self.scaling = alpha / r
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.base.weight.requires_grad_(False)        # Poids pré-entraînés gelés
        self.A = nn.Parameter(torch.empty(r, in_dim))
        self.B = nn.Parameter(torch.zeros(out_dim, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        # x: (B, T, in_dim)
        base_out = torch.einsum('bti,oi->bto', x, self.base.weight)
        h = torch.einsum('bti,ri->btr', x, self.A)    # (B, T, r)
        lora_out = torch.einsum('btr,or->bto', h, self.B) * self.scaling
        return base_out + lora_out`;

export const loraModule: ModuleSpec = {
  id: 'lora',
  title: '12. LoRA (Low-Rank Adaptation)',
  category: 'Vision, Finetuning & Algo',
  why: 'Adapte un grand modèle pré-entraîné avec une fraction minime de paramètres entraînables en supposant que la mise à jour des poids est de rang faible.',
  equationLatex: String.raw`h = W_0 x + \frac{\alpha}{r}\,B(Ax),\quad B_0 = 0`,
  bottlenecks: [
    'Pourquoi initialiser B = 0 et A ~ Kaiming/Gaussienne : garantit Delta W = 0 au pas 0 (identité exacte avec le modèle de base).',
    "Pourquoi LoRA n'ajoute aucune latence à l'inférence une fois fusionné dans W : W_merged = W + (alpha / r) * B @ A.",
    'Choix du rang r, du facteur alpha et des couches cibles (Q, K, V, O vs MLP).',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'lora_root',
    label: 'LoRALinear',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'lora_in', label: 'x (B, T, d)', kind: 'io', family: 'structure', row: 0, col: 0 },
      {
        id: 'lora_block',
        label: 'LoRALinear',
        subtitle: 'r = 8',
        kind: 'group',
        family: 'structure',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'lora_base', label: 'W (gelé)', subtitle: '512 → 512', kind: 'box', family: 'structure', row: 1, col: 0 },
          { id: 'lora_a', label: 'LoRA A', subtitle: '512 → 8', kind: 'linear-down', family: 'output', row: 0, col: 1 },
          { id: 'lora_b', label: 'LoRA B (init 0)', subtitle: '8 → 512', kind: 'linear-up', family: 'output', row: 1, col: 1 },
          { id: 'lora_scale', label: '× α/r', kind: 'op-circle', family: 'attention', row: 2, col: 1 },
          { id: 'lora_add', label: '+', kind: 'op-circle', family: 'structure', row: 3, col: 0 },
        ],
        edges: [
          { id: 'e_li_base', from: '__in__', to: 'lora_base', kind: 'data' },
          { id: 'e_li_a', from: '__in__', to: 'lora_a', kind: 'data' },
          { id: 'e_la_b', from: 'lora_a', to: 'lora_b', kind: 'data' },
          { id: 'e_lb_sc', from: 'lora_b', to: 'lora_scale', kind: 'data' },
          { id: 'e_base_add', from: 'lora_base', to: 'lora_add', kind: 'data' },
          { id: 'e_sc_add', from: 'lora_scale', to: 'lora_add', kind: 'data' },
          { id: 'e_add_out', from: 'lora_add', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'lora_out', label: 'out (B, T, d)', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_lr_in', from: 'lora_in', to: 'lora_block', kind: 'data' },
      { id: 'e_lr_out', from: 'lora_block', to: 'lora_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'lora_in', standardLines: [16, 17], einsumLines: [15, 16] },
    { nodeId: 'lora_block', standardLines: [5, 6], einsumLines: [5, 6] },
    { nodeId: 'lora_base', standardLines: [9, 10, 18], einsumLines: [9, 10, 17] },
    { nodeId: 'lora_a', standardLines: [11, 13, 19], einsumLines: [11, 13, 18] },
    { nodeId: 'lora_b', standardLines: [12, 14, 19], einsumLines: [12, 19] },
    { nodeId: 'lora_scale', standardLines: [8, 19], einsumLines: [8, 19] },
    { nodeId: 'lora_add', standardLines: [20], einsumLines: [20] },
    { nodeId: 'lora_out', standardLines: [20], einsumLines: [20] },
  ],
};
