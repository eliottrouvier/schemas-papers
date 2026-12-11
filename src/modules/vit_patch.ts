import { ModuleSpec } from '../types/diagram';

const codeStandard = `import torch
import torch.nn as nn

class ViTPatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=8, in_ch=3, d_model=128):
        super().__init__()
        self.patch_size = patch_size
        n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_ch, d_model, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)

    def forward(self, x):
        # x: (B, C, H, W)
        B = x.size(0)
        patches = self.proj(x)                        # (B, D, H/P, W/P)
        tokens = patches.flatten(2).transpose(1, 2)   # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)        # (B, 1, D)
        seq = torch.cat([cls, tokens], dim=1)         # (B, N + 1, D)
        return seq + self.pos_embed`;

const codeEinsum = `import torch
import torch.nn as nn

class ViTPatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=8, in_ch=3, d_model=128):
        super().__init__()
        self.patch_size = patch_size
        n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_ch, d_model, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        P = self.patch_size
        # Découpage explicite en patchs (B, C, gh, P, gw, P)
        grid = x.view(B, C, H // P, P, W // P, P)
        tokens = torch.einsum('bchpwq,dcpq->bhwd', grid, self.proj.weight)
        tokens = tokens.reshape(B, -1, self.proj.out_channels) + self.proj.bias
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, tokens], dim=1)         # (B, N + 1, D)
        return seq + self.pos_embed`;

export const vitPatchModule: ModuleSpec = {
  id: 'vit_patch',
  title: '13. Patch Embedding & ViT',
  category: 'Vision, Finetuning & Algo',
  why: 'Convertit une image 2D en séquence de tokens compatible avec une architecture Transformer standard sans biais inductif convolutif fort.',
  equationLatex: String.raw`z_0 = [x_{\mathrm{cls}};\, x_p^1 E;\, \dots;\, x_p^N E] + E_{\mathrm{pos}}`,
  bottlenecks: [
    'Pourquoi une Conv2d(kernel_size=P, stride=P) est strictement équivalente à un découpage en patchs suivi d’une projection linéaire.',
    'Sensibilité quadratique à la taille des patchs P : diviser P par 2 multiplie le nombre de tokens N par 4 et le coût d’attention par 16.',
    'Interpolation bicubique 2D nécessaire sur pos_embed lors du fine-tuning à une résolution différente.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'vit_root',
    label: 'ViTPatchEmbedding',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'vit_in', label: 'img (B, C, H, W)', kind: 'io', family: 'structure', row: 0, col: 0 },
      {
        id: 'vit_block',
        label: 'Patch Embedding',
        subtitle: 'P = 8',
        kind: 'group',
        family: 'embedding',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'vit_conv', label: 'Patchify + Linear', subtitle: 'Conv2d k=P, s=P', kind: 'embedding', family: 'embedding', row: 0, col: 0 },
          { id: 'vit_cls', label: 'Prepend [CLS]', subtitle: '(B, N+1, D)', kind: 'box', family: 'structure', row: 1, col: 0 },
          { id: 'vit_pos', label: '+ Pos Embed', subtitle: '(1, N+1, D)', kind: 'box', family: 'embedding', row: 2, col: 0 },
        ],
        edges: [
          { id: 'e_vi_0', from: '__in__', to: 'vit_conv', kind: 'data' },
          { id: 'e_vi_1', from: 'vit_conv', to: 'vit_cls', kind: 'data' },
          { id: 'e_vi_2', from: 'vit_cls', to: 'vit_pos', kind: 'data' },
          { id: 'e_vi_3', from: 'vit_pos', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'vit_out', label: 'tokens (B, N+1, D)', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_v_in', from: 'vit_in', to: 'vit_block', kind: 'data' },
      { id: 'e_v_out', from: 'vit_block', to: 'vit_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'vit_in', standardLines: [13, 14], einsumLines: [13, 14] },
    { nodeId: 'vit_block', standardLines: [4, 5], einsumLines: [4, 5] },
    { nodeId: 'vit_conv', standardLines: [9, 16, 17], einsumLines: [9, 18, 19, 20] },
    { nodeId: 'vit_cls', standardLines: [10, 18, 19], einsumLines: [10, 21, 22] },
    { nodeId: 'vit_pos', standardLines: [11, 20], einsumLines: [11, 23] },
    { nodeId: 'vit_out', standardLines: [20], einsumLines: [23] },
  ],
};
