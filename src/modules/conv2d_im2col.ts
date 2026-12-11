import { ModuleSpec } from '../types/diagram';

const codeStandard = `import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv2DIm2Col(nn.Module):
    def __init__(self, in_ch=3, out_ch=16, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, kernel_size, kernel_size) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, x):
        # x: (B, C_in, H, W)
        B, C, H, W = x.shape
        H_out = (H + 2 * self.padding - self.k) // self.stride + 1
        W_out = (W + 2 * self.padding - self.k) // self.stride + 1
        cols = F.unfold(x, kernel_size=self.k, padding=self.padding, stride=self.stride)
        w_flat = self.weight.view(self.weight.size(0), -1)   # (C_out, C_in*k*k)
        out = w_flat @ cols + self.bias.view(1, -1, 1)       # (B, C_out, H_out*W_out)
        return out.view(B, self.weight.size(0), H_out, W_out)`;

const codeEinsum = `import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv2DIm2Col(nn.Module):
    def __init__(self, in_ch=3, out_ch=16, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, kernel_size, kernel_size) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, x):
        # x: (B, C_in, H, W)
        B, C, H, W = x.shape
        H_out = (H + 2 * self.padding - self.k) // self.stride + 1
        W_out = (W + 2 * self.padding - self.k) // self.stride + 1
        cols = F.unfold(x, kernel_size=self.k, padding=self.padding, stride=self.stride)
        w_flat = self.weight.view(self.weight.size(0), -1)   # (C_out, K)
        out = torch.einsum('ok,bkl->bol', w_flat, cols) + self.bias.view(1, -1, 1)
        return out.view(B, self.weight.size(0), H_out, W_out)`;

export const conv2dIm2colModule: ModuleSpec = {
  id: 'conv2d_im2col',
  title: '14. Conv2D (im2col / unfold)',
  category: 'Vision, Finetuning & Algo',
  why: 'Extrait des motifs spatiaux invariants par translation tout en ramenant la convolution 2D à un GEMM (produit matriciel dense) ultra-optimisé sur GPU.',
  equationLatex: String.raw`H_{\mathrm{out}}=\left\lfloor\frac{H+2p-k}{s}\right\rfloor+1,\quad Y = W_{\mathrm{flat}}\cdot\mathrm{im2col}(X)`,
  bottlenecks: [
    'Surcoût mémoire de im2col : chaque pixel est dupliqué jusqu’à K_h × K_w fois dans la matrice dépliée.',
    'Formule exacte de sortie : floor((H + 2*padding - dilation*(K - 1) - 1) / stride) + 1.',
    'Compromis coût/expressivité entre convolution dense (C_in × C_out × K^2) et depthwise-separable.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'c2d_root',
    label: 'Conv2DIm2Col',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'c2d_in', label: 'x (B, C_in, H, W)', kind: 'io', family: 'structure', row: 0, col: 0 },
      {
        id: 'c2d_block',
        label: 'Conv2D via im2col',
        subtitle: 'k=3, s=1, p=1',
        kind: 'group',
        family: 'structure',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'c2d_unfold', label: 'F.unfold (im2col)', subtitle: '(B, C·k², L)', kind: 'box', family: 'embedding', row: 0, col: 0 },
          { id: 'c2d_gemm', label: 'GEMM + Bias', subtitle: 'W_flat @ cols', kind: 'linear-up', family: 'output', row: 1, col: 0 },
          { id: 'c2d_reshape', label: 'Fold Spatial', subtitle: '(B, C_out, H_o, W_o)', kind: 'box', family: 'structure', row: 2, col: 0 },
        ],
        edges: [
          { id: 'e_c2_0', from: '__in__', to: 'c2d_unfold', kind: 'data' },
          { id: 'e_c2_1', from: 'c2d_unfold', to: 'c2d_gemm', kind: 'data' },
          { id: 'e_c2_2', from: 'c2d_gemm', to: 'c2d_reshape', kind: 'data' },
          { id: 'e_c2_3', from: 'c2d_reshape', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'c2d_out', label: 'out (B, C_out, H_o, W_o)', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_c_in', from: 'c2d_in', to: 'c2d_block', kind: 'data' },
      { id: 'e_c_out', from: 'c2d_block', to: 'c2d_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'c2d_in', standardLines: [14, 15, 16], einsumLines: [14, 15, 16] },
    { nodeId: 'c2d_block', standardLines: [5, 6], einsumLines: [5, 6] },
    { nodeId: 'c2d_unfold', standardLines: [19], einsumLines: [19] },
    { nodeId: 'c2d_gemm', standardLines: [11, 12, 20, 21], einsumLines: [11, 12, 20, 21] },
    { nodeId: 'c2d_reshape', standardLines: [17, 18, 22], einsumLines: [17, 18, 22] },
    { nodeId: 'c2d_out', standardLines: [22], einsumLines: [22] },
  ],
};
