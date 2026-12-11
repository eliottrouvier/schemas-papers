import { ModuleSpec } from '../types/diagram';

const codeStandard = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CLIPContrastiveLoss(nn.Module):
    def __init__(self, d_img=256, d_txt=256, d_proj=128):
        super().__init__()
        self.img_proj = nn.Linear(d_img, d_proj, bias=False)
        self.txt_proj = nn.Linear(d_txt, d_proj, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, img_feat, txt_feat):
        # img_feat: (N, d_img), txt_feat: (N, d_txt)
        I = F.normalize(self.img_proj(img_feat), dim=-1)   # (N, d_proj)
        T = F.normalize(self.txt_proj(txt_feat), dim=-1)   # (N, d_proj)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (I @ T.transpose(0, 1))           # (N, N)
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.transpose(0, 1), labels)
        return 0.5 * (loss_i2t + loss_t2i)`;

const codeEinsum = `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CLIPContrastiveLoss(nn.Module):
    def __init__(self, d_img=256, d_txt=256, d_proj=128):
        super().__init__()
        self.img_proj = nn.Linear(d_img, d_proj, bias=False)
        self.txt_proj = nn.Linear(d_txt, d_proj, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, img_feat, txt_feat):
        # img_feat: (N, d_img), txt_feat: (N, d_txt)
        I = F.normalize(self.img_proj(img_feat), dim=-1)   # (N, d_proj)
        T = F.normalize(self.txt_proj(txt_feat), dim=-1)   # (N, d_proj)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * torch.einsum('id,jd->ij', I, T)   # (N, N)
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.transpose(0, 1), labels)
        return 0.5 * (loss_i2t + loss_t2i)`;

export const clipContrastiveModule: ModuleSpec = {
  id: 'clip_contrastive',
  title: '11. Contrastive Loss / CLIP',
  category: 'Normalisation & Losses',
  why: 'Aligne deux modalités (image et texte) dans un espace latent partagé permettant la classification zero-shot et la recherche multimodale.',
  equationLatex: String.raw`\mathcal{L}=\tfrac{1}{2}\big(\mathrm{CE}(e^t \hat{I}\hat{T}^\top, y)+\mathrm{CE}(e^t \hat{T}\hat{I}^\top, y)\big)`,
  bottlenecks: [
    'Pourquoi CLIP nécessite de très grands batchs N : les N - 1 autres paires du batch servent de négatifs contrastifs (InfoNCE).',
    'Rôle du paramètre de température apprenable logit_scale et pourquoi il doit être clampé (max=100) pour éviter une instabilité de gradient.',
    'Pourquoi la loss doit être symétrique : aligner image → texte (lignes) et texte → image (colonnes) évite le collapse directionnel.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'clip_root',
    label: 'CLIPContrastiveLoss',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'clip_img_in', label: 'img_feat (N, d_i)', kind: 'io', family: 'structure', row: 0, col: 0 },
      { id: 'clip_txt_in', label: 'txt_feat (N, d_t)', kind: 'io', family: 'structure', row: 0, col: 1 },
      {
        id: 'clip_block',
        label: 'CLIP Dual-Encoder & InfoNCE',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0.5,
        children: [
          { id: 'clip_iproj', label: 'Img Proj', subtitle: '256 → 128', kind: 'linear-down', family: 'output', row: 0, col: 0 },
          { id: 'clip_tproj', label: 'Txt Proj', subtitle: '256 → 128', kind: 'linear-down', family: 'output', row: 0, col: 1 },
          { id: 'clip_inorm', label: 'L2', kind: 'op-circle', family: 'norm', row: 1, col: 0 },
          { id: 'clip_tnorm', label: 'L2', kind: 'op-circle', family: 'norm', row: 1, col: 1 },
          { id: 'clip_sim', label: 'Cosine Sim × e^t', subtitle: 'I @ T^T (N×N)', kind: 'box', family: 'attention', row: 2, col: 0.5 },
          { id: 'clip_ce_i2t', label: 'CE (img→txt)', subtitle: 'lignes', kind: 'softmax', family: 'norm', row: 3, col: 0 },
          { id: 'clip_ce_t2i', label: 'CE (txt→img)', subtitle: 'colonnes', kind: 'softmax', family: 'norm', row: 3, col: 1 },
          { id: 'clip_avg', label: '½+', kind: 'op-circle', family: 'structure', row: 4, col: 0.5 },
        ],
        edges: [
          { id: 'e_cl_0', from: '__in__', to: 'clip_iproj', kind: 'data', label: 'img' },
          { id: 'e_cl_1', from: '__in__', to: 'clip_tproj', kind: 'data', label: 'txt' },
          { id: 'e_cl_2', from: 'clip_iproj', to: 'clip_inorm', kind: 'data' },
          { id: 'e_cl_3', from: 'clip_tproj', to: 'clip_tnorm', kind: 'data' },
          { id: 'e_cl_4', from: 'clip_inorm', to: 'clip_sim', kind: 'data', label: 'I' },
          { id: 'e_cl_5', from: 'clip_tnorm', to: 'clip_sim', kind: 'data', label: 'T' },
          { id: 'e_cl_6', from: 'clip_sim', to: 'clip_ce_i2t', kind: 'data' },
          { id: 'e_cl_7', from: 'clip_sim', to: 'clip_ce_t2i', kind: 'data' },
          { id: 'e_cl_8', from: 'clip_ce_i2t', to: 'clip_avg', kind: 'data' },
          { id: 'e_cl_9', from: 'clip_ce_t2i', to: 'clip_avg', kind: 'data' },
          { id: 'e_cl_10', from: 'clip_avg', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'clip_out', label: 'loss (scalar)', kind: 'io', family: 'structure', row: 2, col: 0.5 },
    ],
    edges: [
      { id: 'e_c_i', from: 'clip_img_in', to: 'clip_block', kind: 'data' },
      { id: 'e_c_t', from: 'clip_txt_in', to: 'clip_block', kind: 'data' },
      { id: 'e_c_o', from: 'clip_block', to: 'clip_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'clip_img_in', standardLines: [13, 14], einsumLines: [13, 14] },
    { nodeId: 'clip_txt_in', standardLines: [13, 14], einsumLines: [13, 14] },
    { nodeId: 'clip_block', standardLines: [6, 7], einsumLines: [6, 7] },
    { nodeId: 'clip_iproj', standardLines: [9, 15], einsumLines: [9, 15] },
    { nodeId: 'clip_tproj', standardLines: [10, 16], einsumLines: [10, 16] },
    { nodeId: 'clip_inorm', standardLines: [15], einsumLines: [15] },
    { nodeId: 'clip_tnorm', standardLines: [16], einsumLines: [16] },
    { nodeId: 'clip_sim', standardLines: [11, 17, 18], einsumLines: [11, 17, 18] },
    { nodeId: 'clip_ce_i2t', standardLines: [19, 20], einsumLines: [19, 20] },
    { nodeId: 'clip_ce_t2i', standardLines: [19, 21], einsumLines: [19, 21] },
    { nodeId: 'clip_avg', standardLines: [22], einsumLines: [22] },
    { nodeId: 'clip_out', standardLines: [22], einsumLines: [22] },
  ],
};
