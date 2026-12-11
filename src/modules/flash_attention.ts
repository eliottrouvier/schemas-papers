import { ModuleSpec } from '../types/diagram';

const codeStandard = `import math
import torch
import torch.nn as nn

class FlashAttentionRef(nn.Module):
    def __init__(self, block_q=4, block_kv=4):
        super().__init__()
        self.block_q = block_q
        self.block_kv = block_kv

    def forward(self, q, k, v):
        # q, k, v: (B, T, d) en HBM -> calcul exact par blocs en SRAM
        B, T, d = q.shape
        scale = 1.0 / math.sqrt(d)
        O = torch.zeros_like(q)
        l = torch.zeros(B, T, 1, device=q.device)
        m = torch.full((B, T, 1), float('-inf'), device=q.device)

        for i in range(0, T, self.block_q):
            q_i = q[:, i:i + self.block_q]                 # Charge bloc Q_i
            o_i = O[:, i:i + self.block_q]
            l_i = l[:, i:i + self.block_q]
            m_i = m[:, i:i + self.block_q]
            for j in range(0, T, self.block_kv):
                k_j = k[:, j:j + self.block_kv]            # Charge blocs K_j, V_j
                v_j = v[:, j:j + self.block_kv]
                s_ij = (q_i @ k_j.transpose(-2, -1)) * scale
                m_ij = s_ij.max(dim=-1, keepdim=True).values
                m_new = torch.maximum(m_i, m_ij)
                p_ij = torch.exp(s_ij - m_new)
                alpha = torch.exp(m_i - m_new)
                l_new = alpha * l_i + p_ij.sum(dim=-1, keepdim=True)
                o_i = (o_i * (alpha * l_i) + p_ij @ v_j) / l_new
                m_i, l_i = m_new, l_new
            O[:, i:i + self.block_q] = o_i
        return O`;

const codeEinsum = `import math
import torch
import torch.nn as nn

class FlashAttentionRef(nn.Module):
    def __init__(self, block_q=4, block_kv=4):
        super().__init__()
        self.block_q = block_q
        self.block_kv = block_kv

    def forward(self, q, k, v):
        # q, k, v: (B, T, d) en HBM -> calcul exact par blocs en SRAM
        B, T, d = q.shape
        scale = 1.0 / math.sqrt(d)
        O = torch.zeros_like(q)
        l = torch.zeros(B, T, 1, device=q.device)
        m = torch.full((B, T, 1), float('-inf'), device=q.device)

        for i in range(0, T, self.block_q):
            q_i = q[:, i:i + self.block_q]
            o_i = O[:, i:i + self.block_q]
            l_i = l[:, i:i + self.block_q]
            m_i = m[:, i:i + self.block_q]
            for j in range(0, T, self.block_kv):
                k_j = k[:, j:j + self.block_kv]
                v_j = v[:, j:j + self.block_kv]
                s_ij = torch.einsum('bqd,bkd->bqk', q_i, k_j) * scale
                m_ij = s_ij.max(dim=-1, keepdim=True).values
                m_new = torch.maximum(m_i, m_ij)
                p_ij = torch.exp(s_ij - m_new)
                alpha = torch.exp(m_i - m_new)
                l_new = alpha * l_i + torch.einsum('bqk->bq', p_ij).unsqueeze(-1)
                pv = torch.einsum('bqk,bkd->bqd', p_ij, v_j)
                o_i = (o_i * (alpha * l_i) + pv) / l_new
                m_i, l_i = m_new, l_new
            O[:, i:i + self.block_q] = o_i
        return O`;

export const flashAttentionModule: ModuleSpec = {
  id: 'flash_attention',
  title: '7. FlashAttention (conceptuel)',
  category: 'Attention & Transformer',
  why: "Calcule l'attention exacte en mémoire linéaire O(T) et beaucoup plus vite en évitant de matérialiser la matrice T × T en HBM (mémoire lente du GPU).",
  equationLatex: String.raw`O_i \leftarrow \frac{e^{m_i - m_{\mathrm{new}}} l_i O_i + e^{S_{ij} - m_{\mathrm{new}}} V_j}{l_{\mathrm{new}}}`,
  bottlenecks: [
    'Goulot IO-awareness : les accès HBM (grande mais lente) dominent le temps de calcul par rapport à la SRAM (petite mais très rapide).',
    'Online softmax : comment mettre à jour m_i, l_i et rescaler O_i bloc par bloc sans jamais connaître tous les blocs K_j simultanément.',
    'Recomputation au backward : on ne stocke que (O, m, l) en O(T) et on recalcule les blocs S_ij en SRAM pendant la rétropropagation.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'fa_root',
    label: 'FlashAttention',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'fa_hbm_in', label: 'Q, K, V (HBM)', kind: 'io', family: 'structure', row: 0, col: 0 },
      {
        id: 'fa_outer',
        label: 'Boucle blocs Q_i',
        subtitle: '× T/B_r',
        kind: 'group',
        family: 'structure',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'fa_load_q', label: 'Load Q_i → SRAM', subtitle: '(B, B_r, d)', kind: 'box', family: 'embedding', row: 0, col: 0 },
          {
            id: 'fa_inner',
            label: 'Boucle SRAM K_j, V_j',
            subtitle: '× T/B_c',
            kind: 'group',
            family: 'attention',
            collapsible: true,
            defaultOpen: true,
            row: 1,
            col: 0,
            children: [
              { id: 'fa_load_kv', label: 'Load K_j, V_j', subtitle: '(B, B_c, d)', kind: 'box', family: 'embedding', row: 0, col: 1 },
              { id: 'fa_q_sram', label: 'Q_i (SRAM)', subtitle: '(B, B_r, d)', kind: 'box', family: 'structure', row: 0, col: 0 },
              { id: 'fa_sij', label: 'S_ij = Q_i K_j^T', subtitle: 'bloc B_r × B_c', kind: 'box', family: 'structure', row: 1, col: 0.5 },
              { id: 'fa_online', label: 'Online Softmax', subtitle: 'm_new, l_new, α', kind: 'softmax', family: 'attention', row: 2, col: 0.5 },
              { id: 'fa_rescale', label: 'Rescale O_i', subtitle: '(α l_i O_i + P V_j) / l_new', kind: 'box', family: 'output', row: 3, col: 0.5 },
            ],
            edges: [
              { id: 'e_fa_0q', from: '__in__', to: 'fa_q_sram', kind: 'data', label: 'Q_i' },
              { id: 'e_fa_0', from: '__in__', to: 'fa_load_kv', kind: 'data', label: 'K_j, V_j' },
              { id: 'e_fa_1q', from: 'fa_q_sram', to: 'fa_sij', kind: 'data' },
              { id: 'e_fa_1', from: 'fa_load_kv', to: 'fa_sij', kind: 'data', label: 'K_j' },
              { id: 'e_fa_v', from: 'fa_load_kv', to: 'fa_rescale', kind: 'data', label: 'V_j' },
              { id: 'e_fa_2', from: 'fa_sij', to: 'fa_online', kind: 'data' },
              { id: 'e_fa_3', from: 'fa_online', to: 'fa_rescale', kind: 'data' },
              { id: 'e_fa_4', from: 'fa_rescale', to: '__out__', kind: 'data' },
            ],
          },
          { id: 'fa_write_o', label: 'Write O_i → HBM', subtitle: 'mémoire O(T)', kind: 'box', family: 'output', row: 2, col: 0 },
        ],
        edges: [
          { id: 'e_fo_0', from: '__in__', to: 'fa_load_q', kind: 'data' },
          { id: 'e_fo_1', from: 'fa_load_q', to: 'fa_inner', kind: 'data' },
          { id: 'e_fo_2', from: 'fa_inner', to: 'fa_write_o', kind: 'data' },
          { id: 'e_fo_3', from: 'fa_write_o', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'fa_out', label: 'O (HBM, O(T))', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_f_in', from: 'fa_hbm_in', to: 'fa_outer', kind: 'data' },
      { id: 'e_f_out', from: 'fa_outer', to: 'fa_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'fa_hbm_in', standardLines: [11, 12, 13, 15, 16, 17], einsumLines: [11, 12, 13, 15, 16, 17] },
    { nodeId: 'fa_outer', standardLines: [19], einsumLines: [19] },
    { nodeId: 'fa_load_q', standardLines: [20, 21, 22, 23], einsumLines: [20, 21, 22, 23] },
    { nodeId: 'fa_q_sram', standardLines: [20], einsumLines: [20] },
    { nodeId: 'fa_inner', standardLines: [24], einsumLines: [24] },
    { nodeId: 'fa_load_kv', standardLines: [25, 26], einsumLines: [25, 26] },
    { nodeId: 'fa_sij', standardLines: [14, 27], einsumLines: [14, 27] },
    { nodeId: 'fa_online', standardLines: [28, 29, 30, 31, 32], einsumLines: [28, 29, 30, 31, 32] },
    { nodeId: 'fa_rescale', standardLines: [33, 34], einsumLines: [33, 34, 35] },
    { nodeId: 'fa_write_o', standardLines: [35], einsumLines: [36] },
    { nodeId: 'fa_out', standardLines: [36], einsumLines: [37] },
  ],
};
