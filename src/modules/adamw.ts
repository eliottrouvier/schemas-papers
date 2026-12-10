import { ModuleSpec } from '../types/diagram';

const codeStandard = `import torch

class AdamWStep:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            # Decoupled weight decay appliqué directement sur le poids
            p.mul_(1.0 - self.lr * self.wd)
            self.m[i].mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            self.v[i].mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
            m_hat = self.m[i] / (1.0 - self.b1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.b2 ** self.t)
            p.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)`;

const codeEinsum = `import torch

class AdamWStep:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            # Decoupled weight decay appliqué directement sur le poids
            p.mul_(1.0 - self.lr * self.wd)
            g_sq = torch.einsum('...,...->...', g, g)
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * g_sq
            m_hat = self.m[i] / (1.0 - self.b1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.b2 ** self.t)
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))`;

export const adamwModule: ModuleSpec = {
  id: 'adamw',
  title: '12. AdamW (1 pas d’optimisation)',
  category: 'Vision, Finetuning & Algo',
  why: "Adapte le pas d'apprentissage par paramètre via les moments d'ordre 1 et 2 tout en appliquant une régularisation L2 découplée du gradient adaptatif.",
  bottlenecks: [
    "Pourquoi le weight decay couplé d'Adam classique (ajouté au gradient) est mathématiquement différent d'AdamW.",
    'Pourquoi la correction de biais (1 - beta^t) est indispensable aux premières itérations (m_0 = v_0 = 0).',
    'Empreinte mémoire d’AdamW : 2 tenseurs fp32 par paramètre (m et v = 8 octets/paramètre en plus des poids et gradients).',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'aw_root',
    label: 'AdamWStep',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'aw_in', label: 'p, g = p.grad', kind: 'io', family: 'structure', row: 0, col: 0 },
      {
        id: 'aw_block',
        label: 'AdamW Step (t += 1)',
        kind: 'group',
        family: 'structure',
        collapsible: true,
        defaultOpen: true,
        row: 1,
        col: 0,
        children: [
          { id: 'aw_wd', label: 'Weight Decay', subtitle: 'p *= (1 - lr·wd)', kind: 'box', family: 'output', row: 0, col: 0 },
          { id: 'aw_m', label: 'Moment 1 (m_t)', subtitle: 'β1·m + (1-β1)·g', kind: 'box', family: 'attention', row: 0, col: 1 },
          { id: 'aw_v', label: 'Moment 2 (v_t)', subtitle: 'β2·v + (1-β2)·g²', kind: 'box', family: 'attention', row: 0, col: 2 },
          { id: 'aw_bias', label: 'Bias Correction', subtitle: 'm̂, v̂', kind: 'box', family: 'norm', row: 1, col: 1 },
          { id: 'aw_upd', label: 'Param Update', subtitle: 'p -= lr·m̂/(√v̂+ε)', kind: 'op-circle', family: 'output', row: 2, col: 0 },
        ],
        edges: [
          { id: 'e_aw_0', from: '__in__', to: 'aw_wd', kind: 'data' },
          { id: 'e_aw_1', from: '__in__', to: 'aw_m', kind: 'data' },
          { id: 'e_aw_2', from: '__in__', to: 'aw_v', kind: 'data' },
          { id: 'e_aw_3', from: 'aw_m', to: 'aw_bias', kind: 'data' },
          { id: 'e_aw_4', from: 'aw_v', to: 'aw_bias', kind: 'data' },
          { id: 'e_aw_5', from: 'aw_wd', to: 'aw_upd', kind: 'data' },
          { id: 'e_aw_6', from: 'aw_bias', to: 'aw_upd', kind: 'data' },
          { id: 'e_aw_7', from: 'aw_upd', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'aw_out', label: 'p_updated', kind: 'io', family: 'structure', row: 2, col: 0 },
    ],
    edges: [
      { id: 'e_a_in', from: 'aw_in', to: 'aw_block', kind: 'data' },
      { id: 'e_a_out', from: 'aw_block', to: 'aw_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'aw_in', standardLines: [17, 18, 19, 20], einsumLines: [17, 18, 19, 20] },
    { nodeId: 'aw_block', standardLines: [3, 15, 16], einsumLines: [3, 15, 16] },
    { nodeId: 'aw_wd', standardLines: [9, 22], einsumLines: [9, 22] },
    { nodeId: 'aw_m', standardLines: [11, 23], einsumLines: [11, 24] },
    { nodeId: 'aw_v', standardLines: [12, 24], einsumLines: [12, 23, 25] },
    { nodeId: 'aw_bias', standardLines: [25, 26], einsumLines: [26, 27] },
    { nodeId: 'aw_upd', standardLines: [27], einsumLines: [28] },
    { nodeId: 'aw_out', standardLines: [27], einsumLines: [28] },
  ],
};
