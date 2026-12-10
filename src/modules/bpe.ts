import { ModuleSpec } from '../types/diagram';

const codeStandard = `class SimpleBPE:
    def __init__(self):
        self.merges = {}

    def get_stats(self, ids):
        counts = {}
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + 1
        return counts

    def merge(self, ids, pair, new_id):
        out = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text, num_merges=16):
        ids = list(text.encode('utf-8'))
        for step in range(num_merges):
            stats = self.get_stats(ids)
            if not stats:
                break
            top_pair = max(stats, key=lambda p: (stats[p], p))
            new_id = 256 + step
            ids = self.merge(ids, top_pair, new_id)
            self.merges[top_pair] = new_id
        return ids

    def encode(self, text):
        ids = list(text.encode('utf-8'))
        while len(ids) >= 2:
            stats = self.get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            ids = self.merge(ids, pair, self.merges[pair])
        return ids`;

const codeEinsum = `import torch

class SimpleBPE:
    def __init__(self):
        self.merges = {}

    def get_stats(self, ids):
        if len(ids) < 2:
            return {}
        # Comptage de paires via produit de masques one-hot sur les IDs locaux
        t = torch.tensor(ids, dtype=torch.long)
        uniq, inv = torch.unique(t, return_inverse=True)
        K = uniq.size(0)
        oh = torch.nn.functional.one_hot(inv, K).float()
        mat = torch.einsum('ni,nj->ij', oh[:-1], oh[1:]).long()
        counts = {}
        nz = (mat > 0).nonzero(as_tuple=False)
        for r, c in nz.tolist():
            counts[(int(uniq[r]), int(uniq[c]))] = int(mat[r, c])
        return counts

    def merge(self, ids, pair, new_id):
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text, num_merges=16):
        ids = list(text.encode('utf-8'))
        for step in range(num_merges):
            stats = self.get_stats(ids)
            if not stats:
                break
            top_pair = max(stats, key=lambda p: (stats[p], p))
            new_id = 256 + step
            ids = self.merge(ids, top_pair, new_id)
            self.merges[top_pair] = new_id
        return ids

    def encode(self, text):
        ids = list(text.encode('utf-8'))
        while len(ids) >= 2:
            stats = self.get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            ids = self.merge(ids, pair, self.merges[pair])
        return ids`;

export const bpeModule: ModuleSpec = {
  id: 'bpe',
  title: '14. BPE (Byte Pair Encoding)',
  category: 'Vision, Finetuning & Algo',
  why: 'Construit un vocabulaire sous-mot compact sans mots inconnus (OOV), équilibrant longueur de séquence et taille de la matrice d’embedding.',
  bottlenecks: [
    "Pourquoi l'ordre exact d'application des merges appris (rang le plus bas en premier) est critique à l'encodage.",
    "Impact de la taille du vocabulaire sur le coût de la LM Head et la compression (surtout hors anglais, chiffres et code).",
    'Rôle de la pré-tokenisation par regex (ex: GPT-4) pour éviter des fusions absurdes à cheval sur la ponctuation.',
  ],
  codeStandard,
  codeEinsum,
  root: {
    id: 'bpe_root',
    label: 'SimpleBPE',
    kind: 'group',
    family: 'structure',
    row: 0,
    col: 0,
    children: [
      { id: 'bpe_in', label: 'text (UTF-8)', kind: 'io', family: 'structure', row: 0, col: 0 },
      { id: 'bpe_bytes', label: 'UTF-8 Bytes', subtitle: '0..255', kind: 'embedding', family: 'embedding', row: 1, col: 0 },
      {
        id: 'bpe_train',
        label: 'Train Loop',
        subtitle: '× num_merges',
        kind: 'group',
        family: 'attention',
        collapsible: true,
        defaultOpen: true,
        row: 2,
        col: 0,
        children: [
          { id: 'bpe_stats', label: 'Count Pairs', subtitle: '(a, b) → freq', kind: 'box', family: 'structure', row: 0, col: 0 },
          { id: 'bpe_top', label: 'Argmax Pair', subtitle: 'top_pair', kind: 'op-circle', family: 'attention', row: 1, col: 0 },
          { id: 'bpe_merge', label: 'Merge & Record', subtitle: 'new_id = 256+k', kind: 'box', family: 'output', row: 2, col: 0 },
        ],
        edges: [
          { id: 'e_bp_0', from: '__in__', to: 'bpe_stats', kind: 'data' },
          { id: 'e_bp_1', from: 'bpe_stats', to: 'bpe_top', kind: 'data' },
          { id: 'e_bp_2', from: 'bpe_top', to: 'bpe_merge', kind: 'data' },
          { id: 'e_bp_3', from: 'bpe_merge', to: '__out__', kind: 'data' },
        ],
      },
      { id: 'bpe_encode', label: 'Encode (min rank)', subtitle: 'apply merges', kind: 'box', family: 'ff', row: 3, col: 0 },
      { id: 'bpe_out', label: 'token_ids', kind: 'io', family: 'structure', row: 4, col: 0 },
    ],
    edges: [
      { id: 'e_b_0', from: 'bpe_in', to: 'bpe_bytes', kind: 'data' },
      { id: 'e_b_1', from: 'bpe_bytes', to: 'bpe_train', kind: 'data' },
      { id: 'e_b_2', from: 'bpe_train', to: 'bpe_encode', kind: 'data' },
      { id: 'e_b_3', from: 'bpe_encode', to: 'bpe_out', kind: 'data' },
    ],
  },
  bindings: [
    { nodeId: 'bpe_in', standardLines: [23, 35], einsumLines: [33, 45] },
    { nodeId: 'bpe_bytes', standardLines: [24, 36], einsumLines: [34, 46] },
    { nodeId: 'bpe_train', standardLines: [23, 25], einsumLines: [33, 35] },
    { nodeId: 'bpe_stats', standardLines: [5, 6, 7, 8, 9, 26], einsumLines: [7, 14, 15, 36] },
    { nodeId: 'bpe_top', standardLines: [29], einsumLines: [39] },
    { nodeId: 'bpe_merge', standardLines: [11, 15, 16, 30, 31, 32], einsumLines: [22, 25, 26, 40, 41, 42] },
    { nodeId: 'bpe_encode', standardLines: [35, 37, 38, 39, 40, 41, 42], einsumLines: [45, 47, 48, 49, 50, 51, 52] },
    { nodeId: 'bpe_out', standardLines: [33, 43], einsumLines: [43, 53] },
  ],
};
