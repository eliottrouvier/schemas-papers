# PyTorch ByHand

Visualiseur interactif de briques PyTorch d'entretien ML/DL (code Standard / `einsum`, équation phare LaTeX et graphe SVG hiérarchique dépliable).

Démo live : https://eliottrouvier.github.io/schemas-papers/

## Modules (16)

**Attention & Transformer**
1. Scaled Dot-Product Attention (SDPA)
2. Multi-Head Attention (MHA)
3. Grouped-Query Attention (GQA) & KV Cache
4. Sliding Window Attention (SWA)
5. RoPE (Rotary Positional Embedding)
6. Bloc Transformer (Pre-Norm) + SwiGLU
7. FlashAttention (conceptuel)

**Normalisation & Losses**
8. LayerNorm vs RMSNorm vs BatchNorm
9. Softmax stable & Cross-Entropy Loss
10. Sampling LLM (Temperature, Top-k, Top-p)
11. Contrastive Loss / CLIP

**Vision, Finetuning & Algo**
12. LoRA (Low-Rank Adaptation)
13. Patch Embedding & Vision Transformer (ViT)
14. Conv2D (`im2col` / `unfold`)
15. AdamW (1 pas d'optimisation)
16. BPE (Byte Pair Encoding)

## Commandes locales

```bash
npm install
npm run dev                        # Serveur local (http://localhost:5173)
npm run typecheck                  # Vérification TypeScript
npm test                           # Suite Vitest (layout, sync, intégrité)
npm run build                      # Build production (base /schemas-papers/)
python3 scripts/verify_pytorch.py  # Validation PyTorch réelle des 16 modules
```
