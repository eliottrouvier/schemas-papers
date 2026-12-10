# PyTorch ByHand

Visualiseur interactif de briques PyTorch d'entretien ML/DL (code Standard / `einsum` synchronisé avec un graphe SVG hiérarchique dépliable).

Démo live : https://eliottrouvier.github.io/schemas-papers/

## Modules (15)

**Attention & Transformer**
1. Scaled Dot-Product Attention (SDPA)
2. Multi-Head Attention (MHA)
3. Grouped-Query Attention (GQA) & KV Cache
4. RoPE (Rotary Positional Embedding)
5. Bloc Transformer (Pre-Norm) + SwiGLU
6. FlashAttention (conceptuel)

**Normalisation & Losses**
7. LayerNorm vs RMSNorm vs BatchNorm
8. Softmax stable & Cross-Entropy Loss
9. Sampling LLM (Temperature, Top-k, Top-p)
10. Contrastive Loss / CLIP

**Vision, Finetuning & Algo**
11. LoRA (Low-Rank Adaptation)
12. Patch Embedding & Vision Transformer (ViT)
13. Conv2D (`im2col` / `unfold`)
14. AdamW (1 pas d'optimisation)
15. BPE (Byte Pair Encoding)

## Commandes locales

```bash
npm install
npm run dev                  # Serveur local (http://localhost:5173)
npm run typecheck            # Vérification TypeScript
npm test                     # Suite Vitest (layout, sync, intégrité)
npm run build                # Build production (base /schemas-papers/)
python3 scripts/verify_pytorch.py  # Validation PyTorch réelle (30 snippets)
```
