import ast
import pathlib
import re
import sys
import torch

MODULES_DIR = pathlib.Path(__file__).resolve().parent.parent / "src" / "modules"


def extract_code(ts_path: pathlib.Path, var_name: str) -> str | None:
    text = ts_path.read_text(encoding="utf-8")
    pattern = rf"const {var_name} = `([\s\S]*?)`;"
    match = re.search(pattern, text)
    return match.group(1) if match else None


def exec_snippet(code: str) -> dict:
    ast.parse(code)
    ns: dict = {}
    exec(code, ns)
    return ns


def run_equivalence_checks() -> None:
    torch.manual_seed(42)

    files = sorted(p for p in MODULES_DIR.glob("*.ts") if p.name != "index.ts")
    assert len(files) == 16, f"Expected 16 module files, got {len(files)}"

    loaded: dict[str, tuple[dict, dict | None]] = {}
    snippet_count = 0
    for f in files:
        std_code = extract_code(f, "codeStandard")
        assert std_code is not None, f"Missing codeStandard in {f.name}"
        ein_code = extract_code(f, "codeEinsum")
        loaded[f.stem] = (
            exec_snippet(std_code),
            exec_snippet(ein_code) if ein_code is not None else None,
        )
        snippet_count += 2 if ein_code is not None else 1
    print(f"AST + exec OK for {snippet_count} PyTorch snippets across 16 modules.")

    # 1. SDPA
    s_ns, e_ns = loaded["sdpa"]
    q, k, v = torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16)
    assert torch.allclose(
        s_ns["ScaledDotProductAttention"]()(q, k, v),
        e_ns["ScaledDotProductAttention"]()(q, k, v),
        atol=1e-5,
    ), "SDPA mismatch"

    # 2. MHA
    s_ns, e_ns = loaded["mha"]
    ms, me = s_ns["MultiHeadAttention"](32, 4), e_ns["MultiHeadAttention"](32, 4)
    me.load_state_dict(ms.state_dict())
    x = torch.randn(2, 5, 32)
    assert torch.allclose(ms(x), me(x), atol=1e-5), "MHA mismatch"

    # 3. GQA & KV Cache (prefill T > 1 causal + decode T = 1)
    s_ns, e_ns = loaded["gqa_kv_cache"]
    ms, me = s_ns["GQAttentionKVCache"](32, 4, 2), e_ns["GQAttentionKVCache"](32, 4, 2)
    me.load_state_dict(ms.state_dict())
    x1, x2 = torch.randn(2, 4, 32), torch.randn(2, 1, 32)
    o1_s, c1_s = ms(x1)
    o1_e, c1_e = me(x1)
    assert torch.allclose(o1_s, o1_e, atol=1e-5), "GQA prefill mismatch"
    o2_s, _ = ms(x2, c1_s)
    o2_e, _ = me(x2, c1_e)
    assert torch.allclose(o2_s, o2_e, atol=1e-5), "GQA decode mismatch"

    # 4. SWA (Sliding Window Attention: prefill T > W + decode T = 1 with cache <= W)
    s_ns, e_ns = loaded["swa"]
    ms, me = s_ns["SlidingWindowAttention"](32, 4, window_size=3), e_ns["SlidingWindowAttention"](32, 4, window_size=3)
    me.load_state_dict(ms.state_dict())
    x_pre, x_dec = torch.randn(2, 6, 32), torch.randn(2, 1, 32)
    o1_s, c1_s = ms(x_pre)
    o1_e, c1_e = me(x_pre)
    assert c1_s[0].size(2) == 3 and c1_e[0].size(2) == 3, "SWA cache must be trimmed to W"
    assert torch.allclose(o1_s, o1_e, atol=1e-5), "SWA prefill mismatch"
    o2_s, c2_s = ms(x_dec, c1_s)
    o2_e, c2_e = me(x_dec, c1_e)
    assert c2_s[0].size(2) == 3 and c2_e[0].size(2) == 3, "SWA decode cache must stay <= W"
    assert torch.allclose(o2_s, o2_e, atol=1e-5), "SWA decode mismatch"

    # 5. RoPE
    s_ns, e_ns = loaded["rope"]
    ms, me = s_ns["RoPE"](16, 32), e_ns["RoPE"](16, 32)
    q, k = torch.randn(2, 4, 6, 16), torch.randn(2, 4, 6, 16)
    qs, ks = ms(q, k)
    qe, ke = me(q, k)
    assert torch.allclose(qs, qe, atol=1e-5) and torch.allclose(ks, ke, atol=1e-5), "RoPE mismatch"

    # 6. Transformer + SwiGLU
    s_ns, e_ns = loaded["transformer_swiglu"]
    ms, me = s_ns["SwiGLU"](32, 64), e_ns["SwiGLU"](32, 64)
    with torch.no_grad():
        me.w_gate.copy_(ms.w_gate.weight)
        me.w_up.copy_(ms.w_up.weight)
        me.w_down.copy_(ms.w_down.weight)
    x = torch.randn(2, 5, 32)
    assert torch.allclose(ms(x), me(x), atol=1e-5), "SwiGLU mismatch"
    tb = s_ns["TransformerBlock"](32, 4, 64)
    assert tb(x).shape == x.shape

    # 7. FlashAttention
    s_ns, e_ns = loaded["flash_attention"]
    q, k, v = torch.randn(2, 8, 16), torch.randn(2, 8, 16), torch.randn(2, 8, 16)
    fs = s_ns["FlashAttentionRef"](4, 4)(q, k, v)
    fe = e_ns["FlashAttentionRef"](4, 4)(q, k, v)
    ref_fa = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(fs, ref_fa, atol=1e-5) and torch.allclose(fs, fe, atol=1e-5), "FlashAttention mismatch"

    # 8. Norms (train + eval modes for BatchNorm running stats)
    s_ns, e_ns = loaded["norms"]
    ms, me = s_ns["NormalizationSuite"](16), e_ns["NormalizationSuite"](16)
    x = torch.randn(2, 5, 16)
    for a, b in zip(ms(x), me(x)):
        assert torch.allclose(a, b, atol=1e-5), "Norm train mismatch"
    ms.eval()
    me.eval()
    for a, b in zip(ms(x), me(x)):
        assert torch.allclose(a, b, atol=1e-5), "Norm eval mismatch"

    # 9. Softmax & Cross-Entropy
    s_ns, e_ns = loaded["softmax_ce"]
    logits = torch.randn(6, 10)
    targets = torch.tensor([1, 3, -100, 7, 2, 0])
    ls = s_ns["StableCrossEntropy"]()(logits, targets)
    le = e_ns["StableCrossEntropy"]()(logits, targets)
    ref = torch.nn.functional.cross_entropy(logits, targets, ignore_index=-100)
    assert torch.allclose(ls, ref, atol=1e-5) and torch.allclose(ls, le, atol=1e-5), "CE mismatch"

    # 10. Sampling
    s_ns, e_ns = loaded["sampling"]
    logits = torch.randn(2, 20)
    ps = s_ns["NucleusSampler"](0.8, 10, 0.9)(logits)
    pe = e_ns["NucleusSampler"](0.8, 10, 0.9)(logits)
    assert torch.allclose(ps, pe, atol=1e-5), "Sampling mismatch"

    # 11. CLIP
    s_ns, e_ns = loaded["clip_contrastive"]
    ms, me = s_ns["CLIPContrastiveLoss"](32, 32, 16), e_ns["CLIPContrastiveLoss"](32, 32, 16)
    me.load_state_dict(ms.state_dict())
    im, tx = torch.randn(4, 32), torch.randn(4, 32)
    assert torch.allclose(ms(im, tx), me(im, tx), atol=1e-5), "CLIP mismatch"

    # 12. LoRA
    s_ns, e_ns = loaded["lora"]
    ms, me = s_ns["LoRALinear"](32, 32, r=4), e_ns["LoRALinear"](32, 32, r=4)
    with torch.no_grad():
        me.base.weight.copy_(ms.base.weight)
        me.A.copy_(ms.lora_A.weight)
        me.B.copy_(ms.lora_B.weight)
    x = torch.randn(2, 4, 32)
    assert torch.allclose(ms(x), me(x), atol=1e-5), "LoRA mismatch"

    # 13. ViT Patch Embedding
    s_ns, e_ns = loaded["vit_patch"]
    ms, me = s_ns["ViTPatchEmbedding"](16, 4, 3, 24), e_ns["ViTPatchEmbedding"](16, 4, 3, 24)
    me.load_state_dict(ms.state_dict())
    img = torch.randn(2, 3, 16, 16)
    assert torch.allclose(ms(img), me(img), atol=1e-5), "ViT mismatch"

    # 14. Conv2D im2col
    s_ns, e_ns = loaded["conv2d_im2col"]
    ms, me = s_ns["Conv2DIm2Col"](3, 8, 3, 1, 1), e_ns["Conv2DIm2Col"](3, 8, 3, 1, 1)
    me.load_state_dict(ms.state_dict())
    img = torch.randn(2, 3, 8, 8)
    os_c = ms(img)
    oe_c = me(img)
    ref_c = torch.nn.functional.conv2d(img, ms.weight, ms.bias, stride=1, padding=1)
    assert torch.allclose(os_c, ref_c, atol=1e-5) and torch.allclose(os_c, oe_c, atol=1e-5), "Conv2D mismatch"

    # 15. AdamW (Standard only, compared to torch.optim.AdamW)
    s_ns, _ = loaded["adamw"]
    p1 = torch.nn.Parameter(torch.randn(4, 4))
    p2 = torch.nn.Parameter(p1.detach().clone())
    g = torch.randn(4, 4)
    p1.grad, p2.grad = g.clone(), g.clone()
    s_ns["AdamWStep"]([p1], lr=1e-2, weight_decay=0.05).step()
    torch.optim.AdamW([p2], lr=1e-2, weight_decay=0.05).step()
    assert torch.allclose(p1, p2, atol=1e-6), "AdamW vs torch.optim.AdamW mismatch"

    # 16. BPE (Standard only)
    s_ns, _ = loaded["bpe"]
    sample = "aaabdaaabac aaabdaaabac"
    bs = s_ns["SimpleBPE"]()
    trained = bs.train(sample, 4)
    encoded = bs.encode(sample)
    assert trained == encoded and len(encoded) < len(sample), "BPE train/encode consistency failed"

    print(f"ALL 16 PYTORCH MODULES ({snippet_count} SNIPPETS) PASSED REAL TORCH CHECKS!")


if __name__ == "__main__":
    try:
        run_equivalence_checks()
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
