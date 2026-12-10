import ast
import pathlib
import re
import sys
import torch

MODULES_DIR = pathlib.Path(__file__).resolve().parent.parent / "src" / "modules"


def extract_code(ts_path: pathlib.Path, var_name: str) -> str:
    text = ts_path.read_text(encoding="utf-8")
    pattern = rf"const {var_name} = `([\s\S]*?)`;"
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"Missing {var_name} in {ts_path.name}")
    return match.group(1)


def exec_snippet(code: str) -> dict:
    ast.parse(code)
    ns: dict = {}
    exec(code, ns)
    return ns


def run_equivalence_checks() -> None:
    torch.manual_seed(42)

    files = sorted(p for p in MODULES_DIR.glob("*.ts") if p.name != "index.ts")
    assert len(files) == 15, f"Expected 15 module files, got {len(files)}"

    loaded: dict[str, tuple[dict, dict]] = {}
    for f in files:
        std_code = extract_code(f, "codeStandard")
        ein_code = extract_code(f, "codeEinsum")
        loaded[f.stem] = (exec_snippet(std_code), exec_snippet(ein_code))
    print(f"AST + exec OK for {len(loaded) * 2} PyTorch snippets.")

    # 1. SDPA
    s_ns, e_ns = loaded["sdpa"]
    q, k, v = torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16)
    out_s = s_ns["ScaledDotProductAttention"]()(q, k, v)
    out_e = e_ns["ScaledDotProductAttention"]()(q, k, v)
    assert torch.allclose(out_s, out_e, atol=1e-5), "SDPA mismatch"

    # 2. MHA
    s_ns, e_ns = loaded["mha"]
    ms, me = s_ns["MultiHeadAttention"](32, 4), e_ns["MultiHeadAttention"](32, 4)
    me.load_state_dict(ms.state_dict())
    x = torch.randn(2, 5, 32)
    assert torch.allclose(ms(x), me(x), atol=1e-5), "MHA mismatch"

    # 3. GQA & KV Cache
    s_ns, e_ns = loaded["gqa_kv_cache"]
    ms, me = s_ns["GQAttentionKVCache"](32, 4, 2), e_ns["GQAttentionKVCache"](32, 4, 2)
    me.load_state_dict(ms.state_dict())
    x1, x2 = torch.randn(2, 3, 32), torch.randn(2, 1, 32)
    o1_s, c1_s = ms(x1)
    o1_e, c1_e = me(x1)
    assert torch.allclose(o1_s, o1_e, atol=1e-5), "GQA step 1 mismatch"
    o2_s, _ = ms(x2, c1_s)
    o2_e, _ = me(x2, c1_e)
    assert torch.allclose(o2_s, o2_e, atol=1e-5), "GQA step 2 KV cache mismatch"

    # 4. RoPE
    s_ns, e_ns = loaded["rope"]
    ms, me = s_ns["RoPE"](16, 32), e_ns["RoPE"](16, 32)
    q, k = torch.randn(2, 4, 6, 16), torch.randn(2, 4, 6, 16)
    qs, ks = ms(q, k)
    qe, ke = me(q, k)
    assert torch.allclose(qs, qe, atol=1e-5) and torch.allclose(ks, ke, atol=1e-5), "RoPE mismatch"

    # 5. Transformer + SwiGLU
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

    # 6. Norms
    s_ns, e_ns = loaded["norms"]
    ms, me = s_ns["NormalizationSuite"](16), e_ns["NormalizationSuite"](16)
    x = torch.randn(2, 5, 16)
    for a, b in zip(ms(x), me(x)):
        assert torch.allclose(a, b, atol=1e-5), "Norm mismatch"

    # 7. Softmax & Cross-Entropy
    s_ns, e_ns = loaded["softmax_ce"]
    logits = torch.randn(6, 10)
    targets = torch.tensor([1, 3, -100, 7, 2, 0])
    ls = s_ns["StableCrossEntropy"]()(logits, targets)
    le = e_ns["StableCrossEntropy"]()(logits, targets)
    ref = torch.nn.functional.cross_entropy(logits, targets, ignore_index=-100)
    assert torch.allclose(ls, ref, atol=1e-5) and torch.allclose(ls, le, atol=1e-5), "CE mismatch"

    # 8. Sampling
    s_ns, e_ns = loaded["sampling"]
    logits = torch.randn(2, 20)
    ps = s_ns["NucleusSampler"](0.8, 10, 0.9)(logits)
    pe = e_ns["NucleusSampler"](0.8, 10, 0.9)(logits)
    assert torch.allclose(ps, pe, atol=1e-5), "Sampling mismatch"

    # 9. LoRA
    s_ns, e_ns = loaded["lora"]
    ms, me = s_ns["LoRALinear"](32, 32, r=4), e_ns["LoRALinear"](32, 32, r=4)
    with torch.no_grad():
        me.base.weight.copy_(ms.base.weight)
        me.A.copy_(ms.lora_A.weight)
        me.B.copy_(ms.lora_B.weight)
    x = torch.randn(2, 4, 32)
    assert torch.allclose(ms(x), me(x), atol=1e-5), "LoRA mismatch"

    # 10. ViT Patch Embedding
    s_ns, e_ns = loaded["vit_patch"]
    ms, me = s_ns["ViTPatchEmbedding"](16, 4, 3, 24), e_ns["ViTPatchEmbedding"](16, 4, 3, 24)
    me.load_state_dict(ms.state_dict())
    img = torch.randn(2, 3, 16, 16)
    assert torch.allclose(ms(img), me(img), atol=1e-5), "ViT mismatch"

    # 11. Conv2D im2col
    s_ns, e_ns = loaded["conv2d_im2col"]
    ms, me = s_ns["Conv2DIm2Col"](3, 8, 3, 1, 1), e_ns["Conv2DIm2Col"](3, 8, 3, 1, 1)
    me.load_state_dict(ms.state_dict())
    img = torch.randn(2, 3, 8, 8)
    os_c = ms(img)
    oe_c = me(img)
    ref_c = torch.nn.functional.conv2d(img, ms.weight, ms.bias, stride=1, padding=1)
    assert torch.allclose(os_c, ref_c, atol=1e-5) and torch.allclose(os_c, oe_c, atol=1e-5), "Conv2D mismatch"

    # 12. AdamW
    s_ns, e_ns = loaded["adamw"]
    p1 = torch.nn.Parameter(torch.randn(4, 4))
    p2 = torch.nn.Parameter(p1.detach().clone())
    g = torch.randn(4, 4)
    p1.grad, p2.grad = g.clone(), g.clone()
    s_ns["AdamWStep"]([p1]).step()
    e_ns["AdamWStep"]([p2]).step()
    assert torch.allclose(p1, p2, atol=1e-6), "AdamW mismatch"

    # 13. FlashAttention
    s_ns, e_ns = loaded["flash_attention"]
    q, k, v = torch.randn(2, 8, 16), torch.randn(2, 8, 16), torch.randn(2, 8, 16)
    fs = s_ns["FlashAttentionRef"](4, 4)(q, k, v)
    fe = e_ns["FlashAttentionRef"](4, 4)(q, k, v)
    ref_fa = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(fs, ref_fa, atol=1e-5) and torch.allclose(fs, fe, atol=1e-5), "FlashAttention mismatch"

    # 14. BPE
    s_ns, e_ns = loaded["bpe"]
    sample = "aaabdaaabac aaabdaaabac"
    bs, be = s_ns["SimpleBPE"](), e_ns["SimpleBPE"]()
    assert bs.train(sample, 4) == be.train(sample, 4), "BPE train mismatch"
    assert bs.encode(sample) == be.encode(sample), "BPE encode mismatch"

    # 15. CLIP
    s_ns, e_ns = loaded["clip_contrastive"]
    ms, me = s_ns["CLIPContrastiveLoss"](32, 32, 16), e_ns["CLIPContrastiveLoss"](32, 32, 16)
    me.load_state_dict(ms.state_dict())
    im, tx = torch.randn(4, 32), torch.randn(4, 32)
    assert torch.allclose(ms(im, tx), me(im, tx), atol=1e-5), "CLIP mismatch"

    print("ALL 15 PYTORCH MODULES (30 SNIPPETS) PASSED REAL TORCH EQUIVALENCE CHECKS!")


if __name__ == "__main__":
    try:
        run_equivalence_checks()
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
