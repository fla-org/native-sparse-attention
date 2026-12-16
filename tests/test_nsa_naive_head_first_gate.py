import sys

import torch

try:
    import fla.ops.common.utils  # noqa: F401
except ModuleNotFoundError:  # older installed fla wheel used while validating this repo
    import fla.ops.utils as _fla_ops_utils
    sys.modules["fla.ops.common.utils"] = _fla_ops_utils

from native_sparse_attention.ops.naive import naive_nsa_with_compression


def test_naive_compression_head_first_rearranges_g_swa():
    torch.manual_seed(0)
    B, T, HQ, H, D, BS = 1, 128, 64, 4, 64, 32
    q = torch.randn(B, T, HQ, D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    g_cmp = torch.rand(B, T, HQ, dtype=torch.bfloat16, device="cuda")
    g_slc = torch.rand(B, T, HQ, dtype=torch.bfloat16, device="cuda")
    g_swa = torch.rand(B, T, HQ, dtype=torch.bfloat16, device="cuda")

    old_disable = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    try:
        out, _ = naive_nsa_with_compression(q, k, v, g_cmp, g_slc, g_swa, 2, BS, 32)
        out_hf, _ = naive_nsa_with_compression(
            q.permute(0, 2, 1, 3).contiguous(),
            k.permute(0, 2, 1, 3).contiguous(),
            v.permute(0, 2, 1, 3).contiguous(),
            g_cmp.permute(0, 2, 1).contiguous(),
            g_slc.permute(0, 2, 1).contiguous(),
            g_swa.permute(0, 2, 1).contiguous(),
            2, BS, 32, head_first=True,
        )
    finally:
        torch._dynamo.config.disable = old_disable

    assert out_hf.shape == (B, HQ, T, D)
    torch.testing.assert_close(out_hf.permute(0, 2, 1, 3), out, atol=1e-2, rtol=1e-2)
