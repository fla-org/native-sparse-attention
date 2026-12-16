import sys

import torch

try:
    import fla.ops.common.utils  # noqa: F401
except ModuleNotFoundError:  # older installed fla wheel used while validating this repo
    import fla.ops.utils as _fla_ops_utils
    sys.modules["fla.ops.common.utils"] = _fla_ops_utils

from native_sparse_attention.ops.parallel import parallel_nsa


def test_parallel_nsa_head_first_uses_head_first_block_indices():
    torch.manual_seed(0)
    B, T, HQ, H, D, BS, S = 2, 64, 64, 4, 64, 32, 4
    q = torch.randn(B, T, HQ, D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    g_slc = torch.rand(B, T, HQ, device="cuda")
    g_swa = torch.rand(B, T, HQ, device="cuda")
    block_indices = torch.zeros(B, T, H, S, dtype=torch.long, device="cuda")
    block_indices[:, T // 2 :, 0::2, 0] = 1
    block_counts = torch.ones(B, T, H, dtype=torch.long, device="cuda")

    out = parallel_nsa(q, k, v, None, g_slc, g_swa, block_indices, block_counts, block_size=BS, window_size=0)
    out_hf = parallel_nsa(
        q.permute(0, 2, 1, 3).contiguous(),
        k.permute(0, 2, 1, 3).contiguous(),
        v.permute(0, 2, 1, 3).contiguous(),
        None,
        g_slc.permute(0, 2, 1).contiguous(),
        g_swa.permute(0, 2, 1).contiguous(),
        block_indices.permute(0, 2, 1, 3).contiguous(),
        block_counts.permute(0, 2, 1).contiguous(),
        block_size=BS,
        window_size=0,
        head_first=True,
    )
    torch.testing.assert_close(out_hf.permute(0, 2, 1, 3), out, atol=1e-2, rtol=1e-2)
