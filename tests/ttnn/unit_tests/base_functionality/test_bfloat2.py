# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch

import ttnn


def test_bfloat2_host_roundtrip_matches_canonical_packer():
    source = torch.linspace(-3.0, 3.0, 1024, dtype=torch.float32).reshape(32, 32)
    tensor = ttnn.from_torch(source, dtype=ttnn.bfloat2_b, layout=ttnn.TILE_LAYOUT)
    actual = ttnn.to_torch(tensor).numpy()

    packed = np.asarray(
        ttnn._ttnn.bfp_utils.pack_bfp2(
            np.ascontiguousarray(source.numpy().reshape(-1)), row_major_input=True, is_exp_a=False
        )
    )
    expected = np.asarray(ttnn._ttnn.bfp_utils.unpack_bfp2(packed, row_major_output=True, is_exp_a=False)).reshape(
        32, 32
    )

    assert tensor.dtype == ttnn.bfloat2_b
    assert tensor.layout == ttnn.TILE_LAYOUT
    assert packed.size == 80
    assert packed.nbytes == 320
    np.testing.assert_array_equal(actual, expected)
