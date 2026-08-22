"""Run the non-aligned long-context oracle against the optimized decoder."""

from __future__ import annotations

import torch

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_long_context_oracle
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.optimized_decoder import OptimizedDecoder


def main() -> None:
    def verify_quantized_cache_rows(source, cache, logical_rows):
        flat_cache = ttnn.reshape(cache.tensor, [cache.rows, cache.width])
        records = []
        for logical_row in logical_rows:
            physical_row = cache.host_page_table[logical_row // 32] * 32 + logical_row % 32
            source_row = ttnn.slice(
                source,
                [0, 0, logical_row, 0],
                [1, 1, logical_row + 1, cache.width],
            )
            expected = ttnn.to_torch(ttnn.typecast(source_row, cache.tensor.dtype)).reshape(1, cache.width)
            actual = ttnn.to_torch(
                ttnn.slice(flat_cache, [physical_row, 0], [physical_row + 1, cache.width])
            ).reshape(1, cache.width)
            exact = torch.equal(expected, actual)
            if not exact:
                raise AssertionError(
                    f"quantized cache mismatch logical={logical_row} physical={physical_row}"
                )
            records.append({"logical_row": logical_row, "physical_row": physical_row, "exact": True})
        return records

    run_long_context_oracle.FunctionalDecoder = OptimizedDecoder
    run_long_context_oracle._verify_cache_rows = verify_quantized_cache_rows
    assert run_long_context_oracle.FunctionalDecoder is OptimizedDecoder
    run_long_context_oracle.main()


if __name__ == "__main__":
    main()
