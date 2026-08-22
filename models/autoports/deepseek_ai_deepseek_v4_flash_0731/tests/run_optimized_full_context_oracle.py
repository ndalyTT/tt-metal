"""Run the populated full-context oracle against the optimized BFP8 cache."""

from __future__ import annotations

import torch

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_full_context_cache_oracle
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.optimized_decoder import OptimizedDecoder


def main() -> None:
    seen_cache_tensors: set[int] = set()

    def seed_optimized_cache(cache, logical_page_ranges, *, scale):
        key = id(cache.tensor)
        if key in seen_cache_tensors:
            return [{"shared_optimized_cache": True, "seeded_by_an_earlier_alias": True}]
        seen_cache_tensors.add(key)
        records = []
        for first_page, end_page in logical_page_ranges:
            page_count = end_page - first_page
            host = torch.randn(1, 1, page_count * 32, cache.width, dtype=torch.bfloat16) * scale
            physical_pages = cache.host_page_table[first_page:end_page]
            value = ttnn.from_torch(
                host,
                device=cache.tensor.device(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
            cache_value = ttnn.typecast(value, cache.tensor.dtype)
            page_table = ttnn.from_torch(
                torch.tensor(physical_pages, dtype=torch.int32).reshape(1, -1),
                device=cache.tensor.device(),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.experimental.paged_fill_cache(cache.tensor, cache_value, page_table, batch_idx=0)
            expected = ttnn.to_torch(cache_value).reshape(-1, cache.width)
            flat = ttnn.reshape(cache.tensor, [cache.rows, cache.width])
            samples = []
            for offset in sorted({0, page_count * 16, page_count * 32 - 1}):
                logical_row = first_page * 32 + offset
                logical_page, within_page = divmod(logical_row, 32)
                physical_row = cache.host_page_table[logical_page] * 32 + within_page
                actual = ttnn.to_torch(
                    ttnn.slice(flat, [physical_row, 0], [physical_row + 1, cache.width])
                ).reshape(1, cache.width)
                exact = torch.equal(expected[offset : offset + 1], actual)
                if not exact:
                    raise AssertionError(
                        f"quantized cache seed mismatch logical={logical_row} physical={physical_row}"
                    )
                samples.append({"logical_row": logical_row, "physical_row": physical_row, "exact": True})
            records.append(
                {
                    "logical_page_start": first_page,
                    "logical_page_end": end_page,
                    "physical_pages": list(physical_pages),
                    "samples": samples,
                    "cache_dtype": str(cache.tensor.dtype),
                }
            )
        return records

    run_full_context_cache_oracle.FunctionalDecoder = OptimizedDecoder
    run_full_context_cache_oracle._seed_pages = seed_optimized_cache
    assert run_full_context_cache_oracle.FunctionalDecoder is OptimizedDecoder
    run_full_context_cache_oracle.main()


if __name__ == "__main__":
    main()
