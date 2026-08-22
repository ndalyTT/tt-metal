"""Run the functional full-context oracle against the fused decoder/cache layout."""

from __future__ import annotations

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_full_context_cache_oracle
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.fused_decoder import FusedDecoder


def main() -> None:
    seen_cache_tensors: set[int] = set()
    original_seed = run_full_context_cache_oracle._seed_pages

    def seed_fused_cache(cache, logical_page_ranges, *, scale):
        key = id(cache.tensor)
        if key in seen_cache_tensors:
            return [{"shared_fused_cache": True, "seeded_by_an_earlier_alias": True}]
        seen_cache_tensors.add(key)
        return original_seed(cache, logical_page_ranges, scale=scale)

    run_full_context_cache_oracle.FunctionalDecoder = FusedDecoder
    run_full_context_cache_oracle._seed_pages = seed_fused_cache
    assert run_full_context_cache_oracle.FunctionalDecoder is FusedDecoder
    run_full_context_cache_oracle.main()


if __name__ == "__main__":
    main()
