"""Run the non-aligned long-context oracle against the fused decoder."""

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_long_context_oracle
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.fused_decoder import FusedDecoder


def main() -> None:
    run_long_context_oracle.FunctionalDecoder = FusedDecoder
    assert run_long_context_oracle.FunctionalDecoder is FusedDecoder
    run_long_context_oracle.main()


if __name__ == "__main__":
    main()
