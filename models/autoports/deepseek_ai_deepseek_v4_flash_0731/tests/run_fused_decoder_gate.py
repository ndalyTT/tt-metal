"""Run the real-layer gate against ``FusedDecoder`` without a fallback alias."""

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_real_layer_gate
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.fused_decoder import FusedDecoder


def main() -> None:
    run_real_layer_gate.FunctionalDecoder = FusedDecoder
    assert run_real_layer_gate.FunctionalDecoder is FusedDecoder
    run_real_layer_gate.main()


if __name__ == "__main__":
    main()
