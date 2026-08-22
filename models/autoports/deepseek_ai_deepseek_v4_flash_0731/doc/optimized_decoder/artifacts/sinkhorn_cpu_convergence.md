# Sinkhorn convergence screen

This host-side screen used the official dequantized real checkpoint weights,
the gate seed (`29`), a BF16 `[1,33,4,4096]` input, and the exact fused scale
fold/RMSNorm/Sinkhorn equations.  Each cell is the Pearson correlation of the
4x4 combination matrix against the checkpoint's 20-iteration result.  It is a
cheap candidate-ranking screen, not an acceptance gate; the final decision is
made on the full real-weight TTNN decoder output.

| layer / mHC map | 8 | 10 | 12 | 14 | 16 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 attention | 0.982574 | 0.992326 | 0.996651 | 0.998644 | 0.999547 | 0.999912 |
| 0 FFN | 0.999969 | 0.999984 | 0.999992 | 0.999997 | 0.999999 | 1.000000 |
| 2 attention | 0.999899 | 0.999947 | 0.999974 | 0.999988 | 0.999996 | 0.999999 |
| 2 FFN | 0.999857 | 0.999931 | 0.999968 | 0.999986 | 0.999995 | 0.999999 |
| 3 attention | 0.999888 | 0.999945 | 0.999973 | 0.999988 | 0.999996 | 0.999999 |
| 3 FFN | 0.999955 | 0.999976 | 0.999988 | 0.999995 | 0.999998 | 1.000000 |
| 4 attention | 0.999825 | 0.999917 | 0.999961 | 0.999983 | 0.999994 | 0.999999 |
| 4 FFN | 0.999730 | 0.999875 | 0.999943 | 0.999976 | 0.999992 | 0.999998 |

The one-iteration full-device failure is consistent with this screen (layer-0
attention combination PCC 0.627947).  Twelve iterations is the first screened
candidate above 0.995 for every map, so it is the next full-device candidate.
