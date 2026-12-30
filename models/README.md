# Trained models

Both models use the `tetrio` rules and training seed 0.

| File | Network | Pieces | Training settings |
| --- | --- | ---: | --- |
| `tetrio4.npz` | 3 × 512, sees the whole board and preview order | 40.0M | `configs/train/big.toml` |
| `tetrio2.npz` | 2 × 128, summary features only | 40.0M | An earlier version of `default.toml`: practice boards were Doubles only, 25% of games for the first 18.0M pieces, then none |

Use one with `net:models/tetrio4.npz` wherever an agent name is expected, or `search5x16:models/tetrio4.npz` to look five pieces ahead.
