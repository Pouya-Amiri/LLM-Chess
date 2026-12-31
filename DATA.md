# External data, models and code

Nothing in this table is redistributed in this repository. Fetch each item at the version given.

## Data

| Item | Source | Version | Licence | Used for |
|---|---|---|---|---|
| ChessBench action values (`train/action_value-*.bag`, 2,148 shards; test bags) | `https://storage.googleapis.com/searchless_chess/data/` via `data_pipeline/download.slurm` | as published with searchless_chess commit `90ae0e6b121673fc3079aaeffa047580bb600c0a` | CC BY 4.0; Lichess-derived parts CC0 | all chess training data |
| FineWeb-Edu `sample/100BT` (140 Parquet files; the last one held out for evaluation) | `HuggingFaceFW/fineweb-edu` on Hugging Face via `gemma3_270m_mix/download_nl.py` | revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (sha256 of each file checked) | ODC-By 1.0 | chess + text mix, KL experiments |
| Syzygy endgame tablebases, 3–5 pieces (WDL + DTZ) | standard Syzygy tables, e.g. `https://tablebase.lichess.ovh/tables/standard/` | — | freely distributed | mate-aware RL and RL round 2 rewards |
| lm-evaluation-harness task data (HellaSwag, PIQA, ARC, WinoGrande, LAMBADA) | downloaded by `lm_eval` 0.4.13 | lm-eval defaults | per dataset | language benchmarks |

The frozen opening suite `benchmarks/openings_v1.tsv` (40 positions, SHA-256
`98fa0393298e8a2d03a7567ffd69e9182b81faf0c62d54fa0895c515b3fa28b0`) is part of this repository.

## Base models (Hugging Face)

| Model | Revision | Licence | Local folder |
|---|---|---|---|
| `google/gemma-3-270m` | `9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1` | Gemma Terms of Use | `models/gemma-3-270m` |
| `google/gemma-3-270m-it` | `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` | Gemma Terms of Use | `models/gemma-3-270m-it` |
| `google/gemma-4-E2B` | `d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f` | Apache 2.0 | `models/gemma-4-e2b` |

Gemma models require accepting Google's terms on Hugging Face before download. Models fine-tuned
from Gemma 3 are derivatives under the Gemma Terms of Use. If you redistribute them, include those
terms and the use restrictions.

## Code

| Item | Source | Version | Licence | Used for |
|---|---|---|---|---|
| searchless_chess | `https://github.com/google-deepmind/searchless_chess` | commit `90ae0e6b121673fc3079aaeffa047580bb600c0a` (used unmodified, cloned to `searchless_chess/`) | Apache 2.0 | `.bag` reading, 1,968-move action space |
| Stockfish | `https://github.com/official-stockfish/Stockfish` | commit `21b0974f8d1603e695aaa8148ba7fcd28bc47704` (dev-20260208), binary at `Stockfish/src/stockfish` | GPL-3.0 | benchmark opponent, labelling, error analysis |
