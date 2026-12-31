# Benchmark results

Every run in the main README's results table and the untrained baselines: 1,700 games per run against Stockfish, 100 at each of 17
`UCI_Elo` levels (1320–3190). The Gemma 4 E2B runs will be added when they finish.

| File in each run folder | Contents |
|---|---|
| `summary.json` | settings, joint Elo with 95% intervals, and wins, draws, losses and game endings per level |
| `games/elo_<level>.pgn` | all 100 games against that level |
| `move_quality.json` | quality of the model's moves, judged by Stockfish at 200,000 nodes per position: blunders, mistakes, accuracy, by game phase and level |

In the games, `White`/`Black` gives the model's *format*, so an RL model carries the name of the model it started from
(for example `e4_fen_move_chess_vocab`). The folder name says which model it is. `model_dir` in the summaries is relative to the
repository root of the original runs.

| Run | Model | Decoding | Elo (95% interval) | Won | Drawn | Lost | Move accuracy | Blunders per 100 moves |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [e1_legal](e1_legal/) | 270M e1 | move scoring | 1613 (1587–1640) | 183 | 257 | 1260 | 93.4% | 1.09 |
| [e1_legalnodraw](e1_legalnodraw/) | 270M e1 | move scoring + draw avoidance | 1676 (1644–1709) | 287 | 144 | 1269 | 94.0% | 0.81 |
| [e1_greedy](e1_greedy/) | 270M e1 | greedy | 1524 (1499–1552) | 115 | 266 | 1319 | 92.9% | 1.19 |
| [e2_legal](e2_legal/) | 270M e2 | move scoring | 1573 (1544–1600) | 121 | 323 | 1256 | 93.0% | 1.16 |
| [e2_greedy](e2_greedy/) | 270M e2 | greedy | 1535 (1507–1560) | 102 | 307 | 1291 | 92.9% | 1.15 |
| [e3_legal](e3_legal/) | 270M e3 | move scoring | 1536 (1507–1567) | 144 | 225 | 1331 | 93.0% | 1.19 |
| [e3_greedy](e3_greedy/) | 270M e3 | greedy | 1416 (1385–1443) | 89 | 180 | 1431 | 92.6% | 1.21 |
| [e4_legal](e4_legal/) | 270M e4 | move scoring | 1809 (1780–1837) | 280 | 366 | 1054 | 94.0% | 0.97 |
| [e4_legalnodraw](e4_legalnodraw/) | 270M e4 | move scoring + draw avoidance | 1947 (1915–1977) | 479 | 190 | 1029 | 95.2% | 0.63 |
| [e4_greedy](e4_greedy/) | 270M e4 | greedy | 1796 (1766–1824) | 283 | 340 | 1077 | 94.0% | 0.95 |
| [e5_legal](e5_legal/) | 270M e5 | move scoring | 1977 (1947–2006) | 400 | 399 | 901 | 94.2% | 0.61 |
| [e5_legalnodraw](e5_legalnodraw/) | 270M e5 | move scoring + draw avoidance | 2081 (2050–2112) | 570 | 230 | 900 | 94.7% | 0.35 |
| [e1_rl_own_games_legal](e1_rl_own_games_legal/) | e1 + RL on its own games | move scoring | 1619 (1592–1648) | 189 | 255 | 1256 | 93.3% | 1.07 |
| [e1_rl_own_games_greedy](e1_rl_own_games_greedy/) | e1 + RL on its own games | greedy | 1571 (1542–1598) | 134 | 294 | 1272 | 93.1% | 1.10 |
| [e4_mate_rl_legal](e4_mate_rl_legal/) | e4 + mate-aware RL | move scoring | 1962 (1930–1996) | 482 | 211 | 1007 | 94.0% | 0.77 |
| [e4_mate_rl_legalnodraw](e4_mate_rl_legalnodraw/) | e4 + mate-aware RL | move scoring + draw avoidance | 2000 (1972–2030) | 570 | 98 | 1032 | 94.2% | 0.63 |
| [e4_mate_rl_greedy](e4_mate_rl_greedy/) | e4 + mate-aware RL | greedy | 1945 (1914–1977) | 472 | 203 | 1025 | 94.0% | 0.74 |
| [e4_mate_rl_round2_legalnodraw](e4_mate_rl_round2_legalnodraw/) | e4 + mate-aware RL + round 2 | move scoring + draw avoidance | 1989 (1958–2021) | 554 | 111 | 1035 | 94.1% | 0.56 |
| [e1_web_text_legal](e1_web_text_legal/) | e1 + web text | move scoring | 1402 (1372–1432) | 91 | 159 | 1450 | 92.7% | 1.27 |
| [e1_web_text_legalnodraw](e1_web_text_legalnodraw/) | e1 + web text | move scoring + draw avoidance | 1474 (1446–1505) | 160 | 110 | 1430 | 93.2% | 1.09 |
| [e1_web_text_greedy](e1_web_text_greedy/) | e1 + web text | greedy | 1332 (1301–1358) | 52 | 161 | 1487 | 92.1% | 1.36 |
| [base_pgn_legal](base_pgn_legal/) | Untrained 270M, continuing a PGN record | move scoring | — | 0 | 0 | 1700 | 89.1% | 1.39 |
| [base_pgn_greedy](base_pgn_greedy/) | Untrained 270M, continuing a PGN record | greedy | — | 0 | 0 | 1700 | 87.9% | 2.06 |
| [instruct_pgn_legal](instruct_pgn_legal/) | Untrained 270M instruct, continuing a PGN record | move scoring | — | 0 | 0 | 1700 | 88.0% | 1.42 |
| [instruct_pgn_greedy](instruct_pgn_greedy/) | Untrained 270M instruct, continuing a PGN record | greedy | — | 0 | 1 | 1699 | 87.6% | 2.03 |
| [instruct_chat_legal](instruct_chat_legal/) | Untrained 270M instruct, chat prompt | move scoring | — | 0 | 0 | 1700 | 87.4% | 2.49 |
| [instruct_chat_greedy](instruct_chat_greedy/) | Untrained 270M instruct, chat prompt | greedy | — | 0 | 0 | 1700 | 87.6% | 2.35 |

Two games of `e4_legalnodraw` are not scored: the benchmark excludes games that Stockfish loses on time or that reach the
ply limit.

Elo is left out for the untrained models: with at most half a point in 1,700 games it cannot be estimated meaningfully.
