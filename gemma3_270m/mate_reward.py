"""Mate-aware reward for RL on won positions (rl_train_mate.py).

Why: the RL pool stores, for every legal move, Stockfish's WDL expectation and its score in centipawns with
mate_score=10000 (a forced mate in d moves = 10000 - d; a move that mates at once = 10000). The original reward
(shared/rl_train.reward_for_move) squashes centipawns through the Lichess curve, which saturates around
+15 pawns: mate-in-1 and "+15 pawns" earn the same reward, so nothing teaches the model to finish. The SFT labels
have the same problem (in lookup bucket 0, 4.2% of positions have a best move in the
top value bucket and 73% of those tie it with other moves).

Classes, from the best move's centipawn score (side to move's view):
  MATE  best >= 9000 (a forced mate was found). Mate moves: r = clip(1 - 0.15 * (d - d_min), 0.4, 1), where d is the
        mate distance and d_min the shortest found. Moves that give up the mate: r = -0.5 while still >= +500 cp,
        otherwise -1 (this includes every drawing move: stalemate, repetition, insufficient material score 0 cp).
  WON   500 <= best < 9000. r = 1 - 2 * tanh(max(0, regret - 100) / 1000), regret = best - cp with both clamped to
        [-3000, 5000] cp: an unsaturated progress signal (a draw from +1000 gives r ~ -0.42, falling to -1 as the advantage is given away;
        +2000 -> +1200 gives r ~ -0.2),
        with a 100 cp dead zone for search noise.
  OTHER everything else: the original reward, unchanged (wdl_weight 0.5).
"""
import math

MATE_CP = 9000
WON_CP = 500
STILL_WINNING_CP = 500


def original_reward(best_score, score, best_cp, cp, wdl_weight=0.5):
    def practical(c):
        return 1.0 / (1.0 + math.exp(-0.00368208 * c))
    regret = wdl_weight * math.tanh(max(0.0, best_score - score) / 0.20) + \
        (1 - wdl_weight) * math.tanh(max(0.0, practical(best_cp) - practical(cp)) / 0.20)
    return 1.0 - 2.0 * regret


def classify(moves):
    best_cp = max(cp for _, cp in moves.values())
    if best_cp >= MATE_CP:
        return "mate"
    if best_cp >= WON_CP:
        return "won"
    return "other"


def rewards(moves, order, wdl_weight=0.5):
    """moves: {uci: [wdl_expectation, cp]}; order: list of uci. Returns (list of rewards in that order, class)."""
    kind = classify(moves)
    best_score = max(s for s, _ in moves.values())
    best_cp = max(cp for _, cp in moves.values())
    out = []
    if kind == "mate":
        d_min = min(10000 - cp for _, cp in moves.values() if cp >= MATE_CP)
        for u in order:
            cp = moves[u][1]
            if cp >= MATE_CP:
                out.append(min(1.0, max(0.4, 1.0 - 0.15 * ((10000 - cp) - d_min))))
            else:
                out.append(-0.5 if cp >= STILL_WINNING_CP else -1.0)
    elif kind == "won":
        clamp = lambda c: max(-3000, min(5000, c))  # noqa: E731
        for u in order:
            regret = max(0.0, clamp(best_cp) - clamp(moves[u][1]) - 100.0)
            out.append(1.0 - 2.0 * math.tanh(regret / 1000.0))
    else:
        for u in order:
            s, cp = moves[u]
            out.append(original_reward(best_score, s, best_cp, cp, wdl_weight))
    return out, kind


def selftest():
    """Hand-made cases; raises on any mismatch."""
    m = {"a": [1.0, 10000], "b": [1.0, 9998], "c": [1.0, 9995], "d": [0.99, 1500], "e": [0.5, 0], "f": [0.0, -900]}
    r, k = rewards(m, list("abcdef"))
    assert k == "mate" and r[0] == 1.0 and abs(r[1] - 0.7) < 1e-9 and r[2] == 0.4 and r[3] == -0.5 and r[4] == -1.0 and r[5] == -1.0, r
    m = {"a": [0.99, 2000], "b": [0.99, 1950], "c": [0.98, 1200], "d": [0.5, 0]}
    r, k = rewards(m, list("abcd"))
    assert k == "won" and r[0] == 1.0 and r[1] == 1.0 and -0.3 < r[2] < 0.0 and r[3] < -0.8, r
    m = {"a": [0.6, 80], "b": [0.55, 40], "c": [0.2, -400]}
    r, k = rewards(m, list("abc"))
    assert k == "other" and r[0] == 1.0 and r == [original_reward(0.6, s, 80, c) for s, c in m.values()], r
    return True


if __name__ == "__main__":
    print("mate_reward selftest:", selftest())
