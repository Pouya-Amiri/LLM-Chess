"""Reward for RL round 2 (rl_train_r2.py): mate_reward.py for Stockfish-labelled positions, plus exact tablebase
rewards for every position with <= 5 pieces.

Stockfish-labelled rows ("label" != "syzygy"): mate_reward.rewards, unchanged (classes mate / won / other).

Tablebase rows ("label" == "syzygy", built by build_pool_r2.tablebase_moves): every move carries "tb": [wdl, d]
from the MOVER's point of view (wdl 2 win, 0 draw, -2 loss; the 50-move "cursed win" / "blessed loss" (+-1) and wins
the fifty-move counter would cut off count as draws, because the benchmark applies the fifty-move rule), and d the
plies from the root to the next zeroing event under perfect play: 0 for a mate, 1 for a capture or pawn move that
keeps the win, |DTZ after| + 1 otherwise (Stockfish's tablebase root ranking). Class "tb":
  best result WIN:  winning moves r = clip(1 - step * (d - d_min) / 2, 0.4, 1) (step per move, d in plies);
                    step 0.15 without pawns on the board (there DTZ ~ distance to mate or to the next capture, so
                    this is r1's shortest-mate pressure), 0.05 with pawns (DTZ counts to the next pawn move or capture,
                    a progress measure, not a mate distance). Drawing or losing moves: -1.
  best result DRAW: drawing moves 1, losing moves -1.
  best result LOSS: every move 1 (nothing to learn against perfect defence; the KL target stays the prior).
"""
import mate_reward as MR

WIN, DRAW, LOSS = 1, 0, -1
STEP_NO_PAWNS, STEP_PAWNS, FLOOR = 0.15, 0.05, 0.4


def result(wdl):
    return WIN if wdl == 2 else LOSS if wdl == -2 else DRAW


def tb_rewards(tb, order, pawns):
    """tb: {uci: [wdl, dtz]} from the mover's view after the move; returns rewards in `order`."""
    res = {u: result(tb[u][0]) for u in order}
    best = max(res.values())
    if best == LOSS:
        return [1.0] * len(order)
    if best == DRAW:
        return [1.0 if res[u] == DRAW else -1.0 for u in order]
    step = STEP_PAWNS if pawns else STEP_NO_PAWNS
    d_min = min(tb[u][1] for u in order if res[u] == WIN)
    return [min(1.0, max(FLOOR, 1.0 - step * (tb[u][1] - d_min) / 2)) if res[u] == WIN else -1.0 for u in order]


def rewards(row, order, wdl_weight=0.5):
    """(rewards in `order`, class) for one pool row."""
    if row.get("label") == "syzygy":
        pawns = "p" in row["fen"].split()[0].lower()
        return tb_rewards(row["tb"], order, pawns), "tb"
    return MR.rewards(row["moves"], order, wdl_weight)


def selftest():
    tb = {"a": [2, 0], "b": [2, 6], "c": [2, 18], "d": [0, 0], "e": [-2, 5], "f": [1, 40]}
    r = tb_rewards(tb, list("abcdef"), pawns=False)
    assert r[0] == 1.0 and abs(r[1] - 0.55) < 1e-9 and r[2] == 0.4 and r[3:] == [-1.0, -1.0, -1.0], r
    r = tb_rewards(tb, list("abc"), pawns=True)
    assert r[0] == 1.0 and abs(r[1] - 0.85) < 1e-9 and abs(r[2] - 0.55) < 1e-9, r
    r = tb_rewards({"a": [0, 0], "b": [-2, 3], "c": [-1, 7]}, list("abc"), pawns=True)
    assert r == [1.0, -1.0, 1.0], r  # a blessed loss is a draw under the fifty-move rule
    assert tb_rewards({"a": [-2, 3], "b": [-2, 9]}, list("ab"), pawns=False) == [1.0, 1.0]
    row = {"fen": "8/8/8/8/8/8/8/8 w - - 0 1", "moves": {"a": [0.6, 80], "b": [0.2, -400]}, "best_move": "a"}
    assert rewards(row, ["a", "b"])[1] == "other" and rewards(row, ["a", "b"])[0] == MR.rewards(row["moves"], ["a", "b"])[0]
    return True


if __name__ == "__main__":
    print("reward_r2 selftest:", selftest())
