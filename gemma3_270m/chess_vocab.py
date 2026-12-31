"""Custom chess vocabulary for experiment 4, and the ChessBench move table.

Vocabulary (fixed order; ids are positions in ``ChessVocab.tokens``):

    <pad> <eos> <bos> <unk>          ids 0-3, the same ids as in Gemma's tokenizer
    <fen> <k> <moves> <best_move> <next_fen>
    every character of the 86-char normalized FEN, one token each
    the 1,968 UCI moves of the ChessBench action space (Ruoss et al., 2024), one token each
    <ctrl0> ... <ctrl63>             value buckets (unused by experiment 4's format)

Experiment 4's example (no newlines; the markers delimit fields):

    <bos> <fen> c1 c2 ... c86 <best_move> MOVE <eos>

The loss starts at <best_move>, as in experiment 1, whose loss starts at its
"<best_move>" marker.
"""
import json
from pathlib import Path

import chess

SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>"]
MARKERS = ["<fen>", "<k>", "<moves>", "<best_move>", "<next_fen>"]
# Board pieces/empties, separators, side to move, castling, en-passant squares, counters.
FEN_CHARS = sorted(set(".pnbrqkPNBRQK" + "|" + "wb" + "KQkq-" + "abcdefgh36" + "0123456789"))
BUCKETS = [f"<ctrl{i}>" for i in range(64)]
NORMALIZED_FEN_LENGTH = 86


def chessbench_moves():
    """All 1,968 UCI moves in ChessBench action order.

    Same algorithm as searchless_chess/src/utils.py::_compute_all_possible_actions
    (queen + knight moves from every square, then promotions); selftest_cpu.py checks
    that both give the identical list.
    """
    moves = []
    board = chess.BaseBoard.empty()
    for square in range(64):
        targets = []
        board.set_piece_at(square, chess.Piece.from_symbol("Q"))
        targets += board.attacks(square)
        board.set_piece_at(square, chess.Piece.from_symbol("N"))
        targets += board.attacks(square)
        board.remove_piece_at(square)
        moves += [chess.square_name(square) + chess.square_name(t) for t in targets]
    files = "abcdefgh"
    for rank, next_rank in (("2", "1"), ("7", "8")):
        for index, file in enumerate(files):
            moves += [f"{file}{rank}{file}{next_rank}{p}" for p in "qrbn"]
            if file > "a":
                moves += [f"{file}{rank}{files[index - 1]}{next_rank}{p}" for p in "qrbn"]
            if file < "h":
                moves += [f"{file}{rank}{files[index + 1]}{next_rank}{p}" for p in "qrbn"]
    assert len(moves) == len(set(moves)) == 1968
    return moves


MOVES = chessbench_moves()


class ChessVocab:
    pad_id, eos_id, bos_id, unk_id = 0, 1, 2, 3

    def __init__(self):
        self.tokens = SPECIALS + MARKERS + FEN_CHARS + MOVES + BUCKETS
        self.id = {token: index for index, token in enumerate(self.tokens)}
        if len(self.id) != len(self.tokens):
            raise RuntimeError("vocabulary has duplicate entries")

    def __len__(self):
        return len(self.tokens)

    def encode_fen_move(self, normalized_fen, move):
        """Experiment-4 example: (token ids, context length, move start, move end)."""
        if len(normalized_fen) != NORMALIZED_FEN_LENGTH:
            raise ValueError(f"normalized FEN must have {NORMALIZED_FEN_LENGTH} characters")
        ids = [self.bos_id, self.id["<fen>"]] + [self.id[c] for c in normalized_fen]
        context = len(ids)                     # loss starts at <best_move>
        ids += [self.id["<best_move>"], self.id[move], self.eos_id]
        return ids, context, context + 1, context + 2

    def prompt(self, normalized_fen):
        """Inference prompt: everything before the move token."""
        ids, _, start, _ = self.encode_fen_move(normalized_fen, MOVES[0])
        return ids[:start]

    def move_ids(self):
        return [self.id[m] for m in MOVES]

    def decode(self, ids):
        return " ".join(self.tokens[i] for i in ids)

    def save(self, path):
        Path(path).write_text(json.dumps({"tokens": self.tokens, "pad_id": self.pad_id, "eos_id": self.eos_id,
                                          "bos_id": self.bos_id, "unk_id": self.unk_id}, indent=0) + "\n")
