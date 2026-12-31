"""Vocabulary and format of experiment 5 (action values), built on experiment 4's chess vocabulary.

e5 example (one move of one position; loss from <value>):

    <bos> <fen> c1 ... c86 <action> MOVE <value> <ctrlN> <eos>

N = min(63, floor(64 * clip(win_prob, 0, 1))), the value bucket of data_pipeline/build_lookup.py (the 64 <ctrlN>
tokens are already in experiment 4's vocabulary, unused there). The two markers are appended after
experiment 4's 2,074 tokens, so every e4 token keeps its id; chess_vocab.py is not changed (it is
part of the benchmark's code hash).
"""
from chess_vocab import BUCKETS, NORMALIZED_FEN_LENGTH, ChessVocab

AV_MARKERS = ["<action>", "<value>"]


def value_bucket(win_prob):
    return min(63, int(64 * min(1.0, max(0.0, float(win_prob)))))


def bucket_centre(bucket):
    """Win probability at the centre of a value bucket."""
    return (bucket + 0.5) / 64


class ChessVocabAV(ChessVocab):
    def __init__(self):
        super().__init__()
        base = len(self.tokens)
        self.tokens = self.tokens + AV_MARKERS
        self.id = {token: index for index, token in enumerate(self.tokens)}
        if len(self.id) != len(self.tokens) or [self.id[m] for m in AV_MARKERS] != [base, base + 1]:
            raise RuntimeError("action-value markers must be appended after the e4 vocabulary")
        self.bucket_ids = [self.id[b] for b in BUCKETS]

    def prompt(self, normalized_fen, move):
        """Inference prompt for one move: everything before the value token."""
        if len(normalized_fen) != NORMALIZED_FEN_LENGTH:
            raise ValueError(f"normalized FEN must have {NORMALIZED_FEN_LENGTH} characters")
        return ([self.bos_id, self.id["<fen>"]] + [self.id[c] for c in normalized_fen]
                + [self.id["<action>"], self.id[move], self.id["<value>"]])

    def encode_fen_action_value(self, normalized_fen, move, bucket):
        """(token ids, context length, value start, value end); loss from <value> as e4's from <best_move>."""
        ids = self.prompt(normalized_fen, move)
        context = len(ids) - 1                       # index of <value>
        ids += [self.bucket_ids[bucket], self.eos_id]
        return ids, context, context + 1, context + 2
