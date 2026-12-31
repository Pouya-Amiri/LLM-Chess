"""The normalized 86-character FEN used in every prompt, split key and duplicate check."""
import re

FORMAT_VERSION = "gemma3-fen-uci-v1"
NORMALIZED_FEN_LENGTH = 86


def normalize_fen(fen):
    """Match prepare_data.normalize_fens exactly for one FEN."""
    parts = fen.split(" ")
    if len(parts) != 6:
        raise ValueError(f"Expected 6-field FEN, got: {fen!r}")
    board, turn, castling, ep, halfmove, fullmove = parts
    expanded = re.sub(r"\d", lambda match: "." * int(match.group(0)), board).replace("/", "")
    fixed_castling = "".join(symbol if symbol in castling else "-" for symbol in "KQkq")
    fixed_ep = "--" if ep == "-" else ep
    normalized = f"{expanded}|{turn}|{fixed_castling}|{fixed_ep}|{halfmove.zfill(5)}|{fullmove.zfill(5)}"
    if len(normalized) != NORMALIZED_FEN_LENGTH:
        raise ValueError(f"Normalized FEN must be {NORMALIZED_FEN_LENGTH} characters, "
                         f"got {len(normalized)} from {fen!r}")
    return normalized
