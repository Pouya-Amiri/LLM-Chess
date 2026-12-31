#!/usr/bin/env python3
"""Build and audit the token store of experiment 5: action values (FEN + move -> value bucket).

    e5_fen_action_value   <bos> <fen> c1..c86 <action> MOVE <value> <ctrlN> <eos>     (chess_vocab_av.py)

Positions, order and train/validation split are those of experiments 1-4: the rows come from
build_data.checked_rows (the same validated lookup rows), and the audit checks the keys against the
base corpus as for e1-e4. For each position ONE move is sampled uniformly among all moves recorded
for it in buckets/by_fen (the full ChessBench action values; the lookup table keeps only the top 5):
    index = int.from_bytes(sha256(normalized_fen)[16:24], "big") % n_moves   over the sorted move list
(bytes 0-7 decide the split, 8-15 the e2 shuffle). Duplicate (FEN, move) rows keep their maximum
win probability, as the lookup build did. Its value bucket is the target.

Checks per row: the lookup's best move has the maximal win probability among the FEN's recorded moves;
the sampled move is legal and in the ChessBench action space; the encoding decodes back to the FEN, the
move and the bucket. The validation split additionally gets, per bucket, the first 8 positions with ALL
their moves and win probabilities (ranking_validation/bucket_XXXX.jsonl), to measure later whether the
model ranks the best move first.

    python gemma3_270m/build_data_e5.py --bucket N        (Slurm array build_e5.slurm)
    python gemma3_270m/build_data_e5.py --index-and-audit (after all 512 buckets)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import chess
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_data as bd  # noqa: E402
from chess_vocab_av import ChessVocabAV, value_bucket  # noqa: E402

EXPERIMENT = "e5_fen_action_value"
E5_FORMAT = "gemma3-270m-e5-action-value-v1"
BY_FEN = bd.ROOT / "buckets" / "by_fen"
OUT = bd.DATA_DIR / EXPERIMENT
RANKING_PER_BUCKET = 8


def move_tables(bucket):
    """raw FEN -> (sorted moves, their max win probabilities) for one by_fen bucket."""
    frame = (pl.read_parquet(BY_FEN / f"bucket_{bucket:04d}.parquet", columns=["fen", "move_uci", "win_prob"])
             .group_by(["fen", "move_uci"]).agg(pl.col("win_prob").max())
             .sort(["fen", "move_uci"])
             .group_by("fen", maintain_order=True).agg(pl.col("move_uci"), pl.col("win_prob")))
    return {f: (m, w) for f, m, w in zip(frame["fen"].to_list(), frame["move_uci"].to_list(),
                                         frame["win_prob"].to_list())}


def sample_index(key, n):
    return int.from_bytes(key[16:24], "big") % n


def e5_rows(bucket, limit=None):
    """Validated e1-e4 rows of one bucket, each with its sampled move, win probability and bucket."""
    rows = bd.checked_rows(bucket)
    raw = pl.read_parquet(bd.INPUT_DIR / f"bucket_{bucket:04d}.parquet", columns=["fen", "best_move"])
    if raw.height != len(rows):
        raise ValueError(f"bucket {bucket}: lookup rows and checked rows differ in number")
    tables = move_tables(bucket)
    out = []
    for i, (r, fen, best) in enumerate(zip(rows, raw["fen"].to_list(), raw["best_move"].to_list())):
        if limit is not None and len(out) >= limit:
            break
        if best != r["best"]:
            raise ValueError(f"bucket {bucket} row {i}: lookup order differs from checked rows")
        if fen not in tables:
            raise ValueError(f"bucket {bucket} row {i}: FEN missing from by_fen: {fen}")
        moves, wps = tables[fen]
        values = dict(zip(moves, wps))
        if best not in values or values[best] < max(wps):
            raise ValueError(f"bucket {bucket} row {i}: lookup best move {best} is not a max-value move")
        j = sample_index(r["key"], len(moves))
        move, wp = moves[j], float(wps[j])
        board = chess.Board(fen)
        if chess.Move.from_uci(move) not in board.legal_moves or move not in bd.MOVE_SET:
            raise ValueError(f"bucket {bucket} row {i}: sampled move {move} is illegal or outside the action space")
        keep_all = r["split"] == "validation"  # only the ranking set needs every move (memory)
        out.append({**r, "raw_fen": fen, "move": move, "win_prob": wp, "bucket": value_bucket(wp),
                    "n_moves": len(moves), "index": j,
                    "all_moves": moves if keep_all else None, "all_wps": wps if keep_all else None})
    return out


def encode(rows, vocab):
    encoded = []
    for r in rows:
        ids, context, start, end = vocab.encode_fen_action_value(r["fen"], r["move"], r["bucket"])
        text = vocab.decode(ids).split()
        if ("".join(text[2:2 + 86]) != r["fen"] or text[89] != r["move"] or text[91] != f"<ctrl{r['bucket']}>"
                or text[88] != "<action>" or text[90] != "<value>" or len(ids) != 93):
            raise ValueError(f"encoding does not decode back for {r['fen']}")
        encoded.append((ids, context, start, end))
    return encoded


def build_bucket(bucket):
    manifest = OUT / "manifests" / f"bucket_{bucket:04d}.json"
    if manifest.exists():
        print(f"bucket {bucket:04d}: complete, skipping", flush=True)
        return
    started = time.monotonic()
    vocab = ChessVocabAV()
    rows = e5_rows(bucket)
    stats = {}
    for split in ("train", "validation"):
        split_rows = [r for r in rows if r["split"] == split]
        stats[split] = bd.write_split(EXPERIMENT, bucket, split, split_rows, encode(split_rows, vocab))
        if split == "validation":
            ranking = OUT / "ranking_validation" / f"bucket_{bucket:04d}.jsonl"
            ranking.parent.mkdir(parents=True, exist_ok=True)
            ranking.write_text("".join(json.dumps({"fen": r["fen"], "raw_fen": r["raw_fen"], "best": r["best"],
                                                   "moves": r["all_moves"], "win_probs": r["all_wps"]}) + "\n"
                                       for r in split_rows[:RANKING_PER_BUCKET]))
    source = bd.INPUT_DIR / f"bucket_{bucket:04d}.parquet"
    by_fen = BY_FEN / f"bucket_{bucket:04d}.parquet"
    histogram = np.bincount([r["bucket"] for r in rows], minlength=64).tolist()
    bd.atomic_json(manifest, {"format_version": bd.FORMAT_VERSION, "e5_format": E5_FORMAT, "experiment": EXPERIMENT,
                              "bucket": bucket, "source": str(source), "source_size": source.stat().st_size,
                              "source_mtime_ns": source.stat().st_mtime_ns, "by_fen": str(by_fen),
                              "by_fen_size": by_fen.stat().st_size, "rows": len(rows), "splits": stats,
                              "mean_moves_per_position": float(np.mean([r["n_moves"] for r in rows])),
                              "value_bucket_histogram": histogram})
    print(json.dumps({"bucket": bucket, "rows": len(rows), "elapsed_seconds": round(time.monotonic() - started, 1)}),
          flush=True)


def index_and_audit():
    bd.build_index(EXPERIMENT)
    bd.audit(EXPERIMENT)  # also checks keys and order against the base corpus (= e1-e4 positions)
    vocab = ChessVocabAV()
    for split in ("train", "validation"):
        directory = OUT / f"{split}_tokens"
        item = json.loads((directory / "index.json").read_text())["buckets"][0]
        a = {p: np.load(directory / item[f"{p}_file"], mmap_mode="r") for p in bd.PARTS}
        for row in range(2):
            ids = a["tokens"][int(a["offsets"][row]):int(a["offsets"][row + 1])].tolist()
            print(f"--- {EXPERIMENT} {split} row {row}: {len(ids)} tokens, loss from {int(a['ctx_lens'][row])}, "
                  f"value token {int(a['move_start'][row])}:{int(a['move_end'][row])}")
            print(vocab.decode(ids))
    vocab.save(bd.DATA_DIR / "chess_vocab_av.json")
    bd.atomic_json(OUT / "format.json", {
        "experiment": EXPERIMENT, "e5_format": E5_FORMAT, "store_format_version": bd.FORMAT_VERSION,
        "sequence": "<bos> <fen> 86 FEN chars <action> MOVE <value> <ctrlN> <eos>; loss from <value>",
        "value_bucket": "N = min(63, floor(64 * clip(win_prob, 0, 1)))",
        "move_sampling": "one move per position, uniform over the FEN's recorded moves (by_fen, deduplicated "
                         "by max win_prob, sorted): index = int(sha256[16:24], big-endian) mod n",
        "positions": "identical keys and order to experiments 1-4 (audit)", "vocabulary": "chess_vocab_av.json",
        "vocabulary_size": len(vocab)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bucket", type=int)
    group.add_argument("--index-and-audit", action="store_true")
    args = parser.parse_args()
    if args.bucket is not None:
        build_bucket(args.bucket)
    else:
        index_and_audit()


if __name__ == "__main__":
    main()
