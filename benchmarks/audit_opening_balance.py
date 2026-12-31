#!/usr/bin/env python3
"""Evaluate every frozen opening position with a fixed Stockfish budget."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import chess
import chess.engine


def load_openings(path: Path):
    openings = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        fields = raw_line.split("\t")
        if len(fields) != 3:
            raise ValueError(
                f"{path}:{line_number}: expected three tab-separated fields"
            )
        opening_id, name, moves_text = (
            field.strip() for field in fields
        )
        board = chess.Board()
        for ply, move_uci in enumerate(moves_text.split(), start=1):
            move = chess.Move.from_uci(move_uci)
            if move not in board.legal_moves:
                raise ValueError(
                    f"{path}:{line_number}: illegal {move_uci} at ply {ply}"
                )
            board.push(move)
        openings.append((opening_id, name, board))
    if not openings:
        raise ValueError(f"No openings found in {path}")
    return openings


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main():
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--opening-suite",
        type=Path,
        default=project_dir / "benchmarks/openings_v1.tsv",
    )
    parser.add_argument(
        "--stockfish-path",
        type=Path,
        default=project_dir / "Stockfish/src/stockfish",
    )
    parser.add_argument("--nodes", type=int, default=5_000_000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--hash-mb", type=int, default=512)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=project_dir / "benchmarks/openings_v1_balance.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=project_dir / "benchmarks/openings_v1_balance.md",
    )
    args = parser.parse_args()

    if args.nodes <= 0 or args.threads <= 0 or args.hash_mb <= 0:
        parser.error("nodes, threads, and hash must all be positive")

    suite_path = args.opening_suite.resolve()
    engine_path = args.stockfish_path.resolve()
    if not suite_path.is_file():
        parser.error(f"Missing opening suite: {suite_path}")
    if not engine_path.is_file() or not os.access(engine_path, os.X_OK):
        parser.error(f"Missing/non-executable Stockfish: {engine_path}")

    openings = load_openings(suite_path)
    suite_hash = hashlib.sha256(suite_path.read_bytes()).hexdigest()
    engine_hash = hashlib.sha256(engine_path.read_bytes()).hexdigest()
    results = []

    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=30)
    try:
        options = {}
        if "Threads" in engine.options:
            options["Threads"] = args.threads
        if "Hash" in engine.options:
            options["Hash"] = args.hash_mb
        if "UCI_ShowWDL" in engine.options:
            options["UCI_ShowWDL"] = True
        engine.configure(options)

        for index, (opening_id, name, board) in enumerate(openings, start=1):
            info = engine.analyse(
                board,
                chess.engine.Limit(nodes=args.nodes),
                game=object(),
            )
            score = info["score"].pov(chess.WHITE)
            mate = score.mate() if score.is_mate() else None
            cp = None if mate is not None else score.score()

            if mate is not None:
                flag = "MATE"
                score_text = f"M{mate:+d}"
            elif abs(cp) > 120:
                flag = ">120cp"
                score_text = f"{cp:+d}"
            elif abs(cp) > 80:
                flag = ">80cp"
                score_text = f"{cp:+d}"
            else:
                flag = "OK"
                score_text = f"{cp:+d}"

            pv_board = board.copy()
            pv_san = []
            for move in info.get("pv", [])[:10]:
                if move not in pv_board.legal_moves:
                    break
                pv_san.append(pv_board.san(move))
                pv_board.push(move)

            wdl = info.get("wdl")
            wdl_white = None
            if wdl is not None:
                white_wdl = wdl.pov(chess.WHITE)
                wdl_white = {
                    "wins": white_wdl.wins,
                    "draws": white_wdl.draws,
                    "losses": white_wdl.losses,
                }

            result = {
                "id": opening_id,
                "name": name,
                "fen": board.fen(),
                "score_cp_white": cp,
                "mate_white": mate,
                "flag": flag,
                "depth": info.get("depth"),
                "seldepth": info.get("seldepth"),
                "nodes": info.get("nodes"),
                "nps": info.get("nps"),
                "wdl_white_per_1000": wdl_white,
                "pv_san": " ".join(pv_san),
            }
            results.append(result)
            print(
                f"{index:02d}/40 {opening_id} {score_text:>6s} "
                f"{flag:>6s} depth={result['depth']} {name}",
                flush=True,
            )
    finally:
        engine.quit()

    flagged_80 = sum(
        result["mate_white"] is not None
        or abs(result["score_cp_white"]) > 80
        for result in results
    )
    flagged_120 = sum(
        result["mate_white"] is not None
        or abs(result["score_cp_white"]) > 120
        for result in results
    )
    mates = sum(result["mate_white"] is not None for result in results)

    payload = {
        "score_perspective": "White",
        "suite_path": str(suite_path),
        "suite_sha256": suite_hash,
        "stockfish_path": str(engine_path),
        "stockfish_sha256": engine_hash,
        "analysis": {
            "nodes_per_position": args.nodes,
            "threads": args.threads,
            "hash_mb": args.hash_mb,
            "positions": len(results),
        },
        "counts": {
            "absolute_score_over_80cp_or_mate": flagged_80,
            "absolute_score_over_120cp_or_mate": flagged_120,
            "mate_scores": mates,
        },
        "results": results,
    }
    atomic_write(
        args.json_output.resolve(),
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
    )

    lines = [
        "# Frozen opening-suite balance audit",
        "",
        f"Scores are from White's perspective. Fixed budget: "
        f"{args.nodes:,} nodes/position, {args.threads} thread(s), "
        f"{args.hash_mb} MiB hash.",
        "",
        f"Suite SHA-256: `{suite_hash}`",
        "",
        "| ID | Opening | Eval (cp) | Flag | Depth | SelDepth | PV |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for result in results:
        score_text = (
            f"M{result['mate_white']:+d}"
            if result["mate_white"] is not None
            else f"{result['score_cp_white']:+d}"
        )
        lines.append(
            f"| {result['id']} | {result['name']} | {score_text} | "
            f"{result['flag']} | {result['depth']} | "
            f"{result['seldepth']} | {result['pv_san']} |"
        )
    lines.extend(
        [
            "",
            f"- `|eval| > 80 cp` or mate: **{flagged_80}/{len(results)}**",
            f"- `|eval| > 120 cp` or mate: **{flagged_120}/{len(results)}**",
            f"- Mate scores: **{mates}/{len(results)}**",
            "",
        ]
    )
    atomic_write(args.markdown_output.resolve(), "\n".join(lines))
    print(f"Wrote {args.json_output.resolve()}")
    print(f"Wrote {args.markdown_output.resolve()}")


if __name__ == "__main__":
    main()
