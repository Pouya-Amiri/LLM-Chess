"""Benchmark core shared by gemma3_270m/bench.py and the game-playing scripts: frozen opening suite,
paired game schedule and seeds, calibrated Stockfish opponent, game-end rules (v2 adjudication)
and the joint Elo estimate.
"""
import hashlib
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import chess
import chess.engine
import chess.pgn


ADJUDICATION = "auto+occurred-threefold+fifty-v2"


def game_outcome(board: chess.Board) -> Optional[chess.Outcome]:
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        return outcome
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if board.is_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return None


@dataclass(frozen=True)
class OpponentSpec:
    mode: str          # "weak_nodes" or "elo"
    value: int         # node budget or UCI_Elo

    @property
    def label(self) -> str:
        if self.mode == "weak_nodes":
            return f"Stockfish weak (Skill 0, {self.value} nodes/move)"
        return f"Stockfish UCI_Elo {self.value}"

    @property
    def slug(self) -> str:
        if self.mode == "weak_nodes":
            return f"weak_skill0_nodes{self.value}"
        return f"elo_{self.value}"


@dataclass(frozen=True)
class OpeningSpec:
    opening_id: str
    name: str
    moves: Tuple[str, ...]


@dataclass(frozen=True)
class GameCase:
    case_id: str
    gemma_is_white: bool
    opening: Optional[OpeningSpec]


def load_opening_suite(path: Path) -> Tuple[list[OpeningSpec], str]:
    """Load and strictly validate a frozen TSV opening suite."""
    raw = path.read_bytes()
    suite_hash = hashlib.sha256(raw).hexdigest()
    openings = []
    seen_ids = set()
    seen_positions = set()

    for line_number, raw_line in enumerate(
        raw.decode("utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        fields = raw_line.split("\t")
        if len(fields) != 3:
            raise ValueError(
                f"{path}:{line_number}: expected 3 tab-separated fields"
            )

        opening_id, name, moves_text = (
            field.strip() for field in fields
        )
        moves = tuple(moves_text.split())

        if not opening_id or not name or not moves:
            raise ValueError(
                f"{path}:{line_number}: empty id, name, or move list"
            )
        if opening_id in seen_ids:
            raise ValueError(
                f"{path}:{line_number}: duplicate id {opening_id!r}"
            )
        if len(moves) % 2:
            raise ValueError(
                f"{path}:{line_number}: opening must end after Black's move"
            )

        board = chess.Board()
        for ply, move_uci in enumerate(moves, start=1):
            try:
                move = chess.Move.from_uci(move_uci)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid UCI move "
                    f"{move_uci!r} at ply {ply}"
                ) from exc
            if move not in board.legal_moves:
                raise ValueError(
                    f"{path}:{line_number}: illegal move {move_uci!r} "
                    f"at ply {ply} in {board.fen()}"
                )
            board.push(move)

        if game_outcome(board) is not None:
            raise ValueError(
                f"{path}:{line_number}: opening is already game over"
            )

        position_key = board.epd()
        if position_key in seen_positions:
            raise ValueError(
                f"{path}:{line_number}: duplicate final position"
            )

        seen_ids.add(opening_id)
        seen_positions.add(position_key)
        openings.append(OpeningSpec(opening_id, name, moves))

    if not openings:
        raise ValueError(f"Opening suite is empty: {path}")

    return openings, suite_hash


def build_game_schedule(
    normal_games: int,
    paired_games: int,
    openings: list[OpeningSpec],
) -> list[GameCase]:
    """Build a color-balanced, stable schedule shared by every opponent."""
    if normal_games < 0 or paired_games < 0:
        raise ValueError("game counts must be non-negative")
    if normal_games % 2:
        raise ValueError("--normal-games must be even")
    if paired_games % 2:
        raise ValueError("--paired-games must be even")

    required_openings = paired_games // 2
    if required_openings > len(openings):
        raise ValueError(
            f"--paired-games={paired_games} needs {required_openings} "
            f"openings, but the suite has only {len(openings)}"
        )

    schedule = [
        GameCase(
            case_id=f"startpos-{index + 1:02d}",
            gemma_is_white=(index % 2 == 0),
            opening=None,
        )
        for index in range(normal_games)
    ]

    for opening in openings[:required_openings]:
        schedule.extend(
            [
                GameCase(
                    case_id=f"{opening.opening_id}-white",
                    gemma_is_white=True,
                    opening=opening,
                ),
                GameCase(
                    case_id=f"{opening.opening_id}-black",
                    gemma_is_white=False,
                    opening=opening,
                ),
            ]
        )

    if not schedule:
        raise ValueError("at least one game must be requested")

    white_games = sum(case.gemma_is_white for case in schedule)
    if white_games * 2 != len(schedule):
        raise ValueError("schedule is not color-balanced")

    return schedule


def seed_game(base_seed: int, spec: OpponentSpec, case: GameCase) -> int:
    """Reset sampling/fallback RNGs so each frozen case is independent."""
    import torch

    material = (
        f"{base_seed}|{spec.mode}|{spec.value}|{case.case_id}"
    ).encode("utf-8")
    game_seed = int.from_bytes(
        hashlib.sha256(material).digest()[:8],
        "big",
    ) % (2**31)
    random.seed(game_seed)
    torch.manual_seed(game_seed)
    torch.cuda.manual_seed_all(game_seed)
    return game_seed


def create_stockfish(
    sf_path: str,
    spec: OpponentSpec,
    threads: int = 1,
    hash_mb: int = 64,
) -> chess.engine.SimpleEngine:
    if not os.path.exists(sf_path):
        raise FileNotFoundError(f"Stockfish binary not found at '{sf_path}'")

    engine = chess.engine.SimpleEngine.popen_uci(sf_path)

    options = {}

    if "Threads" in engine.options:
        options["Threads"] = threads

    if "Hash" in engine.options:
        options["Hash"] = hash_mb

    if spec.mode == "elo":
        if (
            "UCI_Elo" not in engine.options
            or "UCI_LimitStrength" not in engine.options
        ):
            engine.quit()
            raise RuntimeError(
                "This Stockfish build does not expose "
                "UCI_Elo/UCI_LimitStrength"
            )

        elo_option = engine.options["UCI_Elo"]
        min_elo = int(elo_option.min)
        max_elo = int(elo_option.max)

        if not min_elo <= spec.value <= max_elo:
            engine.quit()
            raise ValueError(
                f"Requested Stockfish Elo {spec.value}, "
                f"but this build supports {min_elo}..{max_elo}."
            )

        options["UCI_LimitStrength"] = True
        options["UCI_Elo"] = spec.value

    elif spec.mode == "weak_nodes":
        if "Skill Level" not in engine.options:
            engine.quit()
            raise RuntimeError(
                "This Stockfish build does not expose Skill Level"
            )

        if "UCI_LimitStrength" in engine.options:
            options["UCI_LimitStrength"] = False

        options["Skill Level"] = 0

    else:
        engine.quit()
        raise ValueError(f"Unknown opponent mode: {spec.mode}")

    engine.configure(options)
    return engine


def estimate_joint_elo(results: list[Dict]) -> Tuple[float, float]:
    """
    Joint quasi-binomial MLE across calibrated UCI_Elo matches.
    Draws contribute 0.5 points.

    Returns (rating, approximate 95% CI half-width).
    """
    usable = [
        r for r in results
        if r["mode"] == "elo"
        and (r["wins"] + r["losses"] + r["draws"]) > 0
    ]

    if not usable:
        return float("nan"), float("nan")

    rating = min(r["target_value"] for r in usable) - 300.0
    c = math.log(10.0) / 400.0

    for _ in range(100):
        grad = 0.0
        hess = 0.0

        for r in usable:
            n = r["wins"] + r["losses"] + r["draws"]
            points = r["wins"] + 0.5 * r["draws"]
            opp = r["target_value"]

            p = 1.0 / (1.0 + 10.0 ** ((opp - rating) / 400.0))
            grad += c * (points - n * p)
            hess -= (c * c) * n * p * (1.0 - p)

        if abs(hess) < 1e-12:
            return float("nan"), float("nan")

        step = grad / hess
        rating -= step

        if abs(step) < 1e-7:
            break

    hess = 0.0
    for r in usable:
        n = r["wins"] + r["losses"] + r["draws"]
        opp = r["target_value"]
        p = 1.0 / (1.0 + 10.0 ** ((opp - rating) / 400.0))
        hess -= (c * c) * n * p * (1.0 - p)

    if hess >= 0:
        return rating, float("nan")

    se = math.sqrt(-1.0 / hess)
    return rating, 1.96 * se


def stockfish_limit(
    gemma_is_white: bool,
    sf_clock: float,
    increment: float,
) -> chess.engine.Limit:
    """
    Provide Stockfish with an actual game clock.

    Gemma is not clock-limited here, so its clock is represented by a
    large harmless value. Stockfish only needs a sensible opponent clock
    for normal UCI time-management context.
    """

    dummy_gemma_clock = 10_000.0

    if gemma_is_white:
        return chess.engine.Limit(
            white_clock=dummy_gemma_clock,
            black_clock=max(sf_clock, 0.001),
            white_inc=0.0,
            black_inc=increment,
        )

    return chess.engine.Limit(
        white_clock=max(sf_clock, 0.001),
        black_clock=dummy_gemma_clock,
        white_inc=increment,
        black_inc=0.0,
    )


def json_finite(value):
    """Convert non-finite floats to JSON null recursively."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_finite(item) for item in value]
    return value
