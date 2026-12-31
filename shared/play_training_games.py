"""Engine pool, openings and game bookkeeping for playing models against Stockfish, used by
gemma3_270m/play_games_e1.py and the RL pool builders.
"""
import hashlib
import queue
import random
from concurrent.futures import ThreadPoolExecutor
import chess
import chess.engine
import chess.pgn
from prepare_rl_pool import ENGINE_TIMEOUT


MODEL_NAME = "Gemma 3 270M"


class EnginePool:
    """Single-threaded Stockfish processes shared by a thread pool."""

    def __init__(self, path, size, hash_mb):
        self.idle = queue.Queue()
        self.engines = []
        for _ in range(size):
            engine = chess.engine.SimpleEngine.popen_uci(path, timeout=ENGINE_TIMEOUT)
            engine.configure({"Threads": 1, "Hash": hash_mb})
            self.engines.append(engine)
            self.idle.put(engine)
        self.executor = ThreadPoolExecutor(size)

    def _run(self, function, *args):
        engine = self.idle.get()
        try:
            return function(engine, *args)
        finally:
            self.idle.put(engine)

    def map(self, function, *iterables):
        return list(self.executor.map(lambda *args: self._run(function, *args), *iterables))

    def close(self):
        self.executor.shutdown()
        for engine in self.engines:
            engine.quit()


def make_opening(engine, rng, excluded, nodes, min_plies, max_plies):
    for _ in range(100):
        board = chess.Board()
        for _ in range(rng.randint(min_plies, max_plies)):
            lines = engine.analyse(board, chess.engine.Limit(nodes=nodes),
                                   multipv=min(5, board.legal_moves.count()),
                                   options={"UCI_LimitStrength": False})
            lines = lines if isinstance(lines, list) else [lines]
            board.push(rng.choice([line["pv"][0] for line in lines if line.get("pv")]))
            if board.is_game_over(claim_draw=True):
                break
        if not board.is_game_over(claim_draw=True) and board.epd() not in excluded:
            return board
    raise RuntimeError("could not find an opening outside the benchmark positions")


def stockfish_move(engine, board, nodes, elo):
    return engine.play(board, chess.engine.Limit(nodes=nodes),
                       options={"UCI_LimitStrength": True, "UCI_Elo": elo}).move


class Game:
    def __init__(self, game_id, model_white, elo, opening):
        self.id, self.elo, self.board = game_id, elo, opening
        self.model_color = chess.WHITE if model_white else chess.BLACK
        self.opening_plies = len(opening.move_stack)

    def model_to_move(self):
        return self.board.turn == self.model_color

    def finished(self, max_plies):
        return self.board.is_game_over(claim_draw=True) or self.board.ply() >= max_plies

    def termination(self):
        outcome = self.board.outcome(claim_draw=True)
        return outcome.termination.name if outcome else "PLY_CAP"

    def pgn(self, seed):
        game = chess.pgn.Game.from_board(self.board)
        outcome = self.board.outcome(claim_draw=True)
        game.headers["Event"] = "Gemma training game vs Stockfish"
        game.headers["White"] = MODEL_NAME if self.model_color == chess.WHITE else f"Stockfish UCI_Elo {self.elo}"
        game.headers["Black"] = MODEL_NAME if self.model_color == chess.BLACK else f"Stockfish UCI_Elo {self.elo}"
        game.headers["Result"] = outcome.result() if outcome else "*"
        game.headers["TrainingGame"] = str(self.id)
        game.headers["TrainingSeed"] = str(seed)
        game.headers["OpponentElo"] = str(self.elo)
        game.headers["OpeningPly"] = str(self.opening_plies)
        game.headers["Termination"] = self.termination()
        return str(game) + "\n\n"


def game_rng(seed, game_id):
    digest = hashlib.sha256(f"{seed}|training-game|{game_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def finished_ids(path):
    """Ids of complete games in games.pgn, dropping a game cut off by a killed job."""
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n\n"):
        text = text[:text.rfind("\n\n[Event ") + 2] if "\n\n[Event " in text else ""
        path.write_text(text, encoding="utf-8")
    ids = set()
    with path.open(encoding="utf-8") as handle:
        while (game := chess.pgn.read_game(handle)) is not None:
            ids.add(int(game.headers["TrainingGame"]))
    return ids
