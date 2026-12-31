#!/usr/bin/env python3
"""Stockfish benchmark for the Gemma 3 270M experiments (protocol gemma3-270m-bench-v3).

    python gemma3_270m/bench.py --experiment e1_fen_move --decoding legal --out DIR

Opponent and schedule (unchanged from the frozen v1/v2 protocol, reused from bench_eval.py):
Stockfish dev-20260208 with UCI_LimitStrength at UCI_Elo 1320 ... 3190 (17 levels), 1 thread,
64 MB hash, real 120 s + 1 s clock; per level 100 games = 20 from the start position
(alternating colours) + the 40 frozen openings of benchmarks/openings_v1.tsv with each colour;
one seed per (level, case). All levels run in parallel worker processes (one Stockfish each).

Fairness and correctness rules:
* Game end only by the rules (bench_eval.game_outcome, "v2"): checkmate, stalemate,
  insufficient material, 75-move rule, fivefold repetition, and a threefold repetition or
  fifty-move count that has *actually occurred*. A draw is never declared because a repetition
  merely *could* be claimed (the v1 artifact). Every game records its termination.
* A Stockfish time forfeit or reaching the 600-ply safety cap is an infrastructure outcome:
  the game is excluded from the score and reported, never counted as a win or draw.
* Stockfish strength is verified: with UCI_Elo, Stockfish picks its move from a MultiPV-4 search
  at depth 1 + int(skill level) (src/search.h, Skill). The search depth of every Stockfish move
  is recorded; moves that stopped short of that depth (other than forced moves) are counted and
  reported, so CPU contention cannot silently weaken the opponent.
* The model sees exactly its training format: the prompt is rebuilt from python-chess's FEN
  with the training normalization, and on every move each legal move's completion tokens are
  asserted to reproduce the training tokenization (prompt + completion == tokenized training text).
* "legal" decoding plays the legal move with the highest model probability of its complete
  completion (move tokens + the token that ends the move: <eos> for e1/e4, newline for e3),
  computed in fp32 in one batch; ties go to the alphabetically first move and are counted.
  "greedy" decoding is free generation; an output that is not a legal move is replaced by a
  random legal move and counted (no sampling retries).
* e2 (FEN + k -> its own candidate list with value buckets -> best move): the model always writes
  its own list first (greedy generation after "<moves>\n", k = min(5, number of legal moves)).
  "legal" then scores every legal move's completion "<best_move>\n" + move + <eos> conditioned on
  that self-written list; "greedy" generates the whole completion and plays the move after
  <best_move>. List diagnostics (malformed lists, illegal or missing entries, whether the move
  played is in the list and has its highest bucket) are recorded per game.
* "legalnodraw" (added 2026-10-31; not for e2) = "legal", except that when the model is ahead in material
  by >= NODRAW_MATERIAL (P=1, N=B=3, R=5, Q=9) it does not play a move after which the game would be a
  draw by the rules or a repetition would start: stalemate, insufficient material, a fifty-move count, or
  a position that already occurred in the game (2-fold; the harness draws on an occurred threefold). It
  plays the most likely remaining legal move; if every move is excluded, the most likely legal move.
  Rationale: in about half the games e1/e4 reached a won position (>= 90% win chance) they drew, 95% of
  them still winning at their last move, by repetition (75%) and stalemate (25%); the FEN carries no move
  history, so the model cannot see repetitions (error_analysis.py). Uses only the rules of chess, like the
  legal-move restriction itself. Per move it records whether the rule was active and changed the move.
* e5 (action values, added 2026-11-05): for every legal move the model reads its training prompt
  '<bos> <fen> c1..c86 <action> MOVE <value>' (chess_vocab_av.py) and predicts one of the 64 value buckets. "legal"
  plays the move with the highest expected win probability sum_b p(b) * (b + 0.5) / 64 (bucket probabilities
  renormalised over the 64 bucket tokens; ties to the alphabetically first move); "legalnodraw" applies the same
  draw rule as above. Greedy decoding is not defined for e5 (it never generates a move).
* The joint Elo is the quasi-binomial MLE of bench_eval.estimate_joint_elo, solved by bisection
  (fit_joint_elo): bench_eval's Newton iteration diverges for players well above 1320 (it gave
  NaN for e4, runs 21064896/7). Re-aggregate an existing run with --aggregate-only.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from chess_vocab import ChessVocab  # noqa: E402
from chess_vocab_av import ChessVocabAV, bucket_centre  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BE = _load("root_bench_eval", ROOT / "shared" / "bench_eval.py")  # opening suite, schedule, seeds, Stockfish, Elo, game_outcome
normalize_fen = _load("g3_fen_format", ROOT / "shared" / "fen_format.py").normalize_fen

PROTOCOL = "gemma3-270m-bench-v3"
ELOS = [1320, 1440, 1560, 1680, 1800, 1920, 2040, 2160, 2280, 2400, 2520, 2640, 2760, 2880, 3000, 3120, 3190]
EXPERIMENTS = ("e1_fen_move", "e2_fen_k_moves", "e3_fen_move_next_fen", "e4_fen_move_chess_vocab", "e5_fen_action_value",
               "e0_instruct_zeroshot", "e0_pgn_continuation", "g4_e1_fen_move")
E2 = "e2_fen_k_moves"
E5 = "e5_fen_action_value"
E0 = "e0_instruct_zeroshot"  # an untrained instruct model, prompted (no chess training)
G4E1 = "g4_e1_fen_move"  # Gemma 4 E2B trained like e1 (gemma4_e1/): e1's text, Gemma 4 tokenizer + 69 tokens
G4_MULTIMODAL = ("vision_tower", "audio_tower")  # as gemma4_e1/train.py MULTIMODAL_MODULES
E0P = "e0_pgn_continuation"  # untrained models (base or instruct) continuing a PGN game record, no chat template
E0P_HEADERS = '[Event "Rated game"]\n[White "Player A"]\n[Black "Player B"]\n[Result "*"]\n\n'
E0P_MAX_NEW_TOKENS = 10


def e0p_text(board):
    """The game so far as a PGN record ending where the next move is written: '... 3.' when White is to move,
    '... 3. Bb5' when Black is. The move is then ' ' + SAN (Gemma's tokens for it start a new word with '▁')."""
    root = board.root()
    movetext = root.variation_san(board.move_stack) if board.move_stack else ""
    if board.turn == chess.WHITE:
        movetext = (movetext + " " if movetext else "") + f"{board.fullmove_number}."
    return E0P_HEADERS + movetext
E0_MAX_NEW_TOKENS = 64  # the model opens with a polite sentence ("Okay, I understand. I will play as White..."):
                        # 12 tokens (gate 22158169) never reached a move
E0_FREE_MOVE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?")


def e0_user_text(board):
    """The zero-shot prompt: side to move, the game so far as PGN movetext, the FEN, the legal moves (UCI)."""
    side = "White" if board.turn == chess.WHITE else "Black"
    root = board.root()
    history = root.variation_san(board.move_stack) if board.move_stack else "(no moves yet)"
    legal = " ".join(sorted(m.uci() for m in board.legal_moves))
    return (f"You are playing chess as {side}. It is your move.\n"
            f"Game so far (PGN): {history}\n"
            f"Current position (FEN): {board.fen()}\n"
            f"Legal moves (UCI): {legal}\n"
            f"Answer with exactly one move from the legal moves above, in UCI notation, and nothing else.")


def e0_chat_text(board):
    """Gemma 3's chat format for one user turn plus the start of the model's turn (= tokenizer.apply_chat_template(
    [{"role": "user", ...}], add_generation_prompt=True) of gemma-3-270m-it; check_bench_instruct.py asserts this)."""
    return f"<start_of_turn>user\n{e0_user_text(board)}<end_of_turn>\n<start_of_turn>model\n"
E2_MAX_NEW_TOKENS = 128  # a 5-move list + decision is ~45 tokens; the gate check asserts the maximum seen
E2_ITEM = re.compile(r"^([a-h][1-8][a-h][1-8][qrbn]?):<ctrl(\d+)>$")
DECODINGS = ("legal", "greedy", "legalnodraw")
NODRAW_MATERIAL = 3
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material_balance(board, color):
    return sum(v * (len(board.pieces(p, color)) - len(board.pieces(p, not color))) for p, v in PIECE_VALUES.items())


def drawish_moves(board):
    """Legal moves (uci) after which the game is drawn by the rules or a position repeats. Board unchanged."""
    out = set()
    for move in list(board.legal_moves):
        board.push(move)
        try:
            if (board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100
                    or board.is_repetition(2)):
                out.add(move.uci())
        finally:
            board.pop()
    return out
UCI = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
EXCLUDED = {"STOCKFISH_TIME_FORFEIT", "MAX_PLIES"}
REPETITION = {"THREEFOLD_REPETITION", "FIVEFOLD_REPETITION"}


def skill_pick_depth(uci_elo):
    """Depth at which Stockfish's strength limiter picks its move (src/search.h, Skill)."""
    e = (uci_elo - 1320) / (3190 - 1320)
    level = min(19.0, max(0.0, ((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438))
    return 1 + int(level)


# ----------------------------------------------------------------------------- model policy
class Policy:
    def __init__(self, experiment, model_dir, tokenizer_dir, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.experiment, self.device = torch, experiment, device
        if experiment == G4E1:
            self.model = self.load_gemma4(model_dir, device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa",
                                                              local_files_only=True).to(device).eval()
        self.softcap = self.model.config.get_text_config().final_logit_softcapping
        self.chess_vocab = experiment == "e4_fen_move_chess_vocab"
        self.action_value = experiment == E5
        if self.action_value:
            self.vocab = ChessVocabAV()
            if self.model.config.get_text_config().vocab_size != len(self.vocab):
                raise RuntimeError("model vocabulary does not match chess_vocab_av")
            self.bucket_ids = torch.tensor(self.vocab.bucket_ids)
            self.centres = torch.tensor([bucket_centre(b) for b in range(64)], dtype=torch.float64)
        elif self.chess_vocab:
            self.vocab = ChessVocab()
            if self.model.config.get_text_config().vocab_size != len(self.vocab):
                raise RuntimeError("model vocabulary does not match chess_vocab")
        elif experiment == E0P:
            self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)  # the model's own tokenizer
            if len(self.tok) > self.model.config.get_text_config().vocab_size + 1:
                raise RuntimeError("model vocabulary does not cover the tokenizer")
            vocab = self.model.config.get_text_config().vocab_size
            words = [i for i, t in enumerate(self.tok.convert_ids_to_tokens(list(range(vocab)))) if t and t.startswith("▁")]
            self.word_start = torch.tensor(words)  # tokens that begin a new word: the move has ended
            if len(words) < 1000:
                raise RuntimeError("tokenizer has no '▁' word-start tokens")
        elif experiment == E0:
            self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)  # the instruct model's own
            if len(self.tok) > self.model.config.get_text_config().vocab_size + 1:  # Gemma 3: 262,145 ids, 262,144 logits (id 262144 unused)
                raise RuntimeError("model vocabulary does not cover the tokenizer")
            self.end_of_turn = self.tok.convert_tokens_to_ids("<end_of_turn>")
            if self.tok.convert_ids_to_tokens(self.end_of_turn) != "<end_of_turn>":
                raise RuntimeError("tokenizer has no <end_of_turn>")
            self.newline = self.tok("\n", add_special_tokens=False)["input_ids"]
        else:
            self.tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
            if self.model.config.get_text_config().vocab_size != len(self.tok):
                raise RuntimeError("model vocabulary does not match the tokenizer")
            self.newline = self.tok("\n", add_special_tokens=False)["input_ids"]
            if len(self.newline) != 1:
                raise RuntimeError("newline is not a single token")
        self.bos, self.eos, self.pad = 2, 1, 0
        if experiment == E2:
            self.best_move_id = self.tok.convert_tokens_to_ids("<best_move>")
            marker = self.tok("<best_move>\n", add_special_tokens=False)["input_ids"]
            if marker != [self.best_move_id] + self.newline:
                raise RuntimeError("'<best_move>\\n' is not <best_move> followed by the newline token")
            self.marker = marker
            self.e2_completions = {}

    def load_gemma4(self, model_dir, device):
        """The Gemma 4 E2B e1 checkpoint as it was trained: vision/audio towers removed (training deleted them), the
        frozen per-layer embedding table kept in bf16 (as stored: training froze it in bf16, so this is bit-exact) with
        its output upcast to fp32, everything else fp32. Loaded straight onto `device` (13.8 GB per copy)."""
        torch = self.torch
        import fcntl
        from transformers import AutoModelForCausalLM
        # Loaded on CPU and cast there, then moved: loading straight onto the GPU materialises the table in fp32 first
        # (19.5 GB per copy; 4 concurrent copies overflowed an 80 GB GPU, job 22407571). One worker per node loads at
        # a time (lock), so the CPU peak is one fp32 copy, not 17.
        lock = Path(os.environ.get("TMPDIR", "/tmp")) / f"g4_bench_load_{os.environ.get('SLURM_JOB_ID', os.getpid())}.lock"
        with open(lock, "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa",
                                                         local_files_only=True)
            for name in G4_MULTIMODAL:
                if hasattr(model.model, name):
                    delattr(model.model, name)
            ple = model.model.language_model.embed_tokens_per_layer
            ple.weight.data = ple.weight.data.to(torch.bfloat16)
            model.to(device)
            fcntl.flock(handle, fcntl.LOCK_UN)
        ple.register_forward_hook(lambda module, inputs, output: output.float())
        model.config.use_cache = True
        return model.eval()

    # --- e2: the model writes its own candidate list, then decides -------------------
    def e2_prompt(self, board):
        """Context as in training (no loss) plus the deterministic '<moves>\\n' that starts the target."""
        fen = normalize_fen(board.fen())
        k = min(5, board.legal_moves.count())
        return [self.bos] + self.tok(f"<fen>\n{fen}\n<k>\n{k}\n<moves>\n", add_special_tokens=False)["input_ids"], k

    def e2_completion(self, uci):
        """Tokens of uci + <eos> after '<best_move>\\n', exactly as in the training text."""
        if uci not in self.e2_completions:
            full = self.tok("<best_move>\n" + uci, add_special_tokens=False)["input_ids"]
            if full[:len(self.marker)] != self.marker:
                raise RuntimeError(f"'<best_move>\\n' is not a token prefix of '<best_move>\\n{uci}'")
            move = full[len(self.marker):]
            if "".join(self.tok.convert_ids_to_tokens(move)) != uci:
                raise RuntimeError(f"completion tokens do not spell {uci}")
            self.e2_completions[uci] = move + [self.eos]
        return self.e2_completions[uci]

    def e2_generate(self, prompt, stop):
        torch = self.torch
        ids = torch.tensor([prompt], device=self.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                      max_new_tokens=E2_MAX_NEW_TOKENS, eos_token_id=stop,
                                      pad_token_id=self.pad)[0, len(prompt):].tolist()
        return out

    def e2_list_diagnostics(self, list_ids, k, legal, played):
        """Counts for one self-written list (the tokens before the newline that precedes <best_move>)."""
        ids = list_ids[:-1] if list_ids and list_ids[-1] == self.newline[0] else list_ids
        text = self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        items = [E2_ITEM.match(x) for x in text.split(",")] if text else []
        diag = {"e2_lists": 1, "e2_list_malformed": 0, "e2_list_items": 0, "e2_list_illegal_items": 0,
                "e2_list_wrong_k": 0, "e2_played_not_in_list": 0, "e2_played_not_max_bucket": 0,
                "e2_list_noncanonical": int(self.tok(text, add_special_tokens=False)["input_ids"] != ids)}
        if not items or not all(items) or not list_ids or list_ids[-1] != self.newline[0]:
            diag["e2_list_malformed"] = 1
            return diag
        moves = {m.group(1): int(m.group(2)) for m in items}
        diag["e2_list_items"] = len(items)
        diag["e2_list_illegal_items"] = sum(m.group(1) not in legal for m in items)
        diag["e2_list_wrong_k"] = int(len(items) != k)
        if played not in moves:
            diag["e2_played_not_in_list"] = 1
        elif moves[played] < max(moves.values()):
            diag["e2_played_not_max_bucket"] = 1
        return diag

    def e2_choose_legal(self, board):
        ucis = sorted(move.uci() for move in board.legal_moves)
        prompt, k = self.e2_prompt(board)
        generated = self.e2_generate(prompt, [self.best_move_id, self.eos])
        well_formed = bool(generated) and generated[-1] == self.best_move_id
        list_ids = generated[:-1] if well_formed else [t for t in generated if t != self.eos]
        context = prompt + list_ids + ([] if well_formed else self.newline) + self.marker
        scores = self.score(context, [self.e2_completion(u) for u in ucis])
        best = max(scores)
        winners = [u for u, s in zip(ucis, scores) if s == best]
        ranked = sorted(scores, reverse=True)
        diag = self.e2_list_diagnostics(list_ids, k, set(ucis), winners[0])
        diag["e2_list_no_best_move_marker"] = int(not well_formed)
        return winners[0], {"source": "legal", "logp": best, "tie": len(winners) > 1,
                            "margin": best - ranked[1] if len(ranked) > 1 else None,
                            "legal_mass": float(np.exp(np.array(scores)).sum()), "diag": diag}

    def e2_choose_greedy(self, board, rng):
        legal = {move.uci() for move in board.legal_moves}
        prompt, k = self.e2_prompt(board)
        out = self.e2_generate(prompt, [self.eos])
        text, list_ids = "", out
        if self.best_move_id in out:
            at = out.index(self.best_move_id)
            list_ids, after = out[:at], out[at + 1:]
            if after[:len(self.newline)] == self.newline and after and after[-1] == self.eos:
                text = "".join(self.tok.convert_ids_to_tokens(after[len(self.newline):-1]))
        ok = bool(UCI.match(text)) and text in legal
        played = text if ok else rng.choice(sorted(legal))
        diag = self.e2_list_diagnostics(list_ids, k, legal, played)
        diag["e2_list_no_best_move_marker"] = int(self.best_move_id not in out)
        if ok:
            return played, {"source": "greedy", "diag": diag}
        return played, {"source": "random_fallback", "raw": text, "diag": diag}

    # --- e0: a prompted instruct model writes its own reply -----------------------
    def e0_choose_greedy(self, board, rng):
        """Free greedy reply (up to E0_MAX_NEW_TOKENS): the first LEGAL UCI move anywhere in it, else the first word that
        reads as a legal SAN move, else a random legal move (counted as a fallback)."""
        torch = self.torch
        legal = {m.uci() for m in board.legal_moves}
        prompt = [self.bos] + self.tok(e0_chat_text(board), add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prompt], device=self.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                      max_new_tokens=E0_MAX_NEW_TOKENS, eos_token_id=[self.end_of_turn, self.eos],
                                      pad_token_id=self.pad)[0, len(prompt):].tolist()
        text = self.tok.decode([t for t in out if t not in (self.end_of_turn, self.eos)], skip_special_tokens=True).strip()
        for found in E0_FREE_MOVE.finditer(text.lower()):
            if found.group(0) in legal:
                return found.group(0), {"source": "greedy", "diag": {"e0_reply_uci": 1}}
        for word in text.split():
            try:
                move = board.parse_san(word.strip(".,;:!?()*\"'`"))
            except ValueError:
                continue
            if move in board.legal_moves:
                return move.uci(), {"source": "greedy", "diag": {"e0_reply_san": 1}}
        return rng.choice(sorted(legal)), {"source": "random_fallback", "raw": text[:80], "diag": {"e0_reply_unusable": 1}}

    # --- exact training format -------------------------------------------------
    def encode(self, board, ucis):
        """Prompt ids and, per move, completion ids; asserts both reproduce the training tokens."""
        fen = normalize_fen(board.fen())
        if self.chess_vocab:
            prompt = self.vocab.prompt(fen)
            completions = []
            for uci in ucis:
                ids, context, start, end = self.vocab.encode_fen_move(fen, uci)
                if ids[:start] != prompt or ids[start:end] != [self.vocab.id[uci]]:
                    raise RuntimeError(f"prompt/completion split differs from training for {uci}")
                completions.append(ids[start:])  # move token + <eos>, exactly as trained
            return prompt, completions
        if self.experiment == E0P:
            text = e0p_text(board)
            prompt = [self.bos] + self.tok(text, add_special_tokens=False)["input_ids"]
            completions = []
            for uci in ucis:
                san = board.san(chess.Move.from_uci(uci))
                full = [self.bos] + self.tok(text + " " + san, add_special_tokens=False)["input_ids"]
                if full[:len(prompt)] != prompt:
                    raise RuntimeError(f"prompt is not a token prefix of the record with move {san}")
                if self.tok.decode(full[len(prompt):]).strip() != san:
                    raise RuntimeError(f"move tokens do not spell {san}")
                completions.append(full[len(prompt):])
            return prompt, completions
        if self.experiment == E0:
            text = e0_chat_text(board)
            prompt = [self.bos] + self.tok(text, add_special_tokens=False)["input_ids"]
            completions = []
            for uci in ucis:
                full = [self.bos] + self.tok(text + uci + "<end_of_turn>", add_special_tokens=False)["input_ids"]
                if full[:len(prompt)] != prompt or full[-1] != self.end_of_turn:
                    raise RuntimeError(f"prompt is not a token prefix of the chat text with reply {uci}")
                if self.tok.decode(full[len(prompt):-1]) != uci:
                    raise RuntimeError(f"reply tokens do not spell {uci}")
                completions.append(full[len(prompt):])  # the move + <end_of_turn>
            return prompt, completions
        before = f"<fen>\n{fen}\n<best_move>\n"
        prompt = [self.bos] + self.tok(before, add_special_tokens=False)["input_ids"]
        completions = []
        for uci in ucis:
            if self.experiment in ("e1_fen_move", G4E1):
                full = [self.bos] + self.tok(before + uci, add_special_tokens=False)["input_ids"] + [self.eos]
                end = len(full)
            else:  # e3: the move is followed by "\n<next_fen>\n..."; score up to and including that newline
                full = [self.bos] + self.tok(f"{before}{uci}\n<next_fen>\n", add_special_tokens=False)["input_ids"]
                upto = [self.bos] + self.tok(before + uci, add_special_tokens=False)["input_ids"]
                if full[:len(upto)] != upto or full[len(upto)] != self.newline[0]:
                    raise RuntimeError(f"move {uci} is not followed by a newline token as in training")
                end = len(upto) + 1
            if full[:len(prompt)] != prompt:
                raise RuntimeError(f"prompt is not a token prefix of the training text for {uci}")
            if "".join(self.tok.convert_ids_to_tokens(full[len(prompt):end - 1])) != uci:
                raise RuntimeError(f"completion tokens do not spell {uci}")
            completions.append(full[len(prompt):end])
        return prompt, completions

    # --- scoring ----------------------------------------------------------------
    def score(self, prompt, completions):
        """Summed log-probability of each completion given the prompt (fp32, one batch)."""
        torch = self.torch
        length = len(prompt) + max(map(len, completions))
        ids = torch.full((len(completions), length), self.pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        rows, cols, targets = [], [], []
        for r, completion in enumerate(completions):
            sequence = prompt + completion
            ids[r, :len(sequence)] = torch.tensor(sequence)
            mask[r, :len(sequence)] = 1
            for offset, token in enumerate(completion):
                rows.append(r); cols.append(len(prompt) + offset - 1); targets.append(token)
        with torch.no_grad():
            hidden = self.model.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                                      use_cache=False).last_hidden_state
            logits = self.model.lm_head(hidden[torch.tensor(rows, device=self.device),
                                               torch.tensor(cols, device=self.device)]).float()
            cap = self.softcap
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            token_lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(targets, device=self.device)[:, None])[:, 0]
            totals = torch.zeros(len(completions), device=self.device).index_add(
                0, torch.tensor(rows, device=self.device), token_lp)
        return totals.double().cpu().tolist()

    def e0p_score(self, prompt, completions):
        """log p(move tokens | record) + log p(the next token starts a new word | record + move), per move (fp32, one
        batch): the move is complete only if the next token is a word start, which removes the bias towards short
        moves and towards moves whose SAN is a prefix of another's."""
        torch = self.torch
        length = len(prompt) + max(map(len, completions))
        ids = torch.full((len(completions), length), self.pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, completion in enumerate(completions):
            sequence = prompt + completion
            ids[r, :len(sequence)] = torch.tensor(sequence)
            mask[r, :len(sequence)] = 1
        with torch.no_grad():
            hidden = self.model.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                                      use_cache=False).last_hidden_state
            scores = []
            cap = self.softcap
            for r, completion in enumerate(completions):
                positions = list(range(len(prompt) - 1, len(prompt) + len(completion)))  # predicts each token + the end
                logits = self.model.lm_head(hidden[r, positions]).float()
                if cap is not None:
                    logits = torch.tanh(logits / cap) * cap
                lp = torch.log_softmax(logits, -1)
                tokens = torch.tensor(completion, device=lp.device)
                move = lp[:-1].gather(1, tokens[:, None]).sum()
                end = torch.logsumexp(lp[-1, self.word_start.to(lp.device)], 0)
                scores.append(float(move + end))
        return scores

    def move_scores(self, board, ucis):
        """Legal-decoding scores of the moves in `ucis` (the experiment's own scoring)."""
        prompt, completions = self.encode(board, ucis)
        if self.experiment == E0P:
            return self.e0p_score(prompt, completions)
        return self.score(prompt, completions)

    def e0p_choose_greedy(self, board, rng):
        """Free continuation of the record: the first word that is not a move number, read as SAN; else a random
        legal move (counted as a fallback)."""
        torch = self.torch
        prompt = [self.bos] + self.tok(e0p_text(board), add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prompt], device=self.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                      max_new_tokens=E0P_MAX_NEW_TOKENS, pad_token_id=self.pad)[0, len(prompt):].tolist()
        text = self.tok.decode(out, skip_special_tokens=True)
        words = [w for w in text.split() if not re.fullmatch(r"\d+\.+", w)]
        if words:
            try:
                move = board.parse_san(words[0].strip("!?"))
                return move.uci(), {"source": "greedy", "diag": {"e0p_reply_san": 1}}
            except ValueError:
                pass
        return rng.choice(sorted(m.uci() for m in board.legal_moves)), {"source": "random_fallback", "raw": text[:60],
                                                                         "diag": {"e0p_reply_unusable": 1}}

    # --- e5: action values ----------------------------------------------------------
    def av_values(self, board, ucis):
        """Expected win probability of each move under the predicted value-bucket distribution (fp32, one batch:
        every prompt has 91 tokens, so no padding). Returns (values, bucket mass) as float64 tensors."""
        torch = self.torch
        fen = normalize_fen(board.fen())
        ids = torch.tensor([self.vocab.prompt(fen, u) for u in ucis], device=self.device)
        with torch.no_grad():
            hidden = self.model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
            logits = self.model.lm_head(hidden[:, -1]).float()
            cap = self.softcap
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            probs = torch.softmax(logits, -1)[:, self.bucket_ids.to(self.device)].double().cpu()
        mass = probs.sum(-1)
        return (probs / mass[:, None] * self.centres).sum(-1), mass

    def av_choose(self, board, excluded=frozenset()):
        ucis = sorted(move.uci() for move in board.legal_moves)
        values, mass = self.av_values(board, ucis)
        allowed = [i for i, u in enumerate(ucis) if u not in excluded] or list(range(len(ucis)))
        best = max(float(values[i]) for i in allowed)
        winners = [ucis[i] for i in allowed if float(values[i]) == best]
        return winners[0], {"source": "legal", "logp": best, "tie": len(winners) > 1,
                            "bucket_mass_min": float(mass.min()), "unrestricted": ucis[int(values.argmax())]}

    def choose_legal(self, board):
        if self.action_value:
            return self.av_choose(board)
        if self.experiment == E2:
            return self.e2_choose_legal(board)
        ucis = sorted(move.uci() for move in board.legal_moves)
        scores = self.move_scores(board, ucis)
        best = max(scores)
        winners = [u for u, s in zip(ucis, scores) if s == best]
        ranked = sorted(scores, reverse=True)
        return winners[0], {"source": "legal", "logp": best, "tie": len(winners) > 1,
                            "margin": best - ranked[1] if len(ranked) > 1 else None,
                            "legal_mass": float(np.exp(np.array(scores)).sum())}

    def choose_legal_nodraw(self, board):
        """choose_legal restricted to non-drawing moves when ahead in material (see the module docstring)."""
        if self.experiment == E2:
            raise RuntimeError("legalnodraw decoding is not implemented for e2")
        ahead = material_balance(board, board.turn) >= NODRAW_MATERIAL
        excluded = drawish_moves(board) if ahead else set()
        if self.action_value:
            move, info = self.av_choose(board, excluded)
            info["diag"] = {"nodraw_active": int(ahead), "nodraw_excluded_moves": len(excluded),
                            "nodraw_all_excluded": int(bool(excluded) and len(excluded) == board.legal_moves.count()),
                            "nodraw_changed": int(move != info["unrestricted"])}
            return move, info
        ucis = sorted(move.uci() for move in board.legal_moves)
        scores = self.move_scores(board, ucis)
        allowed = [i for i, u in enumerate(ucis) if u not in excluded] or list(range(len(ucis)))
        best = max(scores[i] for i in allowed)
        winners = [ucis[i] for i in allowed if scores[i] == best]
        unrestricted = ucis[int(np.argmax(scores))]
        diag = {"nodraw_active": int(ahead), "nodraw_excluded_moves": len(excluded),
                "nodraw_all_excluded": int(bool(excluded) and len(excluded) == len(ucis)),
                "nodraw_changed": int(winners[0] != unrestricted)}
        return winners[0], {"source": "legal", "logp": best, "tie": len(winners) > 1, "diag": diag}

    def choose_greedy(self, board, rng):
        if self.action_value:
            raise RuntimeError("greedy decoding is not defined for e5 (it never generates a move)")
        if self.experiment == E2:
            return self.e2_choose_greedy(board, rng)
        if self.experiment == E0:
            return self.e0_choose_greedy(board, rng)
        if self.experiment == E0P:
            return self.e0p_choose_greedy(board, rng)
        legal = {move.uci() for move in board.legal_moves}
        prompt, _ = self.encode(board, sorted(legal))
        torch = self.torch
        ids = torch.tensor([prompt], device=self.device)
        stop = [self.eos] if self.experiment != "e3_fen_move_next_fen" else [self.newline[0], self.eos]
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                      max_new_tokens=2 if self.chess_vocab else 8, eos_token_id=stop,
                                      pad_token_id=self.pad)[0, len(prompt):].tolist()
        if self.chess_vocab:
            text = self.vocab.tokens[out[0]] if out else ""
        else:
            if not out or out[-1] not in stop:
                text = ""
            else:
                text = "".join(self.tok.convert_ids_to_tokens(out[:-1]))
        if UCI.match(text) and text in legal:
            return text, {"source": "greedy"}
        return rng.choice(sorted(legal)), {"source": "random_fallback", "raw": text}


# ----------------------------------------------------------------------------- one game
def play_game(policy, engine, elo, case, decoding, args, script_hash):
    spec = BE.OpponentSpec("elo", elo)
    seed = BE.seed_game(args.seed, spec, case)
    rng = random.Random(seed)
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers.update({"Event": f"{PROTOCOL} {args.experiment} {decoding} vs Stockfish UCI_Elo {elo}",
                         "White": args.experiment if case.gemma_is_white else f"Stockfish UCI_Elo {elo}",
                         "Black": f"Stockfish UCI_Elo {elo}" if case.gemma_is_white else args.experiment,
                         "BenchmarkCase": case.case_id, "BenchmarkSeed": str(seed), "BenchmarkProtocol": PROTOCOL,
                         "BenchmarkScriptSHA256": script_hash, "TimeControl": f"{int(args.sf_clock)}+{args.sf_inc:g}"})
    node = game
    if case.opening:
        game.headers["OpeningID"] = case.opening.opening_id
        for uci in case.opening.moves:
            move = chess.Move.from_uci(uci)
            board.push(move)
            node = node.add_variation(move)
    else:
        game.headers["OpeningID"] = "startpos"
    token, sf_clock, plies = object(), args.sf_clock, 0
    stats = {"model_moves": 0, "random_fallbacks": 0, "ties": 0, "sf_moves": 0, "sf_shallow": 0,
             "sf_depth_min_margin": None, "model_logp_sum": 0.0}
    required = skill_pick_depth(elo)
    termination, outcome = None, None
    while True:
        outcome = BE.game_outcome(board)
        if outcome is not None:
            termination = outcome.termination.name
            break
        if plies >= args.max_plies:
            termination = "MAX_PLIES"
            break
        if (board.turn == chess.WHITE) == case.gemma_is_white:
            uci, info = (policy.choose_legal(board) if decoding == "legal" else
                         policy.choose_legal_nodraw(board) if decoding == "legalnodraw" else
                         policy.choose_greedy(board, rng))
            stats["model_moves"] += 1
            stats["random_fallbacks"] += info["source"] == "random_fallback"
            stats["ties"] += bool(info.get("tie"))
            stats["model_logp_sum"] += info.get("logp", 0.0)
            for key, value in info.get("diag", {}).items():
                stats[key] = stats.get(key, 0) + value
            move = chess.Move.from_uci(uci)
        else:
            forced = board.legal_moves.count() == 1
            start = time.monotonic()
            result = engine.play(board, BE.stockfish_limit(case.gemma_is_white, sf_clock, args.sf_inc),
                                 game=token, info=chess.engine.INFO_BASIC)
            sf_clock = sf_clock - (time.monotonic() - start) + args.sf_inc
            if sf_clock < 0:
                termination = "STOCKFISH_TIME_FORFEIT"
                break
            stats["sf_moves"] += 1
            depth = result.info.get("depth")
            if not forced:
                margin = (depth if depth is not None else -1) - required
                stats["sf_shallow"] += margin < 0
                stats["sf_depth_min_margin"] = margin if stats["sf_depth_min_margin"] is None else min(stats["sf_depth_min_margin"], margin)
            move = result.move
        if move not in board.legal_moves:
            raise RuntimeError(f"illegal move {move} in {board.fen()}")
        board.push(move)
        node = node.add_variation(move)
        plies += 1
    if termination in EXCLUDED:
        score, result_str = None, "*"
    else:
        winner = outcome.winner  # the outcome that ended the game (None = draw)
        if winner is None:
            score, result_str = 0.5, "1/2-1/2"
        else:
            score = 1.0 if (winner == chess.WHITE) == case.gemma_is_white else 0.0
            result_str = "1-0" if winner == chess.WHITE else "0-1"
    game.headers["Result"] = result_str
    game.headers["Termination"] = termination
    material = sum(v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)))
                   for p, v in ((chess.PAWN, 1), (chess.KNIGHT, 3), (chess.BISHOP, 3), (chess.ROOK, 5), (chess.QUEEN, 9)))
    record = {"case_id": case.case_id, "seed": seed, "model_color": "white" if case.gemma_is_white else "black",
              "opening_id": game.headers["OpeningID"], "plies": plies, "termination": termination, "score": score,
              "model_material_at_end": material if case.gemma_is_white else -material,
              "stockfish_clock_remaining": sf_clock, **stats}
    return record, game


# ----------------------------------------------------------------------------- workers
def run_levels(worker_args):
    levels, args, script_hash, decoding = worker_args[:4]
    index = worker_args[4] if len(worker_args) > 4 else 0
    import torch
    torch.set_num_threads(1)
    device = args.device
    if device == "cuda" and torch.cuda.device_count() > 1:  # several GPUs (Gemma 4): spread the workers over them
        device = f"cuda:{index % torch.cuda.device_count()}"
    policy = Policy(args.experiment, args.model_dir, args.tokenizer_dir, device)
    openings, suite_hash = BE.load_opening_suite(Path(args.opening_suite))
    schedule = BE.build_game_schedule(args.normal_games, args.paired_games, openings)
    out = Path(args.out)
    for elo in levels:
        engine = BE.create_stockfish(str(args.stockfish), BE.OpponentSpec("elo", elo), threads=1, hash_mb=64)
        records = []
        try:
            with open(out / "pgn" / f"elo_{elo}.pgn", "w") as pgn:
                for case in schedule:
                    record, game = play_game(policy, engine, elo, case, decoding, args, script_hash)
                    records.append(record)
                    print(game, file=pgn, end="\n\n")
                    pgn.flush()
                    print(json.dumps({"elo": elo, **{k: record[k] for k in ("case_id", "termination", "score", "plies")}}), flush=True)
        finally:
            engine.quit()
        (out / "levels" / f"elo_{elo}.json").write_text(json.dumps({
            "elo": elo, "skill_pick_depth": skill_pick_depth(elo), "opening_suite_sha256": suite_hash,
            "records": records}, indent=1) + "\n")


# ----------------------------------------------------------------------------- aggregation
def level_counts(records, rule="as_played"):
    w = d = l = 0
    for r in records:
        if r["score"] is None:
            continue
        s = 0.0 if rule == "repetition_as_loss" and r["termination"] in REPETITION else r["score"]
        w += s == 1.0; d += s == 0.5; l += s == 0.0
    return w, d, l


def joint(levels, rule="as_played"):
    results = []
    for elo, records in levels.items():
        w, d, l = level_counts(records, rule)
        results.append({"mode": "elo", "target_value": elo, "wins": w, "draws": d, "losses": l})
    if sum(r["wins"] + 0.5 * r["draws"] for r in results) == 0:
        return float("nan"), float("nan")
    return fit_joint_elo(results)


def fit_joint_elo(results):
    """bench_eval.estimate_joint_elo's estimator (quasi-binomial MLE, draws = 0.5, Fisher 95% half-width),
    solved by bisection. The score equation sum_i n_i * E(r - opp_i) = points is strictly increasing in r,
    so it has one root whenever 0 < points < games, and bisection finds it from any bracket; bench_eval's
    Newton iteration starts 300 below the weakest level and diverges for strong players (NaN for e4)."""
    usable = [(r["target_value"], r["wins"] + r["draws"] + r["losses"], r["wins"] + 0.5 * r["draws"])
              for r in results if r["mode"] == "elo" and r["wins"] + r["draws"] + r["losses"] > 0]
    games, points = sum(n for _, n, _ in usable), sum(p for _, _, p in usable)
    if not usable or not 0 < points < games:
        return float("nan"), float("nan")
    expected = lambda r: sum(n / (1 + 10 ** ((o - r) / 400)) for o, n, _ in usable)  # noqa: E731
    lo, hi = min(o for o, _, _ in usable) - 4000.0, max(o for o, _, _ in usable) + 4000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if expected(mid) < points else (lo, mid)
    rating = 0.5 * (lo + hi)
    c = math.log(10.0) / 400.0
    info = sum(c * c * n * p * (1 - p) for o, n, _ in usable for p in [1 / (1 + 10 ** ((o - rating) / 400))])
    return rating, 1.96 / math.sqrt(info)


def bootstrap(levels, reps, seed=0):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(reps):
        sample = {e: [recs[i] for i in rng.integers(0, len(recs), len(recs))] for e, recs in levels.items()}
        value = joint(sample)[0]
        if math.isfinite(value):
            values.append(value)
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if values else [None, None]


def aggregate(out, meta, name="summary.json"):
    levels = {}
    for path in sorted((out / "levels").glob("elo_*.json")):
        payload = json.loads(path.read_text())
        levels[payload["elo"]] = payload["records"]
    rows, terminations = [], {}
    for elo in sorted(levels):
        recs = levels[elo]
        w, d, l = level_counts(recs)
        n = w + d + l
        for r in recs:
            terminations[r["termination"]] = terminations.get(r["termination"], 0) + 1
        rows.append({"elo": elo, "games": len(recs), "scored": n, "wins": w, "draws": d, "losses": l,
                     "score_pct": 100 * (w + 0.5 * d) / n if n else None,
                     "excluded": len(recs) - n,
                     "repetition_draws": sum(r["termination"] in REPETITION for r in recs),
                     "sf_moves": sum(r["sf_moves"] for r in recs), "sf_shallow": sum(r["sf_shallow"] for r in recs),
                     "model_moves": sum(r["model_moves"] for r in recs),
                     "random_fallbacks": sum(r["random_fallbacks"] for r in recs),
                     "ties": sum(r["ties"] for r in recs)})
    elo, ci = joint(levels)
    elo_rep, ci_rep = joint(levels, "repetition_as_loss")
    summary = {**meta, "complete_levels": sorted(levels), "joint_elo": elo, "joint_elo_ci95_fisher": ci,
               "joint_elo_bootstrap_ci95": bootstrap(levels, 1000), "terminations": terminations,
               "sensitivity_repetition_draws_as_losses": {"joint_elo": elo_rep, "ci95": ci_rep},
               "stockfish_moves": sum(r["sf_moves"] for r in rows),
               "stockfish_moves_below_pick_depth": sum(r["sf_shallow"] for r in rows),
               "model_moves": sum(r["model_moves"] for r in rows),
               "model_random_fallbacks": sum(r["random_fallbacks"] for r in rows),
               "model_ties": sum(r["ties"] for r in rows), "levels": rows}
    diagnostics = {}
    for records in levels.values():
        for r in records:
            for key, value in r.items():
                if key.startswith(("e2_", "nodraw_")):
                    diagnostics[key] = diagnostics.get(key, 0) + value
    if diagnostics:
        summary["model_list_diagnostics"] = diagnostics
    (out / name).write_text(json.dumps(BE.json_finite(summary), indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--decoding", required=True, choices=DECODINGS)
    parser.add_argument("--model-dir", default=None, help="default: ckpt/gemma3-270m/<experiment> (final model)")
    parser.add_argument("--tokenizer-dir", default=str(ROOT / "data" / "gemma3_270m" / "tokenizer"))
    parser.add_argument("--stockfish", default=str(ROOT / "Stockfish" / "src" / "stockfish"))
    parser.add_argument("--opening-suite", default=str(ROOT / "benchmarks" / "openings_v1.tsv"))
    parser.add_argument("--elos", default=",".join(map(str, ELOS)))
    parser.add_argument("--normal-games", type=int, default=20)
    parser.add_argument("--paired-games", type=int, default=80)
    parser.add_argument("--sf-clock", type=float, default=120.0)
    parser.add_argument("--sf-inc", type=float, default=1.0)
    parser.add_argument("--max-plies", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    parser.add_argument("--aggregate-only", action="store_true",
                        help="re-aggregate the finished run in --out (its meta.json and levels/) into summary_refit.json")
    args = parser.parse_args()
    if args.experiment == E5 and args.decoding == "greedy":
        parser.error("e5 supports --decoding legal and legalnodraw only")
    if args.aggregate_only:
        out = Path(args.out)
        meta = json.loads((out / "meta.json").read_text())
        if (meta["experiment"], meta["decoding"]) != (args.experiment, args.decoding):
            parser.error(f"{out} holds {meta['experiment']} {meta['decoding']}")
        meta["refit_by_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        summary = aggregate(out, meta, "summary_refit.json")
        print(json.dumps({k: summary[k] for k in ("joint_elo", "joint_elo_ci95_fisher", "joint_elo_bootstrap_ci95",
                                                  "sensitivity_repetition_draws_as_losses")}, indent=2))
        return
    args.model_dir = args.model_dir or str(ROOT / "ckpt" / "gemma3-270m" / args.experiment)
    if not (Path(args.model_dir) / "model.safetensors").exists():
        parser.error(f"no final model in {args.model_dir}")
    elos = [int(x) for x in args.elos.split(",")]
    out = Path(args.out)
    (out / "pgn").mkdir(parents=True, exist_ok=True)
    (out / "levels").mkdir(exist_ok=True)
    script_hash = hashlib.sha256(b"".join(p.read_bytes() for p in (
        Path(__file__), HERE / "chess_vocab.py", ROOT / "shared" / "bench_eval.py", ROOT / "shared" / "fen_format.py",
        HERE / "chess_vocab_av.py"))).hexdigest()
    meta = {"protocol": PROTOCOL, "experiment": args.experiment, "decoding": args.decoding,
            "model_dir": str(Path(args.model_dir).resolve()), "tokenizer_dir": args.tokenizer_dir,
            "stockfish": args.stockfish, "stockfish_sha256": hashlib.sha256(Path(args.stockfish).read_bytes()).hexdigest(),
            "opening_suite_sha256": hashlib.sha256(Path(args.opening_suite).read_bytes()).hexdigest(),
            "time_control": [args.sf_clock, args.sf_inc], "games_per_level": args.normal_games + args.paired_games,
            "seed": args.seed, "adjudication": BE.ADJUDICATION, "benchmark_script_sha256": script_hash,
            "precision": "fp32"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    groups = [elos[i::args.workers] for i in range(min(args.workers, len(elos)))]
    context = mp.get_context("spawn")
    with context.Pool(len(groups)) as pool:
        pool.map(run_levels, [(g, args, script_hash, args.decoding, i) for i, g in enumerate(groups)])
    summary = aggregate(out, meta)
    print(json.dumps({k: summary[k] for k in ("joint_elo", "joint_elo_bootstrap_ci95", "terminations",
                                              "stockfish_moves_below_pick_depth", "model_random_fallbacks")}, indent=2))


if __name__ == "__main__":
    main()
