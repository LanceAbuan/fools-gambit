"""Stockfish engine wrapper for training and evaluation.

Provides Stockfish as a stronger opponent and position evaluator
for the neural network training pipeline.

IMPORTANT: Only ONE instance should exist. Use the shared instance
from training.server.get_stockfish() — do NOT create new instances.

THREAD SAFETY: All public methods acquire _lock before touching the engine.
This prevents race conditions when the training thread, MCTS, and HTTP
threads all share a single Stockfish subprocess.

CRASH RECOVERY: If the engine dies, methods auto-restart the subprocess
and retry once before returning a safe fallback.
"""
import os
import shutil
import threading
from pathlib import Path

import chess
from stockfish import Stockfish as SF

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
# Candidate binary names, Windows-first (§10 "Stockfish path" bug: the old
# default was a dead WSL path). Resolution chain: STOCKFISH_PATH env ->
# repo-local tools/ -> PATH -> None.
_CANDIDATE_NAMES = ("stockfish.exe", "stockfish") if os.name == "nt" else ("stockfish", "stockfish.exe")


def resolve_stockfish_path() -> str | None:
    """Locate a Stockfish binary: ``STOCKFISH_PATH`` env -> ``tools/`` -> PATH.

    A set-but-invalid ``STOCKFISH_PATH`` falls through to the next source so a
    stale env var can never shadow a working local binary. Returns None when
    nothing resolves; callers decide whether that is fatal.
    """
    env = os.environ.get("STOCKFISH_PATH", "").strip()
    if env and Path(env).is_file():
        return env
    if env:
        print(f"[SF] STOCKFISH_PATH={env!r} does not exist; falling back to tools/ then PATH", flush=True)
    for name in _CANDIDATE_NAMES:
        local = TOOLS_DIR / name
        if local.is_file():
            return str(local)
    return shutil.which("stockfish")


# Kept for backwards compatibility (imported elsewhere), but always derived
# from the resolver above — never a hardcoded dead path again.
STOCKFISH_PATH = resolve_stockfish_path()
SF_DEPTH = 10
SF_THREADS = 2
SF_HASH = 256
_MAX_RESTART = 1  # How many times to auto-restart a dead engine per call


def _stop_engine_process(engine, timeout: float = 5.0) -> None:
    """Best-effort bounded shutdown of a python-stockfish wrapper process.

    ``stockfish.Stockfish`` exposes ``send_quit_command`` / ``__del__`` (no
    ``close``), and a wedged engine can block the quit path indefinitely. Run
    the graceful command in a daemon thread, then fall back to killing the
    underlying Popen handle when the timeout expires.
    """
    proc = getattr(engine, "_stockfish", None)
    stopper = getattr(engine, "send_quit_command", None)
    if not callable(stopper):
        stopper = getattr(engine, "close", None)
    if callable(stopper):
        done = threading.Event()

        def _run() -> None:
            try:
                stopper()
            except Exception:
                pass
            finally:
                done.set()

        thread = threading.Thread(target=_run, name="stockfish-stop", daemon=True)
        thread.start()
        if not done.wait(timeout):
            print("[SF] engine shutdown timed out; killing subprocess", flush=True)
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
    if proc is not None and hasattr(proc, "poll"):
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass


class StockfishPlayer:
    def __init__(self, depth=SF_DEPTH, threads=SF_THREADS, hash_mb=SF_HASH, skill=None):
        """Create the shared-style Stockfish wrapper.

        `skill` optionally pins SF's "Skill Level" (0-20) for the sf-games
        regime ladder; None keeps the engine default (full strength) for
        sf-distill teaching moves.
        """
        self._lock = threading.RLock()
        self._depth = depth
        self._threads = threads
        self._hash_mb = hash_mb
        self._skill = skill
        self._engine = self._create_engine()
        self._alive = True
        # Incremental position cache — keeps SF's TT warm across consecutive moves
        self._cached_fen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
        self._cached_board = chess.Board(self._cached_fen)

    # ---- internal helpers ----

    def _create_engine(self):
        """Create a new Stockfish engine subprocess (env -> tools/ -> PATH)."""
        path = resolve_stockfish_path()
        if path is None:
            raise RuntimeError(
                "no Stockfish binary found: set STOCKFISH_PATH, install tools/stockfish.exe, "
                "or put 'stockfish' on PATH"
            )
        parameters = {
            "Threads": self._threads,
            "Hash": self._hash_mb,
            "MultiPV": 1,
        }
        if self._skill is not None:
            parameters["Skill Level"] = int(self._skill)
        return SF(
            path=path,
            depth=self._depth,
            parameters=parameters,
        )

    @property
    def engine(self):
        """Expose engine for compatibility — always acquire _lock before use."""
        return self._engine

    def _is_alive(self):
        """Probe whether the engine subprocess is still responsive."""
        def _inner():
            try:
                self._engine.get_evaluation()
                return True
            except Exception:
                return False
        try:
            return self._safe_call(_inner)
        except Exception:
            return False

    def _restart(self):
        """Kill the dead subprocess and spawn a fresh one."""
        with self._lock:
            old_engine = self._engine
            self._engine = None
            try:
                _stop_engine_process(old_engine)
            except Exception:
                pass
            self._engine = self._create_engine()
            self._alive = True
            self._cached_fen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
            self._cached_board = chess.Board(self._cached_fen)
            print('[SF] Engine restarted after crash', flush=True)

    def _sync_engine_to_fen(self, fen):
        """Sync the engine to the target FEN.

        A full FEN reset is used instead of a fragile incremental move walk:
        the previous incremental path compared only board_fen/turn (missing
        en-passant/halfmove/fullmove state) and pushed moves twice, which
        could corrupt engine state or raise.
        """
        if fen == self._cached_fen:
            return  # already at target
        target_board = chess.Board(fen)
        self._engine.set_fen_position(fen)
        self._cached_fen = fen
        self._cached_board = target_board

    def _ensure_multipv_1(self):
        """Reset MultiPV to 1 — critical cleanup after batch operations."""
        with self._lock:
            try:
                self._engine.update_engine_parameters({"MultiPV": 1})
            except Exception:
                pass

    def _safe_call(self, fn, *args, **kwargs):
        """Call *fn* under _lock with automatic crash-recovery and timeout."""
        for attempt in range(_MAX_RESTART + 1):
            acquired = self._lock.acquire(timeout=30.0)
            if not acquired:
                print('[SF] TIMEOUT: Failed to acquire Stockfish lock within 30 seconds', flush=True)
                raise TimeoutError("Failed to acquire Stockfish lock within 30 seconds")
            try:
                res = fn(*args, **kwargs)
                return res
            except Exception as e:
                print(f'[SF] ERROR in _safe_call: {e}', flush=True)
                # The process may have died mid-position: drop the cache so the
                # next successful call always re-syncs the engine to its FEN.
                self._cached_fen = None
                self._cached_board = None
                if attempt < _MAX_RESTART:
                    self._restart()
                else:
                    raise
            finally:
                self._lock.release()

    # ---- public API (thread-safe, crash-safe) ----

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        """Safely close the Stockfish engine subprocess."""
        with self._lock:
            try:
                engine = self._engine
                self._engine = None
                _stop_engine_process(engine)
                self._alive = False
            except Exception:
                pass

    def get_move(self, board, depth=None):
        """Get Stockfish's best move as UCI string."""
        def _inner():
            self._sync_engine_to_fen(board.fen())
            if not depth:
                return self._engine.get_best_move()
            previous_depth = self._depth
            self._engine.set_depth(depth)
            try:
                return self._engine.get_best_move()
            finally:
                try:
                    self._engine.set_depth(previous_depth)
                except Exception:
                    pass
        try:
            return self._safe_call(_inner)
        except Exception:
            return None

    def get_best_move_san(self, board):
        """Get Stockfish's best move as SAN string."""
        uci = self.get_move(board)
        if uci in ('0-1', '1-0', None):
            return None
        move = chess.Move.from_uci(uci)
        return board.san(move)

    def get_evaluation_from_mover(self, board):
        """Side-to-move POV centipawns, crash-safe; None when unavailable.

        The raw engine reply is already from the side-to-move's perspective;
        unlike `get_evaluation` this does NOT flip to White's perspective.
        Routes through `_safe_call` so a dead process restarts once and the
        cached FEN is reset on retry.
        """
        def _inner():
            self._sync_engine_to_fen(board.fen())
            info = self._engine.get_evaluation()
            if info['type'] == 'cp':
                return float(info['value'])
            if info['type'] == 'mate':
                return float(info['value'] * 10000)
            return 0.0
        try:
            return self._safe_call(_inner)
        except Exception:
            return None

    def get_evaluation(self, board) -> int | None:
        """Get Stockfish's evaluation in centipawns (positive = white advantage).

        Returns None on engine failure/unavailable so callers can distinguish
        a failed query from a genuine 0.0 draw evaluation.
        """
        def _inner():
            self._sync_engine_to_fen(board.fen())
            info = self._engine.get_evaluation()
            if info['type'] == 'cp':
                val = int(info['value'])
            elif info['type'] == 'mate':
                val = int(info['value'] * 10000)
            else:
                return None
            # Stockfish returns eval from side-to-move perspective; flip for Black
            if board.turn == chess.BLACK:
                val = -val
            return val
        try:
            return self._safe_call(_inner)
        except Exception:
            return None

    def get_evaluation_normalized(self, board) -> float | None:
        """Get Stockfish eval normalized to [-1, 1] range for NN training."""
        cp = self.get_evaluation(board)
        if cp is None:
            return None
        return max(-1.0, min(1.0, cp / 2000.0))

    def evaluate_move(self, board, move):
        """Evaluate the position AFTER making a move. Returns centipawn score."""
        board.push(move)
        eval_ = self.get_evaluation(board)
        board.pop()
        return eval_

    def evaluate_legal_moves(self, board, depth=None):
        """Evaluate every legal move. Returns list of (move, san, eval_cp)."""
        results = []
        for m in board.legal_moves:
            cp = self.evaluate_move(board, m)
            results.append((m, board.san(m), cp))
        return results

    def evaluate_legal_moves_batch(self, board, depth=11):
        """Evaluate all legal moves using MultiPV for speed.

        Uses Stockfish's MultiPV analysis to evaluate multiple moves
        in a single search, much faster than evaluating one by one.
        Returns dict mapping UCI move string to centipawn evaluation.
        """
        def _inner():
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                return {}

            num_moves = len(legal_moves)
            self._sync_engine_to_fen(board.fen())
            depth_overridden = bool(depth)
            max_multipv = min(num_moves, 50)
            try:
                if depth_overridden:
                    self._engine.set_depth(depth)
                self._engine.update_engine_parameters({"MultiPV": max_multipv})
                # python-stockfish's get_top_moves handles MultiPV correctly
                # (repeated get_best_move always returned only the #1 move).
                # Its default turn_perspective=True yields mover-relative cp.
                raw_moves = self._engine.get_top_moves(max_multipv)
            finally:
                self._ensure_multipv_1()
                if depth_overridden:
                    try:
                        self._engine.set_depth(self._depth)
                    except Exception:
                        pass
            eval_map: dict[str, float] = {}
            for m in raw_moves:
                uci = m.get('Move')
                if uci in ('0-1', '1-0', 'resign', None, ''):
                    continue
                cp: float = 0
                if m.get('Centipawn') is not None:
                    cp = float(m['Centipawn'])
                elif m.get('Mate') is not None:
                    cp = float(m['Mate']) * 10000.0
                eval_map[str(uci)] = cp
            # Moves omitted by the MultiPV cap (or missing from the reply) must
            # not look best on a 0.0 default when every observed eval is
            # negative: fill them with the WORST observed evaluation instead.
            fill_cp = min(eval_map.values()) if eval_map else 0.0
            for m in legal_moves:
                uci = m.uci()
                if uci not in eval_map:
                    eval_map[uci] = fill_cp
            return eval_map

        try:
            return self._safe_call(_inner)
        except Exception:
            return {}

    def get_move_quality(self, board, move):
        """Get quality score for a specific move relative to best move."""
        board_after = board.copy()
        board_after.push(move)
        eval_after = self.get_evaluation(board_after)

        best_uci = self.get_move(board)
        if best_uci in ('0-1', '1-0', 'resign', None):
            return {
                'evaluation': eval_after,
                'best_eval': eval_after,
                'diff': 0,
                'accuracy': 1.0,
            }

        best_move = chess.Move.from_uci(best_uci)
        board_after_best = board.copy()
        board_after_best.push(best_move)
        best_eval = self.get_evaluation(board_after_best)

        diff = best_eval - eval_after if board.turn == chess.WHITE else eval_after - best_eval
        accuracy = max(0.0, 1.0 - abs(diff) / 1000.0)

        return {
            'evaluation': eval_after,
            'best_eval': best_eval,
            'diff': diff,
            'accuracy': accuracy,
        }

    def _parse_best_move_eval(self, uci):
        """Extract centipawn evaluation from a UCI best move string."""
        try:
            # Example: "e2e4(cp 15)" or "e2e4(mate 3)"
            if '(' in uci and ')' in uci:
                content = uci[uci.find('('):uci.find(')')+1]
                if 'cp' in content:
                    return int(content.split('cp')[1].split(')')[0].strip())
                elif 'mate' in content:
                    return int(content.split('mate')[1].split(')')[0].strip()) * 10000
        except Exception:
            pass
        return 0

    def get_top_moves(self, board, num_moves=5):
        """Get Stockfish's top N moves with evaluations.

        Uses the built-in get_top_moves() from the stockfish package, which
        correctly handles MultiPV internally. The custom loop that called
        get_best_move() in a loop was broken because get_best_move() always
        returns only the #1 move regardless of MultiPV.
        """
        def _inner():
            legal_count = len(list(board.legal_moves))
            if legal_count == 0:
                return []

            actual_num = min(num_moves, legal_count)
            self._sync_engine_to_fen(board.fen())
            self._engine.update_engine_parameters({"MultiPV": actual_num})

            try:
                # Built-in method that correctly returns MultiPV results
                raw_moves = self._engine.get_top_moves(actual_num)
            finally:
                self._ensure_multipv_1()

            moves = []
            for m in raw_moves:
                uci = m['Move']
                if uci in ('0-1', '1-0', 'resign', None, ''):
                    continue
                move = chess.Move.from_uci(uci)
                san = board.san(move)
                eval_cp = m['Centipawn'] if m['Centipawn'] is not None else 0
                if m['Mate'] is not None:
                    # Scale mate value to centipawn convention (mate_in_N * 10000)
                    # so the frontend can format it as +M3 instead of +0.03
                    eval_cp = m['Mate'] * 10000

                # Flip to White's perspective: Stockfish eval is from side-to-move's POV;
                # negate when Black to move so positive always = good for White.
                if board.turn == chess.BLACK:
                    eval_cp = -eval_cp

                moves.append({
                    'uci': uci,
                    'san': san,
                    'evaluation': eval_cp,
                    'depth': self._engine.get_depth() if hasattr(self._engine, 'get_depth') else self._depth,
                })
            return moves

        try:
            return self._safe_call(_inner)
        except Exception:
            return []

    def analyze_position(self, board):
        """Full position analysis for UI display.

        Single search: uses evaluate_legal_moves_batch for all moves,
        then picks top_moves from the same results. No redundant searches.
        """
        def _inner():
            legal_moves = list(board.legal_moves)
            eval_map = self.evaluate_legal_moves_batch(board, depth=self._depth)

            # Position eval = best move eval (from the single search). Both the
            # position eval and emitted move evaluations are WHITE-positive,
            # matching get_evaluation/get_top_moves; the engine's MultiPV map
            # is mover-relative, so negate every value for Black to move.
            best_cp = max(eval_map.values()) if eval_map else 0
            sign = 1 if board.turn == chess.WHITE else -1
            val = sign * best_cp

            move_analysis = []
            for m in legal_moves:
                uci = m.uci()
                cp_mover = eval_map.get(uci, 0)
                move_analysis.append({
                    'san': board.san(m),
                    'uci': uci,
                    'evaluation': sign * cp_mover,
                    '_mover_eval': cp_mover,
                })
            # Preserve best-first ordering from the mover's perspective before
            # dropping the helper key.
            move_analysis.sort(key=lambda x: x['_mover_eval'], reverse=True)
            for entry in move_analysis:
                del entry['_mover_eval']

            # Top moves come from the same eval_map — no second search needed
            top_moves = []
            seen = set()
            for entry in move_analysis[:5]:
                san = entry['san']
                if san not in seen:
                    seen.add(san)
                    top_moves.append({
                        'san': san,
                        'uci': entry['uci'],
                        'evaluation': entry['evaluation'],
                    })

            return {
                'evaluation': val,
                'evaluation_normalized': max(-1.0, min(1.0, val / 2000.0)),
                'depth': self._depth,
                'top_moves': top_moves,
                'move_analysis': move_analysis[:10],
                'num_legal_moves': len(legal_moves),
            }

        try:
            return self._safe_call(_inner)
        except Exception:
            return {
                'evaluation': 0,
                'evaluation_normalized': 0,
                'top_moves': [],
                'move_analysis': [],
                'num_legal_moves': 0,
            }

    def play_game(self, opponent_move_fn=None, max_moves=200):
        """Play a complete game, optionally with a custom opponent."""
        board = chess.Board()
        move_sans = []
        
        for _ in range(max_moves):
            if board.is_game_over():
                break
            
            if board.turn == chess.WHITE:
                uci = self.get_move(board)
            else:
                if opponent_move_fn:
                    uci = opponent_move_fn(board)
                else:
                    uci = self.get_move(board)
            
            if uci in ('0-1', '1-0', 'resign', None):
                break
            
            try:
                move = chess.Move.from_uci(uci)
                san = board.san(move)
                board.push(move)
                move_sans.append(san)
            except Exception:
                break
        
        if board.is_checkmate():
            result = '1-0' if board.turn == chess.BLACK else '0-1'
        elif board.is_insufficient_material() or board.is_fivefold_repetition() or board.can_claim_draw():
            result = '1/2-1/2'
        else:
            result = '1/2-1/2'

        # Build PGN from a fresh board (one replay loop; the old two-loop
        # version pushed every SAN onto board2 first, so the PGN loop started
        # from the final position and produced an empty movetext).
        board2 = chess.Board()
        game = chess.pgn.Game()
        game.headers["Result"] = result
        current = game
        for san in move_sans:
            try:
                m = board2.parse_san(san)
                current = current.add_variation(m)
                board2.push(m)
            except Exception:
                pass
        pgn = str(game)
        
        return {
            'moves': move_sans,
            'pgn': pgn,
            'result': result,
            'final_fen': board.fen(),
        }