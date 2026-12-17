"""Flask API for training management, live SSE streaming, and Stockfish integration."""
import copy
import logging
import os
import sys
import json
import time
import threading
import queue
import chess
from datetime import datetime
from collections import OrderedDict
from huggingface_hub import HfApi, login
from flask import Blueprint, jsonify, request, Response

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

import torch
torch.backends.cudnn.benchmark = True

from .trainer import Trainer, LOCAL_MODEL_DIR, MIN_BATCH_SIZE
from .tensorize import board_to_tensor
from .stockfish_engine import StockfishPlayer
from .critic_game import CriticGame
from .persistence import EventLog, MetricHistory, EvalHistory, OpeningTracker, ImprovementTracker, get_system_resources

training_bp = Blueprint('training', __name__)

trainer = None
training_thread = None
_lock = threading.Lock()
_training_lifecycle_lock = threading.Lock()
recent_games = []
sse_event_queue = queue.Queue(maxsize=5000)

# ---- PERSISTENT STORAGE ----
event_log = EventLog()
metric_history = MetricHistory()
eval_history = EvalHistory()
opening_tracker = OpeningTracker()
improvement_tracker = ImprovementTracker()

# ---- BROADCAST MANAGER ----
class StreamManager:
    """Manages SSE connections and broadcasts events from a queue."""
    def __init__(self, source_queue: queue.Queue):
        self.source_queue = source_queue
        self._client_queues = []
        self.lock = threading.Lock()
        # Start the background broadcaster
        threading.Thread(target=self._broadcast_loop, daemon=True).start()

    def _broadcast_loop(self):
        """Continuously pulls from source queue and pushes to all connected client queues.

        Events may contain a special ``_sse_event`` key that maps to an SSE
        ``event:`` field.  If present, the broadcast formats the message as::

            event: <_sse_event>
            data: <json-without-_sse_event>

        Otherwise it falls back to a plain ``data:`` message.
        """
        while True:
            try:
                event = self.source_queue.get(timeout=1.0)
                # Store to persistent event log
                try:
                    event_log.add({
                        'type': event.get('_sse_event', 'unknown'),
                        'data': {k: v for k, v in event.items() if k not in ('_sse_event',)},
                        'timestamp': event.get('timestamp', time.time()),
                    })
                except Exception:
                    pass
                # Extract optional SSE event name
                sse_name = event.pop('_sse_event', None)
                # Also strip internal-only keys before serialising
                event.pop('type', None)
                data = json.dumps(event)
                if sse_name:
                    msg = f"event: {sse_name}\ndata: {data}\n\n"
                else:
                    msg = f"data: {data}\n\n"
                with self.lock:
                    dead = []
                    for cq in self._client_queues:
                        try:
                            cq.put_nowait(msg)
                        except queue.Full:
                            dead.append(cq)
                    for dq in dead:
                        self._client_queues.remove(dq)
            except queue.Empty:
                continue
            except Exception as e:
                log.error(f'[STREAM] Broadcast error: {e}')

    def subscribe(self):
        """Return a per-client SSE generator for the Flask route."""
        client_queue = queue.Queue(maxsize=500)
        with self.lock:
            self._client_queues.append(client_queue)

        def generate():
            try:
                while True:
                    try:
                        msg = client_queue.get(timeout=15.0)
                        yield msg.encode('utf-8')
                    except queue.Empty:
                        # Send SSE keepalive comment so the connection stays open
                        yield b": keepalive\n\n"
            except GeneratorExit:
                with self.lock:
                    if client_queue in self._client_queues:
                        self._client_queues.remove(client_queue)
        return generate()

stream_manager = StreamManager(sse_event_queue)

# ---- GAME STATE ----
current_game_moves = []  # legacy: still used for main game status endpoint
current_game_status = "idle"

NUM_GAMES = 10  # 1 main + 9 side games
# Per-game state
game_moves = [[] for _ in range(NUM_GAMES)]
game_fens = ['' for _ in range(NUM_GAMES)]
game_statuses = ['idle' for _ in range(NUM_GAMES)]
game_locks = [threading.Lock() for _ in range(NUM_GAMES)]

# Lock-free snapshots for HTTP status endpoint (written by side games after releasing locks)
side_game_snapshots = [{'status': 'idle', 'moves': []} for _ in range(NUM_GAMES)]

# Per-game SF instances for side games (main game still uses shared _stockfish_instance)
_side_game_sfs = [None] * NUM_GAMES  # index 0 unused; 1-9 for side games

# ---- SINGLE SHARED STOCKFISH (main game) ----
_stockfish_instance = None
_stockfish_lock = threading.Lock()

# Side game execution state
_side_game_running = [False] * NUM_GAMES
_side_game_threads = [None] * NUM_GAMES
_side_game_event_queue = None  # threading.Queue, created in start_side_games
_side_game_event_consumer_thread = None
_side_game_evaluator = None
_side_game_stop_event = None
_side_game_consumer_stop = None
_side_game_lifecycle_lock = threading.Lock()
_side_games_lock = threading.Lock()
_side_games_completed = 0  # incremented when a side game finishes
_side_at_last_train = 0  # snapshot of _side_games_completed at last training batch

# Cycle tracking (read/written by _training_loop and train_status)
_games_this_cycle = 0
_steps_this_cycle = 0
_games_per_cycle = 10
_steps_per_cycle = 20

# ---- THROUGHPUT TRACKING ----
_throughput_start_time = time.time()
_throughput_games = 0
_throughput_positions = 0
_throughput_mcts_nodes = 0
_throughput_train_steps = 0

# ---- EVAL CACHE ----
# LRU cache: FEN -> {eval_cp, eval_norm, top_moves, move_analysis, timestamp}
eval_cache = OrderedDict()
eval_cache_lock = threading.Lock()
EVAL_CACHE_MAX = 2000
EVAL_CACHE_TTL = 600  # seconds

# ---- PERSISTENT STORAGE ----
CACHE_FILE = "eval_cache.json"
_LAST_CACHE_SAVE = 0.0
_CACHE_SAVE_INTERVAL = 30.0  # seconds between disk writes

def load_persistent_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            log.error(f'[CACHE] Error loading cache: {e}')
    return {}

def save_persistent_cache(cache):
    try:
        with open(CACHE_FILE, 'w') as f:
            json.dump(cache, f)
    except Exception as e:
        log.error(f'[CACHE] Error saving cache: {e}')

# Initialize persistent cache
persistent_cache = load_persistent_cache()

# ---- Default play mode ----
play_mode = 'critic'

def _classify_move_quality(diff_cp):
    """Classify move quality by centipawn difference from best."""
    if diff_cp <= 5:
        return 'best'
    if diff_cp <= 15:
        return 'good'
    if diff_cp <= 50:
        return 'ok'
    if diff_cp <= 200:
        return 'bad'
    return 'blunder'

def compute_eval_with_stockfish(board):
    """Compute Stockfish evaluation and top 5 moves for a board position.
    Uses the shared Stockfish instance — no subprocess spawning."""
    sf = get_stockfish()
    if sf is None:
        return {
            'eval_cp': 0,
            'eval_norm': 0.0,
            'top_moves': [],
            'move_analysis': [],
        }
    try:
        top_moves = sf.get_top_moves(board, num_moves=5)
        pos_eval = sf.get_evaluation(board)
        if pos_eval is None:
            return {
                'eval_cp': 0,
                'eval_norm': 0.0,
                'top_moves': [],
                'move_analysis': [],
            }
        eval_norm = max(-1.0, min(1.0, pos_eval / 2000.0))

        # Build move analysis (top 5 best moves)
        best_cp = top_moves[0]['evaluation'] if top_moves else 0
        move_analysis = []
        for m in top_moves:
            diff = best_cp - m['evaluation'] if best_cp >= 0 else m['evaluation'] - best_cp
            diff = abs(diff)
            quality = _classify_move_quality(diff)
            move_analysis.append({
                'san': m['san'],
                'uci': m['uci'],
                'evaluation': m['evaluation'],
                'quality': quality,
                'diff': diff,
            })

        return {
            'eval_cp': pos_eval,
            'eval_norm': eval_norm,
            'top_moves': top_moves,
            'move_analysis': move_analysis,
            'depth': sf.engine.get_depth() if hasattr(sf.engine, 'get_depth') else 12,
        }
    except Exception as e:
        log.error(f'[EVAL] Stockfish eval error: {e}')
        return {
            'eval_cp': 0,
            'eval_norm': 0.0,
            'top_moves': [],
            'move_analysis': [],
        }

def get_cached_eval(fen):
    """Get cached evaluation for a FEN, or None if expired/missing."""
    with eval_cache_lock:
        entry = eval_cache.get(fen)
        if entry and (time.time() - entry['timestamp']) < EVAL_CACHE_TTL:
            return entry

        # Check persistent cache
        if fen in persistent_cache:
            # Note: We don't have a timestamp for persistent entries,
            # so we treat them as valid but could implement a TTL if needed.
            return persistent_cache[fen]

        return None

def set_cached_eval(fen, eval_data):
    """Cache an evaluation result. LRU eviction when full. Throttles disk writes."""
    global _LAST_CACHE_SAVE
    eval_data['timestamp'] = time.time()
    with eval_cache_lock:
        if fen in eval_cache:
            eval_cache.move_to_end(fen)
        else:
            if len(eval_cache) >= EVAL_CACHE_MAX:
                eval_cache.popitem(last=False)
        eval_cache[fen] = eval_data

    # Update persistent cache (in-memory always)
    persistent_cache[fen] = eval_data
    # Throttle disk writes to every _CACHE_SAVE_INTERVAL seconds
    now = time.time()
    if now - _LAST_CACHE_SAVE >= _CACHE_SAVE_INTERVAL:
        save_persistent_cache(persistent_cache)
        _LAST_CACHE_SAVE = now

def get_or_compute_eval(board):
    """Get evaluation from cache or compute it. Always returns fresh data."""
    fen = board.fen()
    cached = get_cached_eval(fen)
    if cached:
        return cached
    result = compute_eval_with_stockfish(board)
    set_cached_eval(fen, result)
    return result

def get_trainer():
    global trainer
    if trainer is None:
        sf = get_stockfish()
        trainer = Trainer(stockfish=sf)
    return trainer

def get_stockfish():
    """Get the single shared Stockfish instance (lazy init)."""
    global _stockfish_instance
    if _stockfish_instance is None:
        with _stockfish_lock:
            if _stockfish_instance is None:
                _stockfish_instance = StockfishPlayer(depth=10, threads=2, hash_mb=256)
                log.info('[SF] Main Stockfish instance created')
    return _stockfish_instance

def _eager_init():
    """Initialize the trainer and all side games on boot."""
    global trainer
    try:
        sf = get_stockfish()
        trainer = Trainer(stockfish=sf)
        log.info('[BOOT] Trainer initialized eagerly')

        # Side game Stockfish instances (None for NN-only)
        for i in range(1, NUM_GAMES):
            _side_game_sfs[i] = None
            log.info(f'[SF] Side game {i} configured for NN-only')

    except Exception as e:
        log.error(f'[BOOT] Eager init failed: {e}')
        import traceback
        traceback.print_exc()

def _side_game_worker(gid, model, num_mcts_simulations, shared_evaluator, event_queue, buffer, stop_event):
    """Entry point for a side-game thread.

    Runs in a daemon thread with its own MCTS tree, sharing a single
    BatchEvaluator (and therefore a single GPU model) with all other
    side games.  The shared evaluator batches NN forward passes across
    all games for maximum GPU throughput.

    Args:
        gid: game index (1-9)
        model: shared ChessNet model on GPU (read-only during inference)
        num_mcts_simulations: MCTS simulations per move
        shared_evaluator: shared BatchEvaluator for all side games
        event_queue: threading.Queue to send events back to main process
        buffer: TrainingBuffer — side game examples are added here after
                each completed game so they contribute to training.
    """
    global _side_games_completed
    from .selfplay import SelfPlayGame

    log.info(f'[SIDE-GAME {gid}] Thread started')

    # Each game gets its own SelfPlayGame (own MCTS tree) but shares the evaluator
    sp = SelfPlayGame(
        model,
        num_mcts_simulations=num_mcts_simulations,
        max_moves=200,
        stockfish=None,
        use_stockfish=False,
        evaluator=shared_evaluator,
    )

    while not stop_event.is_set():
        try:
            board = chess.Board()
            log.info(f'[SIDE-GAME {gid}] New game started')

            # Notify frontend that a new game started
            event_queue.put({
                "type": "game_start",
                "game_id": gid,
                "timestamp": time.time(),
            })

            def on_move_callback(moves):
                event_queue.put({
                    "type": "move",
                    "game_id": gid,
                    "moves": moves,
                    "status": "playing",
                    "timestamp": time.time(),
                })

            game_data = sp.play(on_move=on_move_callback)

            # Contribute training examples to the shared buffer
            examples = game_data.get('examples', [])
            if examples:
                buffer.add(examples)
                log.info(f'[SIDE-GAME {gid}] Added {len(examples)} training examples to buffer')

            # Add a small delay so the game is watchable on the stream


            event_queue.put({
                "type": "finished",
                "game_id": gid,
                "moves": game_data['moves'],
                "result": game_data['result'],
                "status": "finished",
                "timestamp": time.time(),
            })
            with _side_games_lock:
                _side_games_completed += 1
            log.info(f'[SIDE-GAME {gid}] Game finished: {game_data["result"]}')
            stop_event.wait(1.0)

        except Exception as e:
            log.error(f'[SIDE-GAME {gid}] Thread error: {e}')
            import traceback
            traceback.print_exc()
            stop_event.wait(5.0)


def _side_game_event_consumer(event_queue, stop_event):
    """Background thread that reads side-game events and feeds the SSE queue."""
    while not stop_event.is_set():
        try:
            try:
                event = event_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            etype = event.get("type")
            gid = event["game_id"]

            if etype == "game_start":
                side_game_snapshots[gid] = {"status": "playing", "moves": []}
                try:
                    sse_event_queue.put_nowait({
                        "_sse_event": "game_start",
                        "game_id": gid,
                        "timestamp": event.get("timestamp"),
                    })
                except queue.Full:
                    log.warning('[SSE] Queue full, dropping game_start event')

            elif etype == "move":
                moves = event["moves"]
                side_game_snapshots[gid] = {"status": "playing", "moves": moves}
                # Send as SSE 'game_progress' event
                try:
                    sse_event_queue.put_nowait({
                        "_sse_event": "game_progress",
                        "game_id": gid,
                        "move": moves[-1],  # single latest SAN for smooth animation
                        "status": "playing",
                        "timestamp": event.get("timestamp"),
                    })
                except queue.Full:
                    log.warning('[SSE] Queue full, dropping move event')

            elif etype == "finished":
                moves = event["moves"]
                side_game_snapshots[gid] = {"status": "finished", "moves": moves}
                recent_games.append({
                    "result": event["result"],
                    "moves": event["moves"][:20],
                    "timestamp": event["timestamp"],
                    "game_num": gid + 1,
                    "mode": "critic" if event.get("status") == "finished" else "self-play",
                })
                if len(recent_games) > 100:
                    recent_games.pop(0)
                # Send as SSE 'game_progress' event
                try:
                    sse_event_queue.put_nowait({
                        "_sse_event": "game_progress",
                        "game_id": gid,
                        "moves": moves,
                        "result": event["result"],
                        "status": "finished",
                        "timestamp": event.get("timestamp"),
                    })
                except queue.Full:
                    log.warning('[SSE] Queue full, dropping finished event')

        except Exception:
            stop_event.wait(0.1)


def _shutdown_side_games(join_timeout: float = 5.0) -> bool:
    """Stop the current side-game generation and wait for its threads.

    Returns True only when every worker/consumer exited and the shared
    evaluator/queue were torn down. On timeout the globals stay intact so a
    new generation cannot rebind state while old threads are still alive.
    """
    global _side_game_event_queue, _side_game_event_consumer_thread
    global _side_game_threads, _side_game_running, _side_game_evaluator
    global _side_game_stop_event, _side_game_consumer_stop

    stop_event = _side_game_stop_event
    if stop_event is not None:
        stop_event.set()
    for gid in range(1, NUM_GAMES):
        _side_game_running[gid] = False
        t = _side_game_threads[gid]
        if t is not None and t.is_alive():
            t.join(timeout=join_timeout)
    alive_workers = [
        gid
        for gid in range(1, NUM_GAMES)
        if _side_game_threads[gid] is not None and _side_game_threads[gid].is_alive()
    ]
    consumer_stop = _side_game_consumer_stop
    if consumer_stop is not None:
        consumer_stop.set()
    consumer = _side_game_event_consumer_thread
    if consumer is not None and consumer.is_alive():
        consumer.join(timeout=join_timeout)
    consumer_alive = consumer is not None and consumer.is_alive()
    if alive_workers or consumer_alive:
        log.error(
            '[SIDE-GAME] shutdown timed out (workers=%s consumer_alive=%s); '
            'refusing to rebind side-game state',
            alive_workers,
            consumer_alive,
        )
        return False
    evaluator = _side_game_evaluator
    if evaluator is not None:
        try:
            evaluator.close()
        except Exception:
            log.debug('[SIDE-GAME] evaluator close failed', exc_info=True)
    _side_game_evaluator = None
    _side_game_event_queue = None
    _side_game_event_consumer_thread = None
    _side_game_consumer_stop = None
    _side_game_stop_event = None
    for gid in range(1, NUM_GAMES):
        _side_game_threads[gid] = None
    return True


def start_side_games(trainer):
    """Start all side game workers (indices 1-9), one generation at a time."""
    from .selfplay import BatchEvaluator

    global _side_game_event_queue, _side_game_event_consumer_thread
    global _side_game_running, _side_game_threads, _side_game_evaluator
    global _side_game_stop_event, _side_game_consumer_stop

    with _side_game_lifecycle_lock:
        if not _shutdown_side_games():
            log.error('[SIDE-GAME] previous generation still alive; not starting')
            return False
        stop_event = threading.Event()
        consumer_stop = threading.Event()
        event_queue = queue.Queue()
        consumer = threading.Thread(
            target=_side_game_event_consumer,
            args=(event_queue, consumer_stop),
            daemon=True,
            name="side-game-events",
        )
        consumer.start()

        # Side games run concurrently with the training loop's optimizer
        # steps / model mutation: give them a frozen eval copy so inference
        # never races with training or mutates BatchNorm statistics.
        model = copy.deepcopy(trainer.model)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        shared_evaluator = BatchEvaluator(model, batch_size=512, max_wait_time=0.010)

        _side_game_stop_event = stop_event
        _side_game_consumer_stop = consumer_stop
        _side_game_event_queue = event_queue
        _side_game_event_consumer_thread = consumer
        _side_game_evaluator = shared_evaluator

        num_sims = 350  # per side game

        for gid in range(1, NUM_GAMES):
            if _side_game_threads[gid] and _side_game_threads[gid].is_alive():
                continue

            _side_game_running[gid] = True
            t = threading.Thread(
                target=_side_game_worker,
                args=(
                    gid,
                    model,
                    num_sims,
                    shared_evaluator,
                    event_queue,
                    trainer.buffer,
                    stop_event,
                ),
                daemon=True,
                name=f"side-game-{gid}",
            )
            t.start()
            _side_game_threads[gid] = t
            log.info(f'[SIDE-GAME] Started thread {gid} (sims={num_sims})')
    return True

@training_bp.route('/api/train/status')
def train_status():
    """Return training status and live game state."""
    t = get_trainer()
    status = t.get_status()

    # Include all side games (idle, playing, finished) so frontend can seed them all
    side_games_status = []
    for gid in range(1, NUM_GAMES):
        snap = side_game_snapshots[gid]
        side_games_status.append({
            'game_id': gid,
            'status': snap['status'],
            'moves': snap['moves'],
        })

    status['side_games'] = side_games_status
    with _side_games_lock:
        status['side_games_completed'] = _side_games_completed
    status['cycle'] = {
        'games_this_cycle': _games_this_cycle,
        'games_per_cycle': _games_per_cycle,
        'steps_this_cycle': _steps_this_cycle,
        'steps_per_cycle': _steps_per_cycle,
        'min_buffer_for_train': MIN_BATCH_SIZE,
    }
    status['current_game'] = {
        'status': current_game_status,
        'moves': current_game_moves,
    }

    status['recent_games'] = recent_games[-20:]

    # Add system resources
    try:
        status['resources'] = get_system_resources()
    except Exception as e:
        log.warning(f'[STATUS] Failed to get resources: {e}')
        status['resources'] = None

    # Add top openings
    try:
        status['top_openings'] = opening_tracker.get_top_openings(10)
    except Exception:
        status['top_openings'] = []

    # Add recent improvements
    try:
        status['recent_improvements'] = improvement_tracker.get_recent(5)
    except Exception:
        status['recent_improvements'] = []

    return jsonify(status)


@training_bp.route('/api/train/start', methods=['POST'])
def train_start():
    """Start the training loop in a background thread."""
    global training_thread
    global _games_per_cycle, _steps_per_cycle
    raw_body = request.get_data(cache=True)
    if not raw_body or not raw_body.strip():
        data = {}
    else:
        data = request.get_json(silent=True, force=True)
        if data is None:
            return jsonify({"error": "malformed JSON body"}), 400
    if not isinstance(data, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    games_per_cycle = data.get('games_per_cycle', 10)
    steps_per_cycle = data.get('steps_per_cycle', 20)
    mcts_sims = data.get('mcts_simulations', 400)
    use_stockfish = data.get('use_stockfish', True)
    if not isinstance(use_stockfish, bool):
        return jsonify({"error": "use_stockfish must be a boolean"}), 400

    for name, value in (
        ('games_per_cycle', games_per_cycle),
        ('steps_per_cycle', steps_per_cycle),
        ('mcts_simulations', mcts_sims),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return jsonify({"error": f"{name} must be a positive integer"}), 400

    with _training_lifecycle_lock:
        if training_thread and training_thread.is_alive():
            return jsonify({"status": "already running"})

        t = get_trainer()
        # Inputs are validated before mutating globals or starting a thread: a bad
        # value must never leave trainer.running stuck True.
        _games_per_cycle = games_per_cycle
        _steps_per_cycle = steps_per_cycle

        # Reconfigure MCTS simulations if the selfplay engine supports it
        try:
            t.selfplay.num_mcts_simulations = mcts_sims
        except AttributeError:
            pass

        # Train a few steps after each batch of 10 total games (1 main + 9 side)
        steps_per_batch = max(1, steps_per_cycle // games_per_cycle)

        def _training_loop():
            global training_thread, _games_this_cycle, _steps_this_cycle, _games_per_cycle, _steps_per_cycle
            global _side_at_last_train
            global _throughput_games, _throughput_positions, _throughput_train_steps
            try:
                t.running = True
                _throughput_start_time = time.time()
                while t.running:
                    t.status = "critic" if use_stockfish else "self-play"

                    # Notify frontend that a new main game is starting
                    try:
                        sse_event_queue.put_nowait({
                            "_sse_event": "game_start",
                            "game_id": 0,
                            "timestamp": time.time(),
                        })
                    except queue.Full:
                        pass

                    global current_game_status, current_game_moves
                    current_game_status = "playing"

                    def on_move_callback(moves):
                        global current_game_moves, _throughput_positions
                        current_game_moves = moves
                        _throughput_positions += 1
                        try:
                            sse_event_queue.put_nowait({
                                "_sse_event": "game_progress",
                                "game_id": 0,
                                "move": moves[-1],  # single latest SAN for smooth animation
                                "status": "playing",
                                "timestamp": time.time(),
                            })
                        except queue.Full:
                            pass

                    # ── Play ONE game ──
                    game_data = t.play_game(on_move=on_move_callback)
                    result = game_data.get('result', '*')
                    moves = game_data.get('moves', [])
                    _throughput_games += 1

                    current_game_moves = moves
                    recent_games.append({
                        'result': result,
                        'moves': moves[:20],
                        'timestamp': time.time(),
                        'game_num': 1,
                        'mode': 'critic' if use_stockfish else 'self-play',
                    })
                    if len(recent_games) > 100:
                        recent_games.pop(0)

                    # Track opening for this game
                    try:
                        opening_tracker.record_game(moves, result, result == '1-0')
                    except Exception as e:
                        log.warning(f'[TRAINING] Opening tracking error: {e}')

                    # Check for improvements
                    try:
                        prev_elo = t.estimate_elo()
                        sf_results = t._sf_results
                        total_sf = len(sf_results)
                        wins_sf = sum(1 for r in sf_results[-10:] if r == 1.0)
                        prev_win_rate = (wins_sf / max(total_sf, 1)) * 100
                        prev_loss = t.loss

                        # After game, check new values
                        curr_elo = t.estimate_elo()
                        curr_sf_results = t._sf_results
                        curr_wins = sum(1 for r in curr_sf_results[-10:] if r == 1.0)
                        curr_win_rate = (curr_wins / max(len(curr_sf_results), 1)) * 100
                        curr_loss = t.loss

                        improvement_tracker.check_and_record(
                            prev_elo, curr_elo,
                            prev_win_rate, curr_win_rate,
                            prev_loss, curr_loss,
                        )
                    except Exception as e:
                        log.warning(f'[TRAINING] Improvement tracking error: {e}')

                    # Record game metrics to history
                    metric_history.record({
                        'loss': t.loss,
                        'policy_loss': t.policy_loss,
                        'value_loss': t.value_loss,
                        'elo': t.estimate_elo(),
                        'buffer_size': len(t.buffer),
                        'games_played': t.games_played,
                    })

                    # Push game-finished event to SSE
                    try:
                        elapsed = time.time() - _throughput_start_time
                        games_per_hour = (_throughput_games / elapsed * 3600) if elapsed > 0 else 0
                        positions_per_sec = (_throughput_positions / elapsed) if elapsed > 0 else 0
                        train_steps_per_sec = (_throughput_train_steps / elapsed) if elapsed > 0 else 0

                        sse_event_queue.put_nowait({
                            "_sse_event": "game_progress",
                            "game_id": 0,
                            "moves": moves,
                            "result": result,
                            "status": "finished",
                            "timestamp": time.time(),
                        })
                        sse_event_queue.put_nowait({
                            "_sse_event": "status_update",
                            "data": {
                                "status": "playing",
                                "games_played": t.games_played,
                                "result": result,
                                "buffer_size": len(t.buffer),
                                "loss": t.loss,
                                "policy_loss": t.policy_loss,
                                "value_loss": t.value_loss,
                                "step": t.step,
                                "estimated_elo": t.estimate_elo(),
                                "throughput": {
                                    "games_per_hour": round(games_per_hour, 1),
                                    "positions_per_sec": round(positions_per_sec, 0),
                                    "train_steps_per_sec": round(train_steps_per_sec, 1),
                                },
                                "cycle": {
                                    "games_this_cycle": _games_this_cycle,
                                    "games_per_cycle": _games_per_cycle,
                                    "steps_this_cycle": _steps_this_cycle,
                                    "steps_per_cycle": _steps_per_cycle,
                                    "min_buffer_for_train": MIN_BATCH_SIZE,
                                },
                            },
                        })
                    except queue.Full:
                        log.warning('[SSE] Queue full, dropping training events')

                    # ── Train only when 10 total games have completed ──
                    with _side_games_lock:
                        side_completed = _side_games_completed
                        side_at_last_train = _side_at_last_train
                    total_games = t.games_played + side_completed
                    if total_games >= side_at_last_train + 10:
                        _games_this_cycle += 1
                        with _side_games_lock:
                            _side_at_last_train += 10

                        for _ in range(steps_per_batch):
                            if not t.running:
                                break
                            training_result = t.train_step()
                            if training_result:
                                _steps_this_cycle += 1
                                _throughput_train_steps += 1
                                # Record training metrics
                                metric_history.record({
                                    'loss': training_result['loss'],
                                    'policy_loss': training_result.get('policy_loss'),
                                    'value_loss': training_result.get('value_loss'),
                                    'elo': t.estimate_elo(),
                                    'buffer_size': training_result.get('buffer_size', 0),
                                    'games_played': t.games_played,
                                })
                                try:
                                    sse_event_queue.put_nowait({
                                        "_sse_event": "status_update",
                                        "data": {
                                            "status": "training",
                                            "step": training_result['step'],
                                            "loss": training_result['loss'],
                                            "policy_loss": training_result.get('policy_loss'),
                                            "value_loss": training_result.get('value_loss'),
                                            "buffer_size": training_result.get('buffer_size', 0),
                                            "estimated_elo": t.estimate_elo(),
                                            "cycle": {
                                                "games_this_cycle": _games_this_cycle,
                                                "games_per_cycle": _games_per_cycle,
                                                "steps_this_cycle": _steps_this_cycle,
                                                "steps_per_cycle": _steps_per_cycle,
                                                "min_buffer_for_train": MIN_BATCH_SIZE,
                                            },
                                        },
                                    })
                                except queue.Full:
                                    pass

                        # ── Checkpoint at cycle boundary ──
                        if _games_this_cycle >= games_per_cycle:
                            t.save_checkpoint()
                            t.status = "idle"
                            try:
                                sse_event_queue.put_nowait({
                                    "_sse_event": "status_update",
                                    "data": {
                                        "status": "idle",
                                        "games_played": t.games_played,
                                        "step": t.step,
                                        "cycle": {
                                            "games_this_cycle": _games_this_cycle,
                                            "games_per_cycle": _games_per_cycle,
                                            "steps_this_cycle": _steps_this_cycle,
                                            "steps_per_cycle": _steps_per_cycle,
                                            "min_buffer_for_train": MIN_BATCH_SIZE,
                                        },
                                    },
                                })
                            except queue.Full:
                                pass
                            _games_this_cycle = 0
                            _steps_this_cycle = 0

            except Exception as e:
                log.error(f'[TRAINING] Loop error: {e}')
                t.status = "error"
            finally:
                t.running = False

        training_thread = threading.Thread(target=_training_loop, daemon=True)
        training_thread.start()
        log.info('[TRAINING] Training loop started')
        return jsonify({"status": "started"})


@training_bp.route('/api/train/stop', methods=['POST'])
def train_stop():
    """Stop the training loop."""
    with _training_lifecycle_lock:
        t = get_trainer()
        t.running = False
        t.status = "stopped"
    log.info('[TRAINING] Training loop stopped')
    return jsonify({"status": "stopped"})


@training_bp.route('/api/train/stream')
def train_stream():
    """SSE stream for real-time game updates."""
    return Response(stream_manager.subscribe(), mimetype='text/event-stream')

@training_bp.route('/api/train/evaluate', methods=['POST'])
def train_evaluate():
    """Quick Stockfish evaluation for the current position (used by frontend)."""
    data = request.get_json(silent=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    fen = data.get('fen', chess.STARTING_FEN)
    if not isinstance(fen, str):
        return jsonify({"error": "Invalid FEN"}), 400
    try:
        board = chess.Board(fen)
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid FEN"}), 400
    if not board.is_valid():
        return jsonify({"error": "Invalid FEN"}), 400

    result = get_or_compute_eval(board)
    return jsonify({
        'stockfish': {
            'centipawns': result.get('eval_cp', 0),
            'depth': result.get('depth', 10),
        },
        'top_moves': result.get('top_moves', []),
        'cached': 'timestamp' in result,
    })

@training_bp.route('/api/train/analyze', methods=['POST'])
def train_analyze():
    """Full Stockfish analysis — served from cache or shared Stockfish (NO temp instance)."""
    data = request.get_json(silent=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    fen = data.get('fen', chess.STARTING_FEN)
    if not isinstance(fen, str):
        return jsonify({"error": "Invalid FEN"}), 400
    try:
        board = chess.Board(fen)
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid FEN"}), 400
    if not board.is_valid():
        return jsonify({"error": "Invalid FEN"}), 400

    # Try cache first
    cached = get_cached_eval(fen)
    if cached:
        return jsonify({
            'evaluation': cached['eval_cp'],
            'evaluation_normalized': cached['eval_norm'],
            'top_moves': cached['top_moves'],
            'move_analysis': cached['move_analysis'],
            'depth': cached.get('depth', 10),
            'cached': True
        })

    # Compute via shared instance
    result = get_or_compute_eval(board)

    return jsonify({
        'evaluation': result['eval_cp'],
        'evaluation_normalized': result['eval_norm'],
        'top_moves': result['top_moves'],
        'move_analysis': result['move_analysis'],
        'depth': result.get('depth', 10),
        'cached': False
    })

@training_bp.route('/api/train/games')
def train_games():
    return jsonify({"games": recent_games[:20]})

@training_bp.route('/api/train/push', methods=['POST'])
def train_push():
    t = get_trainer()
    success = t.push_checkpoint()
    return jsonify({
        "status": "pushed" if success else "failed",
    })

@training_bp.route('/api/train/model')
def download_model():
    model_path = os.path.join(LOCAL_MODEL_DIR, 'checkpoint.pt')
    if not os.path.exists(model_path):
        return jsonify({"error": "No model available"}), 404
    from flask import send_file
    return send_file(model_path, mimetype='application/octet-stream')

@training_bp.route('/api/train/events')
def train_events():
    """Return persistent historical events for the log viewer."""
    limit = request.args.get('limit', 500, type=int)
    events = event_log.get_all(limit=limit)
    return jsonify({"events": events, "total": len(event_log.get_all())})

@training_bp.route('/api/train/metrics')
def train_metrics():
    """Return metric history for sparkline charts."""
    key = request.args.get('key', None)
    limit = request.args.get('limit', 100, type=int)
    if key:
        history = metric_history.get_history(key, limit=limit)
        return jsonify({key: history})
    else:
        all_history = metric_history.get_all()
        return jsonify(all_history)

@training_bp.route('/api/train/resources')
def train_resources():
    """Return current system resource usage."""
    resources = get_system_resources()
    return jsonify(resources)

@training_bp.route('/api/train/eval-history')
def train_eval_history():
    """Return per-move evaluation history for charting."""
    which = request.args.get('which', 'current')  # 'current' or 'last'
    if which == 'last':
        history = eval_history.get_last_game()
    else:
        history = eval_history.get_current_game()
    return jsonify({"history": history})

@training_bp.route('/api/train/openings')
def train_openings():
    """Return opening frequency statistics."""
    return jsonify({"openings": opening_tracker.get_top_openings(20)})

@training_bp.route('/api/train/improvements')
def train_improvements():
    """Return recent improvement records."""
    return jsonify({"improvements": improvement_tracker.get_recent(20)})

@training_bp.route('/api/train/reset', methods=['POST'])
def train_reset():
    global trainer, recent_games, current_game_moves, training_thread
    global _side_game_running, _side_game_threads, side_game_snapshots
    global _side_games_completed, _side_at_last_train
    global sse_event_queue, _side_game_event_queue

    with _training_lifecycle_lock:
        # 1. Stop training loop
        if trainer is not None:
            trainer.running = False
        if training_thread is not None and training_thread.is_alive():
            training_thread.join(timeout=10)
            if training_thread.is_alive():
                log.error('[RESET] training loop did not stop within 10s; reset aborted')
                return jsonify({"error": "training loop did not stop; reset aborted"}), 500
        training_thread = None
        log.info('[RESET] Training loop stopped')

        # 2. Stop side game threads (explicit shutdown + evaluator close; do not
        # rebind globals while old threads are still alive).
        with _side_game_lifecycle_lock:
            stopped = _shutdown_side_games()
        if not stopped:
            return jsonify({"error": "side games did not stop; reset aborted"}), 500
        with _side_games_lock:
            _side_games_completed = 0
            _side_at_last_train = 0
        log.info('[RESET] Side game threads stopped')

        # 3. Side-game queue was detached by _shutdown_side_games.

        # 4. Delete all checkpoint files
        import glob
        for f in glob.glob(os.path.join(LOCAL_MODEL_DIR, '*.pt')):
            os.remove(f)
            log.info(f'[RESET] Deleted checkpoint: {f}')

        # 5. Clear state
        trainer = None
        recent_games = []
        current_game_moves = []
        for gid in range(NUM_GAMES):
            side_game_snapshots[gid] = {"status": "idle", "moves": []}
        log.info('[RESET] State cleared')

        # 6. Drain SSE queue
        if sse_event_queue is not None:
            while not sse_event_queue.empty():
                try:
                    sse_event_queue.get_nowait()
                except queue.Empty:
                    break

        # 7. Clear eval cache
        with eval_cache_lock:
            eval_cache.clear()

        return jsonify({"status": "reset", "message": "Training fully reset. Use POST /api/train/start to begin fresh."}), 200

def init_and_start(trainer_ref=None):
    """Initialize the trainer and start side games.

    Must be called explicitly (not from module-level code).
    """
    global trainer
    if trainer_ref is not None:
        trainer = trainer_ref
    _eager_init()
    start_side_games(trainer)
