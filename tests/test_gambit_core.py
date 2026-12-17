"""gambit_core correctness gates (FS-7).

python-chess is the oracle: standard perft suite via the Rust binding, plus
randomized differential fuzzing of movegen / FEN state / encoder / legal masks
against ``training.encoder`` (the bit-exact ground truth) on random legal walks
from varied start positions (castling, en passant and promotion rich).
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess
import numpy as np
import pytest

import gambit_core
from tests.test_training_mcts import keyed_rust_callback, requires_rust_search
from training.encoder import encode_state, encode_v2, legal_mask, legal_move_map

PERFT_STARTPOS = [20, 400, 8902, 197_281, 4_865_609]
PERFT_KIWIPETE = [48, 2039, 97_862]
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

# CPW standard perft suite (positions 3-6) at depths that keep pytest fast.
PERFT_SUITE = [
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2812, 43_238, 674_624]),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", [6, 264, 9467, 422_333]),
    ("r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", [6, 264, 9467]),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", [44, 1486, 62_379]),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", [46, 2079, 89_890]),
]

# Varied, feature-rich start positions for the random walks.
WALK_STARTS = [
    chess.STARTING_FEN,
    KIWIPETE,
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",  # castling-rich
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",  # ep-rich
    "2k5/4P3/8/8/8/8/8/2K5 w - - 0 1",  # promotion-rich
    "kn1r4/2P5/8/8/8/8/8/K7 w - - 0 1",  # capture-underpromotion-rich
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",  # pinned-pawn / ep edge cases
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
]

NUM_WALK_GAMES = 44
MAX_WALK_PLIES = 80


def raw_fen(board: chess.Board) -> str:
    """python-chess FEN with the RAW en-passant field.

    python-chess always drops ep squares no enemy pawn can capture (its
    ``"legal"``/``"fen"`` FEN modes), but ``board.ep_square`` — and therefore
    ``training.encoder`` plane 28 and ``gambit_core``'s raw ep state — is set
    unconditionally after any double push. Re-inject it so the FEN handed to
    Rust carries exactly the state the Python encoder sees.
    """
    parts = board.fen().split()
    if board.ep_square is not None:
        parts[3] = chess.SQUARE_NAMES[board.ep_square]
    return " ".join(parts)


def replay_history(root_fen: str, moves: list[str]) -> list[chess.Board]:
    """Most-recent-first history list (t-1, t-2, ...) for the position reached
    by playing `moves` from `root_fen` (a FEN-constructed board has no move
    stack, so the root must be passed explicitly)."""
    replay = chess.Board(root_fen)
    chronological: list[chess.Board] = []
    for uci in moves:
        chronological.append(replay.copy())
        replay.push_uci(uci)
    chronological.reverse()
    return chronological


def walk_random_game(start_fen: str, rng: random.Random):
    """Yield (python_board, uci_chosen) for each position of a random legal game.

    Promotions are over-sampled (50% of the time when available) so the
    underpromotion planes get real coverage.
    """
    board = chess.Board(start_fen)
    yield board, None
    for _ in range(MAX_WALK_PLIES):
        moves = list(board.legal_moves)
        if not moves:
            return
        promos = [m for m in moves if m.promotion]
        if promos and rng.random() < 0.5:
            move = rng.choice(promos)
        else:
            move = rng.choice(moves)
        board.push(move)
        yield board, move.uci()
        if board.is_game_over():
            return


class TestApiSurface:
    def test_version_and_module(self):
        assert gambit_core.__version__

    def test_default_board_is_startpos(self):
        assert gambit_core.Board().fen() == chess.STARTING_FEN
        assert gambit_core.Board.from_fen(chess.STARTING_FEN).fen() == chess.STARTING_FEN

    def test_bad_fen_raises(self):
        with pytest.raises(ValueError):
            gambit_core.Board("not a fen at all!!")
        with pytest.raises(ValueError):
            gambit_core.Board("8/8/8/8/8/8/8/8 w - - 0 1")  # no kings

    def test_illegal_move_raises(self):
        board = gambit_core.Board()
        with pytest.raises(ValueError):
            board.make_move("e2e5")
        with pytest.raises(ValueError):
            board.make_move("e1g1")  # castling blocked by pieces
        with pytest.raises(ValueError):
            board.make_move("nonsense")

    def test_move_counters(self):
        b = gambit_core.Board()
        assert b.turn is True and b.fullmove_number == 1
        b = b.make_move("e2e4")
        assert b.turn is False and b.halfmove_clock == 0
        b = b.make_move("g8f6")
        assert b.turn is True and b.halfmove_clock == 1 and b.fullmove_number == 2

    def test_non_ascii_uci_is_rejected_not_a_panic(self):
        b = gambit_core.Board()
        for uci in ("aé1", "é2e4", "e2e4é"):
            with pytest.raises(ValueError):
                b.make_move(uci)
            with pytest.raises(ValueError):
                gambit_core.make_move(chess.STARTING_FEN, uci)
            with pytest.raises(ValueError):
                gambit_core.step_batch([chess.STARTING_FEN], [uci])

    def test_fullmove_zero_clamps_to_one(self):
        b = gambit_core.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 0")
        assert b.fullmove_number == 1
        assert b.fen().endswith(" 0 1")

    def test_fen_turn_and_castling_grammar_matches_python_chess(self):
        base = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
        for bad_turn in ("W", "B", "white"):
            with pytest.raises(ValueError):
                gambit_core.Board(f"{base} {bad_turn} KQkq - 0 1")
        for bad_castle in ("X", "KQx", "qK", "KQkqK"):
            with pytest.raises(ValueError):
                gambit_core.Board(f"{base} w {bad_castle} - 0 1")
        assert gambit_core.Board(f"{base} w HAha - 0 1").fen().split()[2] == "KQkq"
        assert gambit_core.Board(f"{base} w KK - 0 1").fen().split()[2] == "K"

    def test_fen_partial_fields_and_stale_castling_match_python_chess(self):
        placement = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
        cases = [
            placement,
            f"{placement} b",
            f"{placement} w",
            f"{placement} w KQkq",
            "4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1",
            "r3k3/8/8/8/8/8/8/R3K3 w KQkq - 0 1",
        ]
        for fen in cases:
            oracle = chess.Board(fen)
            rust = gambit_core.Board(fen)
            assert rust.fen() == oracle.fen(), fen

    def test_copy_on_make(self):
        b = gambit_core.Board()
        b2 = b.make_move("e2e4")
        assert b.fen() == chess.STARTING_FEN
        assert b2.fen() != chess.STARTING_FEN


class TestPerft:
    @pytest.mark.parametrize("depth,expected", list(enumerate(PERFT_STARTPOS, start=1)))
    def test_startpos(self, depth, expected):
        assert gambit_core.perft(chess.STARTING_FEN, depth) == expected

    @pytest.mark.parametrize("depth,expected", list(enumerate(PERFT_KIWIPETE, start=1)))
    def test_kiwipete(self, depth, expected):
        assert gambit_core.perft(KIWIPETE, depth) == expected

    @pytest.mark.parametrize("fen,expected", PERFT_SUITE)
    def test_standard_suite(self, fen, expected):
        for depth, nodes in enumerate(expected, start=1):
            assert gambit_core.perft(fen, depth) == nodes, f"{fen} at depth {depth}"

    def test_perft_terminal_positions(self):
        # Checkmate (fool's mate): perft(1) == 0.
        mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
        assert gambit_core.perft(mate, 1) == 0
        # Stalemate: perft(1) == 0.
        stale = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
        assert gambit_core.perft(stale, 1) == 0

    def test_perft_depth_is_bounded(self):
        with pytest.raises(ValueError):
            gambit_core.perft(chess.STARTING_FEN, 999)
        with pytest.raises(ValueError):
            gambit_core.Board().perft(999)


class TestBoardState:
    def test_castling_rights_cleared(self):
        b = gambit_core.Board()
        b = b.make_move("a2a3").make_move("a7a6").make_move("a1a2")
        # White rook left a1: queenside right gone.
        assert "Q" not in b.fen().split()[2]
        b = b.make_move("a8a7")  # black rook leaves a8: black queenside gone
        assert "q" not in b.fen().split()[2]
        b = b.make_move("h2h3").make_move("h7h6").make_move("h1h2")
        # White rook left h1: kingside right gone; only black kingside left.
        assert b.fen().split()[2] == "k"

    def test_ep_square_raw(self):
        # python-chess keeps ep_square after ANY double push; so must we.
        py = chess.Board()
        py.push_san("e4")
        b = gambit_core.Board().make_move("e2e4")
        assert b.fen().split()[3] == "e3"
        # raw_fen() re-injects the ep field python-chess's FEN writer drops
        # (no black pawn can capture on e3 yet).
        assert raw_fen(py).split()[3] == "e3"
        assert raw_fen(py) == b.fen()

    def test_en_passant_capture(self):
        b = gambit_core.Board()
        b = b.make_move("e2e4").make_move("a7a6").make_move("e4e5").make_move("d7d5")
        assert "e5d6" in b.legal_moves()
        b = b.make_move("e5d6")
        assert b.fen().split()[0] == "rnbqkbnr/1pp1pppp/p2P4/8/8/8/PPPP1PPP/RNBQKBNR"

    def test_inconsistent_ep_fen_matches_python_without_phantom_moves(self):
        # White to move with an ep target on the black-side rank is accepted
        # by python-chess but must not generate phantom en-passant captures.
        fen = "4k3/8/8/3PpP2/8/8/8/4K3 w - - e3 0 1"
        py = chess.Board(fen)
        rust = gambit_core.Board(fen)
        assert rust.fen() == raw_fen(py)
        assert set(rust.legal_moves()) == {m.uci() for m in py.legal_moves}
        assert not {"d5e6", "f5e6"} & set(rust.legal_moves())

    def test_in_check(self):
        mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
        assert gambit_core.Board(mate).in_check() is True
        assert gambit_core.Board().in_check() is False

    def test_terminal_checkmate_stalemate(self):
        py_mate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        py_stale = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        assert py_mate.is_checkmate()
        b = gambit_core.Board(py_mate.fen())
        assert b.is_terminal() is True and b.legal_moves() == []
        assert gambit_core.outcome(py_mate.fen()) == "0-1"
        assert py_stale.is_stalemate()
        b = gambit_core.Board(py_stale.fen())
        assert b.is_terminal() is True
        assert gambit_core.outcome(py_stale.fen()) == "1/2-1/2"
        assert gambit_core.outcome(chess.STARTING_FEN) is None

    def test_terminal_insufficient_material(self):
        cases = {
            "8/8/8/8/8/8/8/K5k1 w - - 0 1": True,  # K vs K
            "8/8/8/8/8/8/8/KB4k1 w - - 0 1": True,  # K+B vs K
            "8/8/8/8/8/8/8/KN4k1 w - - 0 1": True,  # K+N vs K
            "8/8/8/8/8/8/8/KNN3k1 w - - 0 1": False,  # two knights can mate
            "8/8/8/8/8/8/8/K1B3k1 w - - 0 1": True,  # K+B vs K, offside bishop
        }
        for fen, expected in cases.items():
            assert gambit_core.Board(fen).is_terminal() is expected, fen
            assert gambit_core.Board(fen).is_terminal() is chess.Board(fen).is_insufficient_material()

    def test_terminal_seventyfive_move_automatic(self):
        # Clock 100 is a fifty-move CLAIM only; the automatic rule is 75
        # moves (clock 150), matching python-chess is_seventyfive_moves().
        for clock, expected in ((100, False), (149, False), (150, True)):
            fen = f"8/8/8/8/8/1k6/8/1K1R4 w - - {clock} 80"
            assert gambit_core.Board(fen).is_terminal() is expected
            assert chess.Board(fen).is_fifty_moves() is True
            assert chess.Board(fen).is_seventyfive_moves() is expected

    def test_step_batch(self):
        fens = [chess.STARTING_FEN] * 5
        ucis = ["e2e4", "d2d4", "g1f3", "c2c4", "a2a3"]
        out = gambit_core.step_batch(fens, ucis)
        assert len(out) == 5
        for fen, uci in zip(fens, ucis):
            assert out.pop(0) == gambit_core.make_move(fen, uci)
        with pytest.raises(ValueError):
            gambit_core.step_batch(fens[:1], ["e2e9"])

    def test_zobrist_stable(self):
        assert gambit_core.zobrist(chess.STARTING_FEN) == gambit_core.zobrist(chess.STARTING_FEN)
        assert gambit_core.zobrist(chess.STARTING_FEN) != gambit_core.zobrist(KIWIPETE)


class TestEncoder:
    def test_encode_shapes(self):
        tensor = gambit_core.Board().encode()
        assert tensor.shape == (29, 8, 8)
        assert tensor.dtype == np.float32
        assert tensor.flags["C_CONTIGUOUS"]
        mask = gambit_core.Board().legal_mask()
        assert mask.shape == (4672,)
        assert mask.dtype == np.float32
        batch = gambit_core.encode_batch([chess.STARTING_FEN, KIWIPETE])
        assert batch.shape == (2, 29, 8, 8)
        masks = gambit_core.legal_masks([chess.STARTING_FEN, KIWIPETE])
        assert masks.shape == (2, 4672)

    def test_encode_batch_matches_singles(self):
        fens = [chess.STARTING_FEN, KIWIPETE, PERFT_SUITE[1][0]]
        batched = gambit_core.encode_batch(fens)
        for i, fen in enumerate(fens):
            assert np.array_equal(batched[i], gambit_core.Board(fen).encode())

    def test_startpos_mask_matches_python_map(self):
        board = chess.Board()
        mask = gambit_core.Board().legal_mask()
        assert set(np.nonzero(mask)[0].tolist()) == set(legal_move_map(board).keys())
        assert mask.sum() == len(list(board.legal_moves))

    def test_kiwipete_mask_and_planes_match_python(self):
        board = chess.Board(KIWIPETE)
        fen = raw_fen(board)
        assert np.array_equal(gambit_core.Board(fen).encode(), encode_state(board))
        assert np.array_equal(gambit_core.legal_masks([fen])[0], legal_mask(board))


class TestDifferentialFuzz:
    """Random legal walks from varied starts: python-chess + training.encoder
    vs gambit_core — bit-exact on every position."""

    def test_random_walks_bit_exact(self):
        rng = random.Random(20261121)
        checked = 0
        fen_pairs: list[tuple[str, chess.Board]] = []
        for game in range(NUM_WALK_GAMES):
            start = WALK_STARTS[game % len(WALK_STARTS)]
            rust = gambit_core.Board(start)
            for board, uci in walk_random_game(start, rng):
                if uci is not None:
                    rust = rust.make_move(uci)
                fen = raw_fen(board)
                # 1. FEN state equality (placement, turn, castling, ep, clocks).
                assert rust.fen() == fen, f"game {game} ply {checked}: FEN divergence"
                # 2. Legal move sets identical.
                py_moves = {m.uci() for m in board.legal_moves}
                assert set(rust.legal_moves()) == py_moves, (
                    f"game {game} ply {checked}: movegen divergence in {fen}"
                )
                # 3. Check/terminal state identical. The Python side mirrors
                # the documented is_terminal semantics exactly: no legal
                # moves (mate/stalemate), the automatic 75-move rule, or
                # insufficient material. Fifty-move claims and repetition
                # draws are excluded by design (the MCTS layer owns them).
                assert rust.in_check() == board.is_check()
                rust_terminal = rust.is_terminal()
                py_terminal = (
                    not any(board.legal_moves)
                    or board.is_seventyfive_moves()
                    or board.is_insufficient_material()
                )
                assert rust_terminal == py_terminal, (
                    f"game {game} ply {checked}: terminal divergence in {fen}"
                )
                fen_pairs.append((fen, board.copy()))  # copy: board mutates in place
                checked += 1
        assert checked >= 1000, f"walk produced only {checked} positions"

        # 4. Encoder + masks: bit-exact on the full collected batch.
        fens = [fen for fen, _ in fen_pairs]
        rust_planes = gambit_core.encode_batch(fens)
        rust_masks = gambit_core.legal_masks(fens)
        py_planes = np.stack([encode_state(board) for _, board in fen_pairs])
        py_masks = np.stack([legal_mask(board) for _, board in fen_pairs])
        assert rust_planes.dtype == np.float32 and rust_planes.shape == py_planes.shape
        assert np.array_equal(rust_planes, py_planes), "encoder planes diverged"
        assert np.array_equal(rust_masks, py_masks), "legal masks diverged"

        # 5. Mask <-> move bijection at a sample of positions.
        for fen, board in fen_pairs[:: max(1, checked // 50)]:
            mask = gambit_core.legal_masks([fen])[0]
            assert set(np.nonzero(mask)[0].tolist()) == set(legal_move_map(board).keys())

    def test_black_perspective_positions(self):
        """Dedicated check that mirroring is exact for black-to-move states."""
        fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
        board = chess.Board(fen)
        assert np.array_equal(gambit_core.Board(fen).encode(), encode_state(board))
        assert np.array_equal(gambit_core.legal_masks([fen])[0], legal_mask(board))


class TestEncoderV2RustMirror:
    """Plane-for-plane rust mirror of `training.encoder.encode_v2` (WP-B),
    implemented by WP-F C4 in gambit_core/src/encoder.rs (>=100 positions,
    strict array equality per row).
    """

    def test_encode_v2_plane_for_plane(self):
        import gambit_core

        rng = random.Random(20261122)
        fens: list[str] = []
        histories: list[list[str]] = []  # UCI move stacks (game history per fen)
        roots: list[str] = []  # per-row game root (rows span 12 games)
        for game in range(12):
            start = WALK_STARTS[game % len(WALK_STARTS)]
            stack: list[str] = []
            for board, uci in walk_random_game(start, rng):
                if uci is not None:
                    stack.append(uci)
                fens.append(raw_fen(board))
                histories.append(list(stack))
                roots.append(start)
        assert len(fens) >= 100
        rust = gambit_core.encode_batch_v2(fens, histories)
        assert rust.shape == (len(fens), 104, 8, 8)
        for row, (fen, moves) in enumerate(zip(fens, histories)):
            board = chess.Board(fen)
            history = replay_history(roots[row], moves)
            expected = encode_v2(board, history)
            assert np.array_equal(rust[row], expected), f"v2 mirror divergence in {fen}"

    def test_encode_v2_accepts_omitted_clocks_after_replay_advances_counters(self):
        rows = gambit_core.encode_batch_v2(
            [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6",
            ],
            [[], ["e2e4"], ["e2e4", "e7e5"]],
        )
        assert rows.shape[0] == 3
        explicit = gambit_core.encode_batch_v2(
            [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
            ],
            [[], ["e2e4"], ["e2e4", "e7e5"]],
        )
        assert np.array_equal(rows, explicit)
        with pytest.raises(ValueError):
            gambit_core.encode_batch_v2(
                [
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
                    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 1",
                ],
                [[], ["e2e4"], ["e2e4", "e7e5"]],
            )

    def test_encode_v2_normalizes_equivalent_fens(self):
        base = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
        rows = gambit_core.encode_batch_v2(
            [
                f"{base} w HAha - 0 0",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 0",
            ],
            [[], ["e2e4"]],
        )
        canonical = gambit_core.encode_batch_v2([f"{base} w KQkq - 0 1"], [[]])
        assert np.array_equal(rows[0], canonical[0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

class TestRustSearchBridge:
    """WP-F C3 pyfunction-level gates (skip without the rebuilt wheel).

    Deeper parity/wrapper coverage lives in tests/test_training_mcts.py
    (TestRustSearchParity / TestRustBackendWrapper); this class pins the
    pyfunction surface itself: config knobs, the (start_fen, moves) history
    argument, and the batched callback contract.
    """

    @requires_rust_search
    def test_search_surface(self):
        assert hasattr(gambit_core, "search")
        assert hasattr(gambit_core, "SearchConfig")
        cfg = gambit_core.SearchConfig()
        assert cfg.cpuct == 1.5
        assert cfg.num_simulations == 64
        assert cfg.batch_size == 1
        assert "SearchConfig" in repr(cfg)
        cfg.num_simulations = 32
        assert cfg.num_simulations == 32

    @requires_rust_search
    def test_mutated_config_is_validated_at_search(self):
        cfg = gambit_core.SearchConfig()
        cfg.dirichlet_alpha = 0.0
        with pytest.raises(ValueError, match="dirichlet_alpha"):
            gambit_core.search(chess.STARTING_FEN, keyed_rust_callback, cfg)

        cfg = gambit_core.SearchConfig()
        cfg.cpuct = float("nan")
        with pytest.raises(ValueError, match="cpuct"):
            gambit_core.search(chess.STARTING_FEN, keyed_rust_callback, cfg)

        cfg = gambit_core.SearchConfig()
        cfg.num_simulations = 0
        with pytest.raises(ValueError, match="num_simulations"):
            gambit_core.search(chess.STARTING_FEN, keyed_rust_callback, cfg)

        cfg = gambit_core.SearchConfig()
        cfg.batch_size = 0
        with pytest.raises(ValueError, match="batch_size"):
            gambit_core.search(chess.STARTING_FEN, keyed_rust_callback, cfg)

    @requires_rust_search
    def test_non_finite_eval_outputs_are_rejected(self):
        def bad_callback(fens):
            n = len(fens)
            return [float("nan")] * (n * 4672), [0.0] * n

        with pytest.raises(ValueError, match="non-finite"):
            gambit_core.search(
                chess.STARTING_FEN,
                bad_callback,
                gambit_core.SearchConfig(num_simulations=2),
            )

    @requires_rust_search
    def test_history_pair_argument_is_validated(self):
        counts, value = gambit_core.search(
            (chess.STARTING_FEN, ["e2e4", "e7e5"]),
            keyed_rust_callback,
            gambit_core.SearchConfig(num_simulations=8, root_noise=False),
        )
        counts = np.asarray(counts)
        assert counts.shape == (4672,)
        assert counts.sum() == 8.0
        assert -1.0 <= float(value) <= 1.0
        with pytest.raises(ValueError):
            gambit_core.search(
                (chess.STARTING_FEN, ["e2e5"]),  # illegal move
                keyed_rust_callback,
                gambit_core.SearchConfig(),
            )
        with pytest.raises(ValueError):
            gambit_core.search(
                ("not a fen", []), keyed_rust_callback, gambit_core.SearchConfig()
            )
        with pytest.raises(ValueError):
            gambit_core.search(
                (chess.STARTING_FEN, ["aé1"]),
                keyed_rust_callback,
                gambit_core.SearchConfig(),
            )

    @requires_rust_search
    def test_batched_callback_receives_wave_batches(self):
        sizes: list[int] = []

        def recorder(fens):
            sizes.append(len(fens))
            return keyed_rust_callback(fens)

        gambit_core.search(
            chess.STARTING_FEN,
            recorder,
            gambit_core.SearchConfig(num_simulations=24, batch_size=6, root_noise=False),
        )
        # Root eval is standalone; the 24 sims run in waves of 6.
        assert sizes[0] == 1
        assert set(sizes[1:]) == {6}

    @requires_rust_search
    def test_default_cfg_matches_python_knobs(self):
        cfg = gambit_core.SearchConfig()
        assert cfg.dirichlet_alpha == 0.3
        assert cfg.dirichlet_epsilon == 0.25
        assert cfg.root_noise is True
        assert cfg.virtual_loss == 1.0

