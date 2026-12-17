//! Position wrapper: the `chess` crate (jordanbray) bitboard rules core plus the
//! python-chess-compatible state that its movegen does not expose:
//!
//! - `raw_ep`: the en-passant **target** square, stored unconditionally after any
//!   double pawn push (python-chess `Board.ep_square` semantics). The chess crate
//!   only stores its internal ep square when a capture is pseudo-possible, so the
//!   encoder cannot use the crate's field.
//! - halfmove clock / fullmove number (needed for the fifty-move rule and FEN IO).
//!
//! Castling rights live in the crate board and are maintained identically to
//! python-chess `push()` (bits cleared at from/to squares of every move; a king
//! move clears the mover's whole backrank); read-time cleaning mirrors
//! python-chess `clean_castling_rights()` for the encoder.

use std::str::FromStr;

use chess::{BitBoard, Board, CastleRights, ChessMove, Color, File, MoveGen, Piece, Rank, Square};

use crate::encoder::policy_index;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Hard cap on exposed perft depth. Deeper recursion can exhaust the native
/// stack / wedge a worker; perft(5) from startpos is the correctness gate.
pub const MAX_PERFT_DEPTH: u32 = 6;

/// Validate the castling field with python-chess's `FEN_CASTLING_REGEX`
/// grammar (`-` or up to two upper-case KQABCDEFGH followed by up to two
/// lower-case kqabcdefgh) and normalize Shredder file letters to the chess
/// crate's standard `KQkq` flags. In standard chess only the corner rooks
/// (a/h files) can castle, so non-corner file letters carry no right and are
/// validated then dropped (matching python-chess `clean_castling_rights`).
fn normalize_castling_field(field: &str) -> Result<String, String> {
    if field == "-" {
        return Ok("-".to_string());
    }
    if field.is_empty() {
        return Err("empty castling field".to_string());
    }
    let mut flags = [false; 4]; // K, Q, k, q
    let mut seen_lower = false;
    let mut upper_count = 0u8;
    let mut lower_count = 0u8;
    for byte in field.bytes() {
        if byte.is_ascii_uppercase() {
            if seen_lower {
                return Err(format!("invalid castling field {field:?}"));
            }
            upper_count += 1;
            if upper_count > 2 {
                return Err(format!("invalid castling field {field:?}"));
            }
            match byte {
                b'K' | b'H' => flags[0] = true,
                b'Q' | b'A' => flags[1] = true,
                b'B'..=b'G' => {}
                _ => return Err(format!("invalid castling field {field:?}")),
            }
        } else {
            seen_lower = true;
            lower_count += 1;
            if lower_count > 2 {
                return Err(format!("invalid castling field {field:?}"));
            }
            match byte {
                b'k' | b'h' => flags[2] = true,
                b'q' | b'a' => flags[3] = true,
                b'b'..=b'g' => {}
                _ => return Err(format!("invalid castling field {field:?}")),
            }
        }
    }
    let mut normalized = String::new();
    for (enabled, ch) in flags.iter().zip(['K', 'Q', 'k', 'q']) {
        if *enabled {
            normalized.push(ch);
        }
    }
    Ok(if normalized.is_empty() {
        "-".to_string()
    } else {
        normalized
    })
}

/// python-chess `BB_DARK_SQUARES`: a1 is dark, dark iff (rank + file) even.
fn square_is_dark(sq: Square) -> bool {
    let i = sq.to_index();
    (i / 8 + i % 8).is_multiple_of(2)
}

fn square_from_index(i: usize) -> Square {
    Square::make_square(Rank::from_index(i / 8), File::from_index(i % 8))
}

pub fn square_name(sq: Square) -> String {
    let i = sq.to_index();
    let mut s = String::with_capacity(2);
    s.push((b'a' + (i % 8) as u8) as char);
    s.push((b'1' + (i / 8) as u8) as char);
    s
}

/// Parse a two-char algebraic square name (`"a1"`..`"h8"`, lowercase).
pub fn parse_square(name: &str) -> Result<Square, String> {
    let b = name.as_bytes();
    if b.len() != 2 || !b[0].is_ascii_lowercase() || !(b'1'..=b'8').contains(&b[1]) {
        return Err(format!("bad square name: {name:?}"));
    }
    let file = b[0] - b'a';
    let rank = b[1] - b'1';
    if file > 7 {
        return Err(format!("bad square name: {name:?}"));
    }
    Ok(square_from_index((rank * 8 + file) as usize))
}

/// Parse a single-char UCI promotion piece (`n`/`b`/`r`/`q`, lowercase).
pub fn parse_promo(c: &str) -> Result<Piece, String> {
    match c {
        "n" => Ok(Piece::Knight),
        "b" => Ok(Piece::Bishop),
        "r" => Ok(Piece::Rook),
        "q" => Ok(Piece::Queen),
        _ => Err(format!("bad promotion piece: {c:?}")),
    }
}

/// FEN/SAN letter for a piece with its color (white upper-case).
pub fn piece_char(piece: Piece, color: Color) -> char {
    let lower = match piece {
        Piece::Pawn => 'p',
        Piece::Knight => 'n',
        Piece::Bishop => 'b',
        Piece::Rook => 'r',
        Piece::Queen => 'q',
        Piece::King => 'k',
    };
    if color == Color::White {
        lower.to_ascii_uppercase()
    } else {
        lower
    }
}

/// A chess position with python-chess-compatible observable state.
#[derive(Clone, Copy, Debug)]
pub struct Position {
    board: Board,
    /// En-passant *target* square (the square behind a double-pushed pawn),
    /// python-chess semantics: set unconditionally on any double push, dropped
    /// on every other move.
    raw_ep: Option<u8>,
    halfmove_clock: u32,
    fullmove_number: u32,
}

impl Position {
    /// Parse a FEN (1-6 fields; missing turn/castling/ep/clock fields default
    /// exactly like python-chess: `w`, `-`, `-`, `0`, `1`).
    ///
    /// Input contract: FENs of positions reachable in legal play (or FENs
    /// python-chess accepts). Castling flags are cleaned against king/rook
    /// presence before the chess crate constructor runs (the crate rejects
    /// stale rights that python-chess silently cleans, e.g. KQkq on a bare
    /// kings-only board). The crate still rejects unsane boards (missing
    /// kings, overlapping pieces).
    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if fields.is_empty() || fields.len() > 6 {
            return Err(format!(
                "FEN must have 1-6 fields (placement [turn castling ep halfmove fullmove]): {fen:?}"
            ));
        }
        let placement = fields[0];
        let turn = if fields.len() >= 2 { fields[1] } else { "w" };
        // Match python-chess's FEN grammar: turn is strictly lowercase w/b,
        // castling accepts the python-chess/Shredder alphabet (A-H/a-h plus
        // KQkq) and is normalized to the standard KQkq form for the crate.
        if turn != "w" && turn != "b" {
            return Err(format!(
                "expected 'w' or 'b' for turn part of FEN: {fen:?}"
            ));
        }
        let castling_field = if fields.len() >= 3 { fields[2] } else { "-" };
        let ep_field = if fields.len() >= 4 { fields[3] } else { "-" };
        let halfmove_field = if fields.len() >= 5 { fields[4] } else { "0" };
        let fullmove_field = if fields.len() >= 6 { fields[5] } else { "1" };
        let raw_ep = if ep_field == "-" {
            None
        } else {
            Some(parse_square(ep_field)?.to_index() as u8)
        };
        let halfmove_clock: u32 = halfmove_field
            .parse()
            .map_err(|_| format!("bad halfmove clock in {fen:?}"))?;
        // python-chess clamps a zero fullmove number to 1 on FEN parse; mirror
        // that so accepted FENs do not diverge in counters or re-emission.
        let fullmove_number: u32 = fullmove_field
            .parse::<u32>()
            .map_err(|_| format!("bad fullmove number in {fen:?}"))?
            .max(1);

        let castling = normalize_castling_field(castling_field)
            .map_err(|e| format!("{e} in FEN {fen:?}"))?;
        // Build the board without castling first: the crate rejects stale
        // rights (no matching king/rook) that python-chess accepts and cleans
        // via `clean_castling_rights()`. Sanitize the normalized flags against
        // the actual placement, then parse the cleaned FEN.
        let base_fen = format!(
            "{placement} {turn} - - {halfmove_clock} {fullmove_number}"
        );
        let base_board = Board::from_str(&base_fen)
            .map_err(|e| format!("invalid FEN {fen:?}: {e}"))?;
        // Python-chess accepts FENs with an ep square that is not consistent
        // with the side to move / a matching double-pushed pawn (it simply
        // never generates an ep capture from it). The chess crate parses only
        // the ep FILE and reconstructs the rank from the side to move, so an
        // inconsistent raw field would manufacture phantom ep moves (and even
        // remove the wrong pawn). Validate the relationship against the
        // placement and pass '-' to the crate when it is inconsistent, while
        // retaining `raw_ep` for FEN round-tripping and encoder plane 28.
        let crate_ep_consistent = match raw_ep {
            None => false,
            Some(ep) => {
                let ep_sq = square_from_index(ep as usize);
                let file = ep % 8;
                let rank = ep / 8;
                let target_empty = base_board.piece_on(ep_sq).is_none();
                // Side to move white: black just pushed from rank 7 to rank 5,
                // ep target on rank 6 (index 5), black pawn one rank behind it.
                // Side to move black: white pushed rank 2 -> 4, ep target on
                // rank 3 (index 2), white pawn one rank ahead of it.
                let (expected_rank, pawn_rank, pawn_color) = match turn {
                    "w" => (5u8, 4u8, Color::Black),
                    "b" => (2u8, 3u8, Color::White),
                    _ => unreachable!("turn validated above"),
                };
                let pushed_sq = square_from_index((pawn_rank as usize) * 8 + file as usize);
                rank == expected_rank
                    && target_empty
                    && base_board.piece_on(pushed_sq) == Some(Piece::Pawn)
                    && base_board.color_on(pushed_sq) == Some(pawn_color)
            }
        };
        let crate_ep_field = if crate_ep_consistent { ep_field } else { "-" };
        let mut cleaned_castling = String::new();
        if castling != "-" {
            let white_king_ok = base_board.piece_on(Square::E1) == Some(Piece::King)
                && base_board.color_on(Square::E1) == Some(Color::White);
            let black_king_ok = base_board.piece_on(Square::E8) == Some(Piece::King)
                && base_board.color_on(Square::E8) == Some(Color::Black);
            let white_rooks = base_board.pieces(Piece::Rook)
                & *base_board.color_combined(Color::White);
            let black_rooks = base_board.pieces(Piece::Rook)
                & *base_board.color_combined(Color::Black);
            let white_h1 = white_rooks & BitBoard::set(Rank::First, File::H) != BitBoard(0);
            let white_a1 = white_rooks & BitBoard::set(Rank::First, File::A) != BitBoard(0);
            let black_h8 = black_rooks & BitBoard::set(Rank::Eighth, File::H) != BitBoard(0);
            let black_a8 = black_rooks & BitBoard::set(Rank::Eighth, File::A) != BitBoard(0);
            for (flag, enabled) in [
                ('K', castling.contains('K') && white_king_ok && white_h1),
                ('Q', castling.contains('Q') && white_king_ok && white_a1),
                ('k', castling.contains('k') && black_king_ok && black_h8),
                ('q', castling.contains('q') && black_king_ok && black_a8),
            ] {
                if enabled {
                    cleaned_castling.push(flag);
                }
            }
        }
        if cleaned_castling.is_empty() {
            cleaned_castling.push('-');
        }
        let parts = [
            placement.to_string(),
            turn.to_string(),
            cleaned_castling,
            crate_ep_field.to_string(),
            halfmove_clock.to_string(),
            fullmove_number.to_string(),
        ];
        let board = Board::from_str(&parts.join(" "))
            .map_err(|e| format!("invalid FEN {fen:?}: {e}"))?;
        Ok(Position {
            board,
            raw_ep,
            halfmove_clock,
            fullmove_number,
        })
    }

    #[allow(dead_code)] // convenience API; used by unit tests
    pub fn starting() -> Position {
        Position::from_fen(START_FEN).expect("start FEN is valid")
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn raw_ep(&self) -> Option<u8> {
        self.raw_ep
    }

    pub fn halfmove_clock(&self) -> u32 {
        self.halfmove_clock
    }

    pub fn fullmove_number(&self) -> u32 {
        self.fullmove_number
    }

    pub fn side_to_move(&self) -> Color {
        self.board.side_to_move()
    }

    /// All legal moves as UCI strings (castling as the king's two-square move,
    /// e.g. `e1g1`; promotions as `a7a8q`, including underpromotions), matching
    /// python-chess `Move.uci()` in standard (non-960) mode.
    pub fn legal_moves_uci(&self) -> Vec<String> {
        MoveGen::new_legal(&self.board)
            .map(|m| move_uci(&m))
            .collect()
    }

    pub fn legal_moves(&self) -> Vec<ChessMove> {
        MoveGen::new_legal(&self.board).collect()
    }

    /// Apply a legal move (copy-on-make). The move MUST be legal; use
    /// [`make_move_uci`] for validated input.
    pub fn make(&self, m: ChessMove) -> Position {
        let mover = self.board.side_to_move();
        let moved = self
            .board
            .piece_on(m.get_source())
            .expect("legal move source square holds a piece");
        let captured = self.board.piece_on(m.get_dest());
        let is_pawn = moved == Piece::Pawn;

        // python-chess push(): ep target set on ANY double pawn push.
        let raw_ep = if is_pawn {
            let diff = m.get_dest().to_index() as i32 - m.get_source().to_index() as i32;
            if diff.abs() == 16 {
                Some(((m.get_source().to_index() + m.get_dest().to_index()) / 2) as u8)
            } else {
                None
            }
        } else {
            None
        };

        let new_board = self.board.make_move_new(m);

        // python-chess is_zeroing(move): pawn move or capture.
        let halfmove_clock = if is_pawn || captured.is_some() {
            0
        } else {
            self.halfmove_clock.saturating_add(1)
        };
        let fullmove_number = if mover == Color::Black {
            self.fullmove_number.saturating_add(1)
        } else {
            self.fullmove_number
        };

        Position {
            board: new_board,
            raw_ep,
            halfmove_clock,
            fullmove_number,
        }
    }

    /// Validate a UCI string against the legal move list and apply it.
    pub fn make_move_uci(&self, uci: &str) -> Result<Position, String> {
        let uci = uci.trim().to_ascii_lowercase();
        // Slice only after proving ASCII: a 4-byte non-ASCII string can pass
        // the length check and then panic on a non-char-boundary slice.
        if !uci.is_ascii() || (uci.len() != 4 && uci.len() != 5) {
            return Err(format!("bad UCI move: {uci:?}"));
        }
        let src = parse_square(&uci[0..2])?;
        let dst = parse_square(&uci[2..4])?;
        let promo = if uci.len() == 5 {
            Some(parse_promo(&uci[4..5])?)
        } else {
            None
        };
        for m in MoveGen::new_legal(&self.board) {
            if m.get_source() == src && m.get_dest() == dst && m.get_promotion() == promo {
                return Ok(self.make(m));
            }
        }
        Err(format!(
            "illegal move {uci} in position {}",
            self.to_fen()
        ))
    }

    /// FEN with the raw en-passant field (always written when set — i.e.
    /// python-chess `board.fen(en_passant="fen")`, which round-trips internal
    /// state; python-chess's default `"legal"` mode *drops* ep squares that no
    /// enemy pawn can capture).
    #[allow(clippy::wrong_self_convention)] // python-chess `board.fen()` naming parity
    pub fn to_fen(&self) -> String {
        let mut placement = String::with_capacity(80);
        for rank in (0..8).rev() {
            let mut empty = 0u32;
            for file in 0..8u32 {
                let sq = square_from_index((rank * 8 + file) as usize);
                match self.board.piece_on(sq) {
                    Some(piece) => {
                        if empty > 0 {
                            placement.push_str(&empty.to_string());
                            empty = 0;
                        }
                        let color = self.board.color_on(sq).expect("piece has a color");
                        placement.push(piece_char(piece, color));
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                placement.push_str(&empty.to_string());
            }
            if rank > 0 {
                placement.push('/');
            }
        }
        let turn = if self.board.side_to_move() == Color::White { "w" } else { "b" };
        let mut castling = String::new();
        let white = self.board.castle_rights(Color::White);
        let black = self.board.castle_rights(Color::Black);
        if white.has_kingside() { castling.push('K'); }
        if white.has_queenside() { castling.push('Q'); }
        if black.has_kingside() { castling.push('k'); }
        if black.has_queenside() { castling.push('q'); }
        if castling.is_empty() {
            castling.push('-');
        }
        let ep = self
            .raw_ep
            .map(|sq| square_name(square_from_index(sq as usize)))
            .unwrap_or_else(|| "-".to_string());
        format!(
            "{placement} {turn} {castling} {ep} {} {}",
            self.halfmove_clock, self.fullmove_number
        )
    }

    /// Is the side to move in check?
    pub fn in_check(&self) -> bool {
        *self.board.checkers() != BitBoard(0)
    }

    /// Legal moves as `(policy_index, move)` pairs in **python-chess
    /// `board.legal_moves` order**.
    ///
    /// python-chess 1.11 `generate_legal_moves` yields:
    /// 1. non-pawn piece moves — from-squares high→low, to-squares high→low
    ///    (`scan_reversed` both loops);
    /// 2. castling — rook squares high→low (kingside before queenside);
    /// 3. pawn captures — from high→low, to high→low, promotions Q,R,B,N;
    /// 4. single pawn pushes — to-squares high→low, promotions Q,R,B,N;
    /// 5. double pawn pushes — to-squares high→low;
    /// 6. en passant captures — capturers high→low.
    ///
    /// When in check, king evasion steps come FIRST (to high→low), then the
    /// same order restricted to capture/block targets, with castling excluded
    /// (`_generate_evasions` calls the pseudo-legal generator with
    /// `from_mask=~kings`).
    ///
    /// The MCTS tree appends children in this order and `_select_child`
    /// breaks PUCT ties toward the earliest child, so bit-exact search parity
    /// between the Python and Rust paths requires this exact order.
    pub fn legal_moves_python_order(&self) -> Vec<(usize, ChessMove)> {
        type SortKey = (i32, i32, i32, i32);
        let board = &self.board;
        let in_check = *board.checkers() != BitBoard(0);
        let ep = self.raw_ep.map(|sq| sq as usize);

        let mut keyed: Vec<(SortKey, usize, ChessMove)> = Vec::new();
        for m in MoveGen::new_legal(board) {
            let from = m.get_source().to_index();
            let to = m.get_dest().to_index();
            let piece = board
                .piece_on(m.get_source())
                .expect("legal move source square holds a piece");
            let is_pawn = piece == Piece::Pawn;
            let diagonal = (from % 8) as i32 - (to % 8) as i32 != 0;
            let is_capture = board.piece_on(m.get_dest()).is_some();
            let rank_diff = (to / 8) as i32 - (from / 8) as i32;
            let is_double = is_pawn && !diagonal && rank_diff.abs() == 2;
            let is_ep = is_pawn && diagonal && !is_capture && ep == Some(to);
            // Castling: python-chess `is_castling` — king two-square move.
            let is_castle = piece == Piece::King && ((from % 8) as i32 - (to % 8) as i32).abs() == 2;
            // Promotion piece order within one (from, to): Q, R, B, N.
            let promo_key = match m.get_promotion() {
                Some(Piece::Queen) => 0,
                Some(Piece::Rook) => 1,
                Some(Piece::Bishop) => 2,
                Some(Piece::Knight) => 3,
                Some(Piece::Pawn) | Some(Piece::King) | None => 0,
            };

            let phase: i32;
            if in_check {
                if is_castle {
                    unreachable!("castling is never legal while in check");
                } else if piece == Piece::King {
                    phase = 0; // evasion king steps come first
                } else if is_ep {
                    phase = 5;
                } else if is_double {
                    phase = 4;
                } else if is_pawn && diagonal {
                    phase = 2; // pawn captures (normal, occupied target)
                } else if is_pawn {
                    phase = 3; // single push
                } else {
                    phase = 1; // non-pawn, non-king piece moves
                }
            } else if is_castle {
                phase = 1;
            } else if !is_pawn {
                phase = 0; // piece moves incl. king steps
            } else if is_ep {
                phase = 5;
            } else if is_double {
                phase = 4;
            } else if diagonal {
                phase = 2; // pawn captures
            } else {
                phase = 3; // single push
            }

            // Piece/king/capture phases order by (from desc, to desc); the
            // push phases iterate TO-squares high→low (from is derivable), so
            // -to there; -from desc is equivalent (from = to ∓ 8/16).
            let key = (phase, -(from as i32), -(to as i32), promo_key);
            keyed.push((key, policy_index(self, &m), m));
        }

        keyed.sort_by_key(|(key, _, _)| *key); // stable: preserves crate order on exact ties
        keyed.into_iter().map(|(_, idx, m)| (idx, m)).collect()
    }

    /// `(policy_index, uci)` pairs in python-chess `board.legal_moves` order —
    /// the FEN-facing form of [`Position::legal_moves_python_order`].
    pub fn legal_move_pairs_fen(fen: &str) -> Result<Vec<(usize, String)>, String> {
        let pos = Position::from_fen(fen)?;
        Ok(pos
            .legal_moves_python_order()
            .into_iter()
            .map(|(idx, m)| (idx, move_uci(&m)))
            .collect())
    }

    /// True when the game is over by an automatic rule: no legal moves
    /// (checkmate/stalemate), the 75-move rule (halfmove clock >= 150), or insufficient material.
    ///
    /// Matches python-chess `is_game_over()` for the history-independent
    /// conditions; threefold/fivefold repetition (which needs the move stack)
    /// is intentionally not covered — the MCTS layer owns repetition state.
    pub fn is_terminal(&self) -> bool {
        if MoveGen::new_legal(&self.board).next().is_none() {
            return true; // checkmate or stalemate (these take precedence)
        }
        if self.halfmove_clock >= 150 {
            return true; // automatic 75-move rule: python-chess is_seventyfive_moves()
        }
        self.is_insufficient_material()
    }

    /// `"1-0"`, `"0-1"` or `"1/2-1/2"` when the game is over, else `None`.
    /// Semantics as [`Position::is_terminal`] (no repetition claims).
    pub fn outcome(&self) -> Option<&'static str> {
        if !self.is_terminal() {
            return None;
        }
        if MoveGen::new_legal(&self.board).next().is_none() {
            if self.in_check() {
                // Side to move is checkmated.
                return Some(if self.board.side_to_move() == Color::White {
                    "0-1"
                } else {
                    "1-0"
                });
            }
            return Some("1/2-1/2"); // stalemate
        }
        Some("1/2-1/2") // 75-move or insufficient material
    }

    /// Exact port of python-chess `Board.is_insufficient_material()`.
    pub fn is_insufficient_material(&self) -> bool {
        self.has_insufficient_material(Color::White) && self.has_insufficient_material(Color::Black)
    }

    fn has_insufficient_material(&self, color: Color) -> bool {
        let b = &self.board;
        let own = *b.color_combined(color);
        let opp = *b.color_combined(!color);
        let pawns = *b.pieces(Piece::Pawn);
        let knights = *b.pieces(Piece::Knight);
        let bishops = *b.pieces(Piece::Bishop);
        let rooks = *b.pieces(Piece::Rook);
        let queens = *b.pieces(Piece::Queen);
        let kings = *b.pieces(Piece::King);

        if own & (pawns | rooks | queens) != BitBoard(0) {
            return false;
        }
        // Knights: only insufficient if we have no other pieces (incl. >1 knight)
        // and the opponent has no pawns, knights, bishops or rooks.
        if own & knights != BitBoard(0) {
            return own.popcnt() <= 2 && (opp & !kings & !queens) == BitBoard(0);
        }
        // Bishops: only insufficient if all bishops (both sides) share one square
        // color and nobody has pawns or knights.
        if own & bishops != BitBoard(0) {
            let mut dark = false;
            let mut light = false;
            for sq in bishops {
                if square_is_dark(sq) {
                    dark = true;
                } else {
                    light = true;
                }
            }
            let same_color = !(dark && light);
            return same_color && pawns == BitBoard(0) && knights == BitBoard(0);
        }
        true
    }

    /// Does `color` have the kingside/queenside castling right after
    /// python-chess `clean_castling_rights()` (rook actually on its corner
    /// square, king on e1/e8)? Returns `(kingside, queenside)`.
    pub fn clean_castling_rights(&self, color: Color) -> (bool, bool) {
        let b = &self.board;
        let rights: CastleRights = b.castle_rights(color);
        if rights == CastleRights::NoRights {
            return (false, false);
        }
        let backrank = color.to_my_backrank();
        let king_ok = b.pieces(Piece::King) & *b.color_combined(color)
            == BitBoard::set(backrank, File::E);
        let pieces = b.pieces(Piece::Rook) & *b.color_combined(color);
        let ks = rights.has_kingside()
            && king_ok
            && pieces & BitBoard::set(backrank, File::H) != BitBoard(0);
        let qs = rights.has_queenside()
            && king_ok
            && pieces & BitBoard::set(backrank, File::A) != BitBoard(0);
        (ks, qs)
    }
}

// --- repetition / transposition identity -------------------------------------
//
// python-chess 1.11 `Board._transposition_key()` — the identity behind
// `can_claim_threefold_repetition` (the WP-C search's claim-draw semantics)
// and the WP-B v2 repetition planes. Components, in order: the five piece
// bitboards (both colors), both color occupancies, side to move, the cleaned
// castling-rights bitboard, and the en-passant target square ONLY when a
// fully legal en-passant capture exists for the side to move.

/// python-chess `_transposition_key()` equivalent (see block comment above).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TranspositionKey {
    pawns: u64,
    knights: u64,
    bishops: u64,
    rooks: u64,
    queens: u64,
    kings: u64,
    white: u64,
    black: u64,
    white_to_move: bool,
    /// Clean castling rights: [W kingside, W queenside, B kingside, B queenside].
    castling: [bool; 4],
    /// Raw ep target square iff the side to move has a fully legal ep capture.
    ep: Option<u8>,
}

impl TranspositionKey {
    /// The key of the SAME placement with the OPPOSITE side to move — python
    /// `flipped = board.copy(stack=False); flipped.turn = not board.turn`
    /// (`training.encoder.repetition_counts` opp comparison).
    ///
    /// The en-passant component is recomputed and is ALWAYS `None` here: an
    /// ep target's rank is fixed by the double push that set it (rank 2 for a
    /// white push, rank 5 for a black push), and only the non-pushing side —
    /// the CURRENT side to move — can ever have a capturer on the required
    /// rank, so the flipped side never has a legal ep capture. Pinned
    /// empirically against python-chess 1.11 in WP-F C2.
    pub fn opponent_turn_key(&self) -> TranspositionKey {
        let mut k = *self;
        k.white_to_move = !k.white_to_move;
        k.ep = None;
        k
    }
}

impl Position {
    /// Fully legal en-passant capture available to the side to move: the raw
    /// ep target square, else None (python-chess `has_legal_en_passant`).
    /// The crate's movegen already applies full king-safety legality (the
    /// classic horizontal ep-pin case included — perft-exact), so "some legal
    /// move is a pawn diagonal onto the empty ep target" is exact.
    pub fn legal_ep(&self) -> Option<u8> {
        let ep = self.raw_ep?;
        for m in MoveGen::new_legal(&self.board) {
            if m.get_dest().to_index() == ep as usize
                && self.board.piece_on(m.get_dest()).is_none()
                && self.board.piece_on(m.get_source()) == Some(Piece::Pawn)
                && m.get_source().to_index() % 8 != m.get_dest().to_index() % 8
            {
                return Some(ep);
            }
        }
        None
    }

    /// Does the side to move have at least one legal move?
    pub fn has_legal_move(&self) -> bool {
        MoveGen::new_legal(&self.board).next().is_some()
    }

    /// Checkmate: side to move is in check with no legal move.
    pub fn is_checkmate(&self) -> bool {
        self.in_check() && !self.has_legal_move()
    }

    /// python-chess `is_zeroing(move)`: the move touches a pawn or captures
    /// (pre-move view of the board).
    pub fn is_zeroing(&self, m: &ChessMove) -> bool {
        let touched =
            BitBoard::from_square(m.get_source()) | BitBoard::from_square(m.get_dest());
        let opp = *self.board.color_combined(!self.board.side_to_move());
        touched & *self.board.pieces(Piece::Pawn) != BitBoard(0)
            || touched & opp != BitBoard(0)
    }

    /// python-chess `_reduces_castling_rights(move)` (pre-move view): the move
    /// touches a clean-castling-rights square or a king while that side still
    /// holds any right. (The `~promoted` guard in python-chess only matters
    /// for variants; unreachable here.)
    pub fn reduces_castling_rights(&self, m: &ChessMove) -> bool {
        let touched =
            BitBoard::from_square(m.get_source()) | BitBoard::from_square(m.get_dest());
        let (wks, wqs) = self.clean_castling_rights(Color::White);
        let (bks, bqs) = self.clean_castling_rights(Color::Black);
        let mut rights = BitBoard(0);
        if wks {
            rights |= BitBoard::from_square(Square::H1);
        }
        if wqs {
            rights |= BitBoard::from_square(Square::A1);
        }
        if bks {
            rights |= BitBoard::from_square(Square::H8);
        }
        if bqs {
            rights |= BitBoard::from_square(Square::A8);
        }
        touched & rights != BitBoard(0)
            || ((wks || wqs)
                && touched & *self.board.pieces(Piece::King)
                    & *self.board.color_combined(Color::White)
                    != BitBoard(0))
            || ((bks || bqs)
                && touched & *self.board.pieces(Piece::King)
                    & *self.board.color_combined(Color::Black)
                    != BitBoard(0))
    }

    /// python-chess `is_irreversible(move)` (pre-move view): zeroing, reduces
    /// castling rights, or the position cedes a legal en passant.
    pub fn is_irreversible(&self, m: &ChessMove) -> bool {
        self.is_zeroing(m) || self.reduces_castling_rights(m) || self.legal_ep().is_some()
    }

    /// python-chess `Board._transposition_key()` for this position.
    pub fn transposition_key(&self) -> TranspositionKey {
        let b = &self.board;
        let (wks, wqs) = self.clean_castling_rights(Color::White);
        let (bks, bqs) = self.clean_castling_rights(Color::Black);
        TranspositionKey {
            pawns: b.pieces(Piece::Pawn).0,
            knights: b.pieces(Piece::Knight).0,
            bishops: b.pieces(Piece::Bishop).0,
            rooks: b.pieces(Piece::Rook).0,
            queens: b.pieces(Piece::Queen).0,
            kings: b.pieces(Piece::King).0,
            white: b.color_combined(Color::White).0,
            black: b.color_combined(Color::Black).0,
            white_to_move: b.side_to_move() == Color::White,
            castling: [wks, wqs, bks, bqs],
            ep: self.legal_ep(),
        }
    }
}

pub fn move_uci(m: &ChessMove) -> String {
    let mut s = String::with_capacity(5);
    s.push_str(&square_name(m.get_source()));
    s.push_str(&square_name(m.get_dest()));
    if let Some(promo) = m.get_promotion() {
        s.push(match promo {
            Piece::Knight => 'n',
            Piece::Bishop => 'b',
            Piece::Rook => 'r',
            Piece::Queen => 'q',
            _ => panic!("invalid promotion piece"),
        });
    }
    s
}

/// Standard perft over the crate's legal movegen.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut nodes = 0u64;
    for m in MoveGen::new_legal(board) {
        if depth == 1 {
            nodes += 1;
        } else {
            nodes += perft(&board.make_move_new(m), depth - 1);
        }
    }
    nodes
}

/// Validate an exposed perft depth against [`MAX_PERFT_DEPTH`].
pub fn validate_perft_depth(depth: u32) -> Result<(), String> {
    if depth > MAX_PERFT_DEPTH {
        return Err(format!(
            "perft depth {depth} exceeds maximum supported depth {MAX_PERFT_DEPTH}"
        ));
    }
    Ok(())
}

/// `perft(fen, depth)` entry point used by tests and the Python binding.
pub fn perft_fen(fen: &str, depth: u32) -> Result<u64, String> {
    validate_perft_depth(depth)?;
    let pos = Position::from_fen(fen)?;
    Ok(perft(&pos.board, depth))
}

#[cfg(test)]
mod perft_tests {
    use super::*;

    fn check(fen: &str, expected: &[u64]) {
        let board = Board::from_str(fen).expect("valid test FEN");
        for (depth, &nodes) in expected.iter().enumerate() {
            assert_eq!(perft(&board, depth as u32 + 1), nodes, "{fen} at depth {}", depth + 1);
        }
    }

    #[test]
    fn perft_startpos() {
        check(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &[20, 400, 8902, 197_281, 4_865_609],
        );
    }

    #[test]
    fn perft_kiwipete() {
        check(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            &[48, 2039, 97_862],
        );
    }

    #[test]
    fn perft_position3() {
        check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43_238, 674_624]);
    }

    #[test]
    fn perft_position4() {
        check(
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            &[6, 264, 9467, 422_333],
        );
    }

    #[test]
    fn perft_position5() {
        check(
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            &[44, 1486, 62_379],
        );
    }

    #[test]
    fn perft_position6() {
        check(
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            &[46, 2079, 89_890],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::Square;

    #[test]
    fn fen_roundtrip_start() {
        let pos = Position::from_fen(START_FEN).unwrap();
        assert_eq!(pos.to_fen(), START_FEN);
    }

    #[test]
    fn raw_ep_set_unconditionally() {
        // 1. e4 (no black pawn anywhere near d/e files) — python-chess keeps
        // ep_square = e3; the chess crate would drop it.
        let pos = Position::from_fen(START_FEN).unwrap().make_move_uci("e2e4").unwrap();
        assert_eq!(pos.raw_ep(), Some(Square::E3.to_index() as u8));
        // 1. e4 a6 2. e5?? not a double push — ep must be gone after any other move.
        let pos2 = pos.make_move_uci("a7a6").unwrap();
        assert_eq!(pos2.raw_ep(), None);
        assert!(pos2.to_fen().ends_with(" - 0 2"));
    }

    #[test]
    fn make_move_state() {
        // 1. a2a3 a7a6 2. Ra1-a2 Ra8-a7 (both lose queenside) 3. h2-h3 h7-h6
        // 4. Rh1-h2 (white loses kingside).
        let pos = Position::from_fen(START_FEN).unwrap();
        assert_eq!(pos.to_fen().split(' ').nth(2), Some("KQkq"));
        let pos = pos.make_move_uci("a2a3").unwrap();
        let pos = pos.make_move_uci("a7a6").unwrap();
        let pos = pos.make_move_uci("a1a2").unwrap();
        assert_eq!(pos.to_fen().split(' ').nth(2), Some("Kkq"));
        let pos = pos.make_move_uci("a8a7").unwrap();
        assert_eq!(pos.to_fen().split(' ').nth(2), Some("Kk"));
        assert_eq!(pos.board.piece_on(Square::A7), Some(Piece::Rook));
        assert_eq!(pos.board.color_on(Square::A7), Some(Color::Black));
        let pos = pos.make_move_uci("h2h3").unwrap();
        let pos = pos.make_move_uci("h7h6").unwrap();
        let pos = pos.make_move_uci("h1h2").unwrap();
        assert_eq!(pos.to_fen().split(' ').nth(2), Some("k"));
    }

    #[test]
    fn halfmove_clock() {
        let pos = Position::from_fen(START_FEN).unwrap();
        let pos = pos.make_move_uci("g1f3").unwrap();
        assert_eq!(pos.halfmove_clock(), 1);
        let pos = pos.make_move_uci("g8f6").unwrap();
        assert_eq!(pos.halfmove_clock(), 2);
        let pos = pos.make_move_uci("e2e4").unwrap();
        assert_eq!(pos.halfmove_clock(), 0); // pawn move zeroes
        assert_eq!(pos.fullmove_number(), 2);
    }

    #[test]
    fn automatic_seventyfive_move_rule_starts_at_clock_150() {
        // Legal position with a rook, so neither mate/stalemate nor
        // insufficient material can mask the 75-move threshold. Clock 100 is
        // only a fifty-move CLAIM (the MCTS layer keeps that logic).
        for (clock, expected) in [(0, false), (100, false), (149, false), (150, true)] {
            let fen = format!("8/8/8/8/8/1k6/8/1K1R4 w - - {clock} 80");
            let pos = Position::from_fen(&fen).unwrap();
            assert_eq!(pos.is_terminal(), expected, "halfmove clock {clock}");
            assert_eq!(pos.outcome().is_some(), expected, "halfmove clock {clock}");
        }
    }

    #[test]
    fn non_ascii_uci_is_an_error_not_a_panic() {
        let pos = Position::starting();
        for uci in ["aé1", "é2e4", "e2e4é"] {
            assert!(pos.make_move_uci(uci).is_err(), "{uci:?} must be rejected");
        }
    }

    #[test]
    fn fullmove_zero_clamps_to_one_like_python_chess() {
        let pos = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 0")
            .expect("fullmove zero is accepted");
        assert_eq!(pos.fullmove_number(), 1);
        assert!(pos.to_fen().ends_with(" 0 1"));
    }

    #[test]
    fn fen_turn_grammar_matches_python_chess() {
        let base = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
        assert!(Position::from_fen(&format!("{base} W KQkq - 0 1")).is_err());
        assert!(Position::from_fen(&format!("{base} B KQkq - 0 1")).is_err());
        assert!(Position::from_fen(&format!("{base} white KQkq - 0 1")).is_err());
        assert!(Position::from_fen(&format!("{base} w KQkq - 0 1")).is_ok());
    }

    #[test]
    fn fen_castling_grammar_and_shredder_normalization() {
        let base = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
        assert!(Position::from_fen(&format!("{base} w X - 0 1")).is_err());
        assert!(Position::from_fen(&format!("{base} w KQx - 0 1")).is_err());
        assert!(Position::from_fen(&format!("{base} w qK - 0 1")).is_err());
        assert!(Position::from_fen(&format!("{base} w KQkqK - 0 1")).is_err());
        // The python-chess castling regex permits repeated letters; duplicate
        // flags collapse to one canonical right.
        let pos = Position::from_fen(&format!("{base} w KK - 0 1")).expect("duplicate K");
        assert!(pos.to_fen().contains(" w K "));
        // Shredder letters map to standard KQkq and round-trip canonically.
        let pos = Position::from_fen(&format!("{base} w HAha - 0 1")).expect("Shredder FEN");
        assert!(pos.to_fen().contains(" w KQkq "));
        let pos = Position::from_fen(&format!("{base} w Hq - 0 1")).expect("partial Shredder FEN");
        assert!(pos.to_fen().contains(" w Kq "));
    }

    #[test]
    fn fen_missing_fields_default_like_python_chess() {
        let placement = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
        let one = Position::from_fen(placement).expect("placement-only FEN");
        assert_eq!(one.to_fen(), format!("{placement} w - - 0 1"));
        assert_eq!(one.side_to_move(), Color::White);
        assert_eq!(one.halfmove_clock(), 0);
        assert_eq!(one.fullmove_number(), 1);

        let two = Position::from_fen(&format!("{placement} b")).expect("turn-only FEN");
        assert_eq!(two.to_fen(), format!("{placement} b - - 0 1"));
        assert_eq!(two.side_to_move(), Color::Black);

        let three = Position::from_fen(&format!("{placement} w KQkq")).expect("no-ep FEN");
        assert_eq!(three.to_fen(), format!("{placement} w KQkq - 0 1"));

        let four = Position::from_fen(&format!("{placement} w KQkq -")).expect("no-clock FEN");
        assert_eq!(four.to_fen(), format!("{placement} w KQkq - 0 1"));
    }

    #[test]
    fn fen_stale_castling_rights_are_cleaned_before_crate_parse() {
        // python-chess accepts this board and cleans all rights (no rooks).
        let bare = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1")
            .expect("stale castling rights are accepted");
        assert_eq!(bare.to_fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 1");

        // Only the rooks actually present on the corners keep their rights.
        let partial = Position::from_fen("r3k3/8/8/8/8/8/8/R3K3 w KQkq - 0 1")
            .expect("partially stale rights are accepted");
        assert_eq!(partial.to_fen(), "r3k3/8/8/8/8/8/8/R3K3 w Qq - 0 1");
    }

    #[test]
    fn perft_rejects_absurd_depth() {
        assert!(perft_fen(START_FEN, MAX_PERFT_DEPTH + 1).is_err());
        assert!(perft_fen(START_FEN, 0).is_ok());
    }

    #[test]
    fn inconsistent_ep_field_does_not_create_phantom_ep_moves() {
        // White to move with an ep target on rank 3 (black-side ep square) is
        // accepted by python-chess but yields no ep captures. The crate would
        // reconstruct e6 from the file + side to move and invent d5e6/f5e6.
        let fen = "4k3/8/8/3PpP2/8/8/8/4K3 w - - e3 0 1";
        let pos = Position::from_fen(fen).expect("inconsistent ep FEN is accepted");
        assert_eq!(pos.raw_ep(), Some(Square::E3.to_index() as u8));
        assert!(pos.to_fen().contains(" e3 "), "raw ep field is retained");
        let moves = pos.legal_moves_uci();
        assert!(
            !moves.iter().any(|m| m == "d5e6" || m == "f5e6"),
            "phantom ep moves generated: {moves:?}"
        );

        // A consistent ep field still reaches the crate and generates the ep
        // capture (black to move after 1.e4, black pawn d4 can capture e3).
        let consistent = Position::from_fen(
            "4k3/8/8/8/3pP3/8/8/4K3 b - - e3 0 1",
        )
        .expect("consistent ep FEN parses");
        assert!(consistent.legal_moves_uci().iter().any(|m| m == "d4e3"));
    }
}
