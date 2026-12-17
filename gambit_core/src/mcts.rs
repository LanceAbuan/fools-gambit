//! PUCT MCTS (WP-F C2) — a bit-faithful port of the python `MCTSSearch`
//! (`training/selfplay.py`, the WP-C search v2) over the C1 arena tree, with
//! virtual loss for in-search parallelism.
//!
//! Contract (must match python `MCTSSearch.search` exactly):
//! - PUCT selection: `score = -child.value_mean + cpuct * child.prior *
//!   sqrt(max(parent.visits, 1)) / (1 + child.visits)`; children iterate in
//!   python-chess `board.legal_moves` order and the strict `>` keeps the
//!   FIRST child on ties.
//! - Root expansion evaluates the root once (softmax over legal logits in
//!   f64), mixes Dirichlet noise `(1-eps)*p + eps*noise` only when there are
//!   2+ legal moves, and never stores the root eval as a visit.
//! - Terminal positions (`is_game_over(claim_draw=True)`, i.e. including
//!   fifty-move and threefold-repetition CLAIMS) get value -1.0 when the
//!   side to move is checkmated, else 0.0 — `terminal_value`.
//! - Negamax backup: the leaf value is credited to the leaf and sign-flipped
//!   at every ply up to and including the root.
//! - Forced-move shortcut: exactly one legal move → `visits[move] = sims`,
//!   root value = the root NN evaluation (the root is never visited, so its
//!   accumulated value mean would be 0.0).
//! - Output: `(4672,) f32` visit counts indexed by the 73x64 policy encoding
//!   + root value + argmax-visit move, identical shapes to `MCTSResult`.
//!
//! Parallelism: simulations run in WAVES of `batch_size` descents. Selections
//! inside a wave apply virtual loss (pending visits + pessimistic effective
//! Q) so concurrent paths diverge; leaves of a wave are evaluated in ONE
//! evaluator call per wave — the pattern C3's python callback will drive
//! (mirroring how `BatchNNEvaluator` aggregates). A leaf selected twice in one
//! wave is evaluated once and both in-flight paths are backed up; an already
//! expanded node is never expanded again. `batch_size = 1` reduces to
//! python-sequential semantics exactly, which is the C6 deterministic parity
//! mode. Threaded execution of a wave (the tree work itself is GIL-free and
//! arena-partitioned) lands with C3/WP-H.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Gamma};

use crate::encoder::{policy_index, POLICY_MOVES};
use crate::position::{Position, TranspositionKey};
use crate::tree::Tree;

/// Knobs for one search — mirrors python `SearchConfig` (puct fields) plus
/// the C2 parallelism/seed knobs python does not have yet.
#[derive(Clone, Debug)]
pub struct SearchConfig {
    /// PUCT exploration constant (python `SearchConfig.cpuct`).
    pub cpuct: f64,
    /// Root Dirichlet noise alpha (python `dirichlet_alpha`).
    pub dirichlet_alpha: f64,
    /// Root noise mixing weight (python `dirichlet_epsilon`).
    pub dirichlet_epsilon: f64,
    /// Apply root noise at all (python `root_noise`).
    pub root_noise: bool,
    /// Simulations per search (python `num_simulations`).
    pub num_simulations: u32,
    /// Virtual-loss magnitude for in-wave selections.
    pub virtual_loss: f64,
    /// Selections per wave (1 = python-sequential parity mode).
    pub batch_size: usize,
    /// Seed for the Dirichlet draw (python seeds via numpy's global rng).
    pub seed: u64,
    /// WP1 (KataGo): force every root child to receive at least
    /// `sqrt(fp_k * prior * visits)` playouts, and subtract that forced
    /// share from the exported policy target. Off = canonical AlphaZero.
    pub forced_playouts: bool,
    /// Forced-playout scale k in `sqrt(k * P * sum(N))` (KataGo uses 2).
    pub fp_k: f64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig {
            cpuct: 1.5,
            dirichlet_alpha: 0.3,
            dirichlet_epsilon: 0.25,
            root_noise: true,
            num_simulations: 64,
            virtual_loss: 1.0,
            batch_size: 1,
            seed: 0,
            forced_playouts: false,
            fp_k: 2.0,
        }
    }
}

/// Batched position evaluator — the Rust mirror of python's `Evaluator`
/// protocol: raw UNMASKED policy logits over the 4672 encoding (row-major,
/// one row per position) and a scalar value per position from the side to
/// move's perspective.
pub trait Evaluator {
    /// Evaluate `batch` (never empty). Returns `(logits, values)` with
    /// `logits.len() == batch.len() * POLICY_MOVES` and
    /// `values.len() == batch.len()`.
    fn evaluate(&mut self, batch: &[Position]) -> (Vec<f32>, Vec<f32>);

    /// History-aware evaluation (WP-H H3). `paths[i]` is the chronological
    /// position sequence from the game ROOT through `batch[i]` inclusive
    /// (`paths[i].last() == &batch[i]`). The 104-plane v2 encoder derives its
    /// deep-history and repetition planes from it; python truncates that
    /// history to the LAST 7 positions (`v2_history_from_stack`), and the
    /// same truncation is the evaluator's job. Default: history-free, so
    /// v1-style evaluators are untouched.
    fn evaluate_history(
        &mut self,
        batch: &[Position],
        _paths: &[Vec<Position>],
    ) -> (Vec<f32>, Vec<f32>) {
        self.evaluate(batch)
    }

    /// True once the evaluator captured a fatal error; searches abort early.
    fn has_error(&self) -> bool {
        false
    }
}

/// Outcome of one root search — the python `MCTSResult` contract.
#[derive(Clone, Debug)]
pub struct SearchResult {
    /// (4672,) f32 visit counts over the 73x64 policy encoding — the training
    /// target (pruned when `forced_playouts` is on, WP1).
    pub visit_counts: Vec<f32>,
    /// Raw (unpruned) visit counts, kept for parity tests and diagnostics.
    pub visit_counts_raw: Vec<f32>,
    /// Root value from the root side-to-move's perspective
    /// (mean of backed-up values; the root NN evaluation in the forced-move
    /// shortcut; `terminal_value` for a terminal root).
    pub root_value: f64,
    /// Most-visited root move (`None` when the root is terminal / has no
    /// legal moves — python `visited_root=False`).
    pub chosen_move: Option<chess::ChessMove>,
    /// False when the search returned early (terminal root / no legal moves).
    pub visited_root: bool,
}

/// Game history strictly before the search root, for repetition state and
/// v2 history planes (WP-H H3).
///
/// Contract: `positions` is chronological (oldest first) and STRICTLY before
/// the search root — for a game played from `P0` with the root at `Pk`, it is
/// `[P0 .. P(k-1)]`. `moves[i]` is the move that produced `positions[i]`
/// (`None` for the game root `P0`, which is where python-chess's pop-walk
/// stops when the move stack empties). `root_move` is the move that produced
/// the search root itself (`None` when the root IS the game start) — without
/// it the repetition walk would stop at the root and never see positions
/// before it, under-detecting threefold claims against python (whose search
/// board carries the full move stack).
#[derive(Clone, Debug, Default)]
pub struct GameHistory {
    pub positions: Vec<Position>,
    pub moves: Vec<Option<chess::ChessMove>>,
    /// The move that produced the search root (`None` at the game start).
    pub root_move: Option<chess::ChessMove>,
}

impl GameHistory {
    /// An empty history (fresh game: the search root IS the game start).
    pub fn empty() -> GameHistory {
        GameHistory::default()
    }

    /// Replay `start` through `ucis` (validated legal, python-chess state
    /// semantics) into (history, root) — the test harness helper.
    pub fn replay(start: &Position, ucis: &[&str]) -> Result<(GameHistory, Position), String> {
        let mut history = GameHistory::empty();
        let mut pos = *start;
        history.positions.push(pos);
        history.moves.push(None);
        for uci in ucis {
            let m = find_legal_uci(&pos, uci)?;
            history.root_move = Some(m);
            pos = pos.make(m);
            history.positions.push(pos);
            history.moves.push(Some(m));
        }
        // Drop the last entry: `positions` must hold only positions BEFORE
        // the returned root, and the root's own move lives in `root_move`.
        history.positions.pop();
        history.moves.pop();
        Ok((history, pos))
    }
}

/// Find the legal move matching a UCI string (python-chess `Move.from_uci` +
/// legality).
pub fn find_legal_uci(pos: &Position, uci: &str) -> Result<chess::ChessMove, String> {
    let uci = uci.trim().to_ascii_lowercase();
    // See Position::make_move_uci: validate ASCII before byte-slicing.
    if !uci.is_ascii() || (uci.len() != 4 && uci.len() != 5) {
        return Err(format!("bad UCI move: {uci:?}"));
    }
    let src = crate::position::parse_square(&uci[0..2])?;
    let dst = crate::position::parse_square(&uci[2..4])?;
    let promo = if uci.len() == 5 {
        Some(crate::position::parse_promo(&uci[4..5])?)
    } else {
        None
    };
    for m in pos.legal_moves() {
        if m.get_source() == src && m.get_dest() == dst && m.get_promotion() == promo {
            return Ok(m);
        }
    }
    Err(format!("illegal move {uci} in position {}", pos.to_fen()))
}

/// python `terminal_value`: a TERMINAL position's value from the side to
/// move's perspective (§10 sign fix: the mated side gets -1.0).
fn terminal_value(pos: &Position) -> f64 {
    if pos.is_checkmate() {
        -1.0
    } else {
        0.0
    }
}

/// The repetition-aware position sequence: game history + the current
/// simulation's path (root ..= current node). Provides python-chess
/// `is_repetition`-style suffix counting over `_transposition_key`s.
struct Seq<'a> {
    base_pos: &'a [Position],
    base_keys: Vec<TranspositionKey>,
    base_moves: &'a [Option<chess::ChessMove>],
    path_pos: Vec<Position>,
    path_keys: Vec<TranspositionKey>,
    path_moves: Vec<Option<chess::ChessMove>>,
    /// The move that produced the search root (`None` at the game start),
    /// captured at `Seq::new` so `reset_path` can re-append the root with
    /// its producing move (WP-H H3 GameHistory contract).
    root_mv: Option<chess::ChessMove>,
}

impl<'a> Seq<'a> {
    fn new(history: &'a GameHistory) -> Seq<'a> {
        debug_assert_eq!(history.positions.len(), history.moves.len());
        Seq {
            base_pos: &history.positions,
            base_keys: history.positions.iter().map(|p| p.transposition_key()).collect(),
            base_moves: &history.moves,
            path_pos: Vec::new(),
            path_keys: Vec::new(),
            path_moves: Vec::new(),
            root_mv: history.root_move,
        }
    }

    fn clear_path(&mut self) {
        self.path_pos.clear();
        self.path_keys.clear();
        self.path_moves.clear();
    }

    /// Reset the per-simulation path to the search root.
    ///
    /// Under the merged WP-H H3 `GameHistory` contract (`positions` are
    /// STRICTLY before the root; the producing move of the root itself
    /// lives in `root_move`) the root is ALWAYS re-appended here, carrying
    /// `root_mv` so the repetition/fifty-move suffix walk (C6 python-chess
    /// `claim_draw=True` parity) steps past the root into the game history
    /// instead of stopping at the seam. (Upstream C3 pushed the root only
    /// on an empty base because its replay base ended AT the root; the H3
    /// contract moved the root into the per-simulation path instead.)
    fn reset_path(&mut self, root: &Position) {
        self.clear_path();
        self.push_path(root, self.root_mv);
    }

    fn push_path(&mut self, pos: &Position, mv: Option<chess::ChessMove>) {
        self.path_pos.push(*pos);
        self.path_keys.push(pos.transposition_key());
        self.path_moves.push(mv);
    }

    fn len(&self) -> usize {
        self.base_pos.len() + self.path_pos.len()
    }

    /// Chronological snapshot of the whole sequence (base history + path).
    /// Captured per wave-leaf BEFORE the next selection clears the path, so
    /// the batched history-aware evaluator sees each leaf's own ancestry.
    fn full_path(&self) -> Vec<Position> {
        let mut v = Vec::with_capacity(self.base_pos.len() + self.path_pos.len());
        v.extend_from_slice(self.base_pos);
        v.extend_from_slice(&self.path_pos);
        v
    }

    fn pos(&self, i: usize) -> &Position {
        if i < self.base_pos.len() {
            &self.base_pos[i]
        } else {
            &self.path_pos[i - self.base_pos.len()]
        }
    }

    fn key(&self, i: usize) -> &TranspositionKey {
        if i < self.base_keys.len() {
            &self.base_keys[i]
        } else {
            &self.path_keys[i - self.base_keys.len()]
        }
    }

    /// The move that produced position `i` (`None` when unknown/oldest).
    fn move_into(&self, i: usize) -> Option<chess::ChessMove> {
        if i == 0 {
            return None;
        }
        if i < self.base_moves.len() {
            self.base_moves[i]
        } else {
            let j = i - self.base_moves.len();
            self.path_moves.get(j).copied().flatten()
        }
    }

    /// Occurrences of `key` in the reversible suffix of positions ending at
    /// `from` (inclusive) — python-chess pops moves off the stack and stops
    /// at `is_irreversible`; this is the same walk without the pops.
    fn suffix_count(&self, from: usize, key: &TranspositionKey) -> u32 {
        let mut i = from;
        let mut count = 0u32;
        loop {
            if self.key(i) == key {
                count += 1;
            }
            if i == 0 {
                break;
            }
            let mv = match self.move_into(i) {
                Some(mv) => mv,
                None => break,
            };
            if self.pos(i - 1).is_irreversible(&mv) {
                break;
            }
            i -= 1;
        }
        count
    }
}

/// python `board.is_game_over(claim_draw=True)` for the LAST position of
/// `seq` (which must be `leaf`), with `legal` its legal moves:
/// mate/stalemate, insufficient material, fifty-move (clock >= 100, or the
/// clock >= 99 variant with a legal non-zeroing move reaching 100 — python
/// `can_claim_fifty_moves`), and threefold-repetition claims (now, or reached
/// by one legal move — python `can_claim_threefold_repetition`).
/// Seventyfive-move / fivefold are subsumed by their claimable counterparts.
fn is_game_over_claim(seq: &Seq, leaf: &Position, legal: &[chess::ChessMove]) -> bool {
    if legal.is_empty() {
        return true; // checkmate or stalemate
    }
    if leaf.is_insufficient_material() {
        return true;
    }
    let clock = leaf.halfmove_clock();
    if clock >= 100 {
        return true; // is_fifty_moves (legal moves exist — checked above)
    }
    let last = seq.len() - 1;
    let key = *seq.key(last);
    if seq.suffix_count(last, &key) >= 3 {
        return true; // threefold now
    }
    if clock >= 99 {
        for m in legal {
            if !leaf.is_zeroing(m) {
                let next = leaf.make(*m);
                if next.halfmove_clock() >= 100 && next.has_legal_move() {
                    return true; // fifty reachable by one quiet move
                }
            }
        }
    }
    for m in legal {
        let next = leaf.make(*m);
        let next_key = next.transposition_key();
        if seq.suffix_count(last, &next_key) >= 2 {
            return true; // threefold reachable by one move
        }
    }
    false
}

/// `board.is_game_over(claim_draw=True)` for `root` given the game's prior
/// positions (`history`, see [`GameHistory`]) — the H3 game loop's per-ply
/// termination check, the same probe the search itself uses at root/leaves.
pub fn is_game_over_claim_draw(root: &Position, history: &GameHistory) -> bool {
    let mut seq = Seq::new(history);
    seq.push_path(root, history.root_move);
    let legal = root.legal_moves();
    is_game_over_claim(&seq, root, &legal)
}

/// Run one search. `root` is the position to search; `history` carries the
/// game's prior positions for repetition claims (empty for a fresh game).
pub fn search(
    root: &Position,
    history: &GameHistory,
    cfg: &SearchConfig,
    evaluator: &mut dyn Evaluator,
) -> SearchResult {
    search_impl(root, history, cfg, evaluator).0
}

/// Search implementation returning the final arena as well, so tests can pin
/// structural invariants (one child list per expanded node) that the public
/// visit-count contract cannot see.
fn search_impl(
    root: &Position,
    history: &GameHistory,
    cfg: &SearchConfig,
    evaluator: &mut dyn Evaluator,
) -> (SearchResult, Tree) {
    let zeros = || vec![0f32; POLICY_MOVES];
    let legal_pairs = root.legal_moves_python_order();
    let plain: Vec<chess::ChessMove> = legal_pairs.iter().map(|(_, m)| *m).collect();
    let mut tree = Tree::new();

    if plain.is_empty() {
        return (
            SearchResult {
                visit_counts: zeros(),
                visit_counts_raw: zeros(),
                root_value: terminal_value(root),
                chosen_move: None,
                visited_root: false,
            },
            tree,
        );
    }

    let mut seq = Seq::new(history);
    seq.push_path(root, history.root_move);

    // Root expansion (python `_evaluate_and_expand(root, add_root_noise=True)`).
    if is_game_over_claim(&seq, root, &plain) {
        let tv = terminal_value(root);
        return (
            SearchResult {
                visit_counts: zeros(),
                visit_counts_raw: zeros(),
                root_value: tv,
                chosen_move: None,
                visited_root: false,
            },
            tree,
        );
    }
    let root_path = seq.full_path();
    let (logits, values) =
        evaluator.evaluate_history(std::slice::from_ref(root), std::slice::from_ref(&root_path));
    debug_assert!(values.len() == 1 && logits.len() >= POLICY_MOVES);
    let noise: Option<Vec<f64>> = if cfg.root_noise && plain.len() > 1 {
        let mut rng = StdRng::seed_from_u64(cfg.seed);
        Some(dirichlet(&mut rng, cfg.dirichlet_alpha, plain.len()))
    } else {
        None
    };
    let root_idx = tree.root();
    expand(&mut tree, root_idx, &legal_pairs, &logits[..POLICY_MOVES], noise.as_deref(), cfg);

    // Forced move: python returns early with visits[move] = sims and the
    // root NN evaluation (the root is never visited, so value_mean is 0.0).
    if plain.len() == 1 {
        let mut counts = zeros();
        counts[legal_pairs[0].0] = cfg.num_simulations as f32;
        return (
            SearchResult {
                visit_counts: counts.clone(),
                visit_counts_raw: counts,
                root_value: f64::from(values[0]),
                chosen_move: Some(plain[0]),
                visited_root: true,
            },
            tree,
        );
    }

    // Simulations in waves.
    let mut remaining = cfg.num_simulations;
    let batch = cfg.batch_size.max(1);
    while remaining > 0 && !evaluator.has_error() {
        let wave = (remaining as usize).min(batch);
        // (path, leaf position, node, history path) per in-wave leaf;
        // terminals are backed up immediately.
        let mut wave_leaves: Vec<(Vec<u32>, Position, u32, Vec<Position>)> =
            Vec::with_capacity(wave);
        for _ in 0..wave {
            let mut pos = *root;
            let mut node = tree.root();
            let mut path = vec![node];
            seq.reset_path(&pos);
            loop {
                let descend = {
                    let n = tree.node(node);
                    n.expanded && !n.children.is_empty() && !n.terminal
                };
                if !descend {
                    break;
                }
                let child = if node == tree.root() && cfg.forced_playouts {
                    select_child_forced(&tree, node, cfg)
                } else {
                    select_child(&tree, node, cfg)
                };
                tree.add_virtual_loss(child);
                let mv = tree.node(child).mv.expect("non-root node has a move");
                pos = pos.make(mv);
                seq.push_path(&pos, Some(mv));
                path.push(child);
                node = child;
            }

            let n = tree.node(node);
            if n.terminal {
                let v = n.terminal_value;
                tree.backup(&path, v);
            } else if let Some(queued_idx) = wave_leaves
                .iter()
                .position(|(_, _, id, _)| *id == node)
            {
                // Selected twice within one wave (virtual loss did not fully
                // deter it). Remove the queued entry so the batch phase cannot
                // evaluate/expand it again, then evaluate the leaf ONCE through
                // the history-aware path — the old code called the
                // history-free evaluator here, feeding v2 models the wrong
                // planes. Both selections took the same tree path, so both
                // in-flight backups settle with that one value.
                let (queued_path, _, queued_node, queued_history) =
                    wave_leaves.remove(queued_idx);
                debug_assert_eq!(queued_node, node);
                let (logits, values) = evaluator.evaluate_history(
                    std::slice::from_ref(&pos),
                    std::slice::from_ref(&queued_history),
                );
                debug_assert_eq!(values.len(), 1);
                debug_assert!(logits.len() >= POLICY_MOVES);
                let value = expand_leaf_with_logits(
                    &mut tree,
                    node,
                    &pos,
                    &logits[..POLICY_MOVES],
                    values[0] as f64,
                    cfg,
                );
                tree.backup(&queued_path, value);
                tree.backup(&path, value);
            } else if is_game_over_claim(&seq, &pos, &pos.legal_moves()) {
                let tv = terminal_value(&pos);
                let n = tree.node_mut(node);
                n.terminal = true;
                n.terminal_value = tv;
                n.expanded = true;
                tree.backup(&path, tv);
            } else {
                let leaf_path = seq.full_path();
                wave_leaves.push((path, pos, node, leaf_path));
            }
        }

        if !wave_leaves.is_empty() {
            let batch_pos: Vec<Position> = wave_leaves.iter().map(|(_, p, _, _)| *p).collect();
            let batch_paths: Vec<Vec<Position>> =
                wave_leaves.iter().map(|(_, _, _, path)| path.clone()).collect();
            let (logits, values) = evaluator.evaluate_history(&batch_pos, &batch_paths);
            debug_assert_eq!(values.len(), batch_pos.len());
            debug_assert!(logits.len() >= batch_pos.len() * POLICY_MOVES);
            for (i, (path, pos, node, _leaf_path)) in wave_leaves.into_iter().enumerate() {
                // values[i] is THIS leaf eval - pass the matching row through
                // so the backup credits the right node.
                let value = expand_leaf_with_logits(
                    &mut tree,
                    node,
                    &pos,
                    &logits[i * POLICY_MOVES..(i + 1) * POLICY_MOVES],
                    values[i] as f64,
                    cfg,
                );
                tree.backup(&path, value);
            }
        }
        remaining -= wave as u32;
    }

    // Export: visit counts over the 4672 encoding + argmax-visit move (first
    // child wins ties, matching python's `max`).
    let mut counts = zeros();
    let root_children = tree.node(tree.root()).children.clone();
    let total_visits = tree.node(tree.root()).effective_visits().max(1) as f64;
    let mut best: Option<(u32, chess::ChessMove)> = None;
    for &c in &root_children {
        let child = tree.node(c);
        let mv = child.mv.expect("non-root node has a move");
        counts[policy_index(root, &mv)] = child.visit_count as f32;
        let better = match best {
            None => true,
            Some((bc, _)) => child.visit_count > bc,
        };
        if better {
            best = Some((child.visit_count, mv));
        }
    }
    let raw_counts = counts.clone();

    // WP1 (KataGo): policy target pruning. The forced playouts above were
    // exploration, not preference — subtract that share from every non-best
    // child (never below 1; children reduced to <=1 visit are dropped).
    if cfg.forced_playouts {
        if let Some((_best_visits, best_mv)) = best {
            let best_idx = policy_index(root, &best_mv);
            for &c in &root_children {
                let child = tree.node(c);
                let mv = child.mv.expect("non-root node has a move");
                let idx = policy_index(root, &mv);
                if idx == best_idx {
                    continue;
                }
                let quota =
                    (cfg.fp_k * child.prior.clamp(0.0, 1.0) * total_visits).sqrt();
                let excess = quota.min(child.visit_count as f64) as f32;
                let kept = child.visit_count as f32 - excess;
                counts[idx] = if kept <= 1.0 { 0.0 } else { kept };
            }
        }
    }

    let result = SearchResult {
        visit_counts: counts,
        visit_counts_raw: raw_counts,
        root_value: tree.node(tree.root()).value_mean(),
        chosen_move: best.map(|(_, mv)| mv),
        visited_root: true,
    };
    (result, tree)
}

/// PUCT child selection (python `_select_child`), over effective (virtual
/// loss inclusive) statistics.
///
/// The parent exploration factor uses COMMITTED visits (`visit_count`), not
/// `effective_visits()`: under batch_size=1 the current simulation's virtual
/// loss on this node would otherwise score the parent as sqrt(V+1) while
/// python-chess scores sqrt(V), breaking sequential parity.
fn select_child(tree: &Tree, node: u32, cfg: &SearchConfig) -> u32 {
    let n = tree.node(node);
    let sqrt_parent = (n.visit_count.max(1) as f64).sqrt();
    let mut best = None;
    let mut best_score = f64::NEG_INFINITY;
    for &c in &n.children {
        let child = tree.node(c);
        let exploit = -child.effective_value_mean(cfg.virtual_loss);
        let explore =
            cfg.cpuct * child.prior * sqrt_parent / (1.0 + child.effective_visits() as f64);
        let score = exploit + explore;
        if score.is_finite() && score > best_score {
            best_score = score;
            best = Some(c);
        }
    }
    // Keep a deterministic legal move even if a degenerate prior made every
    // score non-finite.
    best.unwrap_or(n.children[0])
}

/// Root selection with KataGo forced playouts (WP1): every root child below
/// its quota `sqrt(k * P(c) * sum(N))` is forced (PUCT = +infinity) so that
/// Dirichlet-noise moves receive a minimum share of visits regardless of an
/// early negative evaluation. Among forced children the largest deficit wins.
/// Only used at the root: deeper selections stay plain PUCT.
fn select_child_forced(tree: &Tree, node: u32, cfg: &SearchConfig) -> u32 {
    let n = tree.node(node);
    let total = n.effective_visits().max(1) as f64;
    let mut forced: Option<(u32, f64)> = None; // (child, deficit)
    let mut best = None;
    let mut best_score = f64::NEG_INFINITY;
    for &c in &n.children {
        let child = tree.node(c);
        let visits = child.effective_visits() as f64;
        let quota = (cfg.fp_k * child.prior.clamp(0.0, 1.0) * total).sqrt();
        if visits < quota {
            let deficit = quota - visits;
            if forced.is_none_or(|(_, d)| deficit > d) {
                forced = Some((c, deficit));
            }
            continue;
        }
        let exploit = -child.effective_value_mean(cfg.virtual_loss);
        let explore = cfg.cpuct * child.prior * total.sqrt() / (1.0 + visits);
        let score = exploit + explore;
        if score > best_score {
            best_score = score;
            best = Some(c);
        }
    }
    if let Some((c, _)) = forced {
        return c;
    }
    best.unwrap_or_else(|| n.children[0])
}

/// Wave-leaf expansion from a batch row (no noise below the root). The value
/// is taken from the evaluator VALUES row when provided shape-wise; the
/// logits row drives the priors.
fn expand_leaf_with_logits(
    tree: &mut Tree,
    node: u32,
    pos: &Position,
    logits: &[f32],
    value: f64,
    cfg: &SearchConfig,
) -> f64 {
    let legal_pairs = pos.legal_moves_python_order();
    expand(tree, node, &legal_pairs, &logits[..POLICY_MOVES], None, cfg);
    value
}

/// Create children for `node` from its legal moves (python-chess order) with
/// softmax priors over the legal logits, optionally mixed with root noise.
///
/// Idempotent: an already-expanded node keeps its existing child list. The
/// wave collision path removes its queued entry before expanding, but this
/// guard keeps any stale/duplicate queued entry from cloning the subtree.
fn expand(
    tree: &mut Tree,
    node: u32,
    legal_pairs: &[(usize, chess::ChessMove)],
    logits: &[f32],
    noise: Option<&[f64]>,
    cfg: &SearchConfig,
) {
    if tree.node(node).expanded {
        return;
    }
    let raw: Vec<f64> = legal_pairs.iter().map(|(idx, _)| logits[*idx] as f64).collect();
    let max = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = raw.iter().map(|r| (r - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    for (i, (_, m)) in legal_pairs.iter().enumerate() {
        let mut prior = exps[i] / sum;
        if let Some(nz) = noise {
            prior = (1.0 - cfg.dirichlet_epsilon) * prior + cfg.dirichlet_epsilon * nz[i];
        }
        tree.push_child(node, Some(*m), prior);
    }
    tree.node_mut(node).expanded = true;
}

/// Dirichlet(alpha, n) sample via normalized Gammas (python draws from
/// numpy's Dirichlet — same distribution, independent stream).
fn dirichlet(rng: &mut StdRng, alpha: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return vec![1.0 / n as f64; n];
    }
    let gamma = Gamma::new(alpha, 1.0).expect("dirichlet alpha > 0");
    let xs: Vec<f64> = (0..n).map(|_| gamma.sample(rng)).collect();
    let sum: f64 = xs.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        // Extreme alpha can under/overflow the Gamma samples; fall back to a
        // uniform prior instead of producing NaN probabilities.
        return vec![1.0 / n as f64; n];
    }
    xs.into_iter().map(|x| x / sum).collect()
}

/// Mirror of python `select_move_from_visits`: sample a move index from the
/// visit distribution at temperature `tau` (tau <= 1e-6 degenerates to the
/// argmax — first index on ties, matching python's `max`).
pub fn select_by_temperature(
    legal_indices: &[usize],
    visit_counts: &[f32],
    temperature: f64,
    rng: &mut StdRng,
) -> usize {
    assert!(!legal_indices.is_empty(), "no legal moves to select from");
    if temperature <= 1e-6 {
        let mut best = legal_indices[0];
        for &idx in &legal_indices[1..] {
            if visit_counts[idx] > visit_counts[best] {
                best = idx;
            }
        }
        return best;
    }
    let counts: Vec<f64> = legal_indices
        .iter()
        .map(|&idx| visit_counts[idx].max(0.0) as f64)
        .collect();
    let max_count = counts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_count.is_finite() || max_count <= 0.0 {
        return legal_indices[0];
    }
    // Compute in log space with a max shift exactly like python
    // `select_move_from_visits`: counts ** (1 / temperature) overflows to inf
    // for small temperatures (and inf/inf becomes nan), while the shifted log
    // form turns tiny temperatures into a stable argmax.
    let mut logits: Vec<f64> = counts
        .iter()
        .map(|&c| {
            if c > 0.0 {
                c.ln() / temperature
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for logit in &mut logits {
        *logit -= max_logit;
    }
    let probs: Vec<f64> = logits.iter().map(|l| l.exp()).collect();
    let total: f64 = probs.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        // Python fallback: max(indices, key=visit_counts), first index on ties.
        let mut best = legal_indices[0];
        for &idx in &legal_indices[1..] {
            if visit_counts[idx] > visit_counts[best] {
                best = idx;
            }
        }
        return best;
    }
    let draw = rand::Rng::gen::<f64>(rng) * total;
    let mut acc = 0.0;
    for (i, p) in probs.iter().enumerate() {
        acc += p;
        if draw < acc {
            return legal_indices[i];
        }
    }
    legal_indices[legal_indices.len() - 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::policy_index;
    use crate::position::move_uci;

    const MATE_IN_1: &str = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1";
    const MATED: &str = "3R2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1";
    const SINGLE_MOVE: &str = "7k/5K2/8/8/8/8/8/6R1 b - - 0 1";
    /// Black to move with exactly two legal king moves (Kg8 / Kh7); the white
    /// rook keeps the position non-terminal, so a 3-wide wave must collide.
    const TWO_MOVES: &str = "7k/8/5K2/8/8/8/8/R7 b - - 0 1";

    /// Uniform priors, constant value: the deterministic test double.
    struct StubEvaluator {
        value: f32,
        calls: usize,
        positions: usize,
    }

    impl StubEvaluator {
        fn new(value: f32) -> StubEvaluator {
            StubEvaluator { value, calls: 0, positions: 0 }
        }
    }

    impl Evaluator for StubEvaluator {
        fn evaluate(&mut self, batch: &[Position]) -> (Vec<f32>, Vec<f32>) {
            self.calls += 1;
            self.positions += batch.len();
            (
                vec![0.0f32; batch.len() * POLICY_MOVES],
                vec![self.value; batch.len()],
            )
        }
    }

    /// Records the exact evaluator-call shape and positions, so a wave test can
    /// prove a collided leaf is evaluated once and that the collision path
    /// still uses history-aware evaluation.
    #[derive(Default)]
    struct RecordingEvaluator {
        calls: usize,
        batch_sizes: Vec<usize>,
        history_batches: Vec<usize>,
        positions: Vec<String>,
    }

    impl Evaluator for RecordingEvaluator {
        fn evaluate(&mut self, batch: &[Position]) -> (Vec<f32>, Vec<f32>) {
            self.calls += 1;
            self.batch_sizes.push(batch.len());
            self.positions.extend(batch.iter().map(|p| p.to_fen()));
            (
                vec![0.0f32; batch.len() * POLICY_MOVES],
                vec![0.0f32; batch.len()],
            )
        }

        fn evaluate_history(
            &mut self,
            batch: &[Position],
            paths: &[Vec<Position>],
        ) -> (Vec<f32>, Vec<f32>) {
            self.history_batches.push(paths.len());
            self.evaluate(batch)
        }
    }

    fn search_uci(
        fen: &str,
        ucis: &[&str],
        cfg: &SearchConfig,
        evaluator: &mut dyn Evaluator,
    ) -> SearchResult {
        let start = Position::from_fen(fen).expect("valid test fen");
        let (history, root) = GameHistory::replay(&start, ucis).expect("legal replay");
        search(&root, &history, cfg, evaluator)
    }

    #[test]
    fn mate_in_1_is_found() {
        let mut ev = StubEvaluator::new(0.0);
        let cfg = SearchConfig { num_simulations: 96, seed: 7, ..SearchConfig::default() };
        let result = search_uci(MATE_IN_1, &[], &cfg, &mut ev);
        assert!(result.visited_root);
        let best = result.chosen_move.expect("live root has a move");
        assert_eq!(move_uci(&best), "d1d8");
        let total: f32 = result.visit_counts.iter().sum();
        assert_eq!(total, 96.0);
        let max = result.visit_counts.iter().cloned().fold(f32::MIN, f32::max);
        assert!(max >= 48.0, "the mate should dominate: max={max}");
    }

    /// WP1: skewed priors + forced playouts — a low-prior move must receive a
    /// minimum share of visits, and the exported target drops that forced
    /// share (pruned sum < raw times).
    struct SkewEvaluator {
        hot_uci: &'static str,
        root: Position,
    }

    impl Evaluator for SkewEvaluator {
        fn evaluate(&mut self, batch: &[Position]) -> (Vec<f32>, Vec<f32>) {
            let mut logits = vec![-6.0f32; batch.len() * POLICY_MOVES];
            let mv = find_legal_uci(&self.root, self.hot_uci).expect("hot move is legal");
            let idx = policy_index(&self.root, &mv);
            for row in 0..batch.len() {
                logits[row * POLICY_MOVES + idx] = 6.0;
            }
            (logits, vec![0.0f32; batch.len()])
        }
    }

    #[test]
    fn forced_playouts_export_pruned_target() {
        const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let start = Position::from_fen(START).expect("startpos");
        let base = SearchConfig {
            num_simulations: 64,
            seed: 3,
            root_noise: false,
            ..SearchConfig::default()
        };
        let mut ev_off = SkewEvaluator { hot_uci: "e2e4", root: start };
        let off = search_uci(START, &[], &base, &mut ev_off);

        let cfg_on = SearchConfig { forced_playouts: true, ..base };
        let mut ev_on = SkewEvaluator { hot_uci: "e2e4", root: start };
        let on = search_uci(START, &[], &cfg_on, &mut ev_on);

        let raw_on: f32 = on.visit_counts_raw.iter().sum();
        let pruned_on: f32 = on.visit_counts.iter().sum();
        let off_total: f32 = off.visit_counts.iter().sum();
        assert_eq!(raw_on, 64.0, "raw export keeps every simulation");
        assert_eq!(off_total, 64.0);
        assert!(
            pruned_on < raw_on,
            "forced share must be pruned from the target: pruned={pruned_on} raw={raw_on}"
        );
        let visited_on = on.visit_counts_raw.iter().filter(|c| **c >= 1.0).count();
        let visited_off = off.visit_counts.iter().filter(|c| **c >= 1.0).count();
        assert!(
            visited_on > visited_off,
            "forced playouts must visit more root moves: on={visited_on} off={visited_off}"
        );
        assert_eq!(on.chosen_move, off.chosen_move, "best move must not change");
    }

    #[test]
    fn terminal_root_needs_no_evaluation() {
        let mut ev = StubEvaluator::new(0.0);
        let cfg = SearchConfig::default();
        let result = search_uci(MATED, &[], &cfg, &mut ev);
        assert!(!result.visited_root);
        assert_eq!(result.root_value, -1.0);
        assert!(result.visit_counts.iter().all(|c| *c == 0.0));
        assert!(result.chosen_move.is_none());
        assert_eq!(ev.calls, 0);
    }

    #[test]
    fn fifty_move_claim_stays_at_100_while_automatic_rule_is_150() {
        // Same legal rook position as the Position threshold test: the
        // history-independent automatic rule is clock >= 150, but the MCTS
        // claim-aware adjudicator must still treat clock >= 100 as a draw.
        let pos = Position::from_fen("8/8/8/8/8/1k6/8/1K1R4 w - - 100 80").unwrap();
        assert!(!pos.is_terminal());
        assert!(is_game_over_claim_draw(&pos, &GameHistory::empty()));
    }

    #[test]
    fn forced_move_shortcut() {
        let mut ev = StubEvaluator::new(0.42);
        let cfg = SearchConfig { num_simulations: 10, ..SearchConfig::default() };
        let result = search_uci(SINGLE_MOVE, &[], &cfg, &mut ev);
        assert!(result.visited_root);
        let mv = result.chosen_move.expect("forced move");
        assert_eq!(move_uci(&mv), "h8h7");
        let root = Position::from_fen(SINGLE_MOVE).unwrap();
        assert_eq!(result.visit_counts[policy_index(&root, &mv)], 10.0);
        let total: f32 = result.visit_counts.iter().sum();
        assert_eq!(total, 10.0);
        // Forced-move root value is the root NN eval, not the unvisited
        // root's 0.0 value_mean.
        assert!((result.root_value - 0.42).abs() < 1e-6);
        assert_eq!(ev.calls, 1);
    }

    #[test]
    fn threefold_claim_semantics_match_python() {
        // Two full knight shuffles: the start position has now occurred three
        // times, so the root is game-over under claim_draw=True semantics
        // (no evaluation, zero visits, draw value).
        let cfg = SearchConfig { num_simulations: 4, ..SearchConfig::default() };
        let shuffle = &["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"];
        let mut ev = StubEvaluator::new(0.0);
        let result = search_uci(crate::position::START_FEN, shuffle, &cfg, &mut ev);
        assert!(!result.visited_root);
        assert_eq!(result.root_value, 0.0);
        assert!(result.visit_counts.iter().all(|c| *c == 0.0));
        assert_eq!(ev.calls, 0);

        // One full shuffle: only one prior occurrence of the start position,
        // so the root is LIVE and the search must evaluate it.
        let mut ev = StubEvaluator::new(0.0);
        let result = search_uci(
            crate::position::START_FEN,
            &["g1f3", "g8f6", "f3g1", "f6g8"],
            &cfg,
            &mut ev,
        );
        assert!(result.visited_root);
        assert_eq!(ev.calls, 5); // root eval + 4 single-leaf waves
    }

    #[test]
    fn wave_collision_expands_once_and_backs_up_both_paths() {
        let root = Position::from_fen(TWO_MOVES).expect("valid test fen");
        let cfg = SearchConfig {
            num_simulations: 3,
            batch_size: 3,
            root_noise: false,
            ..SearchConfig::default()
        };
        let mut ev = RecordingEvaluator::default();
        let (result, tree) = search_impl(&root, &GameHistory::empty(), &cfg, &mut ev);

        assert!(result.visited_root);
        assert_eq!(result.visit_counts.iter().sum::<f32>(), 3.0);

        // Root eval, one inline history-aware eval for the collided leaf, then
        // one residual wave batch. The collision must not re-evaluate or
        // re-expand the leaf; history_batches proves the inline eval did not
        // fall back to the history-free evaluator.
        assert_eq!(ev.calls, 3);
        assert_eq!(ev.batch_sizes, vec![1, 1, 1]);
        assert_eq!(ev.history_batches, vec![1, 1, 1]);
        assert_eq!(ev.positions.len(), 3, "each selected leaf is evaluated once");
        let mut unique = ev.positions.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), 3, "no leaf may appear in two eval rows");

        let root_idx = tree.root();
        let root_children = tree.node(root_idx).children.clone();
        assert_eq!(root_children.len(), 2);
        assert_eq!(tree.node(root_idx).visit_count, 3);
        assert_eq!(tree.node(root_idx).pending, 0);

        let mut expected_nodes = 1 + root_children.len();
        for (i, &child) in root_children.iter().enumerate() {
            let node = tree.node(child);
            assert!(node.expanded, "root child {i} must be expanded");
            let child_pos = root.make(node.mv.expect("root child has a move"));
            let expected_children = child_pos.legal_moves_python_order().len();
            assert_eq!(
                node.children.len(),
                expected_children,
                "root child {i} must have exactly one child per legal move"
            );
            expected_nodes += expected_children;
        }
        assert_eq!(tree.len(), expected_nodes, "no duplicated subtree");

        // Selection order on this position is first child, second child, first
        // child again. The collision must back up both first-child paths and
        // clear both virtual-loss pendings; the second child is backed up once.
        let first = tree.node(root_children[0]);
        assert_eq!(first.visit_count, 2);
        assert_eq!(first.pending, 0);
        let second = tree.node(root_children[1]);
        assert_eq!(second.visit_count, 1);
        assert_eq!(second.pending, 0);
    }

    #[test]
    fn expand_already_expanded_node_is_noop() {
        let pos = Position::from_fen(TWO_MOVES).expect("valid test fen");
        let legal = pos.legal_moves_python_order();
        let logits = vec![0.0f32; POLICY_MOVES];
        let cfg = SearchConfig::default();
        let mut tree = Tree::new();
        let root = tree.root();

        expand(&mut tree, root, &legal, &logits, None, &cfg);
        let children = tree.node(root).children.clone();
        let node_count = tree.len();
        assert_eq!(children.len(), legal.len());

        // Defensive guard: a stale/duplicate expansion request must not append
        // a second copy of the child list.
        expand(&mut tree, root, &legal, &logits, None, &cfg);
        assert_eq!(tree.node(root).children, children);
        assert_eq!(tree.len(), node_count);
    }

    #[test]
    fn wave_batch_sums_and_is_deterministic() {
        let cfg = |seed: u64| SearchConfig {
            num_simulations: 32,
            batch_size: 4,
            root_noise: true,
            seed,
            ..SearchConfig::default()
        };
        let mut ev_a = StubEvaluator::new(0.25);
        let a = search_uci(MATE_IN_1, &[], &cfg(11), &mut ev_a);
        let mut ev_b = StubEvaluator::new(0.25);
        let b = search_uci(MATE_IN_1, &[], &cfg(11), &mut ev_b);
        assert_eq!(a.visit_counts, b.visit_counts, "same seed must reproduce");
        let total: f32 = a.visit_counts.iter().sum();
        assert_eq!(total, 32.0);
        let mut ev_c = StubEvaluator::new(0.25);
        let c = search_uci(MATE_IN_1, &[], &cfg(12), &mut ev_c);
        let all_legal = a
            .visit_counts
            .iter()
            .chain(c.visit_counts.iter())
            .all(|v| *v >= 0.0);
        assert!(all_legal);
    }

    #[test]
    fn sequential_mode_is_batch_one_reduced() {
        // batch_size=1 must equal the plain sequential search: no virtual
        // loss can be in flight when every wave has exactly one selection.
        let cfg = SearchConfig { num_simulations: 24, seed: 3, ..SearchConfig::default() };
        let mut seq = StubEvaluator::new(-0.4);
        let a = search_uci(MATE_IN_1, &[], &cfg, &mut seq);
        let one = SearchConfig { batch_size: 1, ..cfg };
        let mut wav = StubEvaluator::new(-0.4);
        let b = search_uci(MATE_IN_1, &[], &one, &mut wav);
        assert_eq!(a.visit_counts, b.visit_counts);
        assert_eq!(a.root_value, b.root_value);
    }

    #[test]
    fn temperature_argmax_takes_first_max() {
        let mut rng = StdRng::seed_from_u64(1);
        let legal = vec![10usize, 20, 30];
        let mut counts = vec![0.0f32; POLICY_MOVES];
        counts[10] = 4.0;
        counts[30] = 4.0;
        assert_eq!(select_by_temperature(&legal, &counts, 0.0, &mut rng), 10);
    }

    #[test]
    fn temperature_selection_uses_log_space_at_tiny_temperature() {
        let mut rng = StdRng::seed_from_u64(7);
        let legal = vec![10usize, 20, 30];
        let mut counts = vec![0.0f32; POLICY_MOVES];
        counts[10] = 1.0;
        counts[20] = 4.0;
        counts[30] = 2.0;
        // Direct powf overflowed to inf for all positive counts at small tau;
        // the log-space max shift must instead concentrate on the argmax.
        for _ in 0..64 {
            assert_eq!(select_by_temperature(&legal, &counts, 1e-4, &mut rng), 20);
        }
        // All-zero counts keep the python fallback to the first legal index.
        let zeros = vec![0.0f32; POLICY_MOVES];
        assert_eq!(select_by_temperature(&legal, &zeros, 1.0, &mut rng), 10);
        // Temperature 1 samples proportionally but never outside legal_indices.
        for _ in 0..64 {
            assert!(legal.contains(&select_by_temperature(&legal, &counts, 1.0, &mut rng)));
        }
    }

    #[test]
    fn select_child_uses_committed_parent_visits_not_pending() {
        let mut tree = Tree::new();
        let root = tree.root();
        let a = tree.push_child(root, None, 0.5);
        let x = tree.push_child(a, None, 0.5);
        tree.push_child(a, None, 0.5); // y (the losing sibling)
        {
            let na = tree.node_mut(a);
            na.expanded = true;
            na.visit_count = 1;
            na.pending = 1; // current batch=1 simulation already descended into a
            let nx = tree.node_mut(x);
            nx.visit_count = 1;
            nx.value_sum = -0.45;
        }
        let cfg = SearchConfig { cpuct: 1.5, ..SearchConfig::default() };
        // sqrt(parent) must use committed visit_count=1: x scores
        // 0.45 + 0.375 = 0.825 > y's 0.75. Including pending (sqrt(2)) would
        // make y win (1.061 > 0.980) and break sequential parity.
        assert_eq!(select_child(&tree, a, &cfg), x);
    }

    struct VariedValueEvaluator;

    impl Evaluator for VariedValueEvaluator {
        fn evaluate(&mut self, batch: &[Position]) -> (Vec<f32>, Vec<f32>) {
            let values = batch
                .iter()
                .map(|p| {
                    let hash = p
                        .to_fen()
                        .bytes()
                        .fold(0u64, |acc, b| acc.wrapping_mul(131).wrapping_add(b as u64));
                    (((hash % 1801) as f64 / 1000.0) - 0.9) as f32
                })
                .collect();
            (vec![0.0f32; batch.len() * POLICY_MOVES], values)
        }
    }

    /// Reference sequential search for batch_size=1 parity: committed stats, no
    /// virtual loss, same expansion/priors as `expand` and the same negamax
    /// backup. Mirrors python `MCTSSearch` for this deterministic position.
    fn reference_sequential_search(
        root: &Position,
        cfg: &SearchConfig,
        evaluator: &mut dyn Evaluator,
    ) -> Vec<f32> {
        let legal = root.legal_moves_python_order();
        let mut tree = Tree::new();
        let (logits, _values) = evaluator.evaluate(std::slice::from_ref(root));
        let root_node = tree.root();
        expand(&mut tree, root_node, &legal, &logits[..POLICY_MOVES], None, cfg);
        for _ in 0..cfg.num_simulations {
            let mut pos = *root;
            let mut node = tree.root();
            let mut path = vec![node];
            loop {
                let n = tree.node(node);
                if !(n.expanded && !n.children.is_empty() && !n.terminal) {
                    break;
                }
                let sqrt_parent = (n.visit_count.max(1) as f64).sqrt();
                let mut best = None;
                let mut best_score = f64::NEG_INFINITY;
                for &c in &n.children {
                    let child = tree.node(c);
                    let exploit = -child.value_mean();
                    let explore =
                        cfg.cpuct * child.prior * sqrt_parent / (1.0 + child.visit_count as f64);
                    let score = exploit + explore;
                    if score.is_finite() && score > best_score {
                        best_score = score;
                        best = Some(c);
                    }
                }
                let child = best.unwrap_or(n.children[0]);
                let mv = tree.node(child).mv.expect("child has move");
                pos = pos.make(mv);
                path.push(child);
                node = child;
            }
            let n = tree.node(node);
            let value = if n.terminal {
                n.terminal_value
            } else if is_game_over_claim_draw(&pos, &GameHistory::empty()) {
                let tv = terminal_value(&pos);
                let nm = tree.node_mut(node);
                nm.terminal = true;
                nm.terminal_value = tv;
                nm.expanded = true;
                tv
            } else {
                let (leaf_logits, leaf_values) = evaluator.evaluate(std::slice::from_ref(&pos));
                let legal = pos.legal_moves_python_order();
                expand(
                    &mut tree,
                    node,
                    &legal,
                    &leaf_logits[..POLICY_MOVES],
                    None,
                    cfg,
                );
                leaf_values[0] as f64
            };
            let mut back = value;
            for &idx in path.iter().rev() {
                let nm = tree.node_mut(idx);
                nm.visit_count += 1;
                nm.value_sum += back;
                back = -back;
            }
        }
        let mut counts = vec![0f32; POLICY_MOVES];
        for &c in &tree.node(tree.root()).children {
            let child = tree.node(c);
            let mv = child.mv.expect("root child has move");
            counts[policy_index(root, &mv)] = child.visit_count as f32;
        }
        counts
    }

    #[test]
    fn batch_one_varied_values_match_sequential_reference() {
        let root = Position::from_fen(crate::position::START_FEN).expect("startpos");
        let cfg = SearchConfig {
            num_simulations: 32,
            batch_size: 1,
            root_noise: false,
            forced_playouts: false,
            cpuct: 1.5,
            ..SearchConfig::default()
        };
        let mut rust_ev = VariedValueEvaluator;
        let result = search(&root, &GameHistory::empty(), &cfg, &mut rust_ev);
        let mut ref_ev = VariedValueEvaluator;
        let expected = reference_sequential_search(&root, &cfg, &mut ref_ev);
        assert_eq!(result.visit_counts, expected);
        assert_eq!(result.visit_counts_raw, expected);
    }
}
