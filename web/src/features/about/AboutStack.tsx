const STACK = [
  {
    name: 'React',
    role: 'Interface',
    detail:
      'TypeScript, Vite, React Router, and Zustand drive the client. The visual layer is a token-based editorial design system built for clarity on board and dashboard alike.',
  },
  {
    name: 'FastAPI',
    role: 'Gateway',
    detail:
      'Owns game state, validates commands, exposes health and metrics, and terminates the topic-based WebSocket used by Play and Watch.',
  },
  {
    name: 'Python',
    role: 'Orchestration',
    detail:
      'Runs the training loop, self-play workers, arena gates, rating ledger, persistence, and the processes that tie them together.',
  },
  {
    name: 'Rust',
    role: 'Hot path',
    detail:
      'The gambit_core extension uses PyO3 for bitboard move generation, board state, and batched tensor encoding without moving training out of Python.',
  },
  {
    name: 'PyTorch',
    role: 'Learning',
    detail:
      'Defines the residual policy/value network, runs optimization on the local GPU, and writes the checkpoints promoted by the arena.',
  },
] as const;

export function AboutStack() {
  return (
    <section className="about-section" aria-labelledby="about-stack-title">
      <header className="about-section__header">
        <p className="label about-section__eyebrow">02 · Stack</p>
        <h2 id="about-stack-title">One machine, five jobs.</h2>
      </header>
      <ol className="about-stack__list">
        {STACK.map((item, index) => (
          <li className="about-stack__item" key={item.name}>
            <span className="about-stack__index label" aria-hidden="true">
              {String(index + 1).padStart(2, '0')}
            </span>
            <h3>{item.name}</h3>
            <p className="label about-stack__role">{item.role}</p>
            <p className="about-stack__detail muted">{item.detail}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}