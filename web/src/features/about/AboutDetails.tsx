import { ArrowRight } from 'lucide-react';
import { Link } from 'react-router-dom';

const FLOW = [
  { kicker: 'Client', name: 'Browser', detail: 'React · Play / Watch' },
  { kicker: 'Authority', name: 'FastAPI', detail: 'REST · WebSocket' },
  { kicker: 'Learner', name: 'Training', detail: 'Python · Rust · PyTorch' },
  { kicker: 'Memory', name: 'Local disk', detail: 'SQLite · JSONL · checkpoints' },
] as const;

const LIMITATIONS = [
  {
    title: 'One machine sets the ceiling',
    body: 'Training throughput is bounded by the local GPU and the current compact network. This is an inspectable research loop, not a Stockfish replacement.',
  },
  {
    title: 'The Rust fast path is opt-in',
    body: 'gambit_core is a real extension, but the Python path remains the fallback. A host without the compiled wheel can still run, with different performance.',
  },
  {
    title: 'Missing metrics stay missing',
    body: 'When no trainer has written a snapshot, the UI shows an unavailable state. It does not turn absent values into a convincing row of zeroes.',
  },
  {
    title: 'Remote training control is not attached',
    body: 'The current API answers /train/start, /train/stop, and /train/reset with 503. Training is launched from the host machine, not from this page.',
  },
  {
    title: 'Gate status is an inference',
    body: 'The server infers a gate from a live trainer and a quiet journal. A stalled trainer can therefore look like a long arena match.',
  },
  {
    title: 'Production serving is a separate switch',
    body: 'Development uses the Vite proxy. FastAPI single-origin serving expects the canonical build manifest, so this React bundle needs the server-side switch noted in FOUNDATION.md.',
  },
  {
    title: 'Reconnect is a fresh snapshot',
    body: 'The socket restores topic subscriptions, but the server currently ignores last_seq. A reconnect should not be read as a guaranteed replay of missed frames.',
  },
] as const;

const DESTINATIONS = [
  {
    to: '/play',
    title: 'Play',
    description: 'Take a seat against the current champion or another configured opponent.',
  },
  {
    to: '/watch',
    title: 'Watch',
    description: 'Follow live self-play boards, the lobby, and the training journal.',
  },
  {
    to: '/training',
    title: 'Training',
    description: 'Read Elo, loss, win rate, gate state, and available checkpoints.',
  },
  {
    to: '/archive',
    title: 'Archive',
    description: 'Browse completed games and export the records you can read.',
  },
] as const;

export function AboutDetails() {
  return (
    <>
      <section className="about-section" aria-labelledby="about-architecture-title">
        <header className="about-section__header">
          <p className="label about-section__eyebrow">03 · Local-first architecture</p>
          <h2 id="about-architecture-title">The cloud is optional. The machine is not.</h2>
        </header>
        <div className="about-architecture">
          <div className="about-architecture__copy">
            <p className="about-architecture__lead">
              The browser is a client, not the source of truth. FastAPI validates
              every move and owns game state.
            </p>
            <p className="muted">
              Training, inference, metrics, and the archive live on this machine.
              An internet connection is not part of the learning loop; remote
              access can be added without moving the GPU or the data.
            </p>
            <dl className="about-facts">
              <div>
                <dt className="label">Authority</dt>
                <dd>Server-owned game state</dd>
              </div>
              <div>
                <dt className="label">Compute</dt>
                <dd>Local CPU + CUDA GPU</dd>
              </div>
              <div>
                <dt className="label">Memory</dt>
                <dd>SQLite, JSONL ledger, .pt files</dd>
              </div>
            </dl>
          </div>
          <ol className="about-flow" aria-label="Local data flow">
            {FLOW.map((step, index) => (
              <li className="about-flow__step" key={step.name}>
                <span className="label about-flow__kicker">
                  {String(index + 1).padStart(2, '0')} · {step.kicker}
                </span>
                <h3>{step.name}</h3>
                <p className="muted">{step.detail}</p>
                <ArrowRight size={17} aria-hidden="true" />
              </li>
            ))}
          </ol>
        </div>
      </section>

      <section className="about-section" aria-labelledby="about-limits-title">
        <header className="about-section__header">
          <p className="label about-section__eyebrow">04 · Current limitations</p>
          <h2 id="about-limits-title">What this build does not pretend to be.</h2>
        </header>
        <ol className="about-limits__list">
          {LIMITATIONS.map((item, index) => (
            <li className="about-limits__item" key={item.title}>
              <span className="label about-limits__index" aria-hidden="true">
                {String(index + 1).padStart(2, '0')}
              </span>
              <div>
                <h3>{item.title}</h3>
                <p className="muted">{item.body}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="about-section" aria-labelledby="about-links-title">
        <header className="about-section__header">
          <p className="label about-section__eyebrow">05 · Continue</p>
          <h2 id="about-links-title">Go to the board, the feed, or the record.</h2>
        </header>
        <div className="about-links">
          {DESTINATIONS.map((destination) => (
            <Link className="about-link" to={destination.to} key={destination.to}>
              <span className="about-link__top">
                <h3>{destination.title}</h3>
                <ArrowRight size={18} strokeWidth={1.6} aria-hidden="true" />
              </span>
              <p className="muted">{destination.description}</p>
            </Link>
          ))}
        </div>
      </section>
    </>
  );
}