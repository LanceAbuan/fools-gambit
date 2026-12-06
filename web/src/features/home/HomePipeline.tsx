import { Archive, ArrowRight, Cpu, Network, Play } from 'lucide-react';
import { motion } from 'motion/react';
import { Link } from 'react-router-dom';

const STEPS = [
  {
    title: 'Play',
    kicker: 'Browser',
    description:
      'The React board sends intents, never trusted positions. Legal moves, promotion, and game controls stay responsive.',
    icon: Play,
  },
  {
    title: 'API / WS',
    kicker: 'FastAPI',
    description:
      'REST commands mutate server-owned games. The topic socket streams state, lobby, journal, and metrics frames.',
    icon: Network,
  },
  {
    title: 'Rust / Python training',
    kicker: 'Local GPU',
    description:
      'The optional Rust fast path accelerates movegen and tensor encoding. Python/PyTorch runs self-play, search, and gated arena matches on the local GPU.',
    icon: Cpu,
  },
  {
    title: 'Archive',
    kicker: 'SQLite + files',
    description:
      'Finished games, the arena ledger, ratings, and checkpoints stay inspectable on local disk after the live run moves on.',
    icon: Archive,
  },
] as const;

export function HomePipeline() {
  return (
    <section className="home-section" aria-labelledby="home-pipeline-title">
      <header className="home-section__header">
        <div>
          <p className="label home-section__eyebrow">02 · System pipeline</p>
          <h2 id="home-pipeline-title">From a move to a memory.</h2>
        </div>
        <p className="home-pipeline__flow label muted" aria-hidden="true">
          Play → API/WS → Training → Archive
        </p>
      </header>
      <ol className="home-pipeline__list">
        {STEPS.map((step, index) => {
          const Icon = step.icon;
          return (
            <motion.li
              className="home-pipeline__step"
              key={step.title}
              initial={{ opacity: 0, y: 12 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{
                duration: 0.35,
                delay: index * 0.06,
                ease: [0.2, 0, 0, 1],
              }}
            >
              <div className="home-pipeline__step-top">
                <span className="home-pipeline__number label">
                  {String(index + 1).padStart(2, '0')}
                </span>
                <Icon size={20} strokeWidth={1.6} aria-hidden="true" />
              </div>
              <p className="label home-pipeline__kicker">{step.kicker}</p>
              <h3>{step.title}</h3>
              <p className="home-pipeline__description muted">{step.description}</p>
              <ArrowRight className="home-pipeline__arrow" size={18} aria-hidden="true" />
            </motion.li>
          );
        })}
      </ol>
      <div className="home-pipeline__links">
        <Link to="/watch" className="home-text-link">
          Inspect the live feed <ArrowRight size={14} aria-hidden="true" />
        </Link>
        <Link to="/training" className="home-text-link">
          Read the training ledger <ArrowRight size={14} aria-hidden="true" />
        </Link>
      </div>
    </section>
  );
}