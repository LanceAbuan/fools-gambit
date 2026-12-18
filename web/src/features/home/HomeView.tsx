import { ArrowRight, Radio } from 'lucide-react';
import { motion } from 'motion/react';
import { Link } from 'react-router-dom';
import { Button } from '../../components/ui';
import { HomeMetrics } from './HomeMetrics';
import { HomePipeline } from './HomePipeline';
import { HomeStatus } from './HomeStatus';
import { useHomeTelemetry } from './useHomeTelemetry';
import './home.css';

const EASE = [0.2, 0, 0, 1] as const;

export default function HomeView() {
  const telemetry = useHomeTelemetry();

  return (
    <div className="page home">
      <section className="home-hero" aria-labelledby="home-title">
        <motion.div
          className="home-hero__meta"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.3, ease: EASE }}
        >
          <p className="label home-hero__index">00 · Local intelligence</p>
          <p className="label muted">Public training ledger / Open telemetry</p>
        </motion.div>
        <motion.h1
          id="home-title"
          className="home-hero__title"
          aria-label="The Fool's Gambit"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, ease: EASE }}
        >
          <span className="home-hero__title-line">The Fool&apos;s</span>
          <span className="home-hero__title-line home-hero__title-line--offset">
            Gambit
            <span className="home-hero__dot" aria-hidden="true">
              .
            </span>
          </span>
        </motion.h1>
        <div className="home-hero__grid">
          <motion.div
            className="home-hero__statement"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.1, ease: EASE }}
          >
            <p className="home-hero__lede">
              A chess engine learning from the rules alone, one self-play game at a
              time. Play the current champion, watch the loop, and inspect the
              evidence behind every promotion.
            </p>
            <div className="home-hero__actions">
              <Button asChild variant="primary" size="lg">
                <Link to="/play">
                  Play the champion
                  <ArrowRight size={16} strokeWidth={1.75} aria-hidden="true" />
                </Link>
              </Button>
              <Button asChild variant="secondary" size="lg">
                <Link to="/watch">
                  <Radio size={16} strokeWidth={1.75} aria-hidden="true" />
                  Watch training
                </Link>
              </Button>
            </div>
            <p className="label home-hero__note muted">
              Server-authoritative play · Local GPU training · Open telemetry
            </p>
          </motion.div>
          <motion.div
            className="home-hero__status"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.18, ease: EASE }}
          >
            <HomeStatus {...telemetry} />
          </motion.div>
        </div>
      </section>

      <HomeMetrics {...telemetry} />

      <section className="home-brief" aria-labelledby="home-brief-title">
        <div className="home-brief__heading">
          <p className="label home-section__eyebrow">02 · Premise</p>
          <h2 id="home-brief-title">A learner, not a lookup table.</h2>
        </div>
        <div className="home-brief__body">
          <p className="home-brief__lead">
            The Fool&apos;s strength is earned in self-play and gated matches, not
            written into a hand-tuned evaluation.
          </p>
          <p className="muted">
            A residual policy/value network proposes moves, search tests them, and
            each candidate checkpoint must beat the reigning champion before it
            takes the crown. The result is a local research instrument you can play,
            audit, and watch improve.
          </p>
          <ul className="home-brief__list">
            <li>
              <span className="label">Self-play</span>
              <p className="muted">The current network generates its own training games.</p>
            </li>
            <li>
              <span className="label">Gate</span>
              <p className="muted">Promotion requires a measured arena result.</p>
            </li>
            <li>
              <span className="label">Ledger</span>
              <p className="muted">Ratings, games, and checkpoints remain inspectable.</p>
            </li>
          </ul>
        </div>
      </section>

      <HomePipeline />
    </div>
  );
}