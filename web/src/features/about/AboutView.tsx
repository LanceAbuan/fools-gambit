import { motion } from 'motion/react';
import { AboutDetails } from './AboutDetails';
import { AboutStack } from './AboutStack';
import './about.css';

const EASE = [0.2, 0, 0, 1] as const;

export default function AboutView() {
  return (
    <div className="page about">
      <header className="about-hero">
        <motion.p
          className="label about-hero__eyebrow"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.3, ease: EASE }}
        >
          05 · About / The zero card
        </motion.p>
        <div className="about-hero__grid">
          <motion.span
            className="about-hero__zero" aria-hidden="true"
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, ease: EASE }}
          >
            0
          </motion.span>
          <motion.div
            className="about-hero__heading"
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, delay: 0.08, ease: EASE }}
          >
            <h1>A fool, and a gambit.</h1>
            <p className="about-hero__lede muted">
              A chess engine that begins as a beginner, learns in public, and treats
              every game as evidence. The interface is a window into that process,
              not a substitute for it.
            </p>
          </motion.div>
        </div>
      </header>

      <section className="about-story" aria-labelledby="about-story-title">
        <div className="about-story__heading">
          <p className="label about-section__eyebrow">01 · Premise</p>
          <h2 id="about-story-title">Every master was once a beginner.</h2>
        </div>
        <div className="about-story__body">
          <p className="about-story__lead">
            The Fool is named for the tarot&apos;s zero card: the traveler at the
            edge of the known, stepping forward before the path is clear.
          </p>
          <p className="muted">
            The engineering premise is just as direct. Start with the rules of
            chess, let a neural network play itself, and keep only the versions
            that prove stronger in a rated match. No master-game opening library
            supplies the playing strength; the evidence comes from the arena
            ledger.
          </p>
          <p className="muted">
            This project makes that loop visible. You can sit across from the
            current champion, watch self-play frames arrive, read the training
            journal, and follow the checkpoints that earned their place. When the
            machine is quiet or the backend is away, the interface says so.
          </p>
        </div>
      </section>

      <AboutStack />
      <AboutDetails />
    </div>
  );
}