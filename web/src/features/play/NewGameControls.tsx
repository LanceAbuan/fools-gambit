import type { ReactNode } from 'react';
import { Button } from '../../components/ui';
import type { ColorOrRandom, Opponent, Strength } from '../../lib/api';
import type { BackendStatus, UnavailableOpponents } from './useBackendAvailability';
import './controls.css';

interface Choice<T extends string> {
  value: T;
  label: string;
  disabled?: boolean;
  title?: string;
}

interface ChoiceGroupProps<T extends string> {
  legend: string;
  value: T;
  options: Array<Choice<T>>;
  onChange: (value: T) => void;
  disabled?: boolean;
  hint?: ReactNode;
}

function ChoiceGroup<T extends string>({
  legend,
  value,
  options,
  onChange,
  disabled,
  hint,
}: ChoiceGroupProps<T>) {
  return (
    <fieldset className="play-choice" disabled={disabled}>
      <legend className="label">{legend}</legend>
      <div className="play-choice__options" role="group" aria-label={legend}>
        {options.map((option) => (
          <button
            key={option.value}
            type="button"
            className="play-choice__button"
            aria-pressed={value === option.value}
            disabled={disabled || option.disabled}
            title={option.title}
            onClick={() => onChange(option.value)}
          >
            {option.label}
          </button>
        ))}
      </div>
      {hint ? <p className="play-choice__hint muted">{hint}</p> : null}
    </fieldset>
  );
}

const COLORS: Array<Choice<ColorOrRandom>> = [
  { value: 'white', label: 'White' },
  { value: 'black', label: 'Black' },
  { value: 'random', label: 'Random' },
];

const STRENGTHS: Array<Choice<Strength>> = [
  { value: 'wandering', label: 'Wandering' },
  { value: 'curious', label: 'Curious' },
  { value: 'enlightened', label: 'Enlightened' },
];

export interface NewGameControlsProps {
  color: ColorOrRandom;
  opponent: Opponent;
  strength: Strength;
  backend: BackendStatus;
  unavailable: UnavailableOpponents;
  loading: boolean;
  submitting: boolean;
  onColorChange: (color: ColorOrRandom) => void;
  onOpponentChange: (opponent: Opponent) => void;
  onStrengthChange: (strength: Strength) => void;
  onRetryHealth: () => void;
  onStart: () => void;
}

export function NewGameControls({
  color,
  opponent,
  strength,
  backend,
  unavailable,
  loading,
  submitting,
  onColorChange,
  onOpponentChange,
  onStrengthChange,
  onRetryHealth,
  onStart,
}: NewGameControlsProps) {
  const liveDisabled = backend !== 'online';
  const liveHint =
    backend === 'offline'
      ? 'Live opponents unavailable while the backend is offline.'
      : backend === 'degraded'
        ? 'Live opponents unavailable while the backend is degraded.'
        : backend === 'checking'
          ? 'Checking backend availability…'
          : undefined;
  const opponents: Array<Choice<Opponent>> = [
    { value: 'fool', label: 'The Fool' },
    {
      value: 'stockfish',
      label: 'Stockfish',
      disabled: liveDisabled || !!unavailable.stockfish,
      title: unavailable.stockfish,
    },
    {
      value: 'nn',
      label: 'Neural net',
      disabled: liveDisabled || !!unavailable.nn,
      title: unavailable.nn,
    },
  ];

  return (
    <section className="play-panel" aria-labelledby="new-game-heading">
      <div className="play-panel__header">
        <h2 id="new-game-heading" className="play-panel__title">New game</h2>
        <span className="label muted">Server</span>
      </div>
      <div className="play-setup">
        <ChoiceGroup
          legend="Your color"
          value={color}
          options={COLORS}
          onChange={onColorChange}
          hint={liveDisabled ? 'Color also applies to the local demo.' : undefined}
        />
        <ChoiceGroup
          legend="Opponent"
          value={opponent}
          options={opponents}
          onChange={onOpponentChange}
          disabled={liveDisabled}
          hint={liveHint}
        />
        <ChoiceGroup
          legend="Strength"
          value={strength}
          options={STRENGTHS}
          onChange={onStrengthChange}
          disabled={liveDisabled}
          hint="Strength is applied by Stockfish."
        />
        {unavailable.stockfish || unavailable.nn ? (
          <div className="play-availability-block">
            <ul className="play-availability" aria-label="Opponent availability">
              {unavailable.stockfish ? <li>Stockfish: {unavailable.stockfish}</li> : null}
              {unavailable.nn ? <li>Neural net: {unavailable.nn}</li> : null}
            </ul>
            <Button variant="ghost" size="sm" onClick={onRetryHealth}>
              Retry health
            </Button>
          </div>
        ) : null}
        <Button
          variant="primary"
          size="lg"
          onClick={onStart}
          loading={loading}
          disabled={liveDisabled || loading || submitting}
        >
          Start game
        </Button>
      </div>
    </section>
  );
}