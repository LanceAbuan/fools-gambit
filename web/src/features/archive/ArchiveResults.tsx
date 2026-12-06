import { Button, StatusPill } from '../../components/ui';
import type { NormalizedArchiveEntry } from '../../lib/api';
import {
  archiveDate,
  archiveKind,
  archivePlayers,
  archivePlies,
  archiveResult,
  archiveTermination,
  canRequestPgn,
} from './archiveFormat';

function PgnAction({ entry, onOpen }: { entry: NormalizedArchiveEntry; onOpen: (entry: NormalizedArchiveEntry) => void }) {
  if (!canRequestPgn(entry)) return <span className="label feature-section__meta">No replay</span>;
  return <Button size="sm" variant="ghost" onClick={() => onOpen(entry)}>Export PGN</Button>;
}

function ArchiveCards({ rows, onOpen }: { rows: NormalizedArchiveEntry[]; onOpen: (entry: NormalizedArchiveEntry) => void }) {
  return (
    <div className="archive-cards">
      {rows.map((entry, index) => (
        <article className="archive-card" key={`${entry.game_id || archiveKind(entry)}-${index}`}>
          <div className="archive-card__top">
            <StatusPill tone={archiveKind(entry) === 'arena' ? 'info' : 'neutral'}>{archiveKind(entry)}</StatusPill>
            <time className="label feature-section__meta">{archiveDate(entry)}</time>
          </div>
          <h3 className="archive-card__title mono">{entry.game_id || archivePlayers(entry)}</h3>
          <p className="feature-note">{archivePlayers(entry)}</p>
          <dl className="archive-card__facts">
            <div><dt className="label">Result</dt><dd>{archiveResult(entry)}</dd></div>
            <div><dt className="label">Termination</dt><dd>{archiveTermination(entry)}</dd></div>
            <div><dt className="label">Plies</dt><dd className="mono">{archivePlies(entry) ?? '—'}</dd></div>
          </dl>
          <PgnAction entry={entry} onOpen={onOpen} />
        </article>
      ))}
    </div>
  );
}

export function ArchiveResults({
  rows,
  onOpenPgn,
}: {
  rows: NormalizedArchiveEntry[];
  onOpenPgn: (entry: NormalizedArchiveEntry) => void;
}) {
  return (
    <>
      <div className="archive-table-wrap">
        <table className="archive-table">
          <thead>
            <tr>
              <th scope="col">Date</th>
              <th scope="col">Game / players</th>
              <th scope="col">Result</th>
              <th scope="col">Termination</th>
              <th scope="col">Plies</th>
              <th scope="col"><span className="sr-only">Export</span></th>
            </tr>
          </thead>
          <tbody>
            {rows.map((entry, index) => (
              <tr key={`${entry.game_id || archiveKind(entry)}-${index}`}>
                <td><time className="mono">{archiveDate(entry)}</time></td>
                <td>
                  <div className="archive-table__game mono">{entry.game_id || archivePlayers(entry)}</div>
                  <div className="archive-table__sub">{archiveKind(entry)} · {archivePlayers(entry)}</div>
                </td>
                <td>{archiveResult(entry)}</td>
                <td>{archiveTermination(entry)}</td>
                <td className="mono">{archivePlies(entry) ?? '—'}</td>
                <td><PgnAction entry={entry} onOpen={onOpenPgn} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ArchiveCards rows={rows} onOpen={onOpenPgn} />
    </>
  );
}