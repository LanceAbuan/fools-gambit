import { Link } from 'react-router-dom';
import { Button } from '../../components/ui';

export default function NotFoundPage() {
  return (
    <section className="page not-found">
      <p className="label">404 · Off the board</p>
      <h1>This square is empty.</h1>
      <p className="page__lede muted">The page you asked for does not exist.</p>
      <Button asChild variant="primary">
        <Link to="/">Return home</Link>
      </Button>
    </section>
  );
}