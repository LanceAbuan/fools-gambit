import type { ReactNode } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './ui';

export interface PagePlaceholderProps {
  eyebrow: string;
  title: string;
  description: string;
  todo: string;
  children?: ReactNode;
}

export function PagePlaceholder({
  eyebrow,
  title,
  description,
  todo,
  children,
}: PagePlaceholderProps) {
  return (
    <section className="page">
      <header className="page__header">
        <p className="label page__eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p className="page__lede muted">{description}</p>
      </header>
      <div className="page__body">
        {children}
        <Card className="todo-card">
          <CardHeader>
            <CardTitle>Feature agent handoff</CardTitle>
            <CardDescription>Foundation placeholder — no feature logic yet.</CardDescription>
          </CardHeader>
          <CardContent>
            <p className="mono todo-card__text">{todo}</p>
          </CardContent>
        </Card>
      </div>
    </section>
  );
}