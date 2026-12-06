import type { ComponentType } from 'react';
import { createBrowserRouter } from 'react-router-dom';
import { AppShell } from './layout/AppShell';

async function lazyPage(loader: () => Promise<{ default: ComponentType }>) {
  const { default: Component } = await loader();
  return { Component };
}

export const router = createBrowserRouter([
  {
    path: '/',
    element: <AppShell />,
    children: [
      {
        index: true,
        lazy: () => lazyPage(() => import('./routes/HomePage')),
      },
      {
        path: 'play',
        lazy: () => lazyPage(() => import('./routes/PlayPage')),
      },
      {
        path: 'watch',
        lazy: () => lazyPage(() => import('./routes/WatchPage')),
      },
      {
        path: 'training',
        lazy: () => lazyPage(() => import('./routes/TrainingPage')),
      },
      {
        path: 'archive',
        lazy: () => lazyPage(() => import('./routes/ArchivePage')),
      },
      {
        path: 'about',
        lazy: () => lazyPage(() => import('./routes/AboutPage')),
      },
      {
        path: '*',
        lazy: () => lazyPage(() => import('./routes/NotFoundPage')),
      },
    ],
  },
]);