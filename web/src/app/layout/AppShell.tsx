import { Crown, Menu, X } from 'lucide-react';
import { motion } from 'motion/react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { StatusPill, ThemeToggle, type StatusTone } from '../../components/ui';
import { useSessionStore } from '../../lib/stores/session';
import type { SocketState } from '../../lib/ws/machine';
import './app-shell.css';

const NAV_ITEMS = [
  { to: '/', label: 'Home', end: true },
  { to: '/play', label: 'Play', end: false },
  { to: '/watch', label: 'Watch', end: false },
  { to: '/training', label: 'Training', end: false },
  { to: '/archive', label: 'Archive', end: false },
  { to: '/about', label: 'About', end: false },
];

const ROUTE_TITLES: Record<string, string> = {
  '/': "The Fool's Gambit",
  '/play': "Play · The Fool's Gambit",
  '/watch': "Watch · The Fool's Gambit",
  '/training': "Training · The Fool's Gambit",
  '/archive': "Archive · The Fool's Gambit",
  '/about': "About · The Fool's Gambit",
};

function routeTitle(pathname: string): string {
  if (ROUTE_TITLES[pathname]) return ROUTE_TITLES[pathname];
  if (pathname === '/404' || pathname === '/not-found') {
    return "Not found · The Fool's Gambit";
  }
  return "Not found · The Fool's Gambit";
}

const SOCKET_STATUS: Record<SocketState, { label: string; tone: StatusTone }> = {
  idle: { label: 'Offline', tone: 'neutral' },
  connecting: { label: 'Connecting', tone: 'info' },
  open: { label: 'Live', tone: 'live' },
  backoff: { label: 'Reconnecting', tone: 'warning' },
  disposed: { label: 'Closed', tone: 'neutral' },
};

export function AppShell() {
  const location = useLocation();
  const socketState = useSessionStore((state) => state.socketState);
  const status = SOCKET_STATUS[socketState];
  const [menuOpen, setMenuOpen] = useState(false);
  const menuOpenRef = useRef(false);
  const mainRef = useRef<HTMLElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const previousPath = useRef(location.pathname);
  const closeMenu = useCallback((restoreFocus = false) => {
    if (!menuOpenRef.current) return;
    menuOpenRef.current = false;
    setMenuOpen(false);
    if (restoreFocus) toggleRef.current?.focus();
  }, []);

  useEffect(() => {
    menuOpenRef.current = menuOpen;
  }, [menuOpen]);

  useEffect(() => {
    menuOpenRef.current = false;
    setMenuOpen(false);
    document.title = routeTitle(location.pathname);
    if (previousPath.current !== location.pathname) {
      previousPath.current = location.pathname;
      mainRef.current?.focus();
    }
  }, [location.pathname]);

  useEffect(() => {
    if (!menuOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') closeMenu(true);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [menuOpen, closeMenu]);

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="app-header">
        <div className="app-header__inner container">
          <NavLink
            to="/"
            className="app-brand"
            aria-label="The Fool's Gambit home"
            onClick={() => closeMenu(true)}
          >
            <span className="app-brand__mark" aria-hidden="true">
              <Crown size={19} strokeWidth={2} />
            </span>
            <span className="app-brand__name">The Fool&apos;s Gambit</span>
          </NavLink>
          <button
            ref={toggleRef}
            type="button"
            className="app-nav-toggle"
            aria-expanded={menuOpen}
            aria-controls="primary-nav"
            onClick={() =>
              setMenuOpen((open) => {
                const next = !open;
                menuOpenRef.current = next;
                return next;
              })
            }
          >
            {menuOpen ? <X size={18} aria-hidden="true" /> : <Menu size={18} aria-hidden="true" />}
            <span>{menuOpen ? 'Close' : 'Menu'}</span>
          </button>
          <nav
            id="primary-nav"
            className={`app-nav${menuOpen ? ' app-nav--open' : ''}`}
            aria-label="Primary"
          >
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) =>
                  `app-nav__link${isActive ? ' app-nav__link--active' : ''}`
                }
                onClick={() => closeMenu(true)}
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
          <div className="app-header__actions">
            <StatusPill tone={status.tone} pulse={socketState === 'open'}>
              {status.label}
            </StatusPill>
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main id="main" ref={mainRef} tabIndex={-1} className="app-main container">
        <motion.div
          key={location.pathname}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.22, ease: [0.2, 0, 0, 1] }}
        >
          <Outlet />
        </motion.div>
      </main>
      <footer className="app-footer container">
        <span className="label">The Fool&apos;s Gambit</span>
        <span className="label muted">Local chess intelligence · React + FastAPI</span>
      </footer>
    </div>
  );
}