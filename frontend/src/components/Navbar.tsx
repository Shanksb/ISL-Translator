import { Link, NavLink } from 'react-router-dom';
import { Hand } from 'lucide-react';

export default function Navbar() {
  const linkClass = ({ isActive }: { isActive: boolean }) =>
    `text-sm font-medium transition-colors px-3.5 py-2 rounded-lg ${
      isActive
        ? 'bg-teal-500/15 text-teal-300 border border-teal-500/30'
        : 'text-slate-300 hover:text-white hover:bg-white/5 border border-transparent'
    }`;

  return (
    <header className="sticky top-0 z-50 border-b border-white/10 bg-slate-950/75 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
        <Link to="/" className="flex items-center gap-2.5 group">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-teal-400 to-cyan-500 text-slate-950 shadow-lg shadow-teal-500/20 transition-transform group-hover:scale-105">
            <Hand className="h-5 w-5 stroke-[2.5]" />
          </div>
          <div>
            <span className="font-display text-lg font-bold tracking-tight text-white">
              SignSpeak
            </span>
            <span className="ml-2 hidden rounded-full border border-teal-400/25 bg-teal-400/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-teal-300 sm:inline-block">
              ISL v2
            </span>
          </div>
        </Link>

        <nav className="flex items-center gap-1.5">
          <NavLink to="/" end className={linkClass}>
            Home
          </NavLink>
          <NavLink to="/translate" className={linkClass}>
            Live Translator
          </NavLink>
          <NavLink to="/learn" className={linkClass}>
            Learn ISL
          </NavLink>
        </nav>
      </div>
    </header>
  );
}
