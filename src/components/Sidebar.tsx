import React, { useMemo, useState } from 'react';
import { ModuleCategory, ModuleSpec } from '../types/diagram';

interface SidebarProps {
  modules: ModuleSpec[];
  activeId: string;
  isOpen: boolean;
  onSelect: (id: string) => void;
  onClose: () => void;
}

const CATEGORIES: ModuleCategory[] = [
  'Attention & Transformer',
  'Normalisation & Losses',
  'Vision, Finetuning & Algo',
];

export const Sidebar: React.FC<SidebarProps> = ({
  modules,
  activeId,
  isOpen,
  onSelect,
  onClose,
}) => {
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return modules;
    return modules.filter(
      (m) =>
        m.title.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        m.category.toLowerCase().includes(q)
    );
  }, [modules, query]);

  const handleNavKeyDown = (e: React.KeyboardEvent) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    if (filtered.length === 0) return;
    e.preventDefault();
    const idx = filtered.findIndex((m) => m.id === activeId);
    const delta = e.key === 'ArrowDown' ? 1 : -1;
    const nextIdx = (idx + delta + filtered.length) % filtered.length;
    onSelect(filtered[nextIdx].id);
  };

  if (!isOpen) return null;

  return (
    <aside
      className="sidebar"
      aria-label="Modules PyTorch"
      onKeyDown={handleNavKeyDown}
    >
      <div className="brand">
        <span className="brand-name">PyTorch ByHand</span>
        <button
          type="button"
          className="icon-btn sidebar-close-btn"
          onClick={onClose}
          aria-label="Replier le menu"
          title="Replier le menu"
        >
          ×
        </button>
      </div>

      <div className="sidebar-search">
        <input
          type="search"
          className="search-input"
          placeholder="Filtrer (ex: RoPE, CLIP...)"
          aria-label="Filtrer les modules"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      <nav className="sidebar-nav">
        {CATEGORIES.map((category) => {
          const items = filtered.filter((m) => m.category === category);
          if (items.length === 0) return null;
          return (
            <div key={category} className="nav-group">
              <div className="nav-group-title">{category}</div>
              <ul className="nav-list">
                {items.map((mod) => {
                  const isActive = mod.id === activeId;
                  return (
                    <li key={mod.id}>
                      <button
                        type="button"
                        className={isActive ? 'nav-item active' : 'nav-item'}
                        aria-current={isActive ? 'page' : undefined}
                        onClick={() => onSelect(mod.id)}
                      >
                        {mod.title}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          );
        })}
        {filtered.length === 0 && (
          <div className="nav-empty">Aucun module trouvé.</div>
        )}
      </nav>
    </aside>
  );
};
