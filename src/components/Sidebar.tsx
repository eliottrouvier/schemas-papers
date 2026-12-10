import React from 'react';
import { ModuleCategory, ModuleSpec } from '../types/diagram';

interface SidebarProps {
  modules: ModuleSpec[];
  activeId: string;
  onSelect: (id: string) => void;
}

const CATEGORIES: ModuleCategory[] = [
  'Attention & Transformer',
  'Normalisation & Losses',
  'Vision, Finetuning & Algo',
];

export const Sidebar: React.FC<SidebarProps> = ({ modules, activeId, onSelect }) => {
  return (
    <aside className="sidebar" aria-label="Modules PyTorch">
      <div className="brand">
        <span className="brand-name">PyTorch ByHand</span>
        <span className="brand-count">{modules.length} modules</span>
      </div>

      <nav className="sidebar-nav">
        {CATEGORIES.map((category) => {
          const items = modules.filter((m) => m.category === category);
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
      </nav>
    </aside>
  );
};
