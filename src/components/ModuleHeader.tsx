import React from 'react';
import { ModuleSpec } from '../types/diagram';

interface ModuleHeaderProps {
  module: ModuleSpec;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
}

export const ModuleHeader: React.FC<ModuleHeaderProps> = ({
  module,
  sidebarOpen,
  onToggleSidebar,
}) => {
  return (
    <header className="module-header">
      <div className="module-header-top">
        <button
          type="button"
          className="icon-btn sidebar-toggle-btn"
          aria-expanded={sidebarOpen}
          aria-label={sidebarOpen ? 'Masquer la barre latérale' : 'Afficher la barre latérale'}
          title={sidebarOpen ? 'Masquer les modules' : 'Afficher les modules'}
          onClick={onToggleSidebar}
        >
          ☰
        </button>
        <h1 className="module-title">{module.title}</h1>
        <p className="module-why">{module.why}</p>
      </div>
      <details className="module-bottlenecks">
        <summary>Questions et bottlenecks clés ({module.bottlenecks.length})</summary>
        <ul>
          {module.bottlenecks.map((item, idx) => (
            <li key={idx}>{item}</li>
          ))}
        </ul>
      </details>
    </header>
  );
};
