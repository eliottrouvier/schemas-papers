import React, { useMemo } from 'react';
import katex from 'katex';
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
  const renderedEquation = useMemo(() => {
    return katex.renderToString(module.equationLatex, {
      throwOnError: false,
      displayMode: false,
    });
  }, [module.equationLatex]);

  return (
    <header className="module-header">
      <div className="module-header-main">
        <div className="module-header-left">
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
        </div>

        <div
          className="equation-box"
          aria-label="Équation phare"
          dangerouslySetInnerHTML={{ __html: renderedEquation }}
        />
      </div>
    </header>
  );
};
