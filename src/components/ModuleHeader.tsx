import React from 'react';
import { ModuleSpec } from '../types/diagram';

interface ModuleHeaderProps {
  module: ModuleSpec;
}

export const ModuleHeader: React.FC<ModuleHeaderProps> = ({ module }) => {
  return (
    <header className="module-header">
      <div className="module-header-top">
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
