import React, { useEffect, useRef, useState } from 'react';
import { ComputedLayout } from '../types/diagram';
import { EdgePaths } from './svg/EdgePaths';
import { NodeShape } from './svg/NodeShapes';

interface DiagramPaneProps {
  layout: ComputedLayout;
  selectedNodeId: string | null;
  selectionSource: 'diagram' | 'code' | null;
  hoveredNodeId: string | null;
  showHeads: boolean;
  paperDirection: boolean;
  onToggleHeads: () => void;
  onTogglePaperDirection: () => void;
  onSelectNode: (nodeId: string) => void;
  onToggleOpen: (nodeId: string) => void;
  onHoverNode: (nodeId: string | null) => void;
  onClearSelection: () => void;
}

const ZOOM_STEPS = [0.6, 0.75, 0.85, 1.0, 1.15, 1.3, 1.5];

export const DiagramPane: React.FC<DiagramPaneProps> = ({
  layout,
  selectedNodeId,
  selectionSource,
  hoveredNodeId,
  showHeads,
  paperDirection,
  onToggleHeads,
  onTogglePaperDirection,
  onSelectNode,
  onToggleOpen,
  onHoverNode,
  onClearSelection,
}) => {
  const [zoom, setZoom] = useState(1.0);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLDivElement>(null);

  // Close options menu on outside click or Escape
  useEffect(() => {
    if (!menuOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleEsc);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleEsc);
    };
  }, [menuOpen]);

  // Center selected node when selection comes from code click
  useEffect(() => {
    if (selectionSource !== 'code' || !selectedNodeId || !canvasRef.current) return;
    const pos = layout.nodeMap.get(selectedNodeId);
    if (!pos) return;
    const container = canvasRef.current;
    const targetY = (pos.y + pos.height / 2) * zoom - container.clientHeight / 2;
    const targetX = (pos.x + pos.width / 2) * zoom - container.clientWidth / 2;
    container.scrollTo({
      top: Math.max(0, targetY),
      left: Math.max(0, targetX),
      behavior: 'smooth',
    });
  }, [selectedNodeId, selectionSource, layout, zoom]);

  const zoomOut = () => {
    const prev = [...ZOOM_STEPS].reverse().find((z) => z < zoom - 0.01);
    if (prev) setZoom(prev);
  };

  const zoomIn = () => {
    const next = ZOOM_STEPS.find((z) => z > zoom + 0.01);
    if (next) setZoom(next);
  };

  // Render groups back-to-front by depth so children draw above parent containers
  const sortedNodes = [...layout.nodes].sort((a, b) => a.depth - b.depth);

  return (
    <section className="pane diagram-pane" aria-label="Diagramme SVG">
      <header className="pane-header">
        <span className="pane-title">Diagram</span>
        <div className="diagram-controls">
          <div className="zoom-group" aria-label="Contrôles de zoom">
            <button
              type="button"
              className="icon-btn"
              onClick={zoomOut}
              aria-label="Dézoomer"
              title="Dézoomer"
            >
              -
            </button>
            <button
              type="button"
              className="zoom-readout"
              onClick={() => setZoom(1.0)}
              title="Réinitialiser à 100%"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={zoomIn}
              aria-label="Zoomer"
              title="Zoomer"
            >
              +
            </button>
          </div>

          <div className="menu-wrapper" ref={menuRef}>
            <button
              type="button"
              className="icon-btn"
              aria-haspopup="menu"
              aria-expanded={menuOpen}
              aria-label="Plus d'options"
              onClick={() => setMenuOpen((o) => !o)}
            >
              ⋮
            </button>
            {menuOpen && (
              <div className="options-menu" role="menu">
                <label className="menu-item" role="menuitemcheckbox" aria-checked={paperDirection}>
                  <input
                    type="checkbox"
                    checked={paperDirection}
                    onChange={onTogglePaperDirection}
                  />
                  <span>Paper direction (bottom up)</span>
                </label>
                <label className="menu-item" role="menuitemcheckbox" aria-checked={showHeads}>
                  <input
                    type="checkbox"
                    checked={showHeads}
                    onChange={onToggleHeads}
                  />
                  <span>Heads</span>
                </label>
              </div>
            )}
          </div>
        </div>
      </header>

      <div
        className="diagram-canvas"
        ref={canvasRef}
        onClick={onClearSelection}
      >
        <div
          className="svg-stage"
          style={{
            width: Math.max(layout.width * zoom + 120, 420),
            height: Math.max(layout.height * zoom + 60, 320),
          }}
        >
          <svg
            width={layout.width * zoom + 100}
            height={layout.height * zoom + 20}
            viewBox={`0 0 ${layout.width + 100} ${layout.height + 20}`}
            role="img"
            aria-label="Graphe de calcul PyTorch"
          >
            <defs>
              <marker
                id="byhand-arrow"
                viewBox="0 0 10 10"
                refX="8.5"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#71717a" />
              </marker>
            </defs>

            <g transform="translate(10, 10)">
              {sortedNodes
                .filter((pn) => pn.node.kind === 'group' && pn.isOpen)
                .map((pn) => (
                  <NodeShape
                    key={pn.node.id}
                    positioned={pn}
                    isSelected={selectedNodeId === pn.node.id}
                    selectionSource={selectionSource}
                    isHovered={hoveredNodeId === pn.node.id}
                    showHeads={showHeads}
                    paperDirection={paperDirection}
                    onSelect={onSelectNode}
                    onToggleOpen={onToggleOpen}
                    onHover={onHoverNode}
                  />
                ))}

              <EdgePaths edges={layout.edges} />

              {sortedNodes
                .filter((pn) => !(pn.node.kind === 'group' && pn.isOpen))
                .map((pn) => (
                  <NodeShape
                    key={pn.node.id}
                    positioned={pn}
                    isSelected={selectedNodeId === pn.node.id}
                    selectionSource={selectionSource}
                    isHovered={hoveredNodeId === pn.node.id}
                    showHeads={showHeads}
                    paperDirection={paperDirection}
                    onSelect={onSelectNode}
                    onToggleOpen={onToggleOpen}
                    onHover={onHoverNode}
                  />
                ))}
            </g>
          </svg>
        </div>
      </div>
    </section>
  );
};
