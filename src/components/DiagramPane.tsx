import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ComputedLayout } from '../types/diagram';
import { EdgePaths } from './svg/EdgePaths';
import { NodeShape } from './svg/NodeShapes';

interface DiagramPaneProps {
  moduleId: string;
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

const ZOOM_STEPS = [0.45, 0.6, 0.75, 0.85, 1.0, 1.15, 1.3, 1.5];

export const DiagramPane: React.FC<DiagramPaneProps> = ({
  moduleId,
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
  const [isPanning, setIsPanning] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLDivElement>(null);
  const panOriginRef = useRef<{ x: number; y: number; left: number; top: number; moved: boolean } | null>(null);

  const fitToScreen = useCallback(() => {
    const el = canvasRef.current;
    if (!el || layout.width <= 0 || layout.height <= 0) {
      setZoom(1.0);
      return;
    }
    const availW = Math.max(240, el.clientWidth - 28);
    const availH = Math.max(200, el.clientHeight - 28);
    const scaleW = availW / (layout.width + 32);
    const scaleH = availH / (layout.height + 24);
    const next = Math.min(1.0, Math.max(0.45, Math.min(scaleW, scaleH)));
    setZoom(Math.round(next * 100) / 100);
    el.scrollTo({ top: 0, left: 0 });
  }, [layout.width, layout.height]);

  // Auto-fit when switching modules so wide or tall diagrams never clip on load
  useEffect(() => {
    const id = window.requestAnimationFrame(() => {
      fitToScreen();
    });
    return () => window.cancelAnimationFrame(id);
  }, [moduleId, fitToScreen]);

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

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const el = canvasRef.current;
    if (!el) return;
    panOriginRef.current = {
      x: e.clientX,
      y: e.clientY,
      left: el.scrollLeft,
      top: el.scrollTop,
      moved: false,
    };
    setIsPanning(true);

    const onMove = (ev: MouseEvent) => {
      const origin = panOriginRef.current;
      if (!origin || !canvasRef.current) return;
      const dx = ev.clientX - origin.x;
      const dy = ev.clientY - origin.y;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
        origin.moved = true;
      }
      canvasRef.current.scrollLeft = origin.left - dx;
      canvasRef.current.scrollTop = origin.top - dy;
    };

    const onUp = () => {
      setIsPanning(false);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };

    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const handleCanvasClick = () => {
    if (panOriginRef.current?.moved) {
      panOriginRef.current = null;
      return;
    }
    onClearSelection();
  };

  const zoomOut = () => {
    const prev = [...ZOOM_STEPS].reverse().find((z) => z < zoom - 0.02);
    if (prev) setZoom(prev);
  };

  const zoomIn = () => {
    const next = ZOOM_STEPS.find((z) => z > zoom + 0.02);
    if (next) setZoom(next);
  };

  const sortedNodes = [...layout.nodes].sort((a, b) => a.depth - b.depth);
  const svgW = layout.width + 24;
  const svgH = layout.height + 24;

  return (
    <section className="pane diagram-pane" aria-label="Diagramme SVG">
      <header className="pane-header">
        <span className="pane-title">Diagram</span>
        <div className="diagram-controls">
          <button
            type="button"
            className="icon-btn fit-btn"
            onClick={fitToScreen}
            title="Ajuster le graphe à la fenêtre"
          >
            Fit
          </button>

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
        className={isPanning ? 'diagram-canvas panning' : 'diagram-canvas'}
        ref={canvasRef}
        onMouseDown={handleMouseDown}
        onClick={handleCanvasClick}
      >
        <div
          className="svg-stage"
          style={{
            width: Math.max(svgW * zoom, 280),
            height: Math.max(svgH * zoom, 240),
          }}
        >
          <svg
            width={svgW * zoom}
            height={svgH * zoom}
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label="Graphe de calcul PyTorch"
            className="diagram-svg"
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

            <g transform="translate(12, 12)">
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
