import React from 'react';
import { RoutedEdge } from '../../types/diagram';

function buildRoundedManhattanPath(points: Array<{ x: number; y: number }>, radius = 6): string {
  if (points.length < 2) return '';
  if (points.length === 2) {
    return `M ${points[0].x} ${points[0].y} L ${points[1].x} ${points[1].y}`;
  }

  let d = `M ${points[0].x} ${points[0].y}`;
  for (let i = 1; i < points.length - 1; i++) {
    const prev = points[i - 1];
    const curr = points[i];
    const next = points[i + 1];

    const dx1 = curr.x - prev.x;
    const dy1 = curr.y - prev.y;
    const len1 = Math.hypot(dx1, dy1);

    const dx2 = next.x - curr.x;
    const dy2 = next.y - curr.y;
    const len2 = Math.hypot(dx2, dy2);

    const r = Math.min(radius, len1 / 2, len2 / 2);
    if (r < 0.5) {
      d += ` L ${curr.x} ${curr.y}`;
      continue;
    }

    const startX = curr.x - (dx1 / len1) * r;
    const startY = curr.y - (dy1 / len1) * r;
    const endX = curr.x + (dx2 / len2) * r;
    const endY = curr.y + (dy2 / len2) * r;

    d += ` L ${startX} ${startY} Q ${curr.x} ${curr.y} ${endX} ${endY}`;
  }

  const last = points[points.length - 1];
  d += ` L ${last.x} ${last.y}`;
  return d;
}

interface EdgePathsProps {
  edges: RoutedEdge[];
}

export const EdgePaths: React.FC<EdgePathsProps> = ({ edges }) => {
  return (
    <g className="diagram-edges">
      {edges.map((edge) => {
        const pathD = buildRoundedManhattanPath(edge.points, 6);
        const isTie = edge.kind === 'tie';
        const isSkip = edge.kind === 'skip';

        return (
          <g key={edge.id} className={`edge edge-${edge.kind}`}>
            <path
              d={pathD}
              fill="none"
              stroke={isTie ? '#a1a1aa' : isSkip ? '#71717a' : '#71717a'}
              strokeWidth={isTie ? 1.25 : 1.4}
              strokeDasharray={isTie ? '4 4' : undefined}
              markerEnd={isTie || edge.toPort ? undefined : 'url(#byhand-arrow)'}
            />
            {edge.skipJunction && (
              <circle
                cx={edge.skipJunction.x}
                cy={edge.skipJunction.y}
                r={2.8}
                fill="#52525b"
              />
            )}
            {edge.label && edge.labelPos && (
              <text
                x={edge.labelPos.x}
                y={edge.labelPos.y}
                fontSize={10}
                fill="#71717a"
                fontStyle="italic"
                textAnchor={isTie ? 'start' : 'end'}
                dominantBaseline="middle"
              >
                {edge.label}
              </text>
            )}
          </g>
        );
      })}
    </g>
  );
};
