import React from 'react';
import { PositionedNode } from '../../types/diagram';

interface NodeShapesProps {
  positioned: PositionedNode;
  isSelected: boolean;
  selectionSource: 'diagram' | 'code' | null;
  isHovered: boolean;
  showHeads: boolean;
  paperDirection: boolean;
  onSelect: (nodeId: string) => void;
  onToggleOpen: (nodeId: string) => void;
  onHover: (nodeId: string | null) => void;
}

function getColors(
  positioned: PositionedNode,
  isSelected: boolean,
  selectionSource: 'diagram' | 'code' | null,
  isHovered: boolean
): { fill: string; headerFill: string; stroke: string; strokeWidth: number } {
  if (isSelected && selectionSource === 'diagram') {
    return { fill: '#fef3c7', headerFill: '#fde68a', stroke: '#d97706', strokeWidth: 2 };
  }
  if (isSelected && selectionSource === 'code') {
    return { fill: '#ede9fe', headerFill: '#ddd6fe', stroke: '#7c3aed', strokeWidth: 2 };
  }

  const { kind, family } = positioned.node;
  let fill = '#f4f4f5';
  let headerFill = '#e4e4e7';
  let stroke = '#71717a';

  if (kind === 'embedding' || family === 'embedding') {
    fill = '#fce7f3';
    headerFill = '#fbcfe8';
    stroke = '#be185d';
  } else if (kind === 'linear-down' || kind === 'linear-up') {
    fill = '#ccfbf1';
    headerFill = '#99f6e4';
    stroke = '#0f766e';
  } else if (kind === 'ff-hex' || family === 'ff') {
    fill = '#dbeafe';
    headerFill = '#bfdbfe';
    stroke = '#1d4ed8';
  } else if (kind === 'op-circle') {
    fill = '#ffffff';
    headerFill = '#ffffff';
    stroke = '#71717a';
  } else if (kind === 'group' && family === 'attention') {
    fill = positioned.isOpen ? '#faf5ff' : '#f3e8ff';
    headerFill = '#ede9fe';
    stroke = '#7c3aed';
  } else if (kind === 'group') {
    fill = positioned.isOpen ? '#fafafa' : '#f4f4f5';
    headerFill = '#ececef';
    stroke = '#a1a1aa';
  } else if (kind === 'mask' || kind === 'softmax') {
    fill = '#ffffff';
    headerFill = '#f4f4f5';
    stroke = '#71717a';
  }

  if (isHovered) {
    stroke = '#18181b';
  }

  return { fill, headerFill, stroke, strokeWidth: isHovered ? 1.8 : 1.25 };
}

export const NodeShape: React.FC<NodeShapesProps> = ({
  positioned,
  isSelected,
  selectionSource,
  isHovered,
  showHeads,
  paperDirection,
  onSelect,
  onToggleOpen,
  onHover,
}) => {
  const { node, x, y, width, height, isOpen } = positioned;
  const colors = getColors(positioned, isSelected, selectionSource, isHovered);

  const handleClick = (e: React.MouseEvent) => {
    e.stopPropagation();
    onSelect(node.id);
  };

  const handleDoubleClick = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (node.collapsible) {
      onToggleOpen(node.id);
    }
  };

  const commonHandlers = {
    onClick: handleClick,
    onDoubleClick: handleDoubleClick,
    onMouseEnter: () => onHover(node.id),
    onMouseLeave: () => onHover(null),
    style: { cursor: 'pointer' } as React.CSSProperties,
  };

  const renderHintPill = () => {
    if (!isSelected || !node.collapsible) return null;
    const hintText = isOpen ? 'Enter to close' : 'Enter to open';
    const pillW = 86;
    const pillH = 18;
    // Place pill neatly inside the top-right of the title bar (or top-right above a closed box)
    // so it never overlaps right-side residual skip wires.
    const pillX = isOpen ? x + width - pillW - 6 : x + width - pillW;
    const pillY = isOpen ? y + 5 : y - pillH - 4;

    return (
      <g className="hint-pill" pointerEvents="none">
        <rect
          x={pillX}
          y={pillY}
          width={pillW}
          height={pillH}
          rx={9}
          fill="#18181b"
        />
        <text
          x={pillX + pillW / 2}
          y={pillY + pillH / 2 + 0.5}
          fill="#ffffff"
          fontSize={9.5}
          fontWeight={500}
          textAnchor="middle"
          dominantBaseline="middle"
        >
          {hintText}
        </text>
      </g>
    );
  };

  // I/O terminal
  if (node.kind === 'io') {
    return (
      <g {...commonHandlers} data-node-id={node.id}>
        <rect
          x={x}
          y={y}
          width={width}
          height={height}
          rx={4}
          fill={isSelected ? colors.fill : 'transparent'}
          stroke={isSelected ? colors.stroke : 'transparent'}
          strokeWidth={1.2}
        />
        <text
          x={x + width / 2}
          y={y + height / 2}
          fontSize={12.5}
          fontStyle="italic"
          fontWeight={500}
          fill="#27272a"
          textAnchor="middle"
          dominantBaseline="middle"
        >
          {node.label}
        </text>
      </g>
    );
  }

  // Open Group Container
  if (node.kind === 'group' && isOpen) {
    const barH = 28;
    return (
      <g data-node-id={node.id}>
        <rect
          x={x}
          y={y}
          width={width}
          height={height}
          rx={8}
          fill={colors.fill}
          stroke={colors.stroke}
          strokeWidth={colors.strokeWidth}
        />
        <g {...commonHandlers}>
          <path
            d={`M ${x} ${y + barH} L ${x} ${y + 8} Q ${x} ${y} ${x + 8} ${y} L ${x + width - 8} ${y} Q ${x + width} ${y} ${x + width} ${y + 8} L ${x + width} ${y + barH} Z`}
            fill={colors.headerFill}
            stroke={colors.stroke}
            strokeWidth={colors.strokeWidth}
          />
          <text
            x={x + width / 2}
            y={y + barH / 2 + 0.5}
            fontSize={12}
            fontWeight={600}
            fill="#18181b"
            textAnchor="middle"
            dominantBaseline="middle"
          >
            {node.subtitle ? `${node.label} ${node.subtitle}` : node.label}
          </text>
        </g>
        {renderHintPill()}
      </g>
    );
  }

  // Closed Group Container
  if (node.kind === 'group') {
    return (
      <g {...commonHandlers} data-node-id={node.id}>
        <rect
          x={x}
          y={y}
          width={width}
          height={height}
          rx={7}
          fill={colors.fill}
          stroke={colors.stroke}
          strokeWidth={colors.strokeWidth}
        />
        <text
          x={x + width / 2}
          y={y + height / 2 + 0.5}
          fontSize={12.5}
          fontWeight={600}
          fill="#18181b"
          textAnchor="middle"
          dominantBaseline="middle"
        >
          {node.subtitle ? `${node.label}  ${node.subtitle}` : node.label}
        </text>
        {renderHintPill()}
      </g>
    );
  }

  // Operation Circle
  if (node.kind === 'op-circle') {
    const cx = x + width / 2;
    const cy = y + height / 2;
    const r = Math.min(width, height) / 2;
    return (
      <g {...commonHandlers} data-node-id={node.id}>
        <circle
          cx={cx}
          cy={cy}
          r={r}
          fill={colors.fill}
          stroke={colors.stroke}
          strokeWidth={colors.strokeWidth}
        />
        <text
          x={cx}
          y={cy + 0.5}
          fontSize={node.label.length > 2 ? 10 : 14}
          fontWeight={600}
          fill="#18181b"
          textAnchor="middle"
          dominantBaseline="middle"
        >
          {node.label}
        </text>
      </g>
    );
  }

  // Linear Projection Trapezoid (+ optional Multi-Head slices)
  if (node.kind === 'linear-down' || node.kind === 'linear-up') {
    const hasHeadSlices = Boolean(showHeads && node.heads);
    const trapH = hasHeadSlices ? 44 : height;
    const trapY = paperDirection && hasHeadSlices ? y + (height - trapH) : y;

    // Determine whether the narrow edge is on bottom or top
    const narrowBottom =
      (node.kind === 'linear-down' && !paperDirection) ||
      (node.kind === 'linear-up' && paperDirection);

    const inset = 12;
    const topLeft = narrowBottom ? x : x + inset;
    const topRight = narrowBottom ? x + width : x + width - inset;
    const botLeft = narrowBottom ? x + inset : x;
    const botRight = narrowBottom ? x + width - inset : x + width;

    const polyPoints = `${topLeft},${trapY} ${topRight},${trapY} ${botRight},${trapY + trapH} ${botLeft},${trapY + trapH}`;

    const headCount = Math.min(node.heads?.count ?? 4, 6);
    const sliceYStart = paperDirection ? y + 4 : trapY + trapH + 14;

    return (
      <g {...commonHandlers} data-node-id={node.id}>
        <polygon
          points={polyPoints}
          fill={colors.fill}
          stroke={colors.stroke}
          strokeWidth={colors.strokeWidth}
          strokeLinejoin="round"
        />
        <text
          x={x + width / 2}
          y={trapY + (node.subtitle ? trapH * 0.4 : trapH * 0.52)}
          fontSize={12}
          fontWeight={600}
          fill="#134e4a"
          textAnchor="middle"
          dominantBaseline="middle"
        >
          {node.label}
        </text>
        {node.subtitle && (
          <text
            x={x + width / 2}
            y={trapY + trapH * 0.72}
            fontSize={9.5}
            fill="#0f766e"
            textAnchor="middle"
            dominantBaseline="middle"
          >
            {node.subtitle}
          </text>
        )}

        {hasHeadSlices && node.heads && (
          <g className="head-slices">
            {Array.from({ length: headCount }).map((_, idx) => {
              const frac = (idx + 1) / (headCount + 1);
              const fromX = (narrowBottom ? botLeft : topLeft) + frac * (width - inset * 2);
              const fromY = paperDirection ? trapY : trapY + trapH;
              const toX = x + width / 2 - 14 + idx * 5;
              const toY = paperDirection ? sliceYStart + 18 : sliceYStart + idx * 3;
              return (
                <line
                  key={`ray-${idx}`}
                  x1={fromX}
                  y1={fromY}
                  x2={toX}
                  y2={toY}
                  stroke="#0f766e"
                  strokeWidth={0.9}
                  opacity={0.75}
                />
              );
            })}
            {Array.from({ length: headCount }).map((_, idx) => (
              <rect
                key={`slice-${idx}`}
                x={x + width / 2 - 18 + idx * 4}
                y={sliceYStart + idx * 3}
                width={26}
                height={11}
                rx={2}
                fill="#ccfbf1"
                stroke="#0f766e"
                strokeWidth={1}
              />
            ))}
            <text
              x={x + width / 2 + 24}
              y={sliceYStart + 10}
              fontSize={9.5}
              fill="#52525b"
              textAnchor="start"
              dominantBaseline="middle"
            >
              {node.heads.label}
            </text>
          </g>
        )}
      </g>
    );
  }

  // Feedforward / Gated MLP Hexagon
  if (node.kind === 'ff-hex') {
    const cut = 16;
    const midY = y + height / 2;
    const pts = [
      `${x + cut},${y}`,
      `${x + width - cut},${y}`,
      `${x + width},${midY}`,
      `${x + width - cut},${y + height}`,
      `${x + cut},${y + height}`,
      `${x},${midY}`,
    ].join(' ');

    return (
      <g {...commonHandlers} data-node-id={node.id}>
        <polygon
          points={pts}
          fill={colors.fill}
          stroke={colors.stroke}
          strokeWidth={colors.strokeWidth}
          strokeLinejoin="round"
        />
        <text
          x={x + width / 2}
          y={y + (node.subtitle ? height * 0.42 : height * 0.52)}
          fontSize={12}
          fontWeight={600}
          fill="#1e3a8a"
          textAnchor="middle"
          dominantBaseline="middle"
        >
          {node.label}
        </text>
        {node.subtitle && (
          <text
            x={x + width / 2}
            y={y + height * 0.72}
            fontSize={9.5}
            fill="#1d4ed8"
            textAnchor="middle"
            dominantBaseline="middle"
          >
            {node.subtitle}
          </text>
        )}
      </g>
    );
  }

  // Causal / Attention Mask glyph
  if (node.kind === 'mask') {
    const gridSize = 24;
    const cell = gridSize / 4;
    const gx = x + 10;
    const gy = y + (height - gridSize) / 2;
    return (
      <g {...commonHandlers} data-node-id={node.id}>
        <rect
          x={x}
          y={y}
          width={width}
          height={height}
          rx={6}
          fill={colors.fill}
          stroke={colors.stroke}
          strokeWidth={colors.strokeWidth}
        />
        <g>
          {[0, 1, 2, 3].map((r) =>
            [0, 1, 2, 3].map((c) => {
              const active =
                node.maskStyle === 'band' ? c <= r && r - c < 2 : c <= r;
              return (
                <rect
                  key={`${r}-${c}`}
                  x={gx + c * cell}
                  y={gy + r * cell}
                  width={cell - 0.8}
                  height={cell - 0.8}
                  fill={active ? '#7c3aed' : '#e4e4e7'}
                />
              );
            })
          )}
        </g>
        <text
          x={gx + gridSize + 8}
          y={y + (node.subtitle ? height * 0.4 : height * 0.52)}
          fontSize={11}
          fontWeight={600}
          fill="#18181b"
          textAnchor="start"
          dominantBaseline="middle"
        >
          {node.label}
        </text>
        {node.subtitle && (
          <text
            x={gx + gridSize + 8}
            y={y + height * 0.7}
            fontSize={9.5}
            fill="#71717a"
            textAnchor="start"
            dominantBaseline="middle"
          >
            {node.subtitle}
          </text>
        )}
      </g>
    );
  }

  // Softmax bar distribution glyph
  if (node.kind === 'softmax') {
    const bars = [0.35, 0.9, 0.55, 0.2];
    const bx = x + 10;
    const baseY = y + height - 12;
    const maxBarH = 22;
    return (
      <g {...commonHandlers} data-node-id={node.id}>
        <rect
          x={x}
          y={y}
          width={width}
          height={height}
          rx={6}
          fill={colors.fill}
          stroke={colors.stroke}
          strokeWidth={colors.strokeWidth}
        />
        {bars.map((h, idx) => (
          <rect
            key={idx}
            x={bx + idx * 6}
            y={baseY - h * maxBarH}
            width={4}
            height={h * maxBarH}
            rx={1}
            fill="#0f766e"
          />
        ))}
        <text
          x={bx + 30}
          y={y + (node.subtitle ? height * 0.4 : height * 0.52)}
          fontSize={11.5}
          fontWeight={600}
          fill="#18181b"
          textAnchor="start"
          dominantBaseline="middle"
        >
          {node.label}
        </text>
        {node.subtitle && (
          <text
            x={bx + 30}
            y={y + height * 0.7}
            fontSize={9.5}
            fill="#71717a"
            textAnchor="start"
            dominantBaseline="middle"
          >
            {node.subtitle}
          </text>
        )}
      </g>
    );
  }

  // Default: Embedding or Neutral Box
  return (
    <g {...commonHandlers} data-node-id={node.id}>
      <rect
        x={x}
        y={y}
        width={width}
        height={height}
        rx={7}
        fill={colors.fill}
        stroke={colors.stroke}
        strokeWidth={colors.strokeWidth}
      />
      <text
        x={x + width / 2}
        y={y + (node.subtitle ? height * 0.4 : height * 0.52)}
        fontSize={12}
        fontWeight={600}
        fill="#18181b"
        textAnchor="middle"
        dominantBaseline="middle"
      >
        {node.label}
      </text>
      {node.subtitle && (
        <text
          x={x + width / 2}
          y={y + height * 0.72}
          fontSize={9.5}
          fill="#52525b"
          textAnchor="middle"
          dominantBaseline="middle"
        >
          {node.subtitle}
        </text>
      )}
    </g>
  );
};
