import React, { useEffect, useMemo, useRef, useState } from 'react';
import { CodeVariant } from '../types/diagram';
import { tokenizePythonLine } from '../engine/highlight';

interface CodePaneProps {
  code: string;
  variant: CodeVariant;
  hasEinsum: boolean;
  onVariantChange: (v: CodeVariant) => void;
  highlightedLines: number[];
  selectionSource: 'diagram' | 'code' | null;
  onSelectLine: (line: number) => void;
  onHoverLine: (line: number | null) => void;
}

export const CodePane: React.FC<CodePaneProps> = ({
  code,
  variant,
  hasEinsum,
  onVariantChange,
  highlightedLines,
  selectionSource,
  onSelectLine,
  onHoverLine,
}) => {
  const [wrapLines, setWrapLines] = useState(false);
  const lines = useMemo(() => code.split('\n'), [code]);
  const highlightSet = useMemo(() => new Set(highlightedLines), [highlightedLines]);
  const lineRefs = useRef<Map<number, HTMLDivElement>>(new Map());

  useEffect(() => {
    if (selectionSource !== 'diagram' || highlightedLines.length === 0) return;
    const targetLine = highlightedLines[highlightedLines.length - 1];
    const el = lineRefs.current.get(targetLine);
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  }, [highlightedLines, selectionSource]);

  return (
    <section className="pane code-pane" aria-label="Code PyTorch">
      <header className="pane-header">
        <span className="pane-title">PyTorch</span>
        <div className="code-controls">
          <button
            type="button"
            className={wrapLines ? 'icon-btn active-pill' : 'icon-btn'}
            aria-pressed={wrapLines}
            onClick={() => setWrapLines((w) => !w)}
            title="Retour à la ligne automatique"
          >
            Wrap
          </button>
          {hasEinsum && (
            <div className="variant-toggle" role="tablist" aria-label="Variante de code">
              <button
                type="button"
                role="tab"
                aria-selected={variant === 'standard'}
                className={variant === 'standard' ? 'toggle-btn active' : 'toggle-btn'}
                onClick={() => onVariantChange('standard')}
              >
                Standard
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={variant === 'einsum'}
                className={variant === 'einsum' ? 'toggle-btn active' : 'toggle-btn'}
                onClick={() => onVariantChange('einsum')}
              >
                einsum
              </button>
            </div>
          )}
        </div>
      </header>

      <div className="code-scroll" onMouseLeave={() => onHoverLine(null)}>
        <div className={wrapLines ? 'code-lines wrapped' : 'code-lines'}>
          {lines.map((lineText, idx) => {
            const lineNum = idx + 1;
            const isLit = highlightSet.has(lineNum);
            const litClass = isLit
              ? selectionSource === 'code'
                ? 'code-line lit-code'
                : 'code-line lit-diagram'
              : 'code-line';

            return (
              <div
                key={lineNum}
                ref={(el) => {
                  if (el) lineRefs.current.set(lineNum, el);
                  else lineRefs.current.delete(lineNum);
                }}
                className={litClass}
                onClick={() => onSelectLine(lineNum)}
                onMouseEnter={() => onHoverLine(lineNum)}
              >
                <span className="line-number">{lineNum}</span>
                <code className="line-content">
                  {lineText.length === 0 ? (
                    '\u00A0'
                  ) : (
                    tokenizePythonLine(lineText).map((tok, tIdx) => (
                      <span key={tIdx} className={`tok-${tok.type}`}>
                        {tok.value}
                      </span>
                    ))
                  )}
                </code>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
};
