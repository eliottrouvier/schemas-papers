import { describe, expect, it } from 'vitest';
import { MODULES } from '../index';
import { buildNodeIndex } from '../../engine/sync';
import { computeLayout } from '../../engine/layout';
import { DiagramNode } from '../../types/diagram';

function collectCollapsibleIds(node: DiagramNode, out: Set<string>, isRoot = true) {
  if (!isRoot && node.collapsible) out.add(node.id);
  for (const child of node.children ?? []) {
    collectCollapsibleIds(child, out, false);
  }
}

describe('16 modules integrity & layout gate', () => {
  it('registers exactly 16 unique modules', () => {
    expect(MODULES.length).toBe(16);
    const ids = new Set(MODULES.map((m) => m.id));
    expect(ids.size).toBe(16);
  });

  for (const mod of MODULES) {
    describe(`module: ${mod.id}`, () => {
      it('has valid metadata (why + equationLatex + 2..3 bottlenecks)', () => {
        expect(mod.why.trim().length).toBeGreaterThan(15);
        expect(mod.equationLatex.trim().length).toBeGreaterThan(3);
        expect(mod.bottlenecks.length).toBeGreaterThanOrEqual(2);
        expect(mod.bottlenecks.length).toBeLessThanOrEqual(3);
        for (const b of mod.bottlenecks) {
          expect(b.trim().length).toBeGreaterThan(10);
        }
      });

      it('has valid bindings, compact circle labels, and valid edge references', () => {
        const index = buildNodeIndex(mod.root);
        const stdLines = mod.codeStandard.split('\n').length;
        const einLines = mod.codeEinsum ? mod.codeEinsum.split('\n').length : 0;

        // Guard against overflowing labels inside 42px op-circle nodes
        for (const node of index.byId.values()) {
          if (node.kind === 'op-circle') {
            expect(node.label.length).toBeLessThanOrEqual(5);
          }
        }

        expect(mod.bindings.length).toBeGreaterThan(0);
        for (const binding of mod.bindings) {
          expect(index.byId.has(binding.nodeId)).toBe(true);
          expect(binding.standardLines.length).toBeGreaterThan(0);
          for (const ln of binding.standardLines) {
            expect(ln).toBeGreaterThanOrEqual(1);
            expect(ln).toBeLessThanOrEqual(stdLines);
          }
          if (mod.codeEinsum) {
            expect(binding.einsumLines && binding.einsumLines.length).toBeGreaterThan(0);
            for (const ln of binding.einsumLines ?? []) {
              expect(ln).toBeGreaterThanOrEqual(1);
              expect(ln).toBeLessThanOrEqual(einLines);
            }
          }
        }

        for (const node of index.byId.values()) {
          for (const edge of node.edges ?? []) {
            if (edge.from !== '__in__') {
              expect(index.byId.has(edge.from)).toBe(true);
            }
            if (edge.to !== '__out__') {
              expect(index.byId.has(edge.to)).toBe(true);
            }
          }
        }
      });

      it('lays out with zero sibling overlap when fully open or closed', () => {
        const allOpen = new Set<string>();
        collectCollapsibleIds(mod.root, allOpen, true);

        for (const openIds of [new Set<string>(), allOpen]) {
          for (const paperDirection of [false, true]) {
            const layout = computeLayout(mod.root, {
              openIds,
              showHeads: true,
              paperDirection,
            });
            expect(layout.width).toBeGreaterThan(0);
            expect(layout.height).toBeGreaterThan(0);

            const byParent = new Map<string, typeof layout.nodes>();
            for (const pn of layout.nodes) {
              const key = pn.parentId ?? 'root';
              const list = byParent.get(key) ?? [];
              list.push(pn);
              byParent.set(key, list);
            }
            for (const siblings of byParent.values()) {
              for (let i = 0; i < siblings.length; i++) {
                for (let j = i + 1; j < siblings.length; j++) {
                  const a = siblings[i];
                  const b = siblings[j];
                  const overlapX = a.x < b.x + b.width && a.x + a.width > b.x;
                  const overlapY = a.y < b.y + b.height && a.y + a.height > b.y;
                  expect(overlapX && overlapY).toBe(false);
                }
              }
            }
          }
        }
      });
    });
  }
});
