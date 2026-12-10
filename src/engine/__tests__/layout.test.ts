import { describe, expect, it } from 'vitest';
import { computeLayout } from '../layout';
import { sdpaModule } from '../../modules/sdpa';
import { DiagramNode } from '../../types/diagram';

describe('computeLayout', () => {
  it('computes positive bounding boxes and zero sibling overlap', () => {
    const layout = computeLayout(sdpaModule.root, {
      openIds: new Set(['sdpa_core']),
      showHeads: true,
      paperDirection: false,
    });

    expect(layout.width).toBeGreaterThan(0);
    expect(layout.height).toBeGreaterThan(0);
    expect(layout.nodes.length).toBeGreaterThan(5);

    // Check pairwise non-overlap among siblings sharing the same parent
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
  });

  it('expands container height when opened vs closed', () => {
    const closed = computeLayout(sdpaModule.root, {
      openIds: new Set(),
      showHeads: true,
      paperDirection: false,
    });
    const open = computeLayout(sdpaModule.root, {
      openIds: new Set(['sdpa_core']),
      showHeads: true,
      paperDirection: false,
    });

    expect(open.height).toBeGreaterThan(closed.height);
    expect(open.nodes.length).toBeGreaterThan(closed.nodes.length);
  });

  it('flips vertical ordering when paperDirection is enabled', () => {
    const topDown = computeLayout(sdpaModule.root, {
      openIds: new Set(['sdpa_core']),
      showHeads: true,
      paperDirection: false,
    });
    const bottomUp = computeLayout(sdpaModule.root, {
      openIds: new Set(['sdpa_core']),
      showHeads: true,
      paperDirection: true,
    });

    const qTop = topDown.nodeMap.get('in_q')!;
    const outTop = topDown.nodeMap.get('out_sdpa')!;
    expect(qTop.y).toBeLessThan(outTop.y);

    const qBot = bottomUp.nodeMap.get('in_q')!;
    const outBot = bottomUp.nodeMap.get('out_sdpa')!;
    expect(qBot.y).toBeGreaterThan(outBot.y);

    // Ensure flipped children never overlap their open parent group's 28px title bar
    const parent = bottomUp.nodeMap.get('sdpa_core')!;
    const topChild = bottomUp.nodeMap.get('av_matmul')!;
    expect(topChild.y).toBeGreaterThanOrEqual(parent.y + 34);
  });

  it('increases linear node height when showHeads is enabled', () => {
    const sampleRoot: DiagramNode = {
      id: 'r',
      label: 'root',
      kind: 'group',
      family: 'structure',
      row: 0,
      col: 0,
      children: [
        {
          id: 'q_proj',
          label: 'Q',
          subtitle: '512 → 512',
          kind: 'linear-down',
          family: 'output',
          heads: { count: 4, label: '4×128' },
          row: 0,
          col: 0,
        },
      ],
    };

    const off = computeLayout(sampleRoot, {
      openIds: new Set(),
      showHeads: false,
      paperDirection: false,
    });
    const on = computeLayout(sampleRoot, {
      openIds: new Set(),
      showHeads: true,
      paperDirection: false,
    });

    expect(on.nodeMap.get('q_proj')!.height).toBeGreaterThan(
      off.nodeMap.get('q_proj')!.height
    );
  });
});
