import { describe, expect, it } from 'vitest';
import {
  buildNodeIndex,
  createInitialSyncState,
  getEffectiveOpenIds,
  getLinesForNode,
  selectLineFromCode,
  selectNodeFromDiagram,
  toggleNodeOpen,
} from '../sync';
import { sdpaModule } from '../../modules/sdpa';

describe('bidirectional sync engine', () => {
  const index = buildNodeIndex(sdpaModule.root);

  it('maps diagram node click to expected code lines', () => {
    const state = selectNodeFromDiagram(createInitialSyncState(sdpaModule.root), 'causal_mask');
    expect(state.selectedNodeId).toBe('causal_mask');
    expect(state.selectionSource).toBe('diagram');
    expect(getLinesForNode(sdpaModule, state.selectedNodeId, 'standard')).toEqual([12, 13, 14, 15]);
  });

  it('auto-opens closed ancestors on code click and re-closes them when moving away', () => {
    let state = createInitialSyncState(sdpaModule.root);
    // Close sdpa_core manually
    state = toggleNodeOpen(state, 'sdpa_core', index);
    expect(getEffectiveOpenIds(state).has('sdpa_core')).toBe(false);

    // Click line 16 (softmax inside sdpa_core)
    state = selectLineFromCode(state, sdpaModule, 16, 'standard', index);
    expect(state.selectedNodeId).toBe('softmax');
    expect(state.selectionSource).toBe('code');
    expect(state.autoOpenIds.has('sdpa_core')).toBe(true);
    expect(state.manualOpenIds.has('sdpa_core')).toBe(false);

    // Move to line 18 (out_sdpa outside sdpa_core) -> sdpa_core auto-closes
    state = selectLineFromCode(state, sdpaModule, 18, 'standard', index);
    expect(state.selectedNodeId).toBe('out_sdpa');
    expect(getEffectiveOpenIds(state).has('sdpa_core')).toBe(false);
  });

  it('preserves manually opened ancestors when moving code selection', () => {
    let state = createInitialSyncState(sdpaModule.root);
    expect(state.manualOpenIds.has('sdpa_core')).toBe(true);

    state = selectLineFromCode(state, sdpaModule, 16, 'standard', index);
    state = selectLineFromCode(state, sdpaModule, 18, 'standard', index);
    expect(getEffectiveOpenIds(state).has('sdpa_core')).toBe(true);
  });
});
