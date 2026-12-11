import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { CodeVariant } from './types/diagram';
import { MODULES } from './modules';
import { computeLayout } from './engine/layout';
import {
  buildNodeIndex,
  createInitialSyncState,
  getEffectiveOpenIds,
  getLinesForNode,
  getNodeForLine,
  getVisibleRepresentative,
  selectLineFromCode,
  selectNodeFromDiagram,
  SyncState,
  toggleNodeOpen,
} from './engine/sync';
import { Sidebar } from './components/Sidebar';
import { ModuleHeader } from './components/ModuleHeader';
import { SplitPane } from './components/SplitPane';
import { CodePane } from './components/CodePane';
import { DiagramPane } from './components/DiagramPane';

function getInitialModuleId(): string {
  const hash = window.location.hash.replace(/^#/, '').trim();
  if (hash && MODULES.some((m) => m.id === hash)) {
    return hash;
  }
  return MODULES[0].id;
}

export const App: React.FC = () => {
  const [activeModuleId, setActiveModuleId] = useState<string>(getInitialModuleId);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => window.innerWidth >= 1024);
  const [variant, setVariant] = useState<CodeVariant>('standard');
  const [showHeads, setShowHeads] = useState<boolean>(true);
  const [paperDirection, setPaperDirection] = useState<boolean>(false);

  const activeModule = useMemo(
    () => MODULES.find((m) => m.id === activeModuleId) ?? MODULES[0],
    [activeModuleId]
  );

  // Keep URL hash synchronized with active module
  useEffect(() => {
    const targetHash = `#${activeModule.id}`;
    if (window.location.hash !== targetHash) {
      window.history.replaceState(null, '', targetHash);
    }
  }, [activeModule.id]);

  useEffect(() => {
    const onHashChange = () => {
      const next = window.location.hash.replace(/^#/, '').trim();
      if (next && MODULES.some((m) => m.id === next)) {
        setActiveModuleId(next);
      }
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const nodeIndex = useMemo(() => buildNodeIndex(activeModule.root), [activeModule]);

  const [syncState, setSyncState] = useState<SyncState>(() =>
    createInitialSyncState(activeModule.root)
  );

  useEffect(() => {
    setSyncState(createInitialSyncState(activeModule.root));
  }, [activeModule]);

  // Keyboard Enter to open/close selected collapsible block
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Enter') return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'BUTTON' || tag === 'INPUT' || tag === 'SUMMARY') return;
      if (!syncState.selectedNodeId) return;
      const node = nodeIndex.byId.get(syncState.selectedNodeId);
      if (node?.collapsible) {
        e.preventDefault();
        setSyncState((prev) => toggleNodeOpen(prev, node.id, nodeIndex));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [syncState.selectedNodeId, nodeIndex]);

  const openIds = useMemo(() => getEffectiveOpenIds(syncState), [syncState]);

  const layout = useMemo(
    () =>
      computeLayout(activeModule.root, {
        openIds,
        showHeads,
        paperDirection,
      }),
    [activeModule, openIds, showHeads, paperDirection]
  );

  const hasEinsum = Boolean(activeModule.codeEinsum);
  const effectiveVariant: CodeVariant =
    variant === 'einsum' && hasEinsum ? 'einsum' : 'standard';

  const highlightedLines = useMemo(
    () => getLinesForNode(activeModule, syncState.selectedNodeId, effectiveVariant),
    [activeModule, syncState.selectedNodeId, effectiveVariant]
  );

  const handleSelectModule = useCallback((id: string) => {
    setActiveModuleId(id);
    if (window.innerWidth < 1024) {
      setSidebarOpen(false);
    }
  }, []);

  const handleSelectNode = useCallback((nodeId: string) => {
    setSyncState((prev) => selectNodeFromDiagram(prev, nodeId));
  }, []);

  const handleToggleOpen = useCallback(
    (nodeId: string) => {
      setSyncState((prev) => toggleNodeOpen(prev, nodeId, nodeIndex));
    },
    [nodeIndex]
  );

  const handleSelectLine = useCallback(
    (line: number) => {
      setSyncState((prev) =>
        selectLineFromCode(prev, activeModule, line, effectiveVariant, nodeIndex)
      );
    },
    [activeModule, effectiveVariant, nodeIndex]
  );

  const handleHoverLine = useCallback(
    (line: number | null) => {
      if (line === null) {
        setSyncState((prev) => ({ ...prev, hoveredNodeId: null }));
        return;
      }
      const target = getNodeForLine(activeModule, line, effectiveVariant, nodeIndex);
      const visible = target ? getVisibleRepresentative(target, openIds, nodeIndex) : null;
      setSyncState((prev) => ({ ...prev, hoveredNodeId: visible }));
    },
    [activeModule, effectiveVariant, nodeIndex, openIds]
  );

  const handleHoverNode = useCallback((nodeId: string | null) => {
    setSyncState((prev) => ({ ...prev, hoveredNodeId: nodeId }));
  }, []);

  const handleClearSelection = useCallback(() => {
    setSyncState((prev) => ({
      ...prev,
      autoOpenIds: new Set<string>(),
      selectedNodeId: null,
      selectionSource: null,
    }));
  }, []);

  const code =
    effectiveVariant === 'einsum' && activeModule.codeEinsum
      ? activeModule.codeEinsum
      : activeModule.codeStandard;

  return (
    <div className="app-shell">
      <Sidebar
        modules={MODULES}
        activeId={activeModule.id}
        isOpen={sidebarOpen}
        onSelect={handleSelectModule}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="workspace">
        <ModuleHeader
          module={activeModule}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((o) => !o)}
        />
        <SplitPane
          left={
            <CodePane
              code={code}
              variant={effectiveVariant}
              hasEinsum={hasEinsum}
              onVariantChange={setVariant}
              highlightedLines={highlightedLines}
              selectionSource={syncState.selectionSource}
              onSelectLine={handleSelectLine}
              onHoverLine={handleHoverLine}
            />
          }
          right={
            <DiagramPane
              moduleId={activeModule.id}
              layout={layout}
              selectedNodeId={syncState.selectedNodeId}
              selectionSource={syncState.selectionSource}
              hoveredNodeId={syncState.hoveredNodeId}
              showHeads={showHeads}
              paperDirection={paperDirection}
              onToggleHeads={() => setShowHeads((h) => !h)}
              onTogglePaperDirection={() => setPaperDirection((p) => !p)}
              onSelectNode={handleSelectNode}
              onToggleOpen={handleToggleOpen}
              onHoverNode={handleHoverNode}
              onClearSelection={handleClearSelection}
            />
          }
        />
      </main>
    </div>
  );
};
