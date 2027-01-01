import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { startRuntimeInspectionPolling } from './runtimeInspectionPolling';
import { WindowedHierarchy } from './WindowedHierarchy';
import type { ReactNode } from 'react';
import {
  Box,
  ChevronDown,
  ChevronRight,
  Code2,
  Database,
  FileCode2,
  FileText,
  Folder,
  FolderTree,
  Globe2,
  Lightbulb,
  Mountain,
  Lock,
  Unlock,
  Copy,
  Eye,
  EyeOff,
  MoreVertical,
  Plus,
  Search,
  Settings,
  Trash2,
  Waves,
  X,
} from 'lucide-react';

import { activityRegistry, dockPanelIds, getPanel } from './panelRegistry';
import { CommandPalette } from './CommandPalette';
import { commandRegistry } from './commandRegistry';
import { KeybindingService } from './keybindingService';
import { defaultWorkbenchLayout, useWorkbenchLayout } from './workbenchStore';
import type {
  ActivityId,
  CommandContext,
  CommandId,
  EditorRuntimeState,
  StartupState,
  WorkbenchPanelId,
} from './workbenchTypes';
import { ActivityBar } from '../layout/ActivityBar';
import { WorkspaceDock, type WorkspaceLayoutName } from '../layout/WorkspaceDock';
import { MenuBar } from '../layout/MenuBar';
import { StatusBar } from '../layout/StatusBar';
import { PlaySessionBar } from '../layout/PlaySessionBar';
import { WorkspaceTabs } from '../editors/WorkspaceTabs';
import { EditorHost } from '../editors/EditorHost';
import { WorkspaceToolbarHost } from '../editors/WorkspaceToolbarHost';
import { EditorWorkspaceSessions } from '../editors/EditorWorkspaceSessions';
import { createEditorRegistry } from '../editors/editorRegistry';
import { useEditorDocuments } from '../editors/editorDocuments';
import { closeWorkspaceView, openWorkspaceView, resetWorkspaceViews, useWorkspaceTabs } from './workspaceTabs';
import type { EditorDocument } from '../editors/editorTypes';
import { LevelEditor } from '../editors/level/LevelEditor';
import { LevelEditorToolbar } from '../editors/level/LevelEditorToolbar';
import type { WorkflowExecutionSnapshot } from '../../../common/projectWorkflowTypes';
import { useAndroidTargets } from './useAndroidTargets';
import { flattenScene } from '../services/editorHostTypes';
import { hostAssetReference } from '../services/assetReferences';
import type { AssetItem, ConsoleEvent, ProjectSnapshot, SceneEntity } from '../services/editorHostTypes';
import { UiContextMenu, UiContextMenuItem, UiIconButton, UiPanel, UiTab, UiTabs, UiTreeRow } from '../ui';
import { ViewportPanel } from '../viewport/ViewportPanel';
import { WorldEnvironmentInspector } from '../environment/WorldEnvironmentInspector';
import type { HostWorldEnvironment } from '../environment/environmentTypes';
import { InspectorPanel as DataDrivenInspector } from '../inspector/InspectorPanel';
import type { AssetPickerItem } from '../inspector/AssetPicker';
import type { HostProjectComponentSchema } from '../inspector/componentSchemas';
import type { HostEntityId, HostResponse, InspectorEntitySnapshot } from '../inspector/inspectorTypes';
import {
  aggregateInspectorSnapshots,
  hostEntityKey,
  parseSelectedEntitySnapshot,
  quaternionToEulerDegrees,
} from '../inspector/inspectorTypes';
import { ProfilerPanel } from '../profiler/ProfilerPanel';
import type { ProfilerSnapshot } from '../profiler/ProfilerPanel';
import { TerrainViewportOverlay } from '../terrain/TerrainViewportOverlay';
import type { TerrainToolState } from '../terrain/TerrainViewportOverlay';
import { TerrainStackPanel } from '../terrain/TerrainStackPanel';
import type { TerrainModifierStackSnapshot } from '../terrain/TerrainStackPanel';
import { CreateTerrainDialog } from '../terrain/CreateTerrainDialog';
import { ConsolePanel } from '../console/ConsolePanel';
import { BuildOutputPanel } from '../buildOutput/BuildOutputPanel';
import { BuildDashboard } from '../buildOutput/BuildDashboard';
import { BuildToolbar, type BuildDialogAction } from '../buildOutput/BuildToolbar';
import { BuildCreationDialog } from '../buildOutput/BuildCreationDialog';
import { detectHostTargetPlatform, EDITOR_VIEWPORT_TARGET_ID, STANDALONE_TARGET_ID } from '../layout/MainToolbar';
import type { WindowsLivePlaySnapshot } from '../../../common/livePlaySessionTypes';
import {
  RuntimeHierarchyPanel,
  RuntimeInspectorPanel,
  useLivePlayRuntimeInspection,
} from '../hierarchy/RuntimeInspectionPanels';
import { useLivePlayDiagnostics } from '../hierarchy/LivePlayDiagnosticsPanel';
import type { ArcBuildRequest, ArcBuildSnapshot } from '../../../common/buildTypes';
import { AiGatewayApprovalPrompt, AiGatewayPanel } from '../ai/AiGatewayPanel';
import type { ArcAiGatewayStatus } from '../../../preload/preload';
import { RenderGraphPanel } from '../renderGraph/RenderGraphPanel';
import { ShaderEditorPanel } from '../shader/ShaderEditorPanel';
import { LightingPanel } from '../lighting/LightingPanel';
import { SearchPanel } from '../search/SearchPanel';
import { SettingsDialog } from '../settings/SettingsDialog';
import { VersionControlPanel } from '../versionControl/VersionControlPanel';
import { ContentBrowserPanel as ContentBrowserV2 } from '../content/ContentBrowserPanel';
import { assetPresentationStatus } from '../content/assetPresentation';
import { flowDocumentPlaySource, loadFlowDocument } from '../flow/flowDocumentState';

import './workbench.css';
import '../editors/editorShell.css';

export type HostSceneEntity = {
  entity: HostEntityId;
  guid: string;
  parentGuid: string;
  siblingOrder: number;
  name: string;
  kind: 'camera' | 'light' | 'environment' | 'mesh' | 'primitive' | 'imported' | 'unknown';
  active: boolean;
  selected: boolean;
  documentGuid?: string;
  editorFolder?: string;
  collection?: string;
  layer?: string;
  locked?: boolean;
  visible?: boolean;
  pickable?: boolean;
  transform?: {
    position: [number, number, number];
    rotation: [number, number, number, number];
    scale: [number, number, number];
  } | null;
  prefabOverrideCount?: number;
};

type HostSceneSnapshot = {
  sceneGuid: string;
  sceneName: string;
  activeScenePath: string;
  dirty: boolean;
  canUndo: boolean;
  canRedo: boolean;
  undoLabel: string;
  redoLabel: string;
  entities: HostSceneEntity[];
};

type BasicEntityKind =
  'empty' | 'plane' | 'cube' | 'sphere' | 'cylinder' | 'cone' | 'capsule' | 'terrain' | 'ocean' | 'lake' | 'river';

type SceneDocumentState = Omit<HostSceneSnapshot, 'entities'>;

type WorkspaceDocument = {
  guid: string;
  name: string;
  path: string;
  dirty: boolean;
  recovered: boolean;
  readOnly: boolean;
  active: boolean;
  pinned: boolean;
  entityCount: number;
  revision: number;
};

type WorkspaceDocumentsSnapshot = {
  activeDocument: string;
  documents: WorkspaceDocument[];
};

type HostRuntimeSnapshot = {
  state: EditorRuntimeState;
  tickId: number;
  revision: number;
  discardedTicks: number;
  timeScale: number;
  interpolationAlpha: number;
  worldCount: number;
  error: string;
};

type HostAssetSnapshot = {
  guid: string;
  path: string;
  sourcePath: string;
  title: string;
  description: string;
  scope: 'builtin' | 'project' | 'user' | 'organization';
  readOnly: boolean;
  kind: AssetItem['kind'] | 'environment' | 'unknown';
  typeId: string;
  importerId: string;
  state: 'unknown' | 'queued' | 'importing' | 'ready' | 'stale' | 'failed';
  residency: 'metadata' | 'source' | 'derived' | 'cpu' | 'device';
  generation: number;
  strongReferences: number;
  pins: number;
  diagnostic: string;
  dependencies: string[];
  reverseDependencies: string[];
  imported: boolean;
  importRunning: boolean;
  hasLastGood: boolean;
  width: number;
  height: number;
  textureFormat: string;
  mipCount: number;
  tileCount: number;
  streamingMode: 'resident' | 'streamed_mips' | 'virtual_tiles';
  settingsVersion: number;
  artifactSize: number;
  streamingEligibilityError: string;
};

type HostProjectAssetsSnapshot = {
  projectName: string;
  projectRoot: string;
  assetRoot: string;
  cacheRoot: string;
  cacheLocalBytes: number;
  cacheLocalHits: number;
  cacheLocalMisses: number;
  cacheSharedHits: number;
  cacheSharedMisses: number;
  cacheCorruptEntries: number;
  cacheEvictions: number;
  cacheHitRate: number;
  assets: HostAssetSnapshot[];
};

type HostAssetThumbnailSnapshot = {
  path: string;
  width: number;
  height: number;
  dataUrl: string;
};

const fallbackStartupState: StartupState = {
  appVersion: 'dev',
  engineHostConnected: false,
  viewportMode: 'unavailable',
};

const sceneKindFromHost = (kind: HostSceneEntity['kind']): SceneEntity['kind'] => {
  if (kind === 'camera' || kind === 'light' || kind === 'environment' || kind === 'mesh') {
    return kind;
  }
  return 'mesh';
};

export const assetKindFromHost = (kind: HostAssetSnapshot['kind']): AssetItem['kind'] => {
  if (kind === 'environment') return 'texture';
  if (
    kind === 'material' ||
    kind === 'materialInstance' ||
    kind === 'materialFunction' ||
    kind === 'texture' ||
    kind === 'shader' ||
    kind === 'mesh' ||
    kind === 'prefab' ||
    kind === 'water' ||
    kind === 'folder'
  ) {
    return kind;
  }
  return 'scene';
};

const assetNameFromPath = (value: string) => value.split(/[\\/]/).pop() || value;

const timestamp = () => new Date().toLocaleTimeString([], { hour12: false });

const sceneRootId = 'scene-root';
export const worldSelectionId = 'world';

const playWorldBlockedCommands = new Set<CommandId>([
  'file.new',
  'file.open',
  'file.importScene',
  'edit.undo',
  'edit.redo',
  'entity.createOcean',
  'entity.createLake',
  'entity.createRiver',
  'entity.duplicate',
  'entity.delete',
  'viewport.translate',
  'viewport.rotate',
  'viewport.scale',
  'viewport.terrain',
  'viewport.snapToFloor',
]);

const isEditorOnlyHostEntity = (entity: HostSceneEntity) => entity.name.toLocaleLowerCase() === 'editor camera';

const sceneRootEntity = (children: SceneEntity[]): SceneEntity => ({
  id: sceneRootId,
  name: 'Scene',
  kind: 'folder',
  active: true,
  children,
});

export const buildSceneTree = (entities: HostSceneEntity[]): SceneEntity[] => {
  const byGuid = new Map<string, SceneEntity>();
  for (const entity of entities) {
    byGuid.set(entity.guid, {
      id: hostEntityKey(entity.entity),
      guid: entity.guid,
      name: entity.name,
      kind: sceneKindFromHost(entity.kind),
      active: entity.active,
      documentGuid: entity.documentGuid,
      editorFolder: entity.editorFolder,
      collection: entity.collection,
      layer: entity.layer,
      locked: entity.locked,
      visible: entity.visible ?? true,
      pickable: entity.pickable ?? true,
      transform: entity.transform
        ? {
            position: {
              x: entity.transform.position[0],
              y: entity.transform.position[1],
              z: entity.transform.position[2],
            },
            rotation: quaternionToEulerDegrees({
              x: entity.transform.rotation[0],
              y: entity.transform.rotation[1],
              z: entity.transform.rotation[2],
              w: entity.transform.rotation[3],
            }),
            scale: { x: entity.transform.scale[0], y: entity.transform.scale[1], z: entity.transform.scale[2] },
          }
        : undefined,
      prefabOverrideCount: entity.prefabOverrideCount ?? 0,
      children: [],
    });
  }
  const roots: Array<{ order: number; entity: SceneEntity }> = [];
  const childrenByParent = new Map<string, Array<{ order: number; entity: SceneEntity }>>();
  for (const source of entities) {
    const entity = byGuid.get(source.guid)!;
    if (!source.parentGuid || !byGuid.has(source.parentGuid)) {
      roots.push({ order: source.siblingOrder, entity });
      continue;
    }
    entity.parentId = byGuid.get(source.parentGuid)?.id;
    const siblings = childrenByParent.get(source.parentGuid) ?? [];
    siblings.push({ order: source.siblingOrder, entity });
    childrenByParent.set(source.parentGuid, siblings);
  }
  for (const [parentGuid, entries] of childrenByParent) {
    const parent = byGuid.get(parentGuid);
    if (parent) parent.children = entries.sort((a, b) => a.order - b.order).map((entry) => entry.entity);
  }
  return roots.sort((a, b) => a.order - b.order).map((entry) => entry.entity);
};

type HostEventLike = {
  type: string;
  entity?: HostEntityId;
};

export type HostEventRefreshAction = 'none' | 'selection' | 'selected' | 'hierarchy' | 'all';

const validHostEntity = (entity: HostEntityId | undefined): entity is HostEntityId =>
  Boolean(entity && entity.index !== 0xffffffff);

export const classifyHostEventRefresh = (event: HostEventLike, selectedEntityId: string): HostEventRefreshAction => {
  if (event.type === 'entity.selected') {
    const nextSelection = validHostEntity(event.entity) ? hostEntityKey(event.entity) : '';
    return nextSelection === selectedEntityId ? 'none' : 'all';
  }
  if (event.type === 'component.changed') {
    if (!validHostEntity(event.entity)) return 'none';
    return hostEntityKey(event.entity) === selectedEntityId ? 'selected' : 'hierarchy';
  }
  if (event.type === 'terrain.strokeCommitted') {
    if (!validHostEntity(event.entity)) return 'none';
    return hostEntityKey(event.entity) === selectedEntityId ? 'selected' : 'hierarchy';
  }
  if (
    event.type === 'scene.changed' ||
    event.type === 'entity.created' ||
    event.type === 'entity.deleted' ||
    event.type === 'project.opened' ||
    event.type === 'project.moduleReloaded' ||
    event.type === 'project.closed' ||
    event.type === 'asset.changed'
  )
    return 'all';
  return 'none';
};

const parseHostEntityId = (id: string): HostEntityId | null => {
  const [index, generation] = id.split(':').map((part) => Number.parseInt(part, 10));
  if (!Number.isInteger(index) || !Number.isInteger(generation)) {
    return null;
  }
  return { index, generation };
};

const terrainToolStateFromSnapshot = (snapshot: InspectorEntitySnapshot): TerrainToolState | null => {
  if (!snapshot.terrain) return null;
  return {
    entity: snapshot.entity,
    active: true,
    hoverVisible: false,
    tool: snapshot.terrain.brushTool,
    radius: snapshot.terrain.brushRadius,
    strength: snapshot.terrain.brushStrength,
    falloff: snapshot.terrain.brushFalloff,
    activeLayer: snapshot.terrain.activeLayer,
  };
};

export function Workbench({ onProjectClosed }: { onProjectClosed?: () => void } = {}) {
  const { layout, setLayout, resetLayout } = useWorkbenchLayout();
  const [startupState, setStartupState] = useState<StartupState | null>(null);
  const [project, setProject] = useState<ProjectSnapshot | null>(null);
  const [hostConsoleEvents, setHostConsoleEvents] = useState<ConsoleEvent[]>([]);
  const [consoleLocked, setConsoleLocked] = useState(true);
  const [clearedConsoleIds, setClearedConsoleIds] = useState<ReadonlySet<string>>(new Set());
  const [aiGatewayStatus, setAiGatewayStatus] = useState<ArcAiGatewayStatus | null>(null);
  const [selectedEntityId, setSelectedEntityId] = useState('');
  const [selectedEntityIds, setSelectedEntityIds] = useState<ReadonlySet<string>>(new Set());
  const selectedEntityIdRef = useRef(selectedEntityId);
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(null);
  const [assetCache, setAssetCache] = useState<HostProjectAssetsSnapshot | null>(null);
  const [selectedSnapshot, setSelectedSnapshot] = useState<InspectorEntitySnapshot | null>(null);
  const [runtimeScene, setRuntimeScene] = useState<SceneEntity[]>([]);
  const [runtimeSelectedSnapshot, setRuntimeSelectedSnapshot] = useState<InspectorEntitySnapshot | null>(null);
  const [runtimeInspectionLoading, setRuntimeInspectionLoading] = useState(false);
  const runtimeInspectionRevision = useRef(0);
  const [projectComponentSchemas, setProjectComponentSchemas] = useState<HostProjectComponentSchema[]>([]);
  const [buildSnapshot, setBuildSnapshot] = useState<ArcBuildSnapshot | null>(null);
  const [cookSnapshot, setCookSnapshot] = useState<WorkflowExecutionSnapshot | null>(null);
  const [buildDialogAction, setBuildDialogAction] = useState<BuildDialogAction | null>(null);
  useEffect(() => {
    let active = true;
    let eventReceived = false;
    const unsubscribe = window.arc?.build?.onWorkflowState?.((value) => {
      eventReceived = true;
      setCookSnapshot(value);
    });
    void window.arc?.build
      ?.workflowSnapshot?.()
      .then((value) => {
        if (active && !eventReceived) setCookSnapshot(value);
      })
      .catch(() => {});
    return () => {
      active = false;
      unsubscribe?.();
    };
  }, []);
  const [selectedSnapshotLoading, setSelectedSnapshotLoading] = useState(false);
  const selectedSnapshotRevision = useRef(0);
  const hostEventRefreshTimer = useRef<number | null>(null);
  const hostEventRefreshMode = useRef<'none' | 'selected' | 'hierarchy' | 'all'>('none');
  const [worldEnvironment, setWorldEnvironment] = useState<HostWorldEnvironment | null>(null);
  const [documentState, setDocumentState] = useState<SceneDocumentState>({
    sceneGuid: '',
    sceneName: 'Untitled',
    activeScenePath: '',
    dirty: true,
    canUndo: false,
    canRedo: false,
    undoLabel: '',
    redoLabel: '',
  });
  const [workspaceDocuments, setWorkspaceDocuments] = useState<WorkspaceDocumentsSnapshot>({
    activeDocument: '',
    documents: [],
  });
  const {
    documents: editorDocuments,
    activeDocumentId,
    activeDocument,
    syncSingletonDocument,
    activateDocument,
    closeDocument,
  } = useEditorDocuments();
  const {
    tabs: workspaceTabs,
    activeTabId,
    activeView,
    activateTab,
  } = useWorkspaceTabs(editorDocuments, activeDocumentId);
  useEffect(() => {
    resetWorkspaceViews();
  }, [project?.root]);
  const [activeTool, setActiveTool] = useState<'select' | 'translate' | 'rotate' | 'scale' | 'terrain'>('translate');
  const [terrainToolState, setTerrainToolState] = useState<TerrainToolState | null>(null);
  const [coordinateSpace, setCoordinateSpace] = useState<'world' | 'local'>('world');
  const [snapping, setSnapping] = useState(false);
  const [translationSnap, setTranslationSnap] = useState(0.25);
  const [rotationSnap, setRotationSnap] = useState(15);
  const [scaleSnap, setScaleSnap] = useState(0.1);
  const [lastCommand, setLastCommand] = useState('Workbench ready');
  const [viewportGridVisible, setViewportGridVisible] = useState(false);
  const [viewportFocused, setViewportFocused] = useState(false);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [createTerrainOpen, setCreateTerrainOpen] = useState(false);
  const [requestedWorkspaceLayout, setRequestedWorkspaceLayout] = useState<WorkspaceLayoutName | 'Reset' | null>(null);
  const [requestedWorkspacePanel, setRequestedWorkspacePanel] = useState<WorkbenchPanelId | null>(null);
  const keybindings = useRef(new KeybindingService());
  const [profilerSamples, setProfilerSamples] = useState<ProfilerSnapshot[]>([]);
  const [runtimeState, setRuntimeState] = useState<HostRuntimeSnapshot>({
    state: 'stopped',
    tickId: 0,
    revision: 0,
    discardedTicks: 0,
    timeScale: 1,
    interpolationAlpha: 0,
    worldCount: 0,
    error: '',
  });
  const runtimeRevision = useRef(0);
  const runtimeWorldActive = runtimeState.state !== 'stopped';
  const [externalPlay, setExternalPlay] = useState<WindowsLivePlaySnapshot>({
    state: 'stopped',
    sessionId: null,
    instanceId: null,
    pid: null,
    lastReceivedSequence: 0,
    error: null,
  });
  const [externalRuntimeMode, setExternalRuntimeMode] = useState(false);
  const externalInspection = useLivePlayRuntimeInspection(externalPlay);
  const externalDiagnostics = useLivePlayDiagnostics(externalPlay);
  const externalRuntimeVisible = externalRuntimeMode && !runtimeWorldActive && externalPlay.state !== 'stopped';
  useEffect(() => {
    if (!window.arc?.livePlay) return;
    let alive = true;
    const unsub = window.arc.livePlay.onState((snapshot) => {
      if (alive) setExternalPlay(snapshot);
    });
    void window.arc.livePlay
      .snapshot()
      .then((snapshot) => {
        if (alive && snapshot) setExternalPlay(snapshot);
      })
      .catch(() => {});
    return () => {
      alive = false;
      unsub();
    };
  }, []);

  useEffect(() => {
    const workspaceDocument =
      workspaceDocuments.documents.find((entry) => entry.guid === workspaceDocuments.activeDocument) ??
      workspaceDocuments.documents[0] ??
      null;
    const levelDocument: EditorDocument | null = workspaceDocument
      ? {
          id: `level:${workspaceDocument.guid || workspaceDocument.path || 'active'}`,
          kind: 'level',
          title: workspaceDocument.name || 'Untitled',
          path: workspaceDocument.path,
          dirty: workspaceDocument.dirty,
          readOnly: workspaceDocument.readOnly,
          recovered: workspaceDocument.recovered,
        }
      : null;
    syncSingletonDocument('level', levelDocument);
  }, [syncSingletonDocument, workspaceDocuments]);

  const acceptRuntimeSnapshot = useCallback((value: unknown) => {
    if (!value || typeof value !== 'object') return;
    const candidate = value as Partial<HostRuntimeSnapshot>;
    if (
      candidate.state !== 'stopped' &&
      candidate.state !== 'running' &&
      candidate.state !== 'paused' &&
      candidate.state !== 'faulted'
    )
      return;
    const revision = Number(candidate.revision ?? 0);
    if (!Number.isFinite(revision) || revision < runtimeRevision.current) return;
    runtimeRevision.current = revision;
    setRuntimeState({
      state: candidate.state,
      tickId: Number(candidate.tickId ?? 0),
      revision,
      discardedTicks: Number(candidate.discardedTicks ?? 0),
      timeScale: Number(candidate.timeScale ?? 1),
      interpolationAlpha: Number(candidate.interpolationAlpha ?? 0),
      worldCount: Number(candidate.worldCount ?? 0),
      error: String(candidate.error ?? ''),
    });
  }, []);

  const loadAssetThumbnail = useCallback(
    async (path: string): Promise<string | null> => {
      if (!startupState?.engineHostConnected || !window.arc?.host) return null;
      const response = (await window.arc.host.query('asset.thumbnail', {
        path,
        maxSize: 128,
      })) as HostResponse<HostAssetThumbnailSnapshot>;
      return response.succeeded && response.payload?.dataUrl ? response.payload.dataUrl : null;
    },
    [startupState?.engineHostConnected],
  );

  const refreshTerrainToolState = useCallback(async () => {
    if (!window.arc?.host) return;
    const response = (await window.arc.host.query('terrain.toolState')) as HostResponse<TerrainToolState>;
    if (
      response.succeeded &&
      response.payload &&
      hostEntityKey(response.payload.entity) === selectedEntityIdRef.current
    )
      setTerrainToolState(response.payload);
  }, []);

  useEffect(() => {
    if (!activityRegistry.some((activity) => activity.id === layout.activeActivity)) {
      setLayout((current) => ({
        ...current,
        activeActivity: 'scene',
        leftVisible: true,
      }));
    }
  }, [layout.activeActivity, setLayout]);

  useEffect(() => {
    return window.arc?.host?.onLog?.((event) => {
      const entry: ConsoleEvent = {
        id: `host-log-${Date.now()}-${Math.random().toString(36).slice(2)}`,
        level: event.level,
        source: event.source,
        message: event.message,
        timestamp: event.timestamp || timestamp(),
      };
      setHostConsoleEvents((current) => [...current, entry].slice(-1000));
    });
  }, []);

  useEffect(() => {
    if (!window.arc?.aiGateway) return;
    void window.arc.aiGateway.status().then(setAiGatewayStatus);
    return window.arc.aiGateway.onStatus(setAiGatewayStatus);
  }, []);

  useEffect(() => {
    if (!window.arc?.build) return;
    void window.arc.build.snapshot().then(setBuildSnapshot);
    return window.arc.build.onState(setBuildSnapshot);
  }, []);

  useEffect(
    () =>
      window.arc?.host?.onEvent?.((event) => {
        if (event.type === 'profiler.snapshot' && event.payload && typeof event.payload === 'object') {
          const sample = event.payload as ProfilerSnapshot;
          setProfilerSamples((current) => [...current, sample].slice(-3000));
          return;
        }
        if (
          (event.type === 'runtime.stateChanged' ||
            event.type === 'runtime.tickCompleted' ||
            event.type === 'runtime.fault') &&
          event.payload
        ) {
          acceptRuntimeSnapshot(event.payload);
          setLastCommand(event.message || event.type);
          return;
        }
        if (event.type === 'terrain.toolChanged' && event.payload) {
          const next = event.payload as TerrainToolState;
          if (hostEntityKey(next.entity) === selectedEntityIdRef.current) setTerrainToolState(next);
          setLastCommand(event.message || event.type);
          return;
        }
        setLastCommand(event.message || event.type);
        if (event.payload && typeof event.payload === 'object' && 'tool' in event.payload) {
          const payload = event.payload as {
            tool?: unknown;
            coordinateSpace?: unknown;
            snapping?: unknown;
            translationSnap?: unknown;
            rotationSnapDegrees?: unknown;
            scaleSnap?: unknown;
          };
          const tool = String(payload.tool);
          if (tool === 'select' || tool === 'translate' || tool === 'rotate' || tool === 'scale' || tool === 'terrain')
            setActiveTool(tool);
          if (payload.coordinateSpace === 'world' || payload.coordinateSpace === 'local')
            setCoordinateSpace(payload.coordinateSpace);
          if (typeof payload.snapping === 'boolean') setSnapping(payload.snapping);
          if (typeof payload.translationSnap === 'number') setTranslationSnap(payload.translationSnap);
          if (typeof payload.rotationSnapDegrees === 'number') setRotationSnap(payload.rotationSnapDegrees);
          if (typeof payload.scaleSnap === 'number') setScaleSnap(payload.scaleSnap);
        }

        const action = classifyHostEventRefresh(event, selectedEntityIdRef.current);
        if (action === 'none') return;
        if (action === 'selection') {
          const nextSelection = validHostEntity(event.entity) ? hostEntityKey(event.entity) : '';
          selectedEntityIdRef.current = nextSelection;
          setSelectedEntityId(nextSelection);
          if (!nextSelection) {
            ++selectedSnapshotRevision.current;
            setSelectedSnapshot(null);
            return;
          }
          if (hostEventRefreshMode.current === 'hierarchy') hostEventRefreshMode.current = 'all';
          else if (hostEventRefreshMode.current !== 'all') hostEventRefreshMode.current = 'selected';
        } else if (action === 'all') {
          hostEventRefreshMode.current = 'all';
        } else if (action === 'hierarchy' && hostEventRefreshMode.current !== 'all') {
          hostEventRefreshMode.current = 'hierarchy';
        } else if (action === 'selected' && hostEventRefreshMode.current === 'none') {
          hostEventRefreshMode.current = 'selected';
        }

        if (hostEventRefreshTimer.current !== null) return;
        hostEventRefreshTimer.current = window.setTimeout(() => {
          hostEventRefreshTimer.current = null;
          const mode = hostEventRefreshMode.current;
          hostEventRefreshMode.current = 'none';
          if (mode === 'all') void refreshProjectFromHost();
          else if (mode === 'hierarchy') void refreshProjectFromHost(undefined, false);
          else if (mode === 'selected' && selectedEntityIdRef.current)
            void refreshSelectedEntity(selectedEntityIdRef.current, true);
        }, 24);
      }),
    // The host event subscription intentionally reads the latest refresh functions through render scope.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [acceptRuntimeSnapshot],
  );

  useEffect(() => {
    if (activeTool !== 'terrain') return;
    if (selectedSnapshot && !selectedSnapshot.terrain) {
      setActiveTool('select');
      if (startupState?.engineHostConnected)
        void window.arc.host.command('viewport.setTool', {
          tool: 'select',
          coordinateSpace,
          snapping,
          translationSnap,
          rotationSnapDegrees: rotationSnap,
          scaleSnap,
        });
      return;
    }
    if (selectedSnapshot?.terrain) void refreshTerrainToolState();
  }, [
    activeTool,
    coordinateSpace,
    refreshTerrainToolState,
    rotationSnap,
    scaleSnap,
    selectedSnapshot,
    snapping,
    startupState?.engineHostConnected,
    translationSnap,
  ]);

  const commandContext: CommandContext = {
    editorFocused: true,
    viewportFocused,
    textInputFocused: false,
    modalOpen: commandPaletteOpen || settingsOpen || createTerrainOpen,
    playing: runtimeWorldActive,
    hasSelection: Boolean(selectedEntityId && selectedEntityId !== worldSelectionId),
    canUndo: !runtimeWorldActive && documentState.canUndo,
    canRedo: !runtimeWorldActive && documentState.canRedo,
    projectOpen: Boolean(project),
  };

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const textInputFocused = Boolean(target?.matches('input, textarea, select, [contenteditable="true"]'));
      if (textInputFocused && !(event.ctrlKey && event.key.toLocaleLowerCase() === 'k')) return;
      const match = keybindings.current.match(event, { ...commandContext, textInputFocused });
      if (!match) return;
      event.preventDefault();
      if (!match.chordPending) void runCommand(match.command);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  const refreshSelectedEntity = async (
    entityId = selectedEntityId,
    connected = startupState?.engineHostConnected ?? false,
  ) => {
    const requestRevision = ++selectedSnapshotRevision.current;
    if (!connected || !window.arc?.host) {
      if (requestRevision === selectedSnapshotRevision.current) setSelectedSnapshot(null);
      return;
    }
    const replacingSelection = !selectedSnapshot || hostEntityKey(selectedSnapshot.entity) !== entityId;
    if (replacingSelection) setSelectedSnapshotLoading(true);
    try {
      const response = (await window.arc.host.query('entity.selected')) as HostResponse<unknown>;
      if (requestRevision !== selectedSnapshotRevision.current) return;
      if (!response.succeeded || !response.payload) {
        if (replacingSelection) setSelectedSnapshot(null);
        setLastCommand(response.error || 'Could not read selected entity');
        return;
      }
      let next = parseSelectedEntitySnapshot(response.payload);
      if ((next.selectionCount ?? 1) > 1 && next.selectedGuids?.length) {
        const responses = await Promise.all(
          next.selectedGuids.map(
            (guid) => window.arc.host.query('gateway.entity', { guid }) as Promise<HostResponse<unknown>>,
          ),
        );
        if (requestRevision !== selectedSnapshotRevision.current) return;
        const snapshots = responses
          .filter((entry) => entry.succeeded && entry.payload)
          .map((entry) => parseSelectedEntitySnapshot(entry.payload));
        if (snapshots.length !== next.selectedGuids.length)
          throw new Error('Selection changed while the aggregate Inspector snapshot was being built');
        const primary = snapshots.find((entry) => hostEntityKey(entry.entity) === entityId) ?? next;
        next = aggregateInspectorSnapshots(primary, snapshots);
      }
      setSelectedSnapshot(next);
    } catch (error) {
      if (requestRevision !== selectedSnapshotRevision.current) return;
      if (replacingSelection) setSelectedSnapshot(null);
      setLastCommand(error instanceof Error ? error.message : String(error));
    } finally {
      if (requestRevision === selectedSnapshotRevision.current) {
        setSelectedSnapshotLoading(false);
      }
    }
  };

  const refreshWorldEnvironment = async (entityId: string) => {
    const entity = parseHostEntityId(entityId);
    if (!entity || !window.arc?.host) {
      setWorldEnvironment(null);
      return;
    }
    try {
      const response = (await window.arc.host.query('environment.state', {
        entity,
      })) as HostResponse<HostWorldEnvironment>;
      setWorldEnvironment(response.succeeded && response.payload ? response.payload : null);
    } catch {
      setWorldEnvironment(null);
    }
  };

  const runCommand = async (command: CommandId) => {
    const registration = commandRegistry[command];
    if (registration.enabled && !registration.enabled(commandContext)) {
      setLastCommand(registration.disabledReason?.(commandContext) ?? `${registration.label} is unavailable`);
      return;
    }

    if (runtimeWorldActive && playWorldBlockedCommands.has(command)) {
      setLastCommand(`${registration.label} is unavailable while inspecting the Play World`);
      return;
    }

    // Standalone Play owns a separate Development process and must never
    // resume the in-editor Play World or save modified authoring documents.
    if (targetPlatform === 'windows' && selectedPlayTarget === STANDALONE_TARGET_ID && command === 'scene.play') {
      try {
        await window.arc.livePlay.start();
        setLastCommand('Connected to Windows standalone Development runtime');
      } catch (error) {
        setLastCommand(error instanceof Error ? error.message : String(error));
      }
      return;
    }
    if (command === 'scene.stop' && externalPlay.state !== 'stopped') {
      try {
        await window.arc.livePlay.stop();
      } catch (error) {
        setLastCommand(error instanceof Error ? error.message : String(error));
      }
      return;
    }
    // Remote Android and unsupported targets must not fall through to PIE.
    if (
      command === 'scene.play' &&
      runtimeState.state === 'stopped' &&
      (targetPlatform !== detectHostTargetPlatform() || selectedPlayTarget !== EDITOR_VIEWPORT_TARGET_ID)
    ) {
      setLastCommand('This Play destination is not available yet.');
      return;
    }

    if (command === 'view.commandPalette') {
      setCommandPaletteOpen(true);
      return;
    }
    if (command === 'settings.open') {
      setCommandPaletteOpen(false);
      setSettingsOpen(true);
      setLayout((current) => ({ ...current, activityExpanded: false }));
      return;
    }
    if (command === 'layout.reset') {
      resetLayout();
      setRequestedWorkspaceLayout('Reset');
      setLastCommand('Layout reset');
      return;
    }

    if (command === 'layout.levelDesign' || command === 'layout.materials' || command === 'layout.profiling') {
      const name: WorkspaceLayoutName =
        command === 'layout.materials' ? 'Materials' : command === 'layout.profiling' ? 'Profiling' : 'Level Design';
      setRequestedWorkspaceLayout(name);
      setLastCommand(`Switched to ${name} layout`);
      return;
    }

    if (command === 'project.close') {
      try {
        const result = await window.arc.projects.close();
        if (!result.succeeded) {
          setLastCommand(result.error || 'Project close cancelled');
          return;
        }
        onProjectClosed?.();
      } catch (error) {
        setLastCommand(error instanceof Error ? error.message : String(error));
      }
      return;
    }

    if (command === 'file.open' || command === 'file.importScene') {
      const append = command === 'file.importScene';
      try {
        const result = await window.arc?.dialog?.openScene?.({ append });
        if (!result || result.canceled) {
          setLastCommand(append ? 'Scene import canceled' : 'Open scene canceled');
          return;
        }

        const response = result.response as HostResponse<{ entityCount?: number }> | undefined;
        if (!response?.succeeded) {
          setLastCommand(response?.error || 'Scene import failed');
          return;
        }

        await refreshProjectFromHost(result.filePath);
        const count = response.payload?.entityCount ?? 0;
        setLastCommand(
          `${append ? 'Imported' : 'Opened'} ${assetNameFromPath(result.filePath ?? 'scene')} (${count} entities)`,
        );
      } catch (error) {
        setLastCommand(error instanceof Error ? error.message : String(error));
      }
      return;
    }

    if (startupState?.engineHostConnected && window.arc?.host) {
      try {
        let response: HostResponse | undefined;
        if (command === 'file.new') {
          response = (await window.arc.host.command('scene.new', { name: 'Untitled' })) as HostResponse;
        } else if (command === 'file.save' || command === 'assets.saveAll') {
          if (!documentState.activeScenePath) {
            const result = await window.arc.dialog.saveScene();
            if (result.canceled) return setLastCommand('Save canceled');
            response = result.response as HostResponse;
          } else {
            response = (await window.arc.host.command('scene.save')) as HostResponse;
          }
        } else if (command === 'file.saveAs') {
          const result = await window.arc.dialog.saveScene();
          if (result.canceled) return setLastCommand('Save canceled');
          response = result.response as HostResponse;
        } else if (command === 'edit.undo') {
          response = (await window.arc.host.command('history.undo')) as HostResponse;
        } else if (command === 'edit.redo') {
          response = (await window.arc.host.command('history.redo')) as HostResponse;
        } else if (
          command === 'entity.createOcean' ||
          command === 'entity.createLake' ||
          command === 'entity.createRiver'
        ) {
          const kind = command === 'entity.createLake' ? 'lake' : command === 'entity.createRiver' ? 'river' : 'ocean';
          response = (await window.arc.host.command('entity.create', {
            kind,
            ...(selectedSnapshot ? { parent: selectedSnapshot.entity } : {}),
          })) as HostResponse;
        } else if (command === 'entity.duplicate' && selectedSnapshot) {
          response = (await window.arc.host.command('entity.duplicate', {
            entity: selectedSnapshot.entity,
          })) as HostResponse;
        } else if (command === 'entity.delete' && selectedSnapshot) {
          response = (await window.arc.host.command('entity.delete', {
            entity: selectedSnapshot.entity,
          })) as HostResponse;
        } else if (command === 'scene.play') {
          if (runtimeState.state === 'stopped') {
            const prepared = (await window.arc.host.command('runtime.prepareFlowSources')) as HostResponse;
            if (!prepared.succeeded) {
              setLastCommand(prepared.error || 'Could not prepare Flow sources for Play');
              return;
            }
            for (const document of editorDocuments) {
              if (document.kind !== 'flow') continue;
              if (!(await loadFlowDocument(document))) {
                setLastCommand(`Could not load ${document.title} for Play`);
                return;
              }
              const source = flowDocumentPlaySource(document);
              if (!source) continue;
              const staged = (await window.arc.host.command('runtime.stageFlowSource', source)) as HostResponse;
              if (!staged.succeeded) {
                await window.arc.host.command('runtime.prepareFlowSources');
                setLastCommand(staged.error || `Could not stage ${document.title} for Play`);
                return;
              }
            }
          }
          response = (await window.arc.host.command('runtime.resume')) as HostResponse<HostRuntimeSnapshot>;
        } else if (command === 'scene.pause') {
          response = (await window.arc.host.command('runtime.pause')) as HostResponse<HostRuntimeSnapshot>;
        } else if (command === 'scene.stop') {
          response = (await window.arc.host.command('runtime.stop')) as HostResponse<HostRuntimeSnapshot>;
        } else if (command === 'scene.step') {
          response = (await window.arc.host.command('runtime.step', { ticks: 1 })) as HostResponse<HostRuntimeSnapshot>;
        } else if (command.startsWith('viewport.')) {
          if (command === 'viewport.snapToFloor' && selectedSnapshot) {
            response = (await window.arc.host.command('entity.snapToFloor', {
              entity: selectedSnapshot.entity,
            })) as HostResponse;
          } else if (command === 'viewport.frameSelected') {
            await window.arc.viewport.cameraInput({ focusSelected: true });
            return setLastCommand('Framed selected entity');
          }
          const tool = command.slice('viewport.'.length) as typeof activeTool;
          if (
            tool === 'select' ||
            tool === 'translate' ||
            tool === 'rotate' ||
            tool === 'scale' ||
            tool === 'terrain'
          ) {
            response = (await window.arc.host.command('viewport.setTool', {
              tool,
              coordinateSpace,
              snapping,
              translationSnap,
              rotationSnapDegrees: rotationSnap,
              scaleSnap,
            })) as HostResponse;
            if (response?.succeeded) setActiveTool(tool);
          }
        }
        if (response) {
          if (command.startsWith('scene.') && response.succeeded) {
            acceptRuntimeSnapshot(response.payload);
            if (command !== 'scene.stop') void refreshRuntimeInspection();
          }
          setLastCommand(response.succeeded ? `${command} completed` : response.error || `${command} failed`);
          const responsePath =
            response.payload && typeof response.payload === 'object' && 'path' in response.payload
              ? String((response.payload as { path?: unknown }).path ?? '')
              : undefined;
          const refreshesScene =
            command === 'file.new' ||
            command === 'file.save' ||
            command === 'file.saveAs' ||
            command === 'edit.undo' ||
            command === 'edit.redo' ||
            command === 'entity.createOcean' ||
            command === 'entity.createLake' ||
            command === 'entity.createRiver' ||
            command === 'entity.duplicate' ||
            command === 'entity.delete' ||
            command === 'viewport.snapToFloor';
          if (response.succeeded && refreshesScene) await refreshProjectFromHost(responsePath);
          if (response.succeeded && command === 'viewport.terrain')
            setLayout((current) => ({ ...current, leftVisible: true }));
          return;
        }
      } catch (error) {
        setLastCommand(error instanceof Error ? error.message : String(error));
        return;
      }
    }

    setLastCommand(
      startupState?.engineHostConnected
        ? `${command} is not implemented by the native host`
        : 'Native editor host is unavailable',
    );
  };

  const refreshProjectFromHost = async (activeScene?: string, refreshSelection = true) => {
    if (!window.arc?.host) {
      return;
    }

    const [sceneResponse, assetsResponse, documentsResponse, schemasResponse] = await Promise.all([
      window.arc.host.query('scene.hierarchy') as Promise<HostResponse<HostSceneSnapshot>>,
      window.arc.host.query('project.assets') as Promise<HostResponse<HostProjectAssetsSnapshot>>,
      window.arc.host.query('workspace.documents') as Promise<HostResponse<WorkspaceDocumentsSnapshot>>,
      window.arc.host.query('gateway.componentSchemas') as Promise<
        HostResponse<{ components: HostProjectComponentSchema[] }>
      >,
    ]);

    if (!sceneResponse.succeeded || !sceneResponse.payload) {
      return;
    }

    const scenePayload = sceneResponse.payload;
    const hostEntities = scenePayload.entities.filter((entity) => !isEditorOnlyHostEntity(entity));
    const scene = buildSceneTree(hostEntities);
    const { entities: _entities, ...nextDocumentState } = scenePayload;
    void _entities;
    setDocumentState(nextDocumentState);
    if (documentsResponse.succeeded && documentsResponse.payload) setWorkspaceDocuments(documentsResponse.payload);
    if (schemasResponse.succeeded && schemasResponse.payload)
      setProjectComponentSchemas(schemasResponse.payload.components.filter((component) => component.projectComponent));

    const hostAssets = assetsResponse.succeeded && assetsResponse.payload ? assetsResponse.payload : null;
    setAssetCache(hostAssets);
    const assets =
      hostAssets?.assets.map((asset): AssetItem => ({
        id: asset.guid || asset.path,
        name: asset.title?.trim() || assetNameFromPath(asset.path),
        title: asset.title || undefined,
        description: asset.description || undefined,
        path: asset.path,
        sourcePath: asset.sourcePath || asset.path,
        scope: asset.scope,
        readOnly: asset.readOnly,
        kind: assetKindFromHost(asset.kind),
        status: assetPresentationStatus(asset),
        guid: asset.guid,
        typeId: asset.typeId,
        importerId: asset.importerId,
        residency: asset.residency,
        generation: asset.generation,
        diagnostic: asset.diagnostic,
        dependencies: asset.dependencies,
        reverseDependencies: asset.reverseDependencies,
        width: asset.width,
        height: asset.height,
        textureFormat: asset.textureFormat,
        mipLevels: asset.mipCount,
        tileCount: asset.tileCount,
        streamingMode: asset.streamingMode,
        settingsVersion: asset.settingsVersion,
        artifactSize: asset.artifactSize,
        streamingEligibilityError: asset.streamingEligibilityError,
        hasLastGood: asset.hasLastGood,
      })) ??
      project?.assets ??
      [];

    const selected = hostEntities.find((entity) => entity.selected);
    setSelectedEntityIds(
      new Set(hostEntities.filter((entity) => entity.selected).map((entity) => hostEntityKey(entity.entity))),
    );
    if (selected && refreshSelection) {
      const selectedKey = hostEntityKey(selected.entity);
      selectedEntityIdRef.current = selectedKey;
      setSelectedEntityId(selectedKey);
      await refreshSelectedEntity(selectedKey, true);
    } else if (refreshSelection) {
      selectedEntityIdRef.current = '';
      setSelectedEntityId('');
      setSelectedEntityIds(new Set());
      ++selectedSnapshotRevision.current;
      setSelectedSnapshot(null);
    }
    const environmentEntity = hostEntities.find((entity) => entity.kind === 'environment');
    if (environmentEntity) await refreshWorldEnvironment(hostEntityKey(environmentEntity.entity));
    if (activeScene) {
      setSelectedAssetId(activeScene);
    }

    setProject((current) => ({
      ...(current ?? {
        name: hostAssets?.projectName || 'Project',
        root: hostAssets?.projectRoot || '',
        assetRoot: hostAssets?.assetRoot || '',
        activeScene: activeScene ?? '',
        scene: [],
        assets: [],
        console: [],
        renderStats: {
          fps: 0,
          frameTimeMs: 0,
          drawCalls: 0,
          triangles: 0,
          visibleEntities: 0,
          lights: 0,
          gpuMemoryMb: 0,
        },
      }),
      name: hostAssets?.projectName || current?.name || 'Project',
      root: hostAssets?.projectRoot || current?.root || '',
      assetRoot: hostAssets?.assetRoot || current?.assetRoot || '',
      activeScene: activeScene ?? scenePayload.activeScenePath ?? current?.activeScene ?? '',
      scene,
      assets,
      console: current?.console ?? [],
    }));
  };

  const refreshRuntimeInspection = useCallback(
    async (entityId = selectedEntityIdRef.current) => {
      if (!startupState?.engineHostConnected || !window.arc?.host) return;
      const requestRevision = ++runtimeInspectionRevision.current;
      const entity = entityId === worldSelectionId ? null : parseHostEntityId(entityId);
      if (entity) setRuntimeInspectionLoading(true);
      try {
        const [hierarchyResponse, entityResponse] = await Promise.all([
          window.arc.host.query('runtime.hierarchy') as Promise<HostResponse<HostSceneSnapshot>>,
          entity
            ? (window.arc.host.query('runtime.entity', { entity }) as Promise<HostResponse<unknown>>)
            : Promise.resolve(null),
        ]);
        if (requestRevision !== runtimeInspectionRevision.current) return;
        if (hierarchyResponse.succeeded && hierarchyResponse.payload) {
          setRuntimeScene(
            buildSceneTree(hierarchyResponse.payload.entities.filter((entry) => !isEditorOnlyHostEntity(entry))),
          );
        }
        if (!entity) {
          setRuntimeSelectedSnapshot(null);
        } else if (entityResponse?.succeeded && entityResponse.payload) {
          setRuntimeSelectedSnapshot(parseSelectedEntitySnapshot(entityResponse.payload));
        } else {
          setRuntimeSelectedSnapshot(null);
        }
      } catch (error) {
        if (requestRevision !== runtimeInspectionRevision.current) return;
        setLastCommand(error instanceof Error ? error.message : String(error));
      } finally {
        if (requestRevision === runtimeInspectionRevision.current) setRuntimeInspectionLoading(false);
      }
    },
    [startupState?.engineHostConnected],
  );

  const previousRuntimeState = useRef<EditorRuntimeState>('stopped');
  useEffect(() => {
    const previous = previousRuntimeState.current;
    previousRuntimeState.current = runtimeState.state;
    if (runtimeState.state === 'stopped') {
      ++runtimeInspectionRevision.current;
      setRuntimeScene([]);
      setRuntimeSelectedSnapshot(null);
      setRuntimeInspectionLoading(false);
      if (previous !== 'stopped') void refreshProjectFromHost();
      return;
    }

    if (runtimeState.state === 'running') return startRuntimeInspectionPolling(refreshRuntimeInspection);
    void refreshRuntimeInspection();
    // Runtime transitions are authoritative. The authoring refresh intentionally runs only when a session stops.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshRuntimeInspection, runtimeState.state]);

  const reconnectHost = async () => {
    setLastCommand('Reconnecting native editor host...');
    try {
      const state = await window.arc.host.reconnect();
      setStartupState(state);
      if (!state.engineHostConnected) {
        setProject(null);
        setLastCommand(state.hostError || 'Native editor host is unavailable');
        return;
      }
      const runtimeResponse = (await window.arc.host.query('runtime.state')) as HostResponse<HostRuntimeSnapshot>;
      if (runtimeResponse.succeeded) acceptRuntimeSnapshot(runtimeResponse.payload);
      await refreshProjectFromHost();
      setLastCommand('Native editor host reconnected');
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setStartupState({ ...fallbackStartupState, hostError: message });
      setProject(null);
      setLastCommand(message);
    }
  };

  useEffect(() => {
    const startup = window.arc?.getStartupState?.() ?? Promise.resolve(fallbackStartupState);
    void startup
      .then(async (state) => {
        setStartupState(state);
        if (state.engineHostConnected) {
          const runtimeResponse = (await window.arc.host.query('runtime.state')) as HostResponse<HostRuntimeSnapshot>;
          if (runtimeResponse.succeeded) acceptRuntimeSnapshot(runtimeResponse.payload);
          await refreshProjectFromHost();
          return;
        }
        setProject(null);
        setLastCommand(state.hostError || 'Native editor host is unavailable');
      })
      .catch((error) => {
        setStartupState(fallbackStartupState);
        setProject(null);
        setLastCommand(error instanceof Error ? error.message : String(error));
      });
    // Startup owns the first authoritative refresh; later refreshes are event-driven.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [acceptRuntimeSnapshot]);

  const selectEntity = async (entityId: string, additive = false) => {
    if (entityId === worldSelectionId) {
      selectedEntityIdRef.current = worldSelectionId;
      setSelectedEntityId(worldSelectionId);
      setSelectedEntityIds(new Set());
      ++selectedSnapshotRevision.current;
      setSelectedSnapshot(null);
      setTerrainToolState(null);
      if (runtimeWorldActive) setRuntimeSelectedSnapshot(null);
      return;
    }
    if (!additive && entityId === selectedEntityIdRef.current && selectedEntityIds.size === 1) return;
    if (runtimeWorldActive) {
      selectedEntityIdRef.current = entityId;
      setSelectedEntityId(entityId);
      setSelectedEntityIds((current) => {
        if (!additive) return new Set([entityId]);
        const next = new Set(current);
        next.add(entityId);
        return next;
      });
      await refreshRuntimeInspection(entityId);
      return;
    }
    const hostEntity = parseHostEntityId(entityId);
    if (startupState?.engineHostConnected && hostEntity) {
      selectedEntityIdRef.current = entityId;
      setSelectedEntityId(entityId);
      await window.arc.host.command('entity.select', { entity: hostEntity, additive, toggle: additive });
      await refreshProjectFromHost(undefined, true);
    }
  };

  const mutateHierarchyEntity = async (type: string, payload: Record<string, unknown>) => {
    if (runtimeWorldActive) {
      setLastCommand('Play World inspection is read-only');
      return false;
    }
    if (!startupState?.engineHostConnected) return false;
    const response = (await window.arc.host.command(type, payload)) as HostResponse;
    setLastCommand(response.succeeded ? `${type} completed` : response.error || `${type} failed`);
    if (response.succeeded) await refreshProjectFromHost();
    return response.succeeded;
  };

  const renameHierarchyEntity = (entityId: string, name: string) => {
    const entity = parseHostEntityId(entityId);
    if (entity && name.trim()) void mutateHierarchyEntity('entity.rename', { entity, name: name.trim() });
  };

  const setHierarchyEntityActive = (entityId: string, active: boolean) => {
    const entity = parseHostEntityId(entityId);
    if (entity) void mutateHierarchyEntity('entity.setActive', { entity, active });
  };

  const createHierarchyEntity = (kind: BasicEntityKind) => {
    if (kind === 'terrain') {
      setCreateTerrainOpen(true);
      return;
    }
    const parent = selectedSnapshot?.entity;
    void mutateHierarchyEntity('entity.create', { kind, ...(parent ? { parent } : {}) });
  };

  const toggleViewportGrid = async () => {
    const visible = !viewportGridVisible;
    setViewportGridVisible(visible);
    try {
      const state = (await window.arc.host.query('viewport.state')) as HostResponse<{
        renderOptions?: Record<string, unknown>;
      }>;
      if (!state.succeeded || !state.payload?.renderOptions)
        throw new Error(state.error || 'Viewport state is unavailable');
      const response = (await window.arc.host.command('viewport.setRenderOptions', {
        ...state.payload.renderOptions,
        grid: visible,
      })) as HostResponse;
      if (!response.succeeded) throw new Error(response.error || 'Could not update viewport grid');
    } catch (error) {
      setViewportGridVisible(!visible);
      setLastCommand(error instanceof Error ? error.message : String(error));
    }
  };

  const createPrefabFromSelection = async () => {
    if (!selectedSnapshot || !window.arc?.dialog?.createPrefab) {
      setLastCommand('Select an entity before creating a prefab');
      return;
    }
    try {
      const result = await window.arc.dialog.createPrefab(selectedSnapshot.entity);
      if (result.canceled) return setLastCommand('Prefab creation canceled');
      const response = result.response as HostResponse | undefined;
      setLastCommand(response?.succeeded ? 'Prefab created' : response?.error || 'Prefab creation failed');
      if (response?.succeeded) await refreshProjectFromHost(undefined, true);
    } catch (error) {
      setLastCommand(error instanceof Error ? error.message : String(error));
    }
  };

  const instantiatePrefab = async (prefabPath?: string) => {
    if (!window.arc?.host) return;
    try {
      let response: HostResponse | undefined;
      if (prefabPath) {
        response = (await window.arc.host.command('prefab.instantiate', { path: prefabPath })) as HostResponse;
      } else if (window.arc.dialog?.instantiatePrefab) {
        const result = await window.arc.dialog.instantiatePrefab();
        if (result.canceled) return setLastCommand('Prefab instantiation canceled');
        response = result.response as HostResponse | undefined;
      }
      setLastCommand(response?.succeeded ? 'Prefab instantiated' : response?.error || 'Prefab instantiation failed');
      if (response?.succeeded) await refreshProjectFromHost(undefined, true);
    } catch (error) {
      setLastCommand(error instanceof Error ? error.message : String(error));
    }
  };

  const moveHierarchyEntity = (entityId: string, target: SceneEntity, mode: 'before' | 'inside' | 'after') => {
    const entity = parseHostEntityId(entityId);
    if (!entity || entityId === target.id) return;
    if (target.id === sceneRootId) {
      void mutateHierarchyEntity('entity.reparent', { entity, preserveWorld: true });
      return;
    }
    if (mode === 'inside') {
      const parent = parseHostEntityId(target.id);
      if (parent) void mutateHierarchyEntity('entity.reparent', { entity, parent, preserveWorld: true });
      return;
    }
    const allEntities = project ? flattenScene(project.scene) : [];
    const source = allEntities.find((value) => value.id === entityId);
    const siblings = target.parentId
      ? (allEntities.find((value) => value.id === target.parentId)?.children ?? [])
      : (project?.scene ?? []);
    const targetIndex = siblings.findIndex((value) => value.id === target.id);
    const beforeTarget = mode === 'before' ? target : siblings[targetIndex + 1];
    const beforeSibling = beforeTarget ? parseHostEntityId(beforeTarget.id) : null;
    if (source?.parentId === target.parentId) {
      void mutateHierarchyEntity('entity.reorder', { entity, ...(beforeSibling ? { beforeSibling } : {}) });
      return;
    }
    const parent = target.parentId ? parseHostEntityId(target.parentId) : null;
    void mutateHierarchyEntity('entity.reparent', {
      entity,
      ...(parent ? { parent } : {}),
      ...(beforeSibling ? { beforeSibling } : {}),
      preserveWorld: true,
    });
  };

  const updateWorldEnvironment = (next: HostWorldEnvironment) => {
    if (!startupState?.engineHostConnected) {
      setLastCommand('Native editor host is unavailable');
      return;
    }
    setWorldEnvironment(next);
    void window.arc.host
      .command('environment.update', { environment: next })
      .then((response) => {
        const result = response as HostResponse;
        setLastCommand(result.succeeded ? 'World environment updated' : result.error || 'Environment update failed');
      })
      .catch((error) => setLastCommand(error instanceof Error ? error.message : String(error)));
  };

  const applyWorldEnvironmentPreset = async (preset: string) => {
    if (!worldEnvironment || !startupState?.engineHostConnected) return;
    const response = (await window.arc.host.command('environment.applyPreset', {
      entity: worldEnvironment.entity,
      preset,
    })) as HostResponse;
    setLastCommand(response.succeeded ? `Applied ${preset} environment preset` : response.error || 'Preset failed');
    if (response.succeeded) await refreshWorldEnvironment(hostEntityKey(worldEnvironment.entity));
  };

  const applyWorldEnvironmentHdri = async (path: string, asset?: AssetPickerItem): Promise<boolean> => {
    if (!worldEnvironment) return false;
    if (!startupState?.engineHostConnected) {
      setLastCommand('Native editor host is unavailable');
      return false;
    }
    setWorldEnvironment({ ...worldEnvironment, hdriPath: path });
    const assetReference = asset ? hostAssetReference(asset) : null;
    const response = (await window.arc.host.command('environment.setHdri', {
      entity: worldEnvironment.entity,
      ...(assetReference ? { asset: assetReference } : { path }),
    })) as HostResponse;
    setLastCommand(response.succeeded ? 'Environment HDRI loaded' : response.error || 'HDRI load failed');
    await refreshWorldEnvironment(hostEntityKey(worldEnvironment.entity));
    return response.succeeded;
  };

  const selectActivity = (activityId: ActivityId) => {
    const activity = activityRegistry.find((entry) => entry.id === activityId);
    const panel = activity ? getPanel(activity.panelId) : null;

    setLayout((current) => ({
      ...current,
      activeActivity: activityId,
      leftVisible: true,
      bottomVisible: panel?.defaultRegion === 'bottom' ? true : current.bottomVisible,
      activeCenterPanel: panel?.defaultRegion === 'center' ? panel.id : current.activeCenterPanel,
      activeBottomPanel: panel?.defaultRegion === 'bottom' ? panel.id : current.activeBottomPanel,
    }));
    if (activity) setRequestedWorkspacePanel(activity.panelId);
  };

  const setActivityExpanded = (expanded: boolean) =>
    setLayout((current) => ({ ...current, activityExpanded: expanded }));
  const updateViewportToolOptions = async (
    nextSpace: 'world' | 'local',
    nextSnapping: boolean,
    nextTranslationSnap = translationSnap,
    nextRotationSnap = rotationSnap,
    nextScaleSnap = scaleSnap,
  ) => {
    if (!startupState?.engineHostConnected) return setLastCommand('Native editor host is unavailable');
    const response = (await window.arc.host.command('viewport.setTool', {
      tool: activeTool,
      coordinateSpace: nextSpace,
      snapping: nextSnapping,
      translationSnap: nextTranslationSnap,
      rotationSnapDegrees: nextRotationSnap,
      scaleSnap: nextScaleSnap,
    })) as HostResponse;
    if (!response.succeeded) return setLastCommand(response.error || 'Viewport tool update failed');
    setCoordinateSpace(nextSpace);
    setSnapping(nextSnapping);
    setTranslationSnap(nextTranslationSnap);
    setRotationSnap(nextRotationSnap);
    setScaleSnap(nextScaleSnap);
  };

  const inspectedProject = runtimeWorldActive && project ? { ...project, scene: runtimeScene } : project;
  const inspectedSnapshot = runtimeWorldActive ? runtimeSelectedSnapshot : selectedSnapshot;

  const renderLeftPanel = (requestedPanel?: WorkbenchPanelId) => {
    if (!inspectedProject) {
      return <div className="side-loading">Loading workbench data...</div>;
    }

    if (requestedPanel === 'hierarchy' || (!requestedPanel && layout.activeActivity === 'scene')) {
      const authoringHierarchy = (
        <ExplorerPanel
          project={inspectedProject}
          selectedEntityId={selectedEntityId}
          selectedEntityIds={selectedEntityIds}
          onSelectEntity={selectEntity}
          onRenameEntity={renameHierarchyEntity}
          onSetEntityActive={setHierarchyEntityActive}
          onMoveEntity={moveHierarchyEntity}
          onCreateEntity={createHierarchyEntity}
          onDuplicate={() => void runCommand('entity.duplicate')}
          onCreatePrefab={() => void createPrefabFromSelection()}
          onInstantiatePrefab={() => void instantiatePrefab()}
          onDelete={() => void runCommand('entity.delete')}
          readOnly={runtimeWorldActive}
          worldLabel={runtimeWorldActive ? 'Play World' : 'World'}
        />
      );
      if (runtimeWorldActive || externalPlay.state === 'stopped') return authoringHierarchy;
      return (
        <div className="live-runtime-workspace">
          <nav className="live-runtime-mode-switch" aria-label="Hierarchy world view">
            <button type="button" aria-pressed={!externalRuntimeVisible} onClick={() => setExternalRuntimeMode(false)}>
              Authoring
            </button>
            <button type="button" aria-pressed={externalRuntimeVisible} onClick={() => setExternalRuntimeMode(true)}>
              Runtime
            </button>
          </nav>
          {externalRuntimeVisible ? <RuntimeHierarchyPanel inspection={externalInspection} /> : authoringHierarchy}
        </div>
      );
    }

    if (requestedPanel === 'assetExplorer' || (!requestedPanel && layout.activeActivity === 'assets')) {
      return (
        <AssetExplorerPanel
          project={inspectedProject}
          selectedAssetId={selectedAssetId}
          onSelectAsset={setSelectedAssetId}
        />
      );
    }

    if (requestedPanel === 'search' || (!requestedPanel && layout.activeActivity === 'search')) {
      return (
        <SearchPanel
          entities={inspectedProject.scene}
          assets={inspectedProject.assets}
          onSelectEntity={(entityId) => void selectEntity(entityId)}
          onSelectAsset={(assetId) => {
            setSelectedAssetId(assetId);
            if (inspectedProject.assets.find((asset) => asset.id === assetId)?.kind === 'shader')
              setLayout((current) => ({ ...current, activeCenterPanel: 'shaderEditor' }));
          }}
        />
      );
    }

    const panelId = activityRegistry.find((entry) => entry.id === layout.activeActivity)?.panelId ?? 'hierarchy';
    const panel = getPanel(panelId);
    return (
      <PlaceholderPanel
        icon={<panel.icon />}
        title={panel.title}
        text="This panel is available in the main dock area."
      />
    );
  };

  const [viewportCount, setViewportCount] = useState<1 | 2 | 3 | 4>(1);
  const [activeViewportId, setActiveViewportId] = useState('viewport-1');
  const [targetPlatform, setTargetPlatform] = useState<
    'windows' | 'linux' | 'macos' | 'android' | 'ios' | 'xbox' | 'playstation' | 'switch'
  >(() => {
    const saved = window.localStorage.getItem('arc.editor.target-platform.v1');
    if (
      saved === 'windows' ||
      saved === 'linux' ||
      saved === 'macos' ||
      saved === 'android' ||
      saved === 'ios' ||
      saved === 'xbox' ||
      saved === 'playstation' ||
      saved === 'switch'
    )
      return saved;
    const hostPlatform = navigator.platform.toLowerCase();
    if (hostPlatform.includes('mac')) return 'macos';
    if (hostPlatform.includes('linux')) return 'linux';
    return 'windows';
  });

  const [playTargetByPlatform, setPlayTargetByPlatform] = useState<Record<string, string>>(() => {
    try {
      const value: unknown = JSON.parse(window.localStorage.getItem('arc.editor.play-targets.v1') ?? '{}');
      if (!value || typeof value !== 'object' || Array.isArray(value)) return {};
      return Object.fromEntries(
        Object.entries(value).filter((entry): entry is [string, string] => typeof entry[1] === 'string'),
      );
    } catch {
      return {};
    }
  });
  const selectedPlayTarget =
    playTargetByPlatform[targetPlatform] ??
    (targetPlatform === detectHostTargetPlatform() ? EDITOR_VIEWPORT_TARGET_ID : '');

  const selectPlayTarget = (deviceId: string) => {
    setPlayTargetByPlatform((current) => {
      const next = { ...current, [targetPlatform]: deviceId };
      try {
        window.localStorage.setItem('arc.editor.play-targets.v1', JSON.stringify(next));
      } catch {
        // In-memory selection remains valid when preferences cannot be stored.
      }
      return next;
    });
  };

  const androidTargets = useAndroidTargets(
    targetPlatform === 'android' && activeDocument?.kind === 'level' && !settingsOpen,
    project?.root ?? '',
  );

  const renderTerrainViewportOverlay = () => {
    if (runtimeWorldActive || activeTool !== 'terrain' || !selectedSnapshot?.terrain || !project) return undefined;
    const selectedKey = hostEntityKey(selectedSnapshot.entity);
    const visibleTerrainState =
      terrainToolState && hostEntityKey(terrainToolState.entity) === selectedKey
        ? terrainToolState
        : terrainToolStateFromSnapshot(selectedSnapshot)!;
    return (
      <TerrainViewportOverlay
        terrain={selectedSnapshot.terrain}
        state={visibleTerrainState}
        assets={project.assets}
        thumbnailProvider={loadAssetThumbnail}
        onStateChange={setTerrainToolState}
        onStatus={setLastCommand}
        command={async (type, payload) => {
          if (!startupState?.engineHostConnected)
            return { succeeded: false, error: 'Native editor host is unavailable' };
          return window.arc.host.command(type, payload as Record<string, unknown>) as Promise<
            HostResponse<TerrainToolState>
          >;
        }}
      />
    );
  };

  const editorRegistry = createEditorRegistry({
    level: {
      kind: 'level',
      title: 'Level Editor',
      icon: FileText,
      allowMultiple: false,
      render: (_document, context) => (
        <LevelEditor>
          <ViewportPanel
            viewportId={context.instanceId}
            project={project}
            startupState={startupState}
            playSessionActive={runtimeState.state !== 'stopped'}
            onCommand={runCommand}
            onReconnect={reconnectHost}
            gridVisible={viewportGridVisible}
            onGridVisibilityChange={setViewportGridVisible}
            active={!createTerrainOpen && !settingsOpen && (context.instanceId ?? 'viewport-1') === activeViewportId}
            overlay={renderTerrainViewportOverlay()}
            onFocusChange={(focused) => {
              setViewportFocused(focused);
              if (focused) setActiveViewportId(context.instanceId ?? 'viewport-1');
            }}
            onMaximizeToggle={context.onMaximizeToggle}
            onViewportLayoutChange={setViewportCount}
          />
        </LevelEditor>
      ),
      renderToolbar: () => (
        <LevelEditorToolbar
          androidTargets={androidTargets}
          activeTool={activeTool}
          coordinateSpace={coordinateSpace}
          snapping={snapping}
          terrainEnabled={
            !runtimeWorldActive && selectedSnapshot?.terrain !== null && selectedSnapshot?.terrain !== undefined
          }
          translationSnap={translationSnap}
          rotationSnap={rotationSnap}
          scaleSnap={scaleSnap}
          onCommand={runCommand}
          targetPlatform={targetPlatform}
          onTargetPlatformChange={(platform) => {
            setTargetPlatform(platform);
            window.localStorage.setItem('arc.editor.target-platform.v1', platform);
          }}
          targetDevice={targetPlatform === detectHostTargetPlatform() ? selectedPlayTarget : undefined}
          onTargetDeviceChange={selectPlayTarget}
          runtimeState={runtimeState.state}
          enableStandalonePlay={
            detectHostTargetPlatform() === 'windows' && targetPlatform === 'windows' && !runtimeWorldActive
          }
          targetDeviceTitle={
            externalPlay.state !== 'stopped'
              ? `Standalone: ${externalPlay.state}${externalPlay.error ? ` — ${externalPlay.error}` : ''}`
              : undefined
          }
          standaloneSessionState={externalPlay.state}
          authoringDisabled={runtimeWorldActive}
          timeScale={runtimeState.timeScale}
          onTimeScaleChange={(value) => {
            if (!startupState?.engineHostConnected) {
              setLastCommand('Native editor host is unavailable');
              return;
            }
            void window.arc.host.command('runtime.setTimeScale', { value }).then((response) => {
              const result = response as HostResponse<HostRuntimeSnapshot>;
              if (result.succeeded) acceptRuntimeSnapshot(result.payload);
              else setLastCommand(result.error || 'Could not change runtime time scale');
            });
          }}
          onCoordinateSpaceChange={(space) => void updateViewportToolOptions(space, snapping)}
          onToggleSnapping={() => void updateViewportToolOptions(coordinateSpace, !snapping)}
          onTranslationSnapChange={(value) =>
            void updateViewportToolOptions(coordinateSpace, snapping, value, rotationSnap, scaleSnap)
          }
          onRotationSnapChange={(value) =>
            void updateViewportToolOptions(coordinateSpace, snapping, translationSnap, value, scaleSnap)
          }
          onScaleSnapChange={(value) =>
            void updateViewportToolOptions(coordinateSpace, snapping, translationSnap, rotationSnap, value)
          }
        />
      ),
    },
  });

  const renderCenterPanel = (
    panel: WorkbenchPanelId,
    document: EditorDocument,
    active: boolean,
    viewportId?: string,
    onMaximizeToggle?: () => void,
  ) => {
    if (panel === 'viewport') {
      return (
        <EditorHost
          document={document}
          registry={editorRegistry}
          context={{ instanceId: viewportId, onMaximizeToggle, active }}
        />
      );
    }

    if (panel === 'renderGraph') return <RenderGraphPanel />;
    if (panel === 'shaderEditor')
      return <ShaderEditorPanel asset={project?.assets.find((asset) => asset.id === selectedAssetId) ?? null} />;
    return <div className="tool-empty">Panel unavailable.</div>;
  };

  const renderRightPanel = (panel: WorkbenchPanelId) => {
    if (panel === 'inspector') {
      if (externalRuntimeVisible)
        return <RuntimeInspectorPanel inspection={externalInspection} diagnostics={externalDiagnostics} />;
      if (selectedEntityId === worldSelectionId) {
        if (runtimeWorldActive) return <RuntimeWorldPanel runtime={runtimeState} />;
        return (
          <WorldSettingsPanel
            environment={worldEnvironment}
            onEnvironmentChange={updateWorldEnvironment}
            assets={project?.assets ?? []}
            thumbnailProvider={loadAssetThumbnail}
            onEnvironmentPreset={applyWorldEnvironmentPreset}
            onEnvironmentHdri={applyWorldEnvironmentHdri}
          />
        );
      }
      if (!runtimeWorldActive && activeTool === 'terrain' && selectedSnapshot?.terrain) {
        return (
          <TerrainStackPanel
            entity={selectedSnapshot.entity}
            onStatus={setLastCommand}
            command={async (type, payload) => {
              if (!startupState?.engineHostConnected)
                return { succeeded: false, error: 'Native editor host is unavailable' };
              return window.arc.host.command(type, payload as Record<string, unknown>) as Promise<
                HostResponse<TerrainModifierStackSnapshot>
              >;
            }}
          />
        );
      }
      return (
        <DataDrivenInspector
          command={async (type, payload, edit) => {
            if (!startupState?.engineHostConnected)
              return { succeeded: false, error: 'Native editor host is unavailable' };
            if (runtimeWorldActive) return { succeeded: false, error: 'Play World inspection is read-only' };
            return window.arc.host.command(type, payload, edit) as Promise<HostResponse>;
          }}
          loading={runtimeWorldActive ? runtimeInspectionLoading : selectedSnapshotLoading}
          snapshot={inspectedSnapshot}
          coordinateSpace={coordinateSpace}
          onCoordinateSpaceChange={(space) => void updateViewportToolOptions(space, snapping)}
          scene={inspectedProject?.scene ?? []}
          assets={project?.assets ?? []}
          thumbnailProvider={loadAssetThumbnail}
          projectSchemas={projectComponentSchemas}
          onStatus={setLastCommand}
          refresh={async () => {
            if (!startupState?.engineHostConnected) return;
            if (runtimeWorldActive) await refreshRuntimeInspection(selectedEntityId);
            else await refreshSelectedEntity(selectedEntityId, true);
          }}
          readOnly={runtimeWorldActive}
          contextLabel={runtimeWorldActive ? 'Play World' : undefined}
        />
      );
    }
    if (panel === 'worldSettings') {
      if (runtimeWorldActive) return <RuntimeWorldPanel runtime={runtimeState} />;
      return (
        <WorldSettingsPanel
          environment={worldEnvironment}
          onEnvironmentChange={updateWorldEnvironment}
          assets={project?.assets ?? []}
          thumbnailProvider={loadAssetThumbnail}
          onEnvironmentPreset={applyWorldEnvironmentPreset}
          onEnvironmentHdri={applyWorldEnvironmentHdri}
        />
      );
    }
    return <LightingPanel entities={inspectedProject?.scene ?? []} onSelect={(id) => void selectEntity(id)} />;
  };

  const renderBottomPanel = (panel: WorkbenchPanelId) => {
    if (panel === 'contentBrowser') {
      return (
        <ContentBrowserV2
          project={project}
          cache={assetCache}
          selectedAssetId={selectedAssetId}
          onSelectAsset={setSelectedAssetId}
          onCommand={runCommand}
          onInstantiatePrefab={(path) => void instantiatePrefab(path)}
          onAssetAction={async (type, guid) => {
            const response = (await window.arc.host.command(type, { guid })) as HostResponse;
            setLastCommand(response.succeeded ? `${type} completed` : response.error || `${type} failed`);
            if (response.succeeded) await refreshProjectFromHost(undefined, false);
          }}
          onTextureStreamingMode={async (guid, mode) => {
            const response = (await window.arc.host.command('asset.setTextureStreamingMode', {
              guid,
              mode,
            })) as HostResponse;
            setLastCommand(
              response.succeeded ? `Texture mode changed to ${mode}` : response.error || 'Texture mode change failed',
            );
            if (response.succeeded) await refreshProjectFromHost(undefined, false);
          }}
          thumbnailProvider={loadAssetThumbnail}
        />
      );
    }

    if (panel === 'console') {
      const events = [...(project?.console ?? []), ...hostConsoleEvents];
      return (
        <ConsolePanel
          events={events}
          clearedIds={clearedConsoleIds}
          locked={consoleLocked}
          onClear={(current) =>
            setClearedConsoleIds((cleared) => {
              const next = new Set(cleared);
              current.forEach((event) => next.add(event.id));
              return next;
            })
          }
          onLockedChange={setConsoleLocked}
        />
      );
    }

    if (panel === 'buildOutput') {
      return (
        <BuildOutputPanel
          snapshot={buildSnapshot}
          expanded={false}
          onExpandedChange={(value) => {
            if (value) openWorkspaceView('builds', 'Builds');
          }}
          onOpenDiagnostic={(diagnostic) => {
            if (diagnostic.file)
              void window.arc.build.openDiagnostic(diagnostic.file, diagnostic.line, diagnostic.column);
          }}
          onExecute={(request: ArcBuildRequest) => {
            openWorkspaceView('builds', 'Builds');
            void window.arc.build
              .execute(request)
              .then(setBuildSnapshot)
              .catch((reason: unknown) => {
                setLastCommand(reason instanceof Error ? reason.message : String(reason));
              });
          }}
        />
      );
    }

    if (panel === 'versionControl') return <VersionControlPanel />;

    if (panel === 'profiler') {
      return <ProfilerPanel samples={profilerSamples} />;
    }

    if (panel === 'aiAssistant') {
      return (
        <AiGatewayPanel
          status={aiGatewayStatus}
          onApprove={(requestId) => void window.arc.aiGateway.approve(requestId)}
          onDeny={(requestId) => void window.arc.aiGateway.deny(requestId)}
          onRevoke={(clientId) => void window.arc.aiGateway.revoke(clientId)}
          onCancelEdit={(sessionId, clientId) => void window.arc.aiGateway.cancelEdit(sessionId, clientId)}
          onUndoLastEdit={() => void window.arc.aiGateway.undoLastEdit()}
        />
      );
    }

    return (
      <ContentBrowserV2
        project={project}
        cache={assetCache}
        selectedAssetId={selectedAssetId}
        onSelectAsset={setSelectedAssetId}
        onCommand={runCommand}
        onInstantiatePrefab={(path) => void instantiatePrefab(path)}
        onAssetAction={async (type, guid) => {
          const response = (await window.arc.host.command(type, { guid })) as HostResponse;
          setLastCommand(response.succeeded ? `${type} completed` : response.error || `${type} failed`);
          if (response.succeeded) await refreshProjectFromHost(undefined, false);
        }}
        onTextureStreamingMode={async (guid, mode) => {
          const response = (await window.arc.host.command('asset.setTextureStreamingMode', {
            guid,
            mode,
          })) as HostResponse;
          setLastCommand(
            response.succeeded ? `Texture mode changed to ${mode}` : response.error || 'Texture mode change failed',
          );
          if (response.succeeded) await refreshProjectFromHost(undefined, false);
        }}
        thumbnailProvider={loadAssetThumbnail}
      />
    );
  };

  const renderWorkspacePanel = (
    panel: WorkbenchPanelId,
    document: EditorDocument,
    active: boolean,
    instanceId?: string,
    onMaximizeToggle?: () => void,
  ) => {
    if ((dockPanelIds.center as readonly WorkbenchPanelId[]).includes(panel))
      return renderCenterPanel(panel, document, active, instanceId, onMaximizeToggle);
    if ((dockPanelIds.right as readonly WorkbenchPanelId[]).includes(panel)) return renderRightPanel(panel);
    if ((dockPanelIds.bottom as readonly WorkbenchPanelId[]).includes(panel)) return renderBottomPanel(panel);
    return renderLeftPanel(panel);
  };

  const showDetachedPlayBar = runtimeWorldActive && !activeView && activeDocument?.kind !== 'level';

  return (
    <main
      className={`workbench-shell${showDetachedPlayBar ? ' has-detached-play-bar' : ''}${activeView ? ' is-workspace-view' : ''}${activeView?.viewId === 'builds' ? ' is-builds-view' : ''}`}
    >
      {buildDialogAction && (
        <BuildCreationDialog
          key={`${project?.root}:${buildDialogAction}`}
          action={buildDialogAction}
          projectKey={project?.root ?? 'no-project'}
          hostPlatform={detectHostTargetPlatform()}
          preferredPlatform={targetPlatform}
          currentConfiguration={buildSnapshot?.configuration ?? 'RelWithDebInfo'}
          onClose={() => setBuildDialogAction(null)}
          onError={setLastCommand}
        />
      )}
      <MenuBar
        projectTitle={`${documentState.sceneName || 'Untitled'}${documentState.dirty ? '*' : ''}`}
        canUndo={documentState.canUndo}
        canRedo={documentState.canRedo}
        undoLabel={documentState.undoLabel}
        redoLabel={documentState.redoLabel}
        onCommand={runCommand}
        gridVisible={viewportGridVisible}
        onToggleGrid={() => void toggleViewportGrid()}
        onPanel={(panel) => setRequestedWorkspacePanel(panel)}
      />
      <WorkspaceTabs
        tabs={workspaceTabs}
        activeTabId={activeTabId}
        registry={editorRegistry}
        onActivate={(tabId) => activateTab(tabId, activateDocument)}
        onClose={(tabId) => {
          if (tabId.startsWith('view:')) closeWorkspaceView(tabId);
          else closeDocument(tabId);
        }}
      />
      {/* Keep the toolbar DOM slot mounted even for workspace views.
          Its grid track is zero-height for tools, but removing the element
          shifts the workspace and status bar into the wrong rows. */}
      <WorkspaceToolbarHost
        document={activeDocument}
        activeView={activeView}
        registry={editorRegistry}
        buildsToolbar={
          activeView?.viewId === 'builds' ? (
            <BuildToolbar
              snapshot={buildSnapshot}
              workflow={cookSnapshot}
              onCreate={setBuildDialogAction}
              onError={setLastCommand}
            />
          ) : null
        }
      />
      <div className="play-session-host">
        {showDetachedPlayBar && (
          <PlaySessionBar
            state={runtimeState.state as Exclude<EditorRuntimeState, 'stopped'>}
            error={runtimeState.error}
            tickId={runtimeState.tickId}
            onCommand={runCommand}
          />
        )}
      </div>
      <AiGatewayApprovalPrompt
        status={aiGatewayStatus}
        onApprove={(requestId) => void window.arc.aiGateway.approve(requestId)}
        onDeny={(requestId) => void window.arc.aiGateway.deny(requestId)}
        onOpenGateway={() =>
          setLayout((current) => ({
            ...current,
            bottomVisible: true,
            activeBottomPanel: 'aiAssistant',
          }))
        }
      />

      <section
        className={['workbench-body', 'workbench-body-dockview', layout.activityExpanded ? 'activity-expanded' : '']
          .filter(Boolean)
          .join(' ')}
      >
        <ActivityBar
          activeActivity={layout.activeActivity}
          expanded={layout.activityExpanded}
          onExpandedChange={setActivityExpanded}
          onSelectActivity={selectActivity}
          onSettings={() => void runCommand('settings.open')}
        />

        <section className="editor-region dockview-editor-region">
          <EditorWorkspaceSessions
            documents={editorDocuments}
            activeDocumentId={activeView ? null : activeDocumentId}
            projectKey={project?.root ?? 'no-project'}
            renderDocument={(document, isActive) => (
              <WorkspaceDock
                document={document}
                active={isActive}
                activeActivity={layout.activeActivity}
                onRequestHandled={
                  isActive
                    ? () => {
                        setRequestedWorkspaceLayout(null);
                        setRequestedWorkspacePanel(null);
                      }
                    : undefined
                }
                projectKey={project?.root ? encodeURIComponent(project.root) : 'no-project'}
                renderPanel={(panel, instanceId, onMaximizeToggle) =>
                  renderWorkspacePanel(panel, document, isActive, instanceId, onMaximizeToggle)
                }
                requestedLayout={isActive ? requestedWorkspaceLayout : null}
                requestedPanel={isActive ? requestedWorkspacePanel : null}
                requestedViewportCount={viewportCount}
                sidebarExpanded={layout.activityExpanded}
              />
            )}
          />
          {activeView?.viewId === 'builds' && (
            <div className="workspace-view-session" role="tabpanel" aria-label="Builds">
              <BuildDashboard
                presentation="workspace"
                snapshot={buildSnapshot}
                onClose={() => closeWorkspaceView(activeView.id)}
                onOpenDiagnostic={(diagnostic) => {
                  if (diagnostic.file)
                    void window.arc.build.openDiagnostic(diagnostic.file, diagnostic.line, diagnostic.column);
                }}
                onCancel={() => void window.arc.build.execute({ action: 'cancel' })}
              />
            </div>
          )}
        </section>
      </section>

      <StatusBar
        startupState={startupState}
        activeScene={project?.activeScene}
        lastCommand={lastCommand}
        aiControl={
          aiGatewayStatus?.activeEditSession
            ? `AI editing: ${aiGatewayStatus.activeEditSession.label}`
            : aiGatewayStatus?.viewportLease
              ? `AI viewport: ${aiGatewayStatus.viewportLease.clientId}`
              : undefined
        }
        runtimeState={runtimeState.state}
        runtimeError={runtimeState.error}
        projectKey={project?.root ?? 'no-project'}
        onOpenBuilds={() => openWorkspaceView('builds', 'Builds')}
      />
      {settingsOpen && <SettingsDialog onClose={() => setSettingsOpen(false)} onResetLayout={resetLayout} />}
      {commandPaletteOpen && (
        <CommandPalette
          context={{ ...commandContext, modalOpen: true }}
          onClose={() => setCommandPaletteOpen(false)}
          onCommand={(command) => void runCommand(command)}
          shortcut={(command) => keybindings.current.primaryBinding(command)}
        />
      )}
      {createTerrainOpen && (
        <CreateTerrainDialog
          parent={selectedSnapshot?.entity}
          command={(type, payload) => window.arc.host.command(type, payload) as Promise<HostResponse>}
          onClose={() => setCreateTerrainOpen(false)}
          onCreated={() => void refreshProjectFromHost()}
        />
      )}
    </main>
  );
}

function BasicShapeMenuIcon({
  kind,
}: {
  kind: Exclude<BasicEntityKind, 'empty' | 'terrain' | 'ocean' | 'lake' | 'river'>;
}) {
  const common = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.5, strokeLinecap: 'round' as const };
  return (
    <svg aria-hidden="true" className="hierarchy-create-shape-icon" viewBox="0 0 16 16">
      {kind === 'cube' && (
        <>
          <path {...common} d="m8 2 5 2.8v6.3L8 14l-5-2.9V4.8z" />
          <path {...common} d="m3 4.8 5 2.8 5-2.8M8 7.6V14" />
        </>
      )}
      {kind === 'sphere' && (
        <>
          <circle {...common} cx="8" cy="8" r="5.5" />
          <path {...common} d="M2.8 8h10.4M8 2.5c2 1.7 2 9.3 0 11M8 2.5c-2 1.7-2 9.3 0 11" />
        </>
      )}
      {kind === 'cylinder' && (
        <>
          <ellipse {...common} cx="8" cy="4" rx="4.5" ry="1.8" />
          <path {...common} d="M3.5 4v7.8M12.5 4v7.8M3.5 11.8c0 1 2 1.8 4.5 1.8s4.5-.8 4.5-1.8" />
        </>
      )}
      {kind === 'cone' && (
        <>
          <path {...common} d="M8 2.4 3.4 11.6M8 2.4l4.6 9.2" />
          <ellipse {...common} cx="8" cy="11.6" rx="4.6" ry="1.8" />
        </>
      )}
      {kind === 'capsule' && <path {...common} d="M5.2 5a2.8 2.8 0 0 1 5.6 0v6a2.8 2.8 0 0 1-5.6 0z" />}
      {kind === 'plane' && (
        <>
          <path {...common} d="m2.3 10.5 7-6 4.4 2.6-7 6z" />
          <path {...common} d="m5 8.2 4.4 2.6M7.3 6.2l4.4 2.6" />
        </>
      )}
    </svg>
  );
}

export function ExplorerPanel({
  project,
  selectedEntityId,
  selectedEntityIds,
  onSelectEntity,
  onRenameEntity,
  onSetEntityActive,
  onMoveEntity,
  onCreateEntity,
  onDuplicate,
  onCreatePrefab,
  onInstantiatePrefab,
  onDelete,
  readOnly = false,
  worldLabel = 'World',
}: {
  project: ProjectSnapshot;
  selectedEntityId: string;
  selectedEntityIds: ReadonlySet<string>;
  onSelectEntity: (entityId: string, additive?: boolean) => void;
  onRenameEntity: (entityId: string, name: string) => void;
  onSetEntityActive: (entityId: string, active: boolean) => void;
  onMoveEntity: (entityId: string, target: SceneEntity, mode: 'before' | 'inside' | 'after') => void;
  onCreateEntity: (kind: BasicEntityKind) => void;
  onDuplicate: () => void;
  onCreatePrefab: () => void;
  onInstantiatePrefab: () => void;
  onDelete: () => void;
  readOnly?: boolean;
  worldLabel?: string;
}) {
  const [filter, setFilter] = useState('');
  const sceneTree = useMemo(() => [sceneRootEntity(project.scene)], [project.scene]);
  const filteredScene = useMemo(() => filterSceneTree(sceneTree, filter), [sceneTree, filter]);
  const allEntities = useMemo(() => flattenScene(project.scene), [project.scene]);
  const actorCount = allEntities.length;
  const selectedCount = selectedEntityIds.size;
  const [createMenuOpen, setCreateMenuOpen] = useState(false);
  const [createMenuSearch, setCreateMenuSearch] = useState('');
  const [createMenuPosition, setCreateMenuPosition] = useState({ x: 0, y: 0 });
  const createMenuRef = useRef<HTMLDivElement | null>(null);
  const [kindFilter, setKindFilter] = useState<'all' | SceneEntity['kind']>('all');
  const [onlyVisible, setOnlyVisible] = useState(false);
  const [savedSets, setSavedSets] = useState<Record<string, string[]>>(() => {
    try {
      return JSON.parse(localStorage.getItem('arc.hierarchy.selectionSets') ?? '{}') as Record<string, string[]>;
    } catch {
      return {};
    }
  });
  const visibleScene = useMemo(
    () =>
      filterSceneTree(filteredScene, kindFilter === 'all' ? '' : kindFilter).filter(
        (entity) => !onlyVisible || entity.visible !== false,
      ),
    [filteredScene, kindFilter, onlyVisible],
  );
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(() => new Set());
  const hierarchyRows = useMemo(() => {
    const rows: Array<{ entity: SceneEntity | null; depth: number }> = [{ entity: null, depth: 0 }];
    const pending = visibleScene.map((entity) => ({ entity, depth: 0 })).reverse();
    while (pending.length > 0) {
      const row = pending.pop()!;
      rows.push(row);
      if (filter || !collapsed.has(row.entity.guid ?? row.entity.id)) {
        for (let index = (row.entity.children?.length ?? 0) - 1; index >= 0; --index)
          pending.push({ entity: row.entity.children![index], depth: row.depth + 1 });
      }
    }
    return rows;
  }, [visibleScene, collapsed, filter]);
  const setEntityExpanded = (entity: SceneEntity, expanded: boolean) => {
    setCollapsed((current) => {
      const next = new Set(current);
      const key = entity.guid ?? entity.id;
      if (expanded) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  useEffect(() => {
    if (!createMenuOpen) return;
    const closeOnPointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (
        target instanceof Node &&
        (createMenuRef.current?.contains(target) ||
          (target instanceof Element && target.closest('.hierarchy-create-dropdown')))
      )
        return;
      setCreateMenuOpen(false);
      setCreateMenuSearch('');
    };
    document.addEventListener('pointerdown', closeOnPointerDown);
    return () => {
      document.removeEventListener('pointerdown', closeOnPointerDown);
    };
  }, [createMenuOpen]);

  useEffect(() => {
    if (readOnly) {
      setCreateMenuOpen(false);
      setCreateMenuSearch('');
    }
  }, [readOnly]);

  const createMenuQuery = createMenuSearch.trim().toLocaleLowerCase();
  const matchesCreateMenu = (label: string) => !createMenuQuery || label.toLocaleLowerCase().includes(createMenuQuery);
  const emptyEntityMatches = matchesCreateMenu('Empty Entity');
  const terrainMatches = matchesCreateMenu('Terrain');
  const basicShapeKinds = (['cube', 'sphere', 'cylinder', 'cone', 'capsule', 'plane'] as const).filter((kind) =>
    matchesCreateMenu(`${kind === 'cube' ? 'Box' : kind} ${kind}`),
  );
  const waterKinds = (['ocean', 'lake', 'river'] as const).filter((kind) => matchesCreateMenu(kind));

  return (
    <div className="explorer-view">
      <Panel icon={<FolderTree size={14} />} title="Hierarchy">
        <div className="hierarchy-actions">
          <div ref={createMenuRef} className="hierarchy-create-menu">
            <UiIconButton
              active={createMenuOpen}
              disabled={readOnly}
              label={createMenuOpen ? 'Close add entity menu' : 'Add entity'}
              onClick={(event) => {
                const open = !createMenuOpen;
                if (open) {
                  const bounds = event.currentTarget.getBoundingClientRect();
                  const width = 220;
                  setCreateMenuPosition({
                    x: Math.max(8, Math.min(bounds.right - width, window.innerWidth - width - 8)),
                    y: bounds.bottom + 4,
                  });
                } else {
                  setCreateMenuSearch('');
                }
                setCreateMenuOpen(open);
              }}
            >
              <Plus size={13} />
            </UiIconButton>
            {createMenuOpen && (
              <UiContextMenu
                className="hierarchy-create-dropdown"
                aria-label="Add entity"
                portal
                width={220}
                x={createMenuPosition.x}
                y={createMenuPosition.y}
                searchValue={createMenuSearch}
                onSearchValueChange={setCreateMenuSearch}
                searchAriaLabel="Search entities"
                searchPlaceholder="Search entities..."
                onRequestClose={() => {
                  setCreateMenuOpen(false);
                  setCreateMenuSearch('');
                }}
              >
                {emptyEntityMatches && (
                  <UiContextMenuItem
                    leading={<Plus size={14} />}
                    onClick={() => {
                      onCreateEntity('empty');
                      setCreateMenuOpen(false);
                      setCreateMenuSearch('');
                    }}
                  >
                    Empty Entity
                  </UiContextMenuItem>
                )}
                {basicShapeKinds.length > 0 && (
                  <>
                    {emptyEntityMatches && <div className="hierarchy-create-menu-separator" role="separator" />}
                    <div className="hierarchy-create-menu-heading">Basic Shapes</div>
                  </>
                )}
                {basicShapeKinds.map((kind) => (
                  <UiContextMenuItem
                    key={kind}
                    leading={<BasicShapeMenuIcon kind={kind} />}
                    onClick={() => {
                      onCreateEntity(kind);
                      setCreateMenuOpen(false);
                      setCreateMenuSearch('');
                    }}
                  >
                    {kind === 'cube' ? 'Box' : kind[0].toUpperCase() + kind.slice(1)}
                  </UiContextMenuItem>
                ))}
                {terrainMatches && (
                  <>
                    {(emptyEntityMatches || basicShapeKinds.length > 0) && (
                      <div className="hierarchy-create-menu-separator" role="separator" />
                    )}
                    <div className="hierarchy-create-menu-heading">Landscape</div>
                    <UiContextMenuItem
                      leading={<Mountain size={14} />}
                      onClick={() => {
                        onCreateEntity('terrain');
                        setCreateMenuOpen(false);
                        setCreateMenuSearch('');
                      }}
                    >
                      Terrain...
                    </UiContextMenuItem>
                  </>
                )}
                {waterKinds.length > 0 && (
                  <>
                    {(emptyEntityMatches || basicShapeKinds.length > 0 || terrainMatches) && (
                      <div className="hierarchy-create-menu-separator" role="separator" />
                    )}
                    <div className="hierarchy-create-menu-heading">Water</div>
                  </>
                )}
                {waterKinds.map((kind) => (
                  <UiContextMenuItem
                    key={kind}
                    leading={<Waves size={14} />}
                    onClick={() => {
                      onCreateEntity(kind);
                      setCreateMenuOpen(false);
                      setCreateMenuSearch('');
                    }}
                  >
                    {kind[0].toUpperCase() + kind.slice(1)}
                  </UiContextMenuItem>
                ))}
                {createMenuQuery &&
                  !emptyEntityMatches &&
                  basicShapeKinds.length === 0 &&
                  !terrainMatches &&
                  waterKinds.length === 0 && <div className="hierarchy-create-menu-empty">No entities found</div>}
              </UiContextMenu>
            )}
          </div>
          <UiIconButton disabled={readOnly} label="Duplicate selected entity" onClick={onDuplicate}>
            <Copy size={13} />
          </UiIconButton>
          <UiIconButton disabled={readOnly} label="Create prefab from selection" onClick={onCreatePrefab}>
            <Box size={13} />
          </UiIconButton>
          <UiIconButton disabled={readOnly} label="Instantiate prefab" onClick={onInstantiatePrefab}>
            <Database size={13} />
          </UiIconButton>
          <UiIconButton disabled={readOnly} label="Delete selected entity" onClick={onDelete}>
            <Trash2 size={13} />
          </UiIconButton>
        </div>
        <label className="hierarchy-search">
          <Search size={15} />
          <input
            aria-label="Search hierarchy"
            placeholder="Search..."
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          />
        </label>
        <div className="hierarchy-filter-bar">
          <select
            aria-label="Hierarchy kind"
            value={kindFilter}
            onChange={(event) => setKindFilter(event.target.value as typeof kindFilter)}
          >
            <option value="all">All entities</option>
            <option value="mesh">Meshes</option>
            <option value="light">Lights</option>
            <option value="camera">Cameras</option>
            <option value="environment">Environment</option>
          </select>
          <button className={onlyVisible ? 'active' : ''} onClick={() => setOnlyVisible((value) => !value)}>
            {onlyVisible ? <Eye size={12} /> : <EyeOff size={12} />} Visible
          </button>
          <details>
            <summary>Sets</summary>
            <div className="hierarchy-selection-sets">
              <button
                onClick={() => {
                  const next = { ...savedSets, Selection: [...selectedEntityIds] };
                  setSavedSets(next);
                  localStorage.setItem('arc.hierarchy.selectionSets', JSON.stringify(next));
                }}
              >
                Save Selection
              </button>
              {Object.entries(savedSets).map(([name, ids]) => (
                <button key={name} onClick={() => ids.forEach((id, index) => onSelectEntity(id, index > 0))}>
                  {name} ({ids.length})
                </button>
              ))}
            </div>
          </details>
        </div>
        <WindowedHierarchy
          key={`${filter}:${kindFilter}:${onlyVisible}`}
          rows={hierarchyRows}
          rowKey={({ entity }) => (entity ? (entity.guid ?? entity.id) : worldSelectionId)}
          renderRow={({ entity, depth }) =>
            entity ? (
              <SceneTreeItem
                entity={entity}
                depth={depth}
                selectedEntityIds={selectedEntityIds}
                onSelectEntity={onSelectEntity}
                onRenameEntity={onRenameEntity}
                onSetEntityActive={onSetEntityActive}
                onMoveEntity={onMoveEntity}
                expanded={Boolean(filter) || !collapsed.has(entity.guid ?? entity.id)}
                onExpandedChange={(expanded) => setEntityExpanded(entity, expanded)}
                readOnly={readOnly}
              />
            ) : (
              <UiTreeRow
                as="div"
                role="treeitem"
                tabIndex={0}
                className="tree-row entity-row entity-world"
                depth={0}
                selected={selectedEntityId === worldSelectionId}
                onClick={() => onSelectEntity(worldSelectionId)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    onSelectEntity(worldSelectionId);
                  }
                }}
              >
                <span className="hierarchy-expand">
                  <ChevronRight size={13} className="ghost" />
                </span>
                <Globe2 className="entity-icon entity-icon-world" size={14} />
                <span>{worldLabel}</span>
              </UiTreeRow>
            )
          }
        />
        {filteredScene.length === 0 && <div className="hierarchy-empty">No matching entities</div>}
        <footer className="hierarchy-footer">
          {actorCount.toLocaleString()} {readOnly ? 'runtime ' : ''}actors ({selectedCount} selected)
        </footer>
      </Panel>
    </div>
  );
}

const normalizeFilterText = (value: string) =>
  value
    .toLocaleLowerCase()
    .replace(/[_./\\-]+/g, ' ')
    .trim();

const fuzzyIncludes = (value: string, query: string) => {
  if (!query) {
    return true;
  }

  let index = 0;
  for (const character of value) {
    if (character === query[index]) {
      index += 1;
      if (index === query.length) {
        return true;
      }
    }
  }
  return false;
};

const entityMatchesFilter = (entity: SceneEntity, filter: string) => {
  const words = normalizeFilterText(filter).split(/\s+/).filter(Boolean);
  if (words.length === 0) {
    return true;
  }

  const haystack = normalizeFilterText(`${entity.name} ${entity.kind} ${(entity.components ?? []).join(' ')}`);
  return words.every((word) => haystack.includes(word) || fuzzyIncludes(haystack, word));
};

export const filterSceneTree = (entities: SceneEntity[], filter: string): SceneEntity[] => {
  const normalized = normalizeFilterText(filter);
  if (!normalized) {
    return entities;
  }

  return entities.flatMap((entity) => {
    const children = filterSceneTree(entity.children ?? [], normalized);
    if (entityMatchesFilter(entity, normalized) || children.length > 0) {
      return [{ ...entity, children }];
    }
    return [];
  });
};

function AssetExplorerPanel({
  project,
  selectedAssetId,
  onSelectAsset,
}: {
  project: ProjectSnapshot;
  selectedAssetId: string | null;
  onSelectAsset: (assetId: string) => void;
}) {
  return (
    <Panel icon={<Database size={14} />} title="Assets">
      <TreeSection title="Project Assets">
        {project.assets.map((asset) => (
          <AssetRow
            key={asset.id}
            asset={asset}
            selected={asset.id === selectedAssetId}
            onSelect={() => onSelectAsset(asset.id)}
          />
        ))}
      </TreeSection>
    </Panel>
  );
}

function RuntimeWorldPanel({ runtime }: { runtime: HostRuntimeSnapshot }) {
  return (
    <UiPanel className="runtime-world-panel" variant="inspector">
      <header>
        <Globe2 size={16} />
        <div>
          <strong>Play World</strong>
          <span>Isolated runtime session</span>
        </div>
      </header>
      {runtime.error && (
        <div className="runtime-world-error" role="alert">
          {runtime.error}
        </div>
      )}
      <dl>
        <div>
          <dt>State</dt>
          <dd>{`${runtime.state[0].toUpperCase()}${runtime.state.slice(1)}`}</dd>
        </div>
        <div>
          <dt>Tick</dt>
          <dd>{runtime.tickId.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Time Scale</dt>
          <dd>{runtime.timeScale}×</dd>
        </div>
        <div>
          <dt>Runtime Worlds</dt>
          <dd>{runtime.worldCount}</dd>
        </div>
      </dl>
      <p>Runtime entities are inspectable but read-only. Stopping Play returns to the Authoring World.</p>
    </UiPanel>
  );
}

function WorldSettingsPanel({
  environment,
  assets,
  thumbnailProvider,
  onEnvironmentChange,
  onEnvironmentPreset,
  onEnvironmentHdri,
}: {
  environment: HostWorldEnvironment | null;
  assets: ReadonlyArray<AssetItem>;
  thumbnailProvider: (path: string) => Promise<string | null>;
  onEnvironmentChange: (environment: HostWorldEnvironment) => void;
  onEnvironmentPreset: (preset: string) => void;
  onEnvironmentHdri: (path: string, asset?: AssetPickerItem) => Promise<boolean> | boolean | void;
}) {
  return (
    <section className="world-settings-panel">
      {environment ? (
        <WorldEnvironmentInspector
          environment={environment}
          assets={assets}
          thumbnailProvider={thumbnailProvider}
          onChange={onEnvironmentChange}
          onPreset={onEnvironmentPreset}
          onHdri={onEnvironmentHdri}
        />
      ) : (
        <PlaceholderPanel icon={<Settings />} title="World" text="No world environment is available in this scene." />
      )}
    </section>
  );
}

function Panel({ children, icon, title }: { children: ReactNode; icon: ReactNode; title: string }) {
  return (
    <UiPanel className="workbench-panel">
      <UiTabs className="dock-tabs panel-tabs">
        <div className="dock-tab-strip">
          <UiTab active className="dock-tab panel-tab" title={title}>
            {icon}
            <span>{title}</span>
            <X className="dock-tab-close" size={12} />
          </UiTab>
        </div>
        <UiIconButton className="dock-header-action" label={`${title} panel actions`}>
          <MoreVertical size={14} />
        </UiIconButton>
      </UiTabs>
      <div>{children}</div>
    </UiPanel>
  );
}

function TreeSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="tree-section">
      <h3>
        <ChevronDown size={14} /> {title}
      </h3>
      {children}
    </section>
  );
}

function SceneTreeItem({
  entity,
  depth,
  selectedEntityIds,
  onSelectEntity,
  onRenameEntity,
  onSetEntityActive,
  onMoveEntity,
  expanded,
  onExpandedChange,
  readOnly = false,
}: {
  entity: SceneEntity;
  depth: number;
  selectedEntityIds: ReadonlySet<string>;
  onSelectEntity: (entityId: string, additive?: boolean) => void;
  onRenameEntity: (entityId: string, name: string) => void;
  onSetEntityActive: (entityId: string, active: boolean) => void;
  onMoveEntity: (entityId: string, target: SceneEntity, mode: 'before' | 'inside' | 'after') => void;
  expanded: boolean;
  onExpandedChange: (expanded: boolean) => void;
  readOnly?: boolean;
}) {
  const hasChildren = Boolean(entity.children?.length);
  const selectable = entity.id !== sceneRootId;
  const [renaming, setRenaming] = useState(false);
  const [nameDraft, setNameDraft] = useState(entity.name);
  useEffect(() => setNameDraft(entity.name), [entity.name]);
  const showChildren = hasChildren && expanded;
  return (
    <div>
      <UiTreeRow
        as="div"
        role="treeitem"
        aria-level={depth + 1}
        aria-expanded={hasChildren ? expanded : undefined}
        tabIndex={0}
        className={`tree-row entity-row entity-${entity.kind}`}
        depth={depth}
        draggable={selectable && !readOnly}
        selected={selectable && selectedEntityIds.has(entity.id)}
        meta={
          selectable && (
            <span className="hierarchy-row-actions">
              {entity.prefabOverrideCount ? (
                <b className="prefab-override-badge" title={`${entity.prefabOverrideCount} prefab overrides`}>
                  {entity.prefabOverrideCount}
                </b>
              ) : null}
              {entity.layer && <small>{entity.layer}</small>}
              <button
                className="hierarchy-lock-toggle"
                disabled={readOnly}
                title={readOnly ? 'Play World entities are read-only' : entity.locked ? 'Unlock entity' : 'Lock entity'}
              >
                {entity.locked ? <Lock size={11} /> : <Unlock size={11} />}
              </button>
              <button
                aria-label={entity.active ? 'Disable entity' : 'Enable entity'}
                className="hierarchy-active-toggle"
                disabled={readOnly}
                type="button"
                aria-pressed={entity.active}
                onClick={(event) => {
                  event.stopPropagation();
                  onSetEntityActive(entity.id, !entity.active);
                }}
              >
                {entity.active ? <Eye size={12} /> : <EyeOff size={12} />}
              </button>
            </span>
          )
        }
        onClick={(event) => selectable && onSelectEntity(entity.id, event.ctrlKey || event.metaKey)}
        onKeyDown={(event) => {
          if (event.target !== event.currentTarget) return;
          if (hasChildren && (event.key === 'ArrowLeft' || event.key === 'ArrowRight')) {
            event.preventDefault();
            onExpandedChange(event.key === 'ArrowRight');
          }
          if (selectable && (event.key === 'Enter' || event.key === ' ')) {
            event.preventDefault();
            onSelectEntity(entity.id);
          }
        }}
        onDoubleClick={() => selectable && !readOnly && setRenaming(true)}
        onDragStart={(event) => {
          if (!readOnly) event.dataTransfer.setData('application/x-arc-entity', entity.id);
        }}
        onDragOver={(event) => {
          if (readOnly) return;
          event.preventDefault();
          event.dataTransfer.dropEffect = 'move';
        }}
        onDrop={(event) => {
          if (readOnly) return;
          event.preventDefault();
          event.stopPropagation();
          const dragged = event.dataTransfer.getData('application/x-arc-entity');
          const bounds = event.currentTarget.getBoundingClientRect();
          const ratio = (event.clientY - bounds.top) / Math.max(1, bounds.height);
          onMoveEntity(dragged, entity, ratio < 0.3 ? 'before' : ratio > 0.7 ? 'after' : 'inside');
        }}
      >
        <span
          className="hierarchy-expand"
          onClick={(event) => {
            event.stopPropagation();
            if (hasChildren) onExpandedChange(!expanded);
          }}
        >
          {hasChildren && showChildren ? (
            <ChevronDown size={13} />
          ) : (
            <ChevronRight size={13} className={hasChildren ? '' : 'ghost'} />
          )}
        </span>
        <EntityIcon kind={entity.kind} />
        {renaming ? (
          <input
            autoFocus
            className="hierarchy-inline-rename"
            value={nameDraft}
            onClick={(event) => event.stopPropagation()}
            onChange={(event) => setNameDraft(event.target.value)}
            onBlur={() => {
              setRenaming(false);
              if (nameDraft.trim() !== entity.name) onRenameEntity(entity.id, nameDraft);
            }}
            onKeyDown={(event) => {
              if (event.key === 'Enter') event.currentTarget.blur();
              if (event.key === 'Escape') {
                setNameDraft(entity.name);
                setRenaming(false);
              }
            }}
          />
        ) : (
          <span>{entity.name}</span>
        )}
      </UiTreeRow>
    </div>
  );
}

function EntityIcon({ kind }: { kind: SceneEntity['kind'] }) {
  if (kind === 'camera') return <Code2 className="entity-icon entity-icon-camera" size={14} />;
  if (kind === 'light') return <Lightbulb className="entity-icon entity-icon-light" size={14} />;
  if (kind === 'folder') return <Folder className="entity-icon entity-icon-folder" size={14} />;
  return <Box className="entity-icon entity-icon-mesh" size={14} />;
}

function AssetRow({ asset, selected, onSelect }: { asset: AssetItem; selected: boolean; onSelect: () => void }) {
  return (
    <UiTreeRow className="tree-row" selected={selected} meta={<small>{asset.status}</small>} onClick={onSelect}>
      <AssetIcon kind={asset.kind} />
      <span>{asset.name}</span>
    </UiTreeRow>
  );
}

function AssetIcon({ kind }: { kind: AssetItem['kind'] }) {
  if (kind === 'scene') return <FileText size={14} />;
  if (kind === 'shader') return <FileCode2 size={14} />;
  if (kind === 'folder') return <Folder size={14} />;
  return <Database size={14} />;
}

function PlaceholderPanel({ icon, title, text }: { icon: ReactNode; title: string; text: string }) {
  return (
    <div className="empty-state">
      {icon}
      <h3>{title}</h3>
      <p>{text}</p>
    </div>
  );
}

void defaultWorkbenchLayout;
