import { contextBridge, ipcRenderer, sharedTexture, webUtils } from 'electron';
import { receiveSharedViewportTexture } from './sharedViewportTransfer';
import {
  sharedViewportTransferChannel,
  sharedViewportTransferAckChannel,
  type SharedViewportMetadata,
} from '../common/sharedViewportTransfer';
import type {
  ProjectSettingsSnapshot,
  ProjectSettingsApplyRequest,
  ProjectSettingsApplyResult,
} from '../common/projectSettingsTypes';
import type {
  ArcCloneProjectRequest,
  ArcCreateProjectRequest,
  ArcProjectBrowserSnapshot,
  ArcProjectCandidate,
  ArcProjectOperationResult,
} from '../common/projectTypes';
import type {
  EditorSettingsSnapshot,
  ProjectTextFile,
  RecoverySnapshot,
  SourceControlResult,
  SourceControlSnapshot,
} from '../common/editorWorkflowTypes';
import type { ArcExtensionSnapshot } from '../common/extensionTypes';
import type { ArcBuildRequest, ArcBuildSnapshot } from '../common/buildTypes';
import type { WindowsLivePlaySnapshot } from '../common/livePlaySessionTypes';
import type { LivePlayHierarchyState } from '../common/livePlayHierarchyState';
import type { LivePlayDiagnosticsSnapshot } from '../common/livePlayDiagnosticsTypes';
import type { EditorContentServerSnapshot } from '../common/editorContentDiagnosticsTypes';
import type { LivePlayMessage, LivePlayEntity } from '../common/livePlayProtocol';
import type { BuildMonitorEvent, BuildMonitorSnapshot } from '../common/buildMonitorTypes';
import type { BuildHistoryDetail, BuildHistoryPage } from '../common/buildHistoryTypes';
import type {
  WorkflowRequest,
  WorkflowPlan,
  WorkflowRun,
  WorkflowExecutionSnapshot,
  CookWorkflowOptions,
} from '../common/projectWorkflowTypes';
import { createAssetSourceBridge } from './assetSourceBridge';
import { readBuiltinTextFile } from './builtinTextReader';
import {
  importExternalTexture,
  isSupportedTexturePath,
  type ExternalTextureImportResult,
} from './externalTextureImport';
import { ensureExternalAssetImported } from './externalAssetImportLifecycle';
import {
  analyzeExternalModel,
  importExternalModel,
  isSupportedModelPath,
  type ExternalModelImportPlan,
  type ExternalModelImportResult,
} from './externalModelImport';

export type ArcStartupState = {
  appVersion: string;
  engineHostConnected: boolean;
  viewportMode: 'unavailable' | 'native' | 'streamed';
  hostError?: string;
  activeProject?: ArcProjectCandidate | null;
};

export type NativeViewportBounds = {
  viewportId: string;
  x: number;
  y: number;
  width: number;
  height: number;
  devicePixelRatio: number;
};

const sharedViewportSurfaces = new Map<string, string>();
const sharedViewportLastFrames = new Map<string, { generation: number; frameId: number }>();
ipcRenderer.on(
  sharedViewportTransferChannel,
  (_event, id: string, transfer: Electron.SharedTextureTransfer, metadata: SharedViewportMetadata) => {
    receiveSharedViewportTexture(
      id,
      transfer,
      sharedTexture.subtle,
      (ack) => ipcRenderer.send(sharedViewportTransferAckChannel, ack),
      (importedSharedTexture) => {
        const elementId = sharedViewportSurfaces.get(metadata.viewportId);
        const canvas = elementId ? document.getElementById(elementId) : null;
        if (!(canvas instanceof HTMLCanvasElement)) return;
        if (canvas.width !== metadata.width) canvas.width = metadata.width;
        if (canvas.height !== metadata.height) canvas.height = metadata.height;
        const context = canvas.getContext('2d', { alpha: false });
        if (!context) return;
        const previous = sharedViewportLastFrames.get(metadata.viewportId);
        if (previous?.generation === metadata.generation && metadata.frameId <= previous.frameId) return;
        sharedViewportLastFrames.set(metadata.viewportId, {
          generation: metadata.generation,
          frameId: metadata.frameId,
        });
        const frame = importedSharedTexture.getVideoFrame();
        try {
          context.drawImage(frame, 0, 0, canvas.width, canvas.height);
        } finally {
          frame.close();
        }
      },
    );
  },
);

export type ViewportCameraInput = {
  viewportId?: string;
  orbitX?: number;
  orbitY?: number;
  lookX?: number;
  lookY?: number;
  panX?: number;
  panY?: number;
  forward?: number;
  moveRight?: number;
  moveUp?: number;
  moveForward?: number;
  zoom?: number;
  focusSelected?: boolean;
};

export type ViewportPointerInput = {
  viewportId: string;
  phase: 'down' | 'move' | 'up' | 'wheel' | 'leave' | 'cancel' | 'relativeMove';
  x: number;
  y: number;
  button?: number;
  wheel?: number;
  alt?: boolean;
  shift?: boolean;
  control?: boolean;
};

export type OpenSceneDialogOptions = {
  append?: boolean;
};

export type OpenSceneDialogResult = {
  canceled: boolean;
  filePath?: string;
  response?: unknown;
};

export type SaveSceneDialogResult = OpenSceneDialogResult;
export type PrefabDialogResult = OpenSceneDialogResult;

export type HostEditTransaction = {
  id: number;
  phase: 'begin' | 'update' | 'commit' | 'cancel';
  label?: string;
};

export type ArcHostLogEvent = {
  level: 'info' | 'warning' | 'error' | 'debug';
  source: string;
  message: string;
  timestamp: string;
};

export type ArcHostEvent = {
  kind: 'event';
  sequence: number;
  type: string;
  entity: { index: number; generation: number };
  message: string;
  payload: unknown;
};

export type ArcAiGatewayStatus = {
  enabled: boolean;
  endpoint: string;
  discoveryFile: string;
  protocolVersion: number;
  sceneRevision: number;
  worldEpoch: number;
  frameRevision: number;
  eventSequence: number;
  clients: Array<{ id: string; name: string; connectedAt: string; lastSeenAt: string }>;
  pendingEditRequests: Array<{
    id: string;
    clientId: string;
    clientName: string;
    label: string;
    requestedAt: string;
    state: 'pending' | 'approved' | 'denied' | 'expired';
    expiresAt?: string;
  }>;
  activeEditSession: {
    id: string;
    clientId: string;
    label: string;
    startedAt: string;
    lastActivityAt: string;
    expectedSceneRevision: number;
  } | null;
  lastCommittedEdit: {
    clientId: string;
    label: string;
    sceneRevision: number;
    committedAt: string;
  } | null;
  viewportLease: { clientId: string; expiresAt: string } | null;
  audit: Array<{
    sequence: number;
    timestamp: string;
    clientId: string;
    category: string;
    operation: string;
    succeeded: boolean;
    detail: string;
  }>;
};

type ImportedHostAsset = {
  guid: string;
  path: string;
  sourcePath?: string;
  typeId: string;
  state: 'unknown' | 'queued' | 'importing' | 'ready' | 'stale' | 'failed';
  diagnostic?: string;
};

type ProjectAssetsResponse = {
  succeeded: boolean;
  error?: string;
  payload?: { assets?: ImportedHostAsset[] };
};

const arcAssetDragMime = 'application/x-arc-asset';
const normalizedAssetPath = (value: string) => value.replaceAll('\\', '/').toLocaleLowerCase();
const sleep = (milliseconds: number) => new Promise<void>((resolve) => setTimeout(resolve, milliseconds));

const importedAssetLifecycleBridge = {
  queryAssets: async (): Promise<readonly ImportedHostAsset[]> => {
    const response = (await ipcRenderer.invoke('host:query', 'project.assets', {})) as
      ProjectAssetsResponse | undefined;
    return response?.succeeded && response.payload?.assets ? response.payload.assets : [];
  },
  reimportAsset: async (guid: string): Promise<{ succeeded: boolean; error?: string }> =>
    (await ipcRenderer.invoke('host:command', 'asset.reimport', { guid })) as { succeeded: boolean; error?: string },
};

const importDroppedTexture = async (file: File, destinationFolder?: string): Promise<ExternalTextureImportResult> => {
  const sourcePath = webUtils.getPathForFile(file);
  if (!sourcePath) throw new Error(`Could not resolve dropped file '${file.name}'`);
  const snapshot = (await ipcRenderer.invoke('project:snapshot')) as ArcProjectBrowserSnapshot | null;
  const project = snapshot?.activeProject;
  if (!project) throw new Error('Open an ARC project before importing textures');
  const imported = importExternalTexture(sourcePath, project, destinationFolder);
  await ensureExternalAssetImported(imported.path, 'texture', importedAssetLifecycleBridge);
  return imported;
};

const analyzeDroppedModel = (file: File): ExternalModelImportPlan => {
  const sourcePath = webUtils.getPathForFile(file);
  if (!sourcePath) throw new Error(`Could not resolve dropped file '${file.name}'`);
  return analyzeExternalModel(sourcePath);
};

const importDroppedModel = async (
  file: File,
  destinationFolder?: string,
  selectedDependencies?: readonly string[],
): Promise<ExternalModelImportResult> => {
  const sourcePath = webUtils.getPathForFile(file);
  if (!sourcePath) throw new Error(`Could not resolve dropped file '${file.name}'`);
  const snapshot = (await ipcRenderer.invoke('project:snapshot')) as ArcProjectBrowserSnapshot | null;
  const project = snapshot?.activeProject;
  if (!project) throw new Error('Open an ARC project before importing models');
  const imported = importExternalModel(sourcePath, project, destinationFolder, selectedDependencies);
  await ensureExternalAssetImported(imported.path, 'model', importedAssetLifecycleBridge);
  return imported;
};

const waitForImportedAsset = async (relativePath: string, label = 'asset'): Promise<ImportedHostAsset> => {
  const deadline = Date.now() + 15_000;
  const normalized = normalizedAssetPath(relativePath);
  while (Date.now() < deadline) {
    const response = (await ipcRenderer.invoke('host:query', 'project.assets', {})) as
      ProjectAssetsResponse | undefined;
    if (response?.succeeded && response.payload?.assets) {
      const asset = response.payload.assets.find((candidate) => normalizedAssetPath(candidate.path) === normalized);
      if (asset?.state === 'ready') return asset;
      if (asset?.state === 'failed') throw new Error(asset.diagnostic || `${label} import failed: ${relativePath}`);
    }
    await sleep(75);
  }
  throw new Error(`Timed out waiting for ${label} import: ${relativePath}`);
};

const replayImportedAssetDrop = (
  target: Element,
  asset: ImportedHostAsset,
  type = asset.typeId,
  coordinates?: { clientX: number; clientY: number },
): void => {
  if (!target.isConnected) return;
  const transfer = new DataTransfer();
  transfer.setData(
    arcAssetDragMime,
    JSON.stringify({
      guid: asset.guid,
      type,
      pathHint: asset.path,
    }),
  );
  target.dispatchEvent(
    new DragEvent('drop', {
      bubbles: true,
      cancelable: true,
      dataTransfer: transfer,
      clientX: coordinates?.clientX ?? 0,
      clientY: coordinates?.clientY ?? 0,
    }),
  );
};

const externalTextureFiles = (event: DragEvent): File[] =>
  Array.from(event.dataTransfer?.files ?? []).filter((file) => {
    const sourcePath = webUtils.getPathForFile(file);
    return Boolean(sourcePath && isSupportedTexturePath(sourcePath));
  });

const externalModelFiles = (event: DragEvent): File[] =>
  Array.from(event.dataTransfer?.files ?? []).filter((file) => {
    const sourcePath = webUtils.getPathForFile(file);
    return Boolean(sourcePath && isSupportedModelPath(sourcePath));
  });

const installExternalAssetDropHandling = (): void => {
  window.addEventListener('dragover', (event) => {
    if (!event.dataTransfer?.types.includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
  });

  window.addEventListener('drop', (event) => {
    const files = externalTextureFiles(event);
    const modelFiles = externalModelFiles(event);
    if (!files.length && !modelFiles.length) return;
    const target = event.target instanceof Element ? event.target : null;
    if (modelFiles.length && target?.closest('.content-browser-v2')) return;
    event.preventDefault();

    const pickerTarget = target?.closest('.asset-reference-control') ?? null;
    const viewportTarget = target?.closest('.arc-viewport-body') ?? null;
    const dropCoordinates = { clientX: event.clientX, clientY: event.clientY };
    void (async () => {
      try {
        let pickerImport: ExternalTextureImportResult | null = null;
        for (const file of files) {
          const imported = await importDroppedTexture(file);
          pickerImport ??= pickerTarget ? imported : null;
        }
        if (pickerTarget && pickerImport) {
          const asset = await waitForImportedAsset(pickerImport.path, 'texture');
          // Asset publication emits asset.changed; give React one refresh turn so the
          // existing AssetPicker candidate list contains the newly imported texture.
          await sleep(75);
          replayImportedAssetDrop(pickerTarget, asset);
        }

        if (viewportTarget) {
          for (const file of modelFiles) {
            const imported = await importDroppedModel(file);
            const modelAsset = await waitForImportedAsset(imported.path, 'model');
            await sleep(75);
            replayImportedAssetDrop(viewportTarget, modelAsset, 'mesh', dropCoordinates);
          }
        }
      } catch (error) {
        console.error('[ARC] External asset import failed', error);
      }
    })();
  });
};

const assetSourceBridge = createAssetSourceBridge((channel, ...args) => ipcRenderer.invoke(channel, ...args));

const arcApi = {
  getVersion: (): Promise<string> => ipcRenderer.invoke('app:getVersion'),
  getStartupState: (): Promise<ArcStartupState> => ipcRenderer.invoke('editor:getStartupState'),
  assetSources: assetSourceBridge,
  projects: {
    snapshot: (): Promise<ArcProjectBrowserSnapshot | null> => ipcRenderer.invoke('project:snapshot'),
    open: (
      candidate: string,
      options: { readOnly?: boolean; upgrade?: boolean } = {},
    ): Promise<ArcProjectOperationResult> => ipcRenderer.invoke('project:open', candidate, options),
    close: (): Promise<ArcProjectOperationResult> => ipcRenderer.invoke('project:close'),
    launchMatchingEngine: (candidate: string): Promise<ArcProjectOperationResult> =>
      ipcRenderer.invoke('project:launchMatchingEngine', candidate),
    create: (request: ArcCreateProjectRequest): Promise<ArcProjectOperationResult> =>
      ipcRenderer.invoke('project:create', request),
    clone: (request: ArcCloneProjectRequest): Promise<ArcProjectOperationResult> =>
      ipcRenderer.invoke('project:clone', request),
    removeRecent: (descriptorPath: string): Promise<void> => ipcRenderer.invoke('project:removeRecent', descriptorPath),
    delete: (descriptorPath: string): Promise<ArcProjectOperationResult> =>
      ipcRenderer.invoke('project:delete', descriptorPath),
    readText: (path: string, scope: 'project' | 'builtin' = 'project'): Promise<ProjectTextFile> =>
      scope === 'builtin'
        ? Promise.resolve(
            readBuiltinTextFile(path, {
              environmentRoot: process.env.ARC_BUILTIN_ASSETS_PATH,
              resourcesPath: process.resourcesPath,
              cwd: process.cwd(),
            }),
          )
        : ipcRenderer.invoke('project:readText', path),
    writeText: (path: string, text: string): Promise<{ succeeded: boolean }> =>
      ipcRenderer.invoke('project:writeText', path, text),
    createAsset: (request: {
      path: string;
      text: string;
      kind: 'material' | 'materialInstance' | 'materialFunction' | 'flow' | 'shader';
    }): Promise<{
      guid: string;
      path: string;
      sourcePath: string;
      kind: 'material' | 'materialInstance' | 'materialFunction' | 'flow' | 'shader';
      typeId?: string;
      importerId?: string;
      scope?: 'project';
      readOnly?: boolean;
      state?: string;
    }> => ipcRenderer.invoke('project:createAsset', request),
    importTexture: (file: File, destinationFolder?: string): Promise<ExternalTextureImportResult> =>
      importDroppedTexture(file, destinationFolder),
    analyzeModelImport: (file: File): Promise<ExternalModelImportPlan> => Promise.resolve(analyzeDroppedModel(file)),
    importModel: (
      file: File,
      destinationFolder?: string,
      selectedDependencies?: readonly string[],
    ): Promise<ExternalModelImportResult> => importDroppedModel(file, destinationFolder, selectedDependencies),
  },
  settings: {
    project: {
      browseThumbnail: (): Promise<string | null> => ipcRenderer.invoke('projectSettings:browseThumbnail'),
      describe: (): Promise<ProjectSettingsSnapshot['catalog']> => ipcRenderer.invoke('projectSettings:describe'),
      read: (): Promise<ProjectSettingsSnapshot> => ipcRenderer.invoke('projectSettings:read'),
      apply: (request: ProjectSettingsApplyRequest): Promise<ProjectSettingsApplyResult> =>
        ipcRenderer.invoke('projectSettings:apply', request),
      onChanged: (callback: () => void): (() => void) => {
        const listener = () => callback();
        ipcRenderer.on('projectSettings:changed', listener);
        return () => ipcRenderer.removeListener('projectSettings:changed', listener);
      },
    },
    // Local editor preferences remain separate from source-controlled project settings.
    snapshot: (): Promise<EditorSettingsSnapshot | null> => ipcRenderer.invoke('settings:snapshot'),
    openAndroidSdkManager: (): Promise<{ succeeded: boolean; error: string }> =>
      ipcRenderer.invoke('settings:openAndroidSdkManager'),
    update: (
      scope: 'user' | 'project',
      changes: Record<string, unknown>,
      expectedRevision: number,
    ): Promise<EditorSettingsSnapshot | null> =>
      ipcRenderer.invoke('settings:update', scope, changes, expectedRevision),
  },
  sourceControl: {
    snapshot: (): Promise<SourceControlSnapshot | undefined> => ipcRenderer.invoke('vcs:snapshot'),
    diff: (path: string, staged = false): Promise<SourceControlResult | undefined> =>
      ipcRenderer.invoke('vcs:diff', path, staged),
    stage: (paths: string[]): Promise<SourceControlResult | undefined> => ipcRenderer.invoke('vcs:stage', paths),
    unstage: (paths: string[]): Promise<SourceControlResult | undefined> => ipcRenderer.invoke('vcs:unstage', paths),
    discard: (paths: string[]): Promise<SourceControlResult | undefined> => ipcRenderer.invoke('vcs:discard', paths),
    checkout: (reference: string): Promise<SourceControlResult | undefined> =>
      ipcRenderer.invoke('vcs:checkout', reference),
    pull: (): Promise<SourceControlResult | undefined> => ipcRenderer.invoke('vcs:pull'),
    push: (): Promise<SourceControlResult | undefined> => ipcRenderer.invoke('vcs:push'),
    commit: (message: string): Promise<SourceControlResult | undefined> => ipcRenderer.invoke('vcs:commit', message),
  },
  recovery: {
    snapshot: (projectGuid?: string, projectRoot?: string): Promise<RecoverySnapshot | null> =>
      ipcRenderer.invoke('recovery:snapshot', projectGuid, projectRoot),
    restore: (id: string): Promise<unknown> => ipcRenderer.invoke('recovery:restore', id),
    discard: (id: string): Promise<boolean> => ipcRenderer.invoke('recovery:discard', id) ?? false,
  },
  extensions: {
    snapshot: (force = false): Promise<ArcExtensionSnapshot | null> => ipcRenderer.invoke('extensions:snapshot', force),
    executeCommand: (id: string, arguments_: unknown[] = []): Promise<unknown> =>
      ipcRenderer.invoke('extensions:executeCommand', id, arguments_),
  },
  build: {
    monitorSnapshot: (): Promise<BuildMonitorSnapshot> => ipcRenderer.invoke('buildMonitor:snapshot'),
    history: (offset = 0, limit = 50): Promise<BuildHistoryPage> =>
      ipcRenderer.invoke('buildMonitor:history', offset, limit),
    historyDetails: (runId: string, logCursor = 0, eventCursor = 0): Promise<BuildHistoryDetail | null> =>
      ipcRenderer.invoke('buildMonitor:historyDetails', runId, logCursor, eventCursor),
    clearHistory: (): Promise<void> => ipcRenderer.invoke('buildMonitor:clearHistory'),
    revealArtifact: (runId: string, artifactPath: string): Promise<string> =>
      ipcRenderer.invoke('buildMonitor:revealArtifact', runId, artifactPath),
    onMonitorEvent: (callback: (event: BuildMonitorEvent) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, event: BuildMonitorEvent) => callback(event);
      ipcRenderer.on('buildMonitor:event', listener);
      return () => ipcRenderer.removeListener('buildMonitor:event', listener);
    },
    cookOptions: (): Promise<CookWorkflowOptions | null> => ipcRenderer.invoke('workflow:cookOptions'),
    executeWorkflow: (request: WorkflowRequest, authority?: string): Promise<WorkflowRun> =>
      ipcRenderer.invoke('workflow:execute', request, authority),
    workflowSnapshot: (): Promise<WorkflowExecutionSnapshot | null> => ipcRenderer.invoke('workflow:snapshot'),
    cancelWorkflow: (requestId: string): Promise<void> => ipcRenderer.invoke('workflow:cancel', requestId),
    onWorkflowState: (callback: (snapshot: WorkflowExecutionSnapshot) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, snapshot: WorkflowExecutionSnapshot) => callback(snapshot);
      ipcRenderer.on('workflow:state', listener);
      return () => ipcRenderer.removeListener('workflow:state', listener);
    },
    plan: (request: WorkflowRequest): Promise<WorkflowPlan> => ipcRenderer.invoke('build:plan', request),
    snapshot: (): Promise<ArcBuildSnapshot | null> => ipcRenderer.invoke('build:snapshot'),
    execute: (request: ArcBuildRequest): Promise<ArcBuildSnapshot | null> =>
      ipcRenderer.invoke('build:execute', request),
    openDiagnostic: (file: string, line?: number, column?: number): Promise<string> =>
      ipcRenderer.invoke('build:openDiagnostic', file, line, column),
    onState: (callback: (snapshot: ArcBuildSnapshot) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, snapshot: ArcBuildSnapshot) => callback(snapshot);
      ipcRenderer.on('build:state', listener);
      return () => ipcRenderer.removeListener('build:state', listener);
    },
  },
  livePlay: {
    snapshot: (): Promise<WindowsLivePlaySnapshot | null> => ipcRenderer.invoke('livePlay:snapshot'),
    diagnosticsSnapshot: (): Promise<LivePlayDiagnosticsSnapshot | null> =>
      ipcRenderer.invoke('livePlay:diagnosticsSnapshot'),
    contentServerSnapshot: (): Promise<EditorContentServerSnapshot | null> =>
      ipcRenderer.invoke('livePlay:contentServerSnapshot'),
    onDiagnostics: (callback: (snapshot: LivePlayDiagnosticsSnapshot) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, snapshot: LivePlayDiagnosticsSnapshot) => callback(snapshot);
      ipcRenderer.on('livePlay:diagnostics', listener);
      return () => ipcRenderer.removeListener('livePlay:diagnostics', listener);
    },
    start: (): Promise<WindowsLivePlaySnapshot> => ipcRenderer.invoke('livePlay:start'),
    stop: (): Promise<WindowsLivePlaySnapshot> => ipcRenderer.invoke('livePlay:stop'),
    authoritySnapshot: (guid: string, sessionId: string, instanceId: string): Promise<AuthoritySnapshot | null> =>
      ipcRenderer.invoke('livePlay:authoritySnapshot', { guid, sessionId, instanceId }),
    requestAuthority: (
      guid: string,
      sessionId: string,
      instanceId: string,
      action: AuthorityAction,
    ): Promise<boolean> => ipcRenderer.invoke('livePlay:authorityRequest', { guid, sessionId, instanceId, action }),
    /** Read-only native inspection: never routes to the authoring host. */
    inspect: (entity: LivePlayEntity, typeId: string): Promise<string | null> =>
      ipcRenderer.invoke('livePlay:inspect', { entity, component: { typeId, schemaVersion: 1 } }),
    latestHierarchy: (): Promise<Extract<LivePlayMessage, { type: 'hierarchy.snapshot' }> | null> =>
      ipcRenderer.invoke('livePlay:inspectionSnapshot'),
    latestHierarchyState: (): Promise<LivePlayHierarchyState | null> =>
      ipcRenderer.invoke('livePlay:inspectionStateSnapshot'),
    onMessage: (callback: (message: LivePlayMessage) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, message: LivePlayMessage) => callback(message);
      ipcRenderer.on('livePlay:message', listener);
      return () => ipcRenderer.removeListener('livePlay:message', listener);
    },
    onState: (callback: (snapshot: WindowsLivePlaySnapshot) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, snapshot: WindowsLivePlaySnapshot) => callback(snapshot);
      ipcRenderer.on('livePlay:state', listener);
      return () => ipcRenderer.removeListener('livePlay:state', listener);
    },
  },
  host: {
    reconnect: (): Promise<ArcStartupState> => ipcRenderer.invoke('host:reconnect'),
    query: (type: string, payload: Record<string, unknown> = {}): Promise<unknown> =>
      ipcRenderer.invoke('host:query', type, payload),
    command: (type: string, payload: Record<string, unknown> = {}, edit?: HostEditTransaction): Promise<unknown> =>
      ipcRenderer.invoke('host:command', type, payload, edit),
    onLog: (callback: (event: ArcHostLogEvent) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, logEvent: ArcHostLogEvent) => callback(logEvent);
      ipcRenderer.on('host:log', listener);
      return () => ipcRenderer.removeListener('host:log', listener);
    },
    onEvent: (callback: (event: ArcHostEvent) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, hostEvent: ArcHostEvent) => callback(hostEvent);
      ipcRenderer.on('host:event', listener);
      return () => ipcRenderer.removeListener('host:event', listener);
    },
  },
  aiGateway: {
    status: (): Promise<ArcAiGatewayStatus | null> => ipcRenderer.invoke('ai-gateway:status'),
    approve: (requestId: string): Promise<boolean> => ipcRenderer.invoke('ai-gateway:approve', requestId),
    deny: (requestId: string): Promise<boolean> => ipcRenderer.invoke('ai-gateway:deny', requestId),
    revoke: (clientId: string): Promise<void> => ipcRenderer.invoke('ai-gateway:revoke', clientId),
    cancelEdit: (sessionId: string, clientId: string): Promise<unknown> =>
      ipcRenderer.invoke('ai-gateway:cancelEdit', sessionId, clientId),
    undoLastEdit: (): Promise<unknown> => ipcRenderer.invoke('ai-gateway:undoLastEdit'),
    onStatus: (callback: (status: ArcAiGatewayStatus) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, status: ArcAiGatewayStatus) => callback(status);
      ipcRenderer.on('ai-gateway:status', listener);
      return () => ipcRenderer.removeListener('ai-gateway:status', listener);
    },
  },
  dialog: {
    openProject: (): Promise<string | null> => ipcRenderer.invoke('dialog:openProject'),
    projectDestination: (title?: string): Promise<string | null> =>
      ipcRenderer.invoke('dialog:projectDestination', title),
    openScene: (options: OpenSceneDialogOptions = {}): Promise<OpenSceneDialogResult> =>
      ipcRenderer.invoke('dialog:openScene', options),
    saveScene: (): Promise<SaveSceneDialogResult> => ipcRenderer.invoke('dialog:saveScene'),
    createPrefab: (entity: { index: number; generation: number }): Promise<PrefabDialogResult> =>
      ipcRenderer.invoke('dialog:createPrefab', entity),
    instantiatePrefab: (parent?: { index: number; generation: number }): Promise<PrefabDialogResult> =>
      ipcRenderer.invoke('dialog:instantiatePrefab', parent),
  },
  viewport: {
    create: (bounds: NativeViewportBounds): Promise<unknown> => ipcRenderer.invoke('viewport:create', bounds),
    attach: (bounds: NativeViewportBounds): Promise<unknown> => ipcRenderer.invoke('viewport:attach', bounds),
    resize: (bounds: NativeViewportBounds): Promise<unknown> => ipcRenderer.invoke('viewport:resize', bounds),
    detach: (viewportId: string): Promise<unknown> => ipcRenderer.invoke('viewport:detach', viewportId),
    cameraInput: (input: ViewportCameraInput): Promise<unknown> => ipcRenderer.invoke('viewport:cameraInput', input),
    setVisibility: (viewportId: string, visible: boolean): Promise<unknown> =>
      ipcRenderer.invoke('viewport:setVisibility', viewportId, visible),
    pointer: (input: ViewportPointerInput): Promise<unknown> => ipcRenderer.invoke('viewport:pointer', input),
    key: (input: Record<string, unknown>): Promise<unknown> => ipcRenderer.invoke('viewport:key', input),
    registerSurface: (viewportId: string, elementId: string): void => {
      sharedViewportSurfaces.set(viewportId, elementId);
      sharedViewportLastFrames.delete(viewportId);
    },
    unregisterSurface: (viewportId: string): void => {
      sharedViewportSurfaces.delete(viewportId);
      sharedViewportLastFrames.delete(viewportId);
    },
  },
  nativeWindow: {
    minimize: (): Promise<void> => ipcRenderer.invoke('nativeWindow:minimize'),
    toggleMaximize: (): Promise<boolean> => ipcRenderer.invoke('nativeWindow:toggleMaximize'),
    close: (): Promise<void> => ipcRenderer.invoke('nativeWindow:close'),
    respondToClose: (choice: 'save' | 'discard' | 'cancel'): void =>
      ipcRenderer.send('nativeWindow:closeResponse', choice),
    onCloseRequested: (callback: (request: { sceneName: string }) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, request: { sceneName: string }) => callback(request);
      ipcRenderer.on('nativeWindow:closeRequested', listener);
      return () => ipcRenderer.removeListener('nativeWindow:closeRequested', listener);
    },
    isMaximized: (): Promise<boolean> => ipcRenderer.invoke('nativeWindow:isMaximized'),
    onMaximizedChanged: (callback: (maximized: boolean) => void): (() => void) => {
      const listener = (_event: Electron.IpcRendererEvent, maximized: boolean) => callback(maximized);
      ipcRenderer.on('nativeWindow:maximizedChanged', listener);
      return () => ipcRenderer.removeListener('nativeWindow:maximizedChanged', listener);
    },
  },
};

contextBridge.exposeInMainWorld('arc', arcApi);
installExternalAssetDropHandling();

type AuthorityAction = 'override' | 'release';
type AuthoritySnapshot = {
  available: boolean;
  state: 'runtime' | 'acquiring' | 'held' | 'releasing' | 'unknown';
};

export type ArcApi = typeof arcApi;
