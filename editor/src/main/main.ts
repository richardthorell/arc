import {
  deliverSharedViewportTexture,
  forgetWindowViewportEntries,
  settleSharedViewportOperations,
} from './sharedViewportLifecycle';
import {
  app,
  BrowserWindow,
  dialog,
  ipcMain,
  Menu,
  nativeImage,
  powerMonitor,
  screen,
  sharedTexture,
  shell,
} from 'electron';
import type { WebFrameMain } from 'electron';
import { SharedViewportTransfers } from './sharedViewportTransfer';
import { sharedViewportTransferAckChannel } from '../common/sharedViewportTransfer';
import { spawn } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import type { ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { EditorAgentHarness } from './editorAgentHarness';
import { BuiltInAgentAdapter } from './builtInAgentAdapter';
import { installBuiltInAgentIpc } from './builtInAgentIpc';
import { AiGatewayServer } from './aiGatewayServer';
import { ProjectAssetWorkspace } from './projectAssetWorkspace';
import { ProjectService } from './projectService';
import { RecoveryService } from './recoveryService';
import { ExtensionService } from './extensionService';
import { SettingsService } from './settingsService';
import { AndroidTargetService } from './androidTargetService';
import type { AndroidTargetReference } from '../common/androidDeviceTypes';
import { SourceControlService } from './sourceControlService';
import { BuildService } from './buildService';
import { WindowsLivePlaySession, resolvePublishedWindowsLivePlay } from './windowsLivePlaySession';
import { selectWindowsLivePlayProfile } from './windowsLivePlayProfile';
import { WindowsPlayPreparation } from './windowsPlayPreparation';
import { livePlayInspectPayloadSchema } from '../common/livePlayProtocol';
import { emptyLivePlayHierarchy } from '../common/livePlayHierarchyState';
import { LivePlayHierarchyRecovery } from './livePlayHierarchyRecovery';
import { LivePlaySceneBaselineStore } from './livePlaySceneBaseline';
import { EditorCookedContentServer } from './editorCookedContentServer';
import { LivePlayContentPublication } from './livePlayContentPublication';
import { resolveWorkflowCooker } from './cookWorkflowService';
import { LivePlayAuthoringEdits } from './livePlayAuthoringEdits';
import { BuildMonitorService } from './buildMonitorService';
import { resolveBuildArtifactPath } from './buildArtifactAccess';
import { ProjectSettingsService } from './projectSettingsService';
import { webpDimensions } from './projectThumbnail';
import type { ProjectSettingsApplyRequest } from '../common/projectSettingsTypes';
import { resolveWindowsBuildEnvironment } from './windowsBuildWorkflow';
import type { ArcBuildRequest } from '../common/buildTypes';
import type { WorkflowRequest } from '../common/projectWorkflowTypes';
import type { ArcCloneProjectRequest, ArcCreateProjectRequest } from '../common/projectTypes';
import { PerformanceDiagnostics } from './performanceDiagnostics';
import { androidToolchainSettingKeys } from './androidToolchain';
import { resolveAndroidSdkManagerLauncher } from './androidSdkManager';
import { openAndroidDeviceManager } from './androidDeviceManager';

const isDevelopment = !app.isPackaged;
const performanceDiagnostics = new PerformanceDiagnostics({
  enabled: process.env.ARC_EDITOR_PERF === '1' || app.commandLine.hasSwitch('perf-diagnostics'),
  slowOperationMs: Number(process.env.ARC_EDITOR_PERF_SLOW_MS ?? 50),
});
performanceDiagnostics.mark('main process started');
const isCiSmoke =
  Boolean(process.env.ARC_CI_SMOKE_LOG) || process.argv.includes('--ci-smoke') || app.commandLine.hasSwitch('ci-smoke');
const isQuickStart = process.argv.includes('--quick-start') || app.commandLine.hasSwitch('quick-start');
let ciSmokeProjectRoot: string | null = null;

declare const MAIN_WINDOW_VITE_DEV_SERVER_URL: string | undefined;
declare const MAIN_WINDOW_VITE_NAME: string;

let mainWindow: BrowserWindow | null = null;
let hostClient: ArcHostClient | null = null;
let agentHarness: EditorAgentHarness | null = null;
let builtInAgentAdapter: BuiltInAgentAdapter | null = null;
let disposeBuiltInAgentIpc: (() => void) | null = null;
let aiGateway: AiGatewayServer | null = null;
let projectService: ProjectService | null = null;
let settingsService: SettingsService | null = null;
let androidTargetService: AndroidTargetService | null = null;
let sourceControlService: SourceControlService | null = null;
let recoveryService: RecoveryService | null = null;
let extensionService: ExtensionService | null = null;
let buildService: BuildService | null = null;
let livePlaySession: WindowsLivePlaySession | null = null;
const livePlayPreparation = new WindowsPlayPreparation();

async function stopWindowsLivePlay() {
  return livePlayPreparation.stop(async () => livePlaySession?.stop(), stopLivePlayContentServer);
}
let latestLivePlayHierarchy = emptyLivePlayHierarchy();
let hierarchyRecovery: LivePlayHierarchyRecovery | null = null;
let livePlayBaselines: LivePlaySceneBaselineStore | null = null;
let livePlayContentServer: EditorCookedContentServer | null = null;
let livePlayContentPublication: LivePlayContentPublication | null = null;
let livePlayContentStopping: Promise<void> | null = null;
let livePlayAuthoringEdits: LivePlayAuthoringEdits | null = null;
let projectSettingsService: ProjectSettingsService | null = null;
let allowWindowClose = false;
let closeConfirmationPending = false;
let closeChoiceResolve: ((choice: 'save' | 'discard' | 'cancel') => void) | null = null;
let shutdownPending = false;
let shutdownComplete = false;
let fatalHostExitPending = false;

function parseAuthorityRequest(raw: unknown) {
  if (!raw || typeof raw !== 'object') return null;
  const value = raw as Record<string, unknown>;
  if (
    typeof value.guid !== 'string' ||
    !/^(?:[a-f\d]{32}|[a-f\d]{8}(?:-[a-f\d]{4}){3}-[a-f\d]{12})$/iu.test(value.guid) ||
    typeof value.sessionId !== 'string' ||
    typeof value.instanceId !== 'string' ||
    value.sessionId.length > 128 ||
    value.instanceId.length > 128 ||
    (value.action !== undefined && value.action !== 'override' && value.action !== 'release')
  )
    return null;
  return {
    guid: value.guid,
    sessionId: value.sessionId,
    instanceId: value.instanceId,
    action: value.action as 'override' | 'release' | undefined,
  };
}

async function stopLivePlayContentServer(): Promise<void> {
  if (livePlayContentStopping) return livePlayContentStopping;
  const publication = livePlayContentPublication;
  livePlayContentPublication = null;
  const server = livePlayContentServer;
  livePlayContentServer = null;
  // Stop cooker work and wait for any in-flight private file access before
  // closing the listener and deleting the L1.3 baseline directory.
  const stopping = (async () => {
    try {
      await publication?.cancel();
    } finally {
      await server?.stop();
    }
  })();
  livePlayContentStopping = stopping;
  try {
    await stopping;
  } finally {
    if (livePlayContentStopping === stopping) livePlayContentStopping = null;
  }
}

const activeWindow = (): BrowserWindow | null => (mainWindow && !mainWindow.isDestroyed() ? mainWindow : null);

const rendererFrameForWindow = (target: BrowserWindow): WebFrameMain | null => {
  try {
    if (target.isDestroyed() || target.webContents.isDestroyed()) return null;
    const frame = target.webContents.mainFrame;
    return frame && !frame.isDestroyed() ? frame : null;
  } catch {
    // Electron can dispose WebFrameMain between lifecycle callbacks. Treat the
    // renderer as temporarily unavailable instead of surfacing an exception.
    return null;
  }
};

const sendToRenderer = (target: BrowserWindow, channel: string, ...args: unknown[]): boolean => {
  try {
    if (!rendererFrameForWindow(target)) return false;
    target.webContents.send(channel, ...args);
    return true;
  } catch {
    // webContents.send resolves through the current main frame and can race a
    // renderer teardown even after the readiness check above.
    return false;
  }
};

const sendToActiveRenderer = (channel: string, ...args: unknown[]): boolean => {
  const target = activeWindow();
  return target ? sendToRenderer(target, channel, ...args) : false;
};

const isDisposedRendererError = (error: unknown): boolean => {
  const message = error instanceof Error ? error.message : String(error);
  return /render frame was disposed|webframemain|object has been destroyed/i.test(message);
};

const describeHostExit = (code: number | null, signal: NodeJS.Signals | null): string => {
  if (process.platform === 'win32' && code !== null) {
    const unsignedCode = code >>> 0;
    const hexCode = `0x${unsignedCode.toString(16).toUpperCase().padStart(8, '0')}`;
    if (unsignedCode === 0xc0000005) return `Windows exception ${hexCode} (access violation)`;
    if (unsignedCode >= 0x80000000) return `Windows exception ${hexCode}`;
  }
  if (code !== null) return `exit code ${code}`;
  if (signal) return `signal ${signal}`;
  return 'an unknown process error';
};

const showFatalHostExit = (exitReason: string, lastError: string): void => {
  if (isCiSmoke || shutdownPending || shutdownComplete || fatalHostExitPending) return;
  fatalHostExitPending = true;

  const detail = [
    `The ARC native rendering host stopped unexpectedly (${exitReason}).`,
    lastError ? `Last host error: ${lastError}` : '',
    'The editor cannot continue safely and will close.',
  ]
    .filter(Boolean)
    .join('\n\n');

  const options = {
    type: 'error' as const,
    title: 'ARC Native Host Crashed',
    message: 'The ARC native rendering host crashed.',
    detail,
    buttons: ['Close ARC Editor'],
    defaultId: 0,
    noLink: true,
  };
  const target = activeWindow();
  const prompt = target ? dialog.showMessageBox(target, options) : dialog.showMessageBox(options);
  void prompt.finally(() => {
    allowWindowClose = true;
    app.quit();
  });
};

const resolveProjectFile = (relativePath: string): string => {
  const project = projectService?.active();
  if (!project) throw new Error('No project is open');
  const projectRoot = fs.realpathSync(project.projectRoot);
  const normalized = relativePath.replaceAll('\\', '/').replace(/^\/+/, '');
  if (!normalized || normalized === '..' || normalized.startsWith('../') || path.isAbsolute(normalized))
    throw new Error('Project file path must be relative');
  const resolved = path.resolve(projectRoot, normalized);
  const relative = path.relative(projectRoot, resolved);
  if (!relative || relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative))
    throw new Error('Project file path escapes the project');
  const containmentTarget = fs.existsSync(resolved)
    ? fs.realpathSync(resolved)
    : fs.realpathSync(path.dirname(resolved));
  const realRelative = path.relative(projectRoot, containmentTarget);
  if (realRelative === '..' || realRelative.startsWith(`..${path.sep}`) || path.isAbsolute(realRelative))
    throw new Error('Project file path resolves outside the project');
  return resolved;
};

export type HostResponse = {
  kind: 'response';
  requestId: number;
  succeeded: boolean;
  error: string;
  payload: unknown;
  sceneRevision: number;
  worldEpoch: number;
  frameRevision: number;
};

type HostEvent = {
  kind: 'event';
  sequence: number;
  type: string;
  entity: { index: number; generation: number };
  message: string;
  payload: unknown;
};

type HostLogLevel = 'info' | 'warning' | 'error' | 'debug';

type HostLogEvent = {
  level: HostLogLevel;
  source: string;
  message: string;
  timestamp: string;
};

type NativeViewportBounds = {
  viewportId: string;
  x: number;
  y: number;
  width: number;
  height: number;
  devicePixelRatio?: number;
};

type ScaledViewportBounds = Omit<NativeViewportBounds, 'devicePixelRatio'>;

type SharedViewportFrame = {
  viewportId: string;
  frameId: number;
  generation: number;
  width: number;
  height: number;
  format: 'bgra' | 'rgba' | 'rgbaf16';
  handleType: 'win32NtHandle';
  handle: string;
  producerComplete: boolean;
};

const sharedViewportEnabled = process.platform === 'win32' && process.env.ARC_NATIVE_VIEWPORT !== '1';
const connectedViewportMode = (): 'streamed' | 'native' => (sharedViewportEnabled ? 'streamed' : 'native');
const sharedViewportTargets = new Map<string, number>();
const sharedViewportPresented = new Set<string>();
const sharedViewportTransfers = new SharedViewportTransfers();
const sharedViewportFailures = new Map<string, string>();
const sharedViewportPresentationTails = new Map<string, Promise<void>>();
const sharedViewportOutstandingReleases = new Map<string, Set<Promise<void>>>();
const sharedViewportQuiescing = new Set<string>();

const trackSharedViewportRelease = (viewportId: string): { released: Promise<void>; complete: () => void } => {
  let completeRelease!: () => void;
  const released = new Promise<void>((resolve) => {
    completeRelease = resolve;
  });
  const releases = sharedViewportOutstandingReleases.get(viewportId) ?? new Set<Promise<void>>();
  releases.add(released);
  sharedViewportOutstandingReleases.set(viewportId, releases);
  const complete = () => {
    completeRelease();
    releases.delete(released);
    if (releases.size === 0) sharedViewportOutstandingReleases.delete(viewportId);
  };
  return { released, complete };
};

const waitForSharedViewportRelease = async (viewportIds: readonly string[], timeoutMs = 250): Promise<void> => {
  const releases = viewportIds.flatMap((viewportId) => [...(sharedViewportOutstandingReleases.get(viewportId) ?? [])]);
  await settleSharedViewportOperations(releases, timeoutMs);
};

const setWindowSharedViewportsVisible = (target: BrowserWindow, visible: boolean): void => {
  if (!hostClient || target.isDestroyed()) return;
  const webContentsId = target.webContents.id;
  for (const [viewportId, targetWebContentsId] of sharedViewportTargets) {
    if (targetWebContentsId !== webContentsId) continue;
    void hostClient.command('viewport.setVisibility', { viewportId, visible }).catch(() => undefined);
  }
};

const quiesceSharedViewportsForWindow = async (target: BrowserWindow): Promise<void> => {
  if (target.isDestroyed()) return;
  const webContentsId = target.webContents.id;
  const viewportIds = [...sharedViewportTargets]
    .filter(([, targetWebContentsId]) => targetWebContentsId === webContentsId)
    .map(([viewportId]) => viewportId);
  if (viewportIds.length === 0) return;

  viewportIds.forEach((viewportId) => sharedViewportQuiescing.add(viewportId));
  if (hostClient)
    await settleSharedViewportOperations(
      viewportIds.map((viewportId) => hostClient!.command('viewport.setVisibility', { viewportId, visible: false })),
      1000,
    );

  // Drain sends that were already queued before visibility reached the native
  // host, then wait briefly for Chromium to release renderer-side references.
  const tails = viewportIds
    .map((viewportId) => sharedViewportPresentationTails.get(viewportId))
    .filter((tail): tail is Promise<void> => Boolean(tail));
  if (!(await settleSharedViewportOperations(tails)))
    console.warn('Shared viewport delivery did not settle before window close; retaining normal texture ownership');
  await waitForSharedViewportRelease(viewportIds);
};

const setAllSharedViewportsVisible = (visible: boolean): void => {
  if (!hostClient) return;
  for (const viewportId of sharedViewportTargets.keys())
    void hostClient.command('viewport.setVisibility', { viewportId, visible }).catch(() => undefined);
};

const forgetSharedViewportsForWindow = (webContentsId: number): void => {
  forgetWindowViewportEntries(webContentsId, sharedViewportTargets, [
    sharedViewportPresented,
    sharedViewportFailures,
    sharedViewportPresentationTails,
    sharedViewportOutstandingReleases,
    sharedViewportQuiescing,
  ]);
};

const sharedViewportWindow = (viewportId: string): BrowserWindow | null => {
  const webContentsId = sharedViewportTargets.get(viewportId);
  if (webContentsId === undefined) return activeWindow();
  return (
    BrowserWindow.getAllWindows().find((window) => !window.isDestroyed() && window.webContents.id === webContentsId) ??
    null
  );
};

const presentSharedViewportFrame = async (event: HostEvent): Promise<void> => {
  const candidate = event.payload as Partial<SharedViewportFrame>;
  if (
    typeof candidate.viewportId !== 'string' ||
    typeof candidate.handle !== 'string' ||
    typeof candidate.frameId !== 'number' ||
    typeof candidate.generation !== 'number' ||
    typeof candidate.width !== 'number' ||
    typeof candidate.height !== 'number'
  )
    return;

  const frame = candidate as SharedViewportFrame;
  const trackedRelease = trackSharedViewportRelease(frame.viewportId);
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    trackedRelease.complete();
    void hostClient
      ?.command('viewport.frameReleased', {
        viewportId: frame.viewportId,
        frameId: frame.frameId,
        generation: frame.generation,
        consumerHandle: frame.handle,
      })
      .catch(() => undefined);
  };

  const target = sharedViewportWindow(frame.viewportId);
  if (
    sharedViewportQuiescing.has(frame.viewportId) ||
    !target ||
    target.isDestroyed() ||
    target.isMinimized() ||
    !target.isVisible() ||
    !rendererFrameForWindow(target)
  ) {
    // Producer slots must always be returned, even while Chromium has no live
    // renderer frame (minimize, reload, sleep, crash, or window teardown).
    release();
    return;
  }

  try {
    await deliverSharedViewportTexture(
      (allReferencesReleased) => {
        const nativeHandle = BigInt(frame.handle);
        const handle = Buffer.alloc(8);
        handle.writeBigUInt64LE(nativeHandle);
        return sharedTexture.importSharedTexture({
          textureInfo: {
            codedSize: { width: frame.width, height: frame.height },
            pixelFormat: frame.format ?? 'bgra',
            handle: { ntHandle: handle },
            timestamp: frame.frameId,
          },
          allReferencesReleased,
        });
      },
      async (imported) => {
        // Re-read the frame immediately before delivery because navigation or a
        // display/power transition may dispose it after the earlier guard.
        const rendererFrame = rendererFrameForWindow(target);
        if (!rendererFrame) return;
        await sharedViewportTransfers.deliver(rendererFrame, imported, {
          viewportId: frame.viewportId,
          frameId: frame.frameId,
          generation: frame.generation,
          width: frame.width,
          height: frame.height,
        });
        if (!sharedViewportPresented.has(frame.viewportId)) {
          sharedViewportPresented.add(frame.viewportId);
          sendHostLog({
            level: 'info',
            source: 'viewport.sharedTexture',
            message: `Shared GPU viewport '${frame.viewportId}' is active`,
          });
        }
      },
      release,
    );
  } catch (error) {
    if (isDisposedRendererError(error)) {
      // This is an expected lifecycle race during minimize, reload, suspend,
      // renderer restart, or display sleep. Do not recursively report it to the
      // renderer that has just disappeared.
      sharedViewportPresented.delete(frame.viewportId);
      return;
    }
    sendHostLog({
      level: 'error',
      source: 'viewport.sharedTexture',
      message: `Could not import shared viewport frame: ${error instanceof Error ? error.message : String(error)}`,
    });
  }
};

const queueSharedViewportFrame = (event: HostEvent): void => {
  const frame = event.payload as Partial<SharedViewportFrame>;
  if (typeof frame.viewportId !== 'string') {
    void presentSharedViewportFrame(event);
    return;
  }
  const viewportId = frame.viewportId;

  // Electron's texture delivery is asynchronous. Serialize it per viewport so
  // a slower frame can never paint over a newer one or retain producer slots
  // out of order.
  const previous = sharedViewportPresentationTails.get(viewportId) ?? Promise.resolve();
  const current = previous.then(
    () => presentSharedViewportFrame(event),
    () => presentSharedViewportFrame(event),
  );
  sharedViewportPresentationTails.set(viewportId, current);
  const cleanup = () => {
    if (sharedViewportPresentationTails.get(viewportId) === current) sharedViewportPresentationTails.delete(viewportId);
  };
  void current.then(cleanup, cleanup);
};

type CameraInput = {
  viewportId?: string;
  orbitX?: number;
  orbitY?: number;
  lookX?: number;
  lookY?: number;
  panX?: number;
  panY?: number;
  forward?: number;
  zoom?: number;
  focusSelected?: boolean;
};

type OpenSceneDialogOptions = {
  append?: boolean;
};

const hostLogTimestamp = () => new Date().toLocaleTimeString([], { hour12: false });

const sendHostLog = (event: Omit<HostLogEvent, 'timestamp'>): void => {
  const timestamped = {
    ...event,
    timestamp: hostLogTimestamp(),
  } satisfies HostLogEvent;
  agentHarness?.recordHostLog(timestamped);
  sendToActiveRenderer('host:log', timestamped);
};

const normalizeHostLogLevel = (level: string): HostLogLevel => {
  const lowered = level.toLowerCase();
  if (lowered === 'warn' || lowered === 'warning') {
    return 'warning';
  }
  if (lowered === 'error' || lowered === 'fatal') {
    return 'error';
  }
  if (lowered === 'trace' || lowered === 'debug' || lowered === 'perf') {
    return 'debug';
  }
  return 'info';
};

const parseHostLogLine = (line: string, stream: 'stdout' | 'stderr'): Omit<HostLogEvent, 'timestamp'> => {
  const trimmed = line.trim();
  const match = trimmed.match(/^\[(trace|debug|perf|info|warn|warning|error|fatal)\](?:\[([^\]]+)\])?\s*(.*)$/i);
  if (!match) {
    return {
      level: stream === 'stderr' ? 'error' : 'info',
      source: `host.${stream}`,
      message: trimmed,
    };
  }

  return {
    level: normalizeHostLogLevel(match[1]),
    source: match[2] || `host.${stream}`,
    message: match[3] || trimmed,
  };
};

const hostExecutableName = process.platform === 'win32' ? 'arc_host_process.exe' : 'arc_host_process';
const projectToolExecutableName = process.platform === 'win32' ? 'arc-project.exe' : 'arc-project';

const firstExistingPath = (candidates: Array<string | undefined>): string | null =>
  candidates.find((candidate): candidate is string => Boolean(candidate && fs.existsSync(candidate))) ?? null;

const resolveProjectToolPath = (): string | null => {
  const candidates: Array<string | undefined> = [
    process.env.ARC_PROJECT_TOOL_PATH,
    app.isPackaged ? path.join(process.resourcesPath, projectToolExecutableName) : undefined,
    app.isPackaged ? path.join(process.resourcesPath, 'native', projectToolExecutableName) : undefined,
  ];
  for (const root of [path.resolve(process.cwd(), '..'), path.resolve(process.cwd())]) {
    for (const preset of ['editor-vulkan', 'default', 'editor-no-vulkan']) {
      for (const configuration of ['RelWithDebInfo', 'Release', 'Debug'])
        candidates.push(
          path.join(root, 'out', 'build', preset, 'tools', 'project_cli', configuration, projectToolExecutableName),
        );
      candidates.push(path.join(root, 'out', 'build', preset, 'tools', 'project_cli', projectToolExecutableName));
    }
  }
  return firstExistingPath(candidates);
};

const resolveTemplatesRoot = (): string | null =>
  firstExistingPath([
    process.env.ARC_PROJECT_TEMPLATES_PATH,
    app.isPackaged ? path.join(process.resourcesPath, 'templates') : undefined,
    app.isPackaged ? path.join(process.resourcesPath, 'share', 'arc', 'templates') : undefined,
    path.resolve(process.cwd(), '..', 'templates'),
    path.resolve(process.cwd(), 'templates'),
  ]);

const resolveBuiltinAssetsRoot = (): string | null =>
  firstExistingPath([
    process.env.ARC_BUILTIN_ASSETS_PATH,
    app.isPackaged ? path.join(process.resourcesPath, 'assets') : undefined,
    app.isPackaged ? path.join(process.resourcesPath, 'share', 'arc', 'assets') : undefined,
    path.resolve(process.cwd(), '..', 'assets'),
    path.resolve(process.cwd(), 'assets'),
  ]);

const resolveHostProcessPath = (): string | null => {
  const candidates: Array<string | undefined> = [
    process.env.ARC_HOST_PROCESS_PATH,
    app.isPackaged ? path.join(process.resourcesPath, hostExecutableName) : undefined,
    app.isPackaged ? path.join(process.resourcesPath, 'native', hostExecutableName) : undefined,
  ];
  for (const root of [path.resolve(process.cwd(), '..'), path.resolve(process.cwd())]) {
    for (const preset of ['editor-vulkan', 'editor-no-vulkan']) {
      const nativeRoot = path.join(root, 'out', 'build', preset, 'editor', 'native');
      for (const configuration of ['RelWithDebInfo', 'Release', 'Debug']) {
        candidates.push(path.join(nativeRoot, configuration, hostExecutableName));
      }
      candidates.push(path.join(nativeRoot, hostExecutableName));
    }
  }

  return firstExistingPath(candidates);
};

export class ArcHostClient {
  private readonly executablePath: string | null;
  private process: ChildProcessWithoutNullStreams | null = null;
  private reconnectRequired = false;
  private requestId = 1;
  private readonly pending = new Map<
    number,
    { resolve: (value: HostResponse) => void; reject: (reason: Error) => void; finishTiming: () => number }
  >();
  private lastError = '';
  private pendingRuntimeTick: HostEvent | null = null;
  private runtimeTickScheduled = false;
  private readonly coalescedQueries = new Map<string, Promise<HostResponse>>();
  private pointerMoveInFlight = new Map<string, Promise<HostResponse>>();
  private pendingPointerMove = new Map<
    string,
    {
      payload: Record<string, unknown>;
      waiters: Array<{ resolve: (value: HostResponse) => void; reject: (error: unknown) => void }>;
    }
  >();
  private thumbnailActive = 0;
  private readonly thumbnailQueue: Array<() => void> = [];
  private static readonly maxConcurrentThumbnails = 2;
  private readonly eventListeners = new Set<(event: HostEvent) => void>();

  constructor() {
    this.executablePath = resolveHostProcessPath();
    this.start();
  }

  get connected(): boolean {
    return Boolean(this.process && !this.process.killed);
  }

  get error(): string {
    return this.lastError;
  }

  start(): void {
    if (this.process || this.reconnectRequired || !this.executablePath) {
      if (!this.executablePath) {
        this.lastError = 'arc_host_process was not found. Build the native editor host first.';
      }
      return;
    }

    const child = spawn(this.executablePath, [], {
      cwd: path.dirname(this.executablePath),
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    }) as ChildProcessWithoutNullStreams;
    this.process = child;

    const stdout = readline.createInterface({ input: child.stdout });
    stdout.on('line', (line) => this.handleLine(line));
    const stderr = readline.createInterface({ input: child.stderr });
    stderr.on('line', (line) => {
      const diagnostic = line.trim();
      if (diagnostic) {
        const event = parseHostLogLine(diagnostic, 'stderr');
        if (event.level === 'error') this.lastError = event.message;
        sendHostLog(event);
      }
    });
    child.on('exit', (code, signal) => {
      const wasCurrentProcess = this.process === child;
      if (!wasCurrentProcess) return;
      this.process = null;
      this.reconnectRequired = true;

      const hostError = this.lastError;
      const exitReason = describeHostExit(code, signal);
      const exitDetail = hostError
        ? `ARC native host stopped unexpectedly (${exitReason}). ${hostError}`
        : `ARC native host stopped unexpectedly (${exitReason}).`;
      this.lastError = exitDetail;

      sendHostLog({
        level: 'error',
        source: 'host.process',
        message: exitDetail,
      });
      for (const [requestId, pending] of this.pending) {
        pending.finishTiming();
        pending.resolve(this.failedResponse(requestId, exitDetail));
      }
      this.pending.clear();

      console.error(`[arc_host_process] ${exitDetail}`);
      showFatalHostExit(exitReason, hostError);
    });

    if (isCiSmoke) {
      void this.command('project.open', {
        name: 'ARC CI Smoke',
        root: (() => {
          ciSmokeProjectRoot ??= fs.mkdtempSync(path.join(app.getPath('temp'), 'arc-editor-smoke-'));
          return ciSmokeProjectRoot;
        })(),
      }).catch((error) => {
        this.lastError = error instanceof Error ? error.message : String(error);
      });
    }
  }

  stop(): void {
    const child = this.process;
    this.process = null;
    this.reconnectRequired = true;
    child?.kill();

    const message = 'arc_host_process was stopped';
    for (const [requestId, pending] of this.pending) {
      pending.finishTiming();
      pending.resolve(this.failedResponse(requestId, message));
    }
    this.pending.clear();

    // Coalesced pointer moves can otherwise flush after restart and target the
    // new host process. Settle queued callers while reconnect is still blocked.
    for (const pending of this.pendingPointerMove.values())
      for (const waiter of pending.waiters) waiter.resolve(this.failedResponse(0, message));
    this.pendingPointerMove.clear();

    // Run queued thumbnail jobs while reconnectRequired is true. send() will
    // synchronously turn them into failed responses rather than leaking them
    // into a later restarted host session.
    while (this.thumbnailQueue.length > 0) this.thumbnailQueue.shift()?.();
  }

  restart(): void {
    this.stop();
    this.reconnectRequired = false;
    this.lastError = '';
    this.start();
  }

  command(
    type: string,
    payload: Record<string, unknown> = {},
    edit?: Record<string, unknown>,
    expectedSceneRevision?: number,
  ): Promise<HostResponse> {
    if (type === 'viewport.pointer' && payload.phase === 'move') return this.sendPointerMove(payload);
    return this.send({ kind: 'command', type, payload, edit, expectedSceneRevision });
  }

  query(type: string, payload: Record<string, unknown> = {}): Promise<HostResponse> {
    if (type === 'viewport.state') {
      const key = `${type}:${JSON.stringify(payload)}`;
      const current = this.coalescedQueries.get(key);
      if (current) return current;
      const request = this.send({ kind: 'query', type, payload });
      this.coalescedQueries.set(key, request);
      void request.finally(() => {
        if (this.coalescedQueries.get(key) === request) this.coalescedQueries.delete(key);
      });
      return request;
    }
    if (type === 'asset.thumbnail') return this.sendThumbnailQuery(type, payload);
    return this.send({ kind: 'query', type, payload });
  }

  private sendPointerMove(payload: Record<string, unknown>): Promise<HostResponse> {
    const viewportId = typeof payload.viewportId === 'string' ? payload.viewportId : 'viewport-1';
    if (!this.pointerMoveInFlight.has(viewportId)) {
      const request = this.send({ kind: 'command', type: 'viewport.pointer', payload });
      this.pointerMoveInFlight.set(viewportId, request);
      void request.finally(() => this.flushPointerMove(viewportId));
      return request;
    }
    return new Promise((resolve, reject) => {
      const pending = this.pendingPointerMove.get(viewportId);
      if (pending) {
        pending.payload = payload;
        pending.waiters.push({ resolve, reject });
      } else {
        this.pendingPointerMove.set(viewportId, { payload, waiters: [{ resolve, reject }] });
      }
    });
  }

  private flushPointerMove(viewportId: string): void {
    this.pointerMoveInFlight.delete(viewportId);
    const pending = this.pendingPointerMove.get(viewportId);
    if (!pending) return;
    this.pendingPointerMove.delete(viewportId);
    const request = this.send({ kind: 'command', type: 'viewport.pointer', payload: pending.payload });
    this.pointerMoveInFlight.set(viewportId, request);
    void request
      .then(
        (response) => pending.waiters.forEach((waiter) => waiter.resolve(response)),
        (error) => pending.waiters.forEach((waiter) => waiter.reject(error)),
      )
      .finally(() => this.flushPointerMove(viewportId));
  }

  private sendThumbnailQuery(type: string, payload: Record<string, unknown>): Promise<HostResponse> {
    return new Promise((resolve, reject) => {
      const run = () => {
        this.thumbnailActive += 1;
        void this.send({ kind: 'query', type, payload })
          .then(resolve, reject)
          .finally(() => {
            this.thumbnailActive -= 1;
            this.thumbnailQueue.shift()?.();
          });
      };
      if (this.thumbnailActive < ArcHostClient.maxConcurrentThumbnails) run();
      else this.thumbnailQueue.push(run);
    });
  }

  onEvent(listener: (event: HostEvent) => void): () => void {
    this.eventListeners.add(listener);
    return () => this.eventListeners.delete(listener);
  }

  private failedResponse(requestId: number, error: string): HostResponse {
    return {
      kind: 'response',
      requestId,
      succeeded: false,
      error,
      payload: null,
      sceneRevision: 0,
      worldEpoch: 0,
      frameRevision: 0,
    };
  }

  private send(message: {
    kind: 'command' | 'query';
    type: string;
    payload: Record<string, unknown>;
    edit?: Record<string, unknown>;
    expectedSceneRevision?: number;
  }): Promise<HostResponse> {
    this.start();
    const child = this.process;
    if (!child?.stdin.writable) {
      return Promise.resolve(this.failedResponse(0, this.lastError || 'ARC native host is not running'));
    }

    const requestId = this.requestId++;
    const envelope = { ...message, requestId };
    return new Promise((resolve, reject) => {
      this.pending.set(requestId, {
        resolve,
        reject,
        finishTiming: performanceDiagnostics.begin(`host ${message.kind} ${message.type}`),
      });
      child.stdin.write(`${JSON.stringify(envelope)}\n`, (error) => {
        if (error) {
          this.pending.delete(requestId);
          const message = error instanceof Error ? error.message : String(error);
          resolve(this.failedResponse(requestId, message));
        }
      });
    });
  }

  private handleLine(line: string): void {
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch {
      sendHostLog(parseHostLogLine(line, 'stdout'));
      return;
    }

    if (!parsed || typeof parsed !== 'object') {
      return;
    }

    const maybeResponse = parsed as Partial<HostResponse>;
    if ((parsed as Partial<HostEvent>).kind === 'event') {
      const event = parsed as HostEvent;
      for (const listener of this.eventListeners) listener(event);
      if (event.type === 'viewport.frameReady') {
        queueSharedViewportFrame(event);
      } else if (event.type === 'runtime.tickCompleted') {
        this.pendingRuntimeTick = event;
        if (!this.runtimeTickScheduled) {
          this.runtimeTickScheduled = true;
          setImmediate(() => {
            this.runtimeTickScheduled = false;
            const latest = this.pendingRuntimeTick;
            this.pendingRuntimeTick = null;
            if (latest) sendToActiveRenderer('host:event', latest);
          });
        }
      } else {
        sendToActiveRenderer('host:event', event);
      }
      return;
    }
    if (maybeResponse.kind !== 'response' || typeof maybeResponse.requestId !== 'number') {
      sendHostLog({
        level: 'debug',
        source: 'host.stdout',
        message: line,
      });
      return;
    }

    const pending = this.pending.get(maybeResponse.requestId);
    if (!pending) {
      return;
    }
    this.pending.delete(maybeResponse.requestId);
    pending.finishTiming();
    pending.resolve(maybeResponse as HostResponse);
  }
}

const scaleViewportBounds = (
  window: BrowserWindow,
  bounds: NativeViewportBounds,
  useRendererPixelRatio = false,
): ScaledViewportBounds => {
  const display = screen.getDisplayMatching(window.getBounds());
  const displayScale = display.scaleFactor || 1;
  const reportedPixelRatio = Number(bounds.devicePixelRatio);
  const rendererScale =
    Number.isFinite(reportedPixelRatio) && reportedPixelRatio > 0 ? reportedPixelRatio : displayScale;
  // Native child windows use monitor pixels for placement. Shared textures use
  // Chromium's exact backing-store ratio, which also follows zoom and DPI moves.
  const scale = useRendererPixelRatio ? rendererScale : displayScale;
  return {
    viewportId: bounds.viewportId,
    x: Math.round(bounds.x * scale),
    y: Math.round(bounds.y * scale),
    width: Math.max(1, Math.round(bounds.width * scale)),
    height: Math.max(1, Math.round(bounds.height * scale)),
  };
};

const nativeWindowHandleNumber = (window: BrowserWindow): number => {
  const handle = window.getNativeWindowHandle();
  return Number(handle.readBigUInt64LE(0));
};

type SceneDocumentState = { dirty?: boolean; sceneName?: string; activeScenePath?: string };

const saveSceneWithDialog = async (target: BrowserWindow, activeScenePath = ''): Promise<HostResponse | null> => {
  if (activeScenePath) {
    return hostClient?.command('scene.save') ?? null;
  }
  const result = await dialog.showSaveDialog(target, {
    title: 'Save ARC Scene',
    buttonLabel: 'Save',
    defaultPath: 'Untitled.arcscene',
    filters: [{ name: 'ARC Scene', extensions: ['arcscene'] }],
  });
  if (result.canceled || !result.filePath) return null;
  return hostClient?.command('scene.saveAs', { path: result.filePath }) ?? null;
};

const requestWindowCloseChoice = (target: BrowserWindow, sceneName: string): Promise<'save' | 'discard' | 'cancel'> =>
  new Promise((resolve) => {
    closeChoiceResolve = resolve;
    if (!sendToRenderer(target, 'nativeWindow:closeRequested', { sceneName: sceneName || 'Untitled' }))
      resolve('cancel');
  });

const confirmWindowClose = async (target: BrowserWindow): Promise<void> => {
  if (closeConfirmationPending) return;
  closeConfirmationPending = true;
  try {
    const state = await hostClient?.query('scene.hierarchy');
    const document = state?.payload as SceneDocumentState | undefined;
    if (state?.succeeded && document?.dirty) {
      const choice = await requestWindowCloseChoice(target, document.sceneName || 'Untitled');
      if (choice === 'cancel') return;
      if (choice === 'save') {
        const saved = await saveSceneWithDialog(target, document.activeScenePath);
        if (!saved?.succeeded) {
          if (saved) dialog.showErrorBox('Scene Save Failed', saved.error || 'The scene could not be saved.');
          return;
        }
      }
    }
    await quiesceSharedViewportsForWindow(target);
    allowWindowClose = true;
    target.close();
  } catch (error) {
    dialog.showErrorBox('Unable to Close Editor', error instanceof Error ? error.message : String(error));
  } finally {
    closeChoiceResolve = null;
    closeConfirmationPending = false;
  }
};

const finishCiSmoke = (exitCode: number, message?: string): void => {
  if (message) {
    console.error(`[arc-editor-smoke] ${message}`);
  }
  const smokeLog = process.env.ARC_CI_SMOKE_LOG;
  if (smokeLog) {
    try {
      fs.writeFileSync(smokeLog, message ?? 'ok', 'utf8');
    } catch (error) {
      console.error(
        `[arc-editor-smoke] failed to write smoke diagnostic: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    }
  }
  hostClient?.stop();
  hostClient = null;
  if (ciSmokeProjectRoot) {
    try {
      fs.rmSync(ciSmokeProjectRoot, { recursive: true, force: true });
    } catch {
      // The host process may still be releasing its working directory on
      // Windows. The isolated directory is safe to leave for OS temp cleanup.
    }
    ciSmokeProjectRoot = null;
  }
  shutdownComplete = true;
  app.exit(exitCode);
};

const createMainWindow = (): void => {
  performanceDiagnostics.mark('window creation started');
  mainWindow = new BrowserWindow({
    width: 1600,
    height: 1000,
    minWidth: 1180,
    minHeight: 720,
    backgroundColor: '#1e1e1e',
    title: 'ARC Editor',
    autoHideMenuBar: true,
    frame: false,
    show: !isCiSmoke,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  performanceDiagnostics.mark('BrowserWindow created');
  mainWindow.webContents.once('did-finish-load', () => performanceDiagnostics.mark('renderer did-finish-load'));

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    const rendererOrigin = MAIN_WINDOW_VITE_DEV_SERVER_URL
      ? new URL(MAIN_WINDOW_VITE_DEV_SERVER_URL).origin
      : 'file://';
    const requestedOrigin = url.startsWith('file:') ? 'file://' : new URL(url).origin;
    if (requestedOrigin === rendererOrigin) {
      return {
        action: 'allow',
        overrideBrowserWindowOptions: {
          width: 960,
          height: 720,
          minWidth: 480,
          minHeight: 320,
          backgroundColor: '#1e1e1e',
          autoHideMenuBar: true,
          webPreferences: {
            preload: path.join(__dirname, 'preload.js'),
            contextIsolation: true,
            nodeIntegration: false,
            sandbox: false,
          },
        },
      };
    }
    void shell.openExternal(url);
    return { action: 'deny' };
  });
  mainWindow.webContents.on('did-create-window', (child) => {
    child.setMenuBarVisibility(false);
  });

  const rendererWindow = mainWindow;
  // Keep the identity before Electron destroys webContents on the 'closed' event.
  const rendererWebContentsId = rendererWindow.webContents.id;
  rendererWindow.webContents.on('did-start-loading', () => {
    setWindowSharedViewportsVisible(rendererWindow, false);
    sharedViewportPresented.clear();
  });
  rendererWindow.webContents.on('did-finish-load', () => {
    setWindowSharedViewportsVisible(
      rendererWindow,
      !rendererWindow.isDestroyed() && !rendererWindow.isMinimized() && rendererWindow.isVisible(),
    );
  });
  rendererWindow.webContents.on('render-process-gone', (_event, details) => {
    sharedViewportPresented.clear();
    setWindowSharedViewportsVisible(rendererWindow, false);
    console.error(`[renderer] process exited: ${details.reason} (code ${details.exitCode})`);
    if (isCiSmoke || shutdownPending || shutdownComplete || details.reason === 'clean-exit') return;
    // A dead renderer otherwise leaves the frameless BrowserWindow permanently
    // black. Reloading recreates Chromium UI state while the native scene/host
    // remains authoritative and alive.
    setTimeout(() => {
      if (rendererWindow.isDestroyed() || rendererWindow.webContents.isDestroyed()) return;
      rendererWindow.webContents.reload();
    }, 250);
  });

  rendererWindow.on('minimize', () => setWindowSharedViewportsVisible(rendererWindow, false));
  rendererWindow.on('restore', () => setWindowSharedViewportsVisible(rendererWindow, true));
  rendererWindow.on('hide', () => setWindowSharedViewportsVisible(rendererWindow, false));
  rendererWindow.on('show', () => {
    if (!rendererWindow.isMinimized()) setWindowSharedViewportsVisible(rendererWindow, true);
  });
  rendererWindow.on('closed', () => {
    sharedViewportTransfers.releaseDestroyedFrames();
    forgetSharedViewportsForWindow(rendererWebContentsId);
  });

  mainWindow.on('maximize', () => sendToActiveRenderer('nativeWindow:maximizedChanged', true));
  mainWindow.on('unmaximize', () => sendToActiveRenderer('nativeWindow:maximizedChanged', false));
  mainWindow.on('close', (event) => {
    if (isCiSmoke) return;
    if (allowWindowClose) return;
    event.preventDefault();
    if (mainWindow) void confirmWindowClose(mainWindow);
  });

  if (isCiSmoke) {
    const timeout = setTimeout(
      () => finishCiSmoke(1, 'timed out waiting for renderer and native-host handshake'),
      30_000,
    );
    mainWindow.webContents.once('did-fail-load', (_event, code, description) => {
      clearTimeout(timeout);
      finishCiSmoke(1, `renderer failed to load (${code}): ${description}`);
    });
    mainWindow.webContents.once('did-finish-load', () => {
      void (async () => {
        try {
          const response = await hostClient?.query('scene.hierarchy');
          if (!response?.succeeded) {
            throw new Error(response?.error || hostClient?.error || 'native host did not answer');
          }
          clearTimeout(timeout);
          finishCiSmoke(0);
        } catch (error) {
          clearTimeout(timeout);
          finishCiSmoke(1, error instanceof Error ? error.message : String(error));
        }
      })();
    });
  }

  if (MAIN_WINDOW_VITE_DEV_SERVER_URL) {
    void mainWindow.loadURL(MAIN_WINDOW_VITE_DEV_SERVER_URL);
  } else {
    void mainWindow.loadFile(path.join(__dirname, `../renderer/${MAIN_WINDOW_VITE_NAME}/index.html`));
  }

  if (isDevelopment) {
    mainWindow.webContents.openDevTools({ mode: 'detach' });
  }
};

void app.whenReady().then(async () => {
  performanceDiagnostics.mark('app ready');
  Menu.setApplicationMenu(null);
  hostClient = new ArcHostClient();
  performanceDiagnostics.mark('native host spawn requested');
  projectService = new ProjectService({
    userDataPath: app.getPath('userData'),
    currentEngineVersion: app.getVersion(),
    currentEditorPath: app.getPath('exe'),
    projectToolPath: resolveProjectToolPath() ?? '',
    templatesRoot: resolveTemplatesRoot() ?? '',
    builtinAssetsRoot: resolveBuiltinAssetsRoot() ?? '',
    host: hostClient,
  });
  const buildMonitor = new BuildMonitorService((event) => sendToActiveRenderer('buildMonitor:event', event));
  const buildMonitorProject = () => {
    const project = projectService?.active() ?? null;
    buildMonitor.attachProject(project);
    return project?.descriptor.guid ?? null;
  };
  buildService = new BuildService(
    () => projectService?.active() ?? null,
    () => projectService?.projectTool() ?? '',
    hostClient,
    (snapshot) => {
      buildMonitor.observeCommand(snapshot, buildMonitorProject());
      sendToActiveRenderer('build:state', snapshot);
    },
    (snapshot) => {
      buildMonitor.observeWorkflow(snapshot, buildMonitorProject());
      sendToActiveRenderer('workflow:state', snapshot);
    },
    (configuration) =>
      resolveWindowsBuildEnvironment(
        projectService?.projectTool() ?? '',
        settingsService?.snapshot() ?? null,
        configuration,
      ),
    () => projectSettingsService?.isBusy() ?? false,
    (project, runId, stream, text) => buildMonitor.appendRaw(project, runId, stream, text),
  );
  livePlayBaselines = new LivePlaySceneBaselineStore(hostClient);
  livePlayAuthoringEdits = new LivePlayAuthoringEdits(
    hostClient,
    (payload) => livePlaySession?.sendAuthoringProperty(payload) ?? null,
    () => {
      void stopWindowsLivePlay().catch(() => {});
    },
  );
  hostClient.onEvent((event) => livePlayAuthoringEdits?.onHostEvent(event));
  hierarchyRecovery = new LivePlayHierarchyRecovery(
    (reason) => livePlaySession?.requestHierarchyResync(reason) ?? false,
  );
  const hierarchyRepairTick = setInterval(() => {
    hierarchyRecovery?.tick();
    latestLivePlayHierarchy = hierarchyRecovery?.snapshot() ?? emptyLivePlayHierarchy();
  }, 400);
  hierarchyRepairTick.unref();
  livePlaySession = new WindowsLivePlaySession(
    (snapshot) => {
      if (snapshot.state === 'failed' && snapshot.pid === null) {
        const sessionId = snapshot.sessionId;
        // Close sockets before the private L1.3 staging directory is deleted.
        void stopLivePlayContentServer().finally(() => livePlayBaselines?.clear(sessionId ?? undefined));
      }
      if (snapshot.state === 'disconnected') livePlayAuthoringEdits?.disconnect();
      if (snapshot.state === 'failed' || snapshot.state === 'stopped') livePlayAuthoringEdits?.end();
      hierarchyRecovery?.connectionState(snapshot.state);
      latestLivePlayHierarchy = hierarchyRecovery?.snapshot() ?? emptyLivePlayHierarchy();
      sendToActiveRenderer('livePlay:state', snapshot);
    },
    (message) => {
      livePlayAuthoringEdits?.onRuntimeMessage(message);
      if (message.type === 'hierarchy.snapshot' || message.type === 'hierarchy.changed') {
        hierarchyRecovery?.observe(message);
        latestLivePlayHierarchy = hierarchyRecovery?.snapshot() ?? emptyLivePlayHierarchy();
      }
      if (
        message.type === 'hierarchy.snapshot' ||
        message.type === 'hierarchy.changed' ||
        message.type === 'component.inspect.result' ||
        message.type === 'command.ack'
      )
        sendToActiveRenderer('livePlay:message', message);
    },
    process.platform,
    (snapshot) => sendToActiveRenderer('livePlay:diagnostics', snapshot),
  );
  projectSettingsService = new ProjectSettingsService(
    () => projectService?.active() ?? null,
    () => projectService?.projectTool() ?? '',
    () => buildService?.isBusy() ?? false,
    (raw, expected) => {
      projectService!.refreshSettings(raw, expected);
      buildService?.watchProject();
      sendToActiveRenderer('projectSettings:changed');
    },
    undefined,
    (bytes) => {
      const size = webpDimensions(bytes);
      return size?.width === 1280 && size.height === 720;
    },
  );
  settingsService = new SettingsService(
    path.join(app.getPath('userData'), 'editor-settings.v1.json'),
    () => projectService?.active() ?? null,
  );
  androidTargetService = new AndroidTargetService(() => settingsService?.snapshot() ?? null);
  sourceControlService = new SourceControlService(
    () => projectService?.active()?.projectRoot ?? null,
    () => settingsService?.snapshot().values['sourceControl.provider'] !== 'none',
    () => projectService?.active()?.writable ?? false,
  );
  extensionService = new ExtensionService(
    () => projectService?.active() ?? null,
    app.getVersion(),
    () => settingsService?.snapshot().values['extensions.allowProjectExtensions'] !== false,
  );
  performanceDiagnostics.mark('core services constructed');
  recoveryService = new RecoveryService(
    path.join(app.getPath('userData'), 'bootstrap-recovery'),
    hostClient,
    () => settingsService?.snapshot().values ?? {},
  );
  hostClient.onEvent((event) => {
    if (
      event.type === 'component.changed' ||
      event.type === 'scene.changed' ||
      event.type === 'hierarchy.changed' ||
      event.type === 'terrain.strokeCommitted'
    )
      recoveryService?.noteMutation();
  });
  const suppliedProject = process.argv.find((argument) => argument.toLowerCase().endsWith('.arcproject'));
  if (suppliedProject || isQuickStart) {
    const opened = await performanceDiagnostics.measure('startup project open', () =>
      suppliedProject
        ? projectService!.open(suppliedProject)
        : projectService!.openOrCreateQuickStartProject(
            process.env.ARC_EDITOR_QUICK_START_PROJECT ?? path.join(app.getPath('userData'), 'QuickStartProject'),
          ),
    );
    if (opened.succeeded && opened.project) {
      recoveryService.start(opened.project);
      buildService.watchProject();
    } else
      sendHostLog({
        level: 'error',
        source: 'project.browser',
        message: opened.error || 'The startup project could not be opened',
      });
  }
  if (!isCiSmoke) {
    const harness = new EditorAgentHarness(hostClient, {
      assets: new ProjectAssetWorkspace(() => {
        const project = projectService?.active();
        return project
          ? {
              projectRoot: project.projectRoot,
              assetRoots: project.descriptor.assetRoots,
              writable: project.writable,
            }
          : null;
      }),
    });
    agentHarness = harness;
    builtInAgentAdapter = new BuiltInAgentAdapter(harness);
    disposeBuiltInAgentIpc = installBuiltInAgentIpc(builtInAgentAdapter);
    hostClient.onEvent((event) => {
      harness.recordHostEvent(event);
      if (
        event.type === 'project.opened' ||
        event.type === 'project.closed' ||
        (event.type === 'scene.changed' && /opened|loaded|new scene/i.test(event.message))
      ) {
        void harness.invalidateAuthority(event.message || event.type);
      }
    });
    aiGateway = new AiGatewayServer(harness, {
      appDataPath: app.getPath('userData'),
      onStatus: (status) => sendToActiveRenderer('ai-gateway:status', status),
    });
    try {
      await performanceDiagnostics.measure('AI gateway startup', () => aiGateway!.start());
    } catch (error) {
      sendHostLog({
        level: 'error',
        source: 'ai.gateway',
        message: `AI gateway failed to start: ${error instanceof Error ? error.message : String(error)}`,
      });
    }
  }

  ipcMain.on(sharedViewportTransferAckChannel, (event, acknowledgement: unknown) => {
    sharedViewportTransfers.acknowledge(event.senderFrame, acknowledgement);
  });
  ipcMain.handle('app:getVersion', () => app.getVersion());
  ipcMain.handle('editor:getStartupState', () => ({
    appVersion: app.getVersion(),
    engineHostConnected: hostClient?.connected ?? false,
    viewportMode: hostClient?.connected ? connectedViewportMode() : 'unavailable',
    hostError: hostClient?.error ?? '',
    activeProject: projectService?.snapshot().activeProject ?? null,
    ciSmoke: isCiSmoke,
  }));
  ipcMain.handle('project:snapshot', () => projectService?.snapshot() ?? null);
  ipcMain.handle('projectSettings:describe', () => projectSettingsService?.describe());
  ipcMain.handle('projectSettings:read', () => projectSettingsService?.read());
  ipcMain.handle('projectSettings:browseThumbnail', async () => {
    const project = projectService?.active();
    if (!project?.writable) throw new Error('Open a writable project first');
    const result = await dialog.showOpenDialog({
      properties: ['openFile'],
      filters: [{ name: 'Project image', extensions: ['png', 'jpg', 'jpeg', 'webp'] }],
    });
    if (result.canceled || !result.filePaths[0]) return null;
    if (projectService?.active() !== project) throw new Error('Project changed while choosing an image');
    const file = result.filePaths[0];
    if (!/\.(png|jpe?g|webp)$/i.test(file) || !fs.statSync(file).isFile() || fs.statSync(file).size > 5 * 1024 * 1024)
      throw new Error('Choose a PNG, JPEG or WebP image up to 5 MB');
    const bytes = fs.readFileSync(file);
    const extension = path.extname(file).toLowerCase();
    const size = extension === '.webp' ? webpDimensions(bytes) : nativeImage.createFromBuffer(bytes).getSize();
    if (!size || size.width <= 0 || size.height <= 0 || size.width * size.height > 64 * 1024 * 1024)
      throw new Error('Invalid or oversized image dimensions');
    return `data:image/${extension === '.png' ? 'png' : extension === '.webp' ? 'webp' : 'jpeg'};base64,${bytes.toString('base64')}`;
  });
  ipcMain.handle('projectSettings:apply', (_event, request: ProjectSettingsApplyRequest) =>
    projectSettingsService?.apply(request),
  );
  ipcMain.handle(
    'project:open',
    async (_event, candidate: string, options: { readOnly?: boolean; upgrade?: boolean } = {}) => {
      await stopWindowsLivePlay();
      await stopLivePlayContentServer();
      livePlayBaselines?.clear();
      livePlayAuthoringEdits?.end();
      const result = await projectService?.open(candidate, options);
      if (result?.succeeded && result.project) {
        recoveryService?.start(result.project);
        extensionService?.invalidate();
        buildService?.watchProject();
      }
      return result;
    },
  );
  ipcMain.handle('livePlay:snapshot', () => livePlaySession?.snapshot() ?? null);
  ipcMain.handle('livePlay:diagnosticsSnapshot', () => livePlaySession?.diagnosticsSnapshot() ?? null);
  // Read-only operational diagnostics only. The snapshot never includes
  // pairing credentials, cooked disk paths, HTTP headers or raw error text.
  ipcMain.handle('livePlay:contentServerSnapshot', () => {
    const server = livePlayContentServer;
    const project = projectService?.active();
    if (!server || !project) return null;
    const snapshot = server.snapshot();
    return snapshot.projectGuid === project.descriptor.guid ? snapshot : null;
  });
  ipcMain.handle('livePlay:inspectionStateSnapshot', () => {
    const active = livePlaySession?.snapshot();
    const state = hierarchyRecovery?.snapshot();
    const hierarchy = state?.hierarchy;
    if (!active?.sessionId || !active.instanceId || !state || !hierarchy) return null;
    if (hierarchy.sessionId !== active.sessionId || hierarchy.instanceId !== active.instanceId) return null;
    // Never leak a partial page as a current tree. A renderer reload may show
    // the last verified tree, but it must know when that tree is stale.
    return {
      hierarchy,
      pending: null,
      requiresSnapshot: state.requiresSnapshot || Boolean(state.pending) || active.state !== 'connected',
    };
  });
  ipcMain.handle('livePlay:inspectionSnapshot', () => {
    const active = livePlaySession?.snapshot();
    const snapshot = latestLivePlayHierarchy.hierarchy;
    if (active?.state !== 'connected' || latestLivePlayHierarchy.requiresSnapshot || !snapshot) return null;
    return snapshot.sessionId === active.sessionId && snapshot.instanceId === active.instanceId ? snapshot : null;
  });
  ipcMain.handle('livePlay:authoritySnapshot', (_event, raw: unknown) => {
    const request = parseAuthorityRequest(raw);
    if (!request) return null;
    return livePlayAuthoringEdits?.authoritySnapshot(request.guid, request.sessionId, request.instanceId) ?? null;
  });
  ipcMain.handle('livePlay:authorityRequest', (_event, raw: unknown) => {
    const request = parseAuthorityRequest(raw);
    if (!request || !request.action || livePlaySession?.snapshot().state !== 'connected') return false;
    return (
      livePlayAuthoringEdits?.requestAuthority(request.guid, request.sessionId, request.instanceId, request.action) ??
      false
    );
  });
  ipcMain.handle('livePlay:inspect', (_event, raw: unknown) => {
    const parsed = livePlayInspectPayloadSchema.safeParse(raw);
    if (!parsed.success) return null;
    return livePlaySession?.requestRuntimeComponent(parsed.data) ?? null;
  });
  ipcMain.handle('livePlay:stop', async () => {
    try {
      return (await stopWindowsLivePlay()) ?? null;
    } finally {
      await stopLivePlayContentServer();
      livePlayBaselines?.clear();
      livePlayAuthoringEdits?.end();
    }
  });
  ipcMain.handle('livePlay:start', async () => {
    const project = projectService?.active();
    if (!project) throw new Error('Open a project before starting standalone Play');
    if (process.platform !== 'win32') throw new Error('Windows standalone Play requires Windows');
    if (!livePlaySession || !buildService || !livePlayBaselines)
      throw new Error('Windows Live Play service is unavailable');
    if (livePlaySession.snapshot().state !== 'stopped' || livePlayBaselines.current())
      throw new Error('Stop the existing Windows Live Play session before starting a new one');
    // The renderer cannot supply any executable path, cwd, build identity or
    // credentials. The current project's native workflow plan owns all paths.
    const { profile, targetId } = selectWindowsLivePlayProfile(project.descriptor);
    const session = livePlaySession;
    const builds = buildService;
    const baselines = livePlayBaselines;
    const sdkAuthority = builds.workflows.options().authority;
    return livePlayPreparation.run({
      workflows: builds.workflows,
      request: { action: 'build', profile: profile.id, targetId, destination: 'none', sessionId: '' },
      isCurrent: () => projectService?.active() === project && builds.workflows.options().authority === sdkAuthority,
      preparing: () => session.beginPreparation(),
      cleanup: async () => {
        try {
          await session.stop();
        } finally {
          try {
            await stopLivePlayContentServer();
          } finally {
            livePlayAuthoringEdits?.end();
            baselines.clear();
          }
        }
      },
      launch: async (assertCurrent, build) => {
        const plan = await builds.plan({
          action: 'runBuilt',
          profile: profile.id,
          targetId,
          destination: 'local',
          sessionId: '',
        });
        assertCurrent();
        if (plan.projectGuid !== project.descriptor.guid || plan.platform !== 'windows')
          throw new Error('Project workflow returned a different project or platform');
        const published = resolvePublishedWindowsLivePlay(
          project.projectRoot,
          plan.packageOutput,
          plan.projectGuid,
          plan.profile,
          plan.targetId,
          plan,
        );
        if (!build.artifacts.some((artifact) => artifact.kind === 'package' && artifact.buildId === published.buildId))
          throw new Error('The Development publication changed after this Play build');
        const authority = {
          projectGuid: plan.projectGuid,
          buildId: published.buildId,
          targetProfile: plan.profile,
          sessionId: randomUUID(),
          instanceId: randomUUID(),
        };
        // L1.3a: capture current unsaved Authoring World, without a Save or C9 cook.
        // The private staged scene is reserved for L1.3b; it is not sent to
        // the runtime or reused across sessions.
        const baseline = await baselines.prepare({ ...authority, projectRoot: project.projectRoot });
        assertCurrent();
        if (projectService?.active() !== project) throw new Error('Project changed during Live Play scene capture');
        // C9.4b cooks the private L1.3 baseline and freezes a complete C9.1
        // generation before offering any descriptor to the HTTP data plane.
        // No authored scene bytes, credentials or local paths are exposed.
        const contentServer = new EditorCookedContentServer({
          projectRoot: project.projectRoot,
          sessionRoot: baseline.directory,
          projectGuid: authority.projectGuid,
          runtimeBuildId: authority.buildId,
          sessionId: authority.sessionId,
          instanceId: authority.instanceId,
        });
        await contentServer.start();
        try {
          assertCurrent();
        } catch (error) {
          await contentServer.stop();
          throw error;
        }
        livePlayContentServer = contentServer;
        const cooker = resolveWorkflowCooker(projectService?.projectTool() ?? '');
        if (!cooker) throw new Error('ARC asset cooker is unavailable in the selected SDK');
        const publication = new LivePlayContentPublication({
          baseline,
          projectGuid: authority.projectGuid,
          projectRoot: project.projectRoot,
          descriptorPath: project.descriptorPath,
          assetRoots: project.descriptor.assetRoots,
          cooker,
          profile: profile.id,
          target: {
            platform: profile.platform,
            architecture: profile.architecture,
            renderer: profile.renderer,
          },
          textureFamilies: profile.textures.outputs,
          engineVersion: plan.engineVersion,
          server: contentServer,
          isCurrent: () => {
            try {
              assertCurrent();
              return baselines.current() === baseline && livePlayContentServer === contentServer;
            } catch {
              return false;
            }
          },
        });
        livePlayContentPublication = publication;
        const cooked = await publication.start();
        assertCurrent();
        if (projectService?.active() !== project || baselines.current() !== baseline)
          throw new Error('Project changed after the verified C9 release was published');
        // Only editor-main has access to the ephemeral pairing token. No raw
        // authoring scene or token is placed in native argv, env or renderer IPC.
        const origin = contentServer.snapshot().origin;
        if (!origin) throw new Error('Cooked content listener stopped before launch');
        const token = contentServer.issueClientToken();
        livePlayAuthoringEdits?.begin(baseline);
        await session.start({
          executable: published.executable,
          cwd: published.cwd,
          context: {
            authority,
            schemaHash: createHash('sha256').update('arc.live-play/v1').digest('hex'),
            capabilities: ['session.observe', 'content.observe', 'entity.edit', 'entity.inspect'],
            content: {
              origin,
              token,
              sceneGuid: baseline.sceneGuid,
              sceneAssetGuid: cooked.sceneAssetGuid,
              authoringSha256: baseline.sha256,
              authoringRevision: baseline.sceneRevision,
              descriptorSha256: cooked.descriptorSha256,
              generation: cooked.generation,
              textureFamily: cooked.textureFamily,
            },
          },
        });
        // Connection means only that the control socket is authenticated.
        // Fail Play unless the native process actually loaded the verified
        // target-cooked unsaved scene and correlated this exact release.
        assertCurrent();
        await session.awaitBaselineStatus(
          {
            sceneGuid: baseline.sceneGuid,
            authoringRevision: baseline.sceneRevision,
            authoringSha256: baseline.sha256,
            cookedGeneration: cooked.generation,
            cookedReleaseSha256: cooked.descriptorSha256,
          },
          120_000,
        );
        assertCurrent();
        if (projectService?.active() !== project || baselines.current() !== baseline)
          throw new Error('Project changed during Live Play scene activation');
        return session.snapshot();
      },
    });
  });

  ipcMain.handle('project:close', async () => {
    const target = activeWindow();
    let scene: SceneDocumentState | undefined;
    try {
      scene = (await hostClient?.query('scene.hierarchy'))?.payload as SceneDocumentState | undefined;
    } catch {
      // A crashed host cannot report dirty state; closing the project remains available.
    }
    if (target && scene?.dirty) {
      const choice = await dialog.showMessageBox(target, {
        type: 'warning',
        title: 'Close ARC Project',
        message: `Save changes to ${scene.sceneName || 'Untitled'} before closing the project?`,
        detail: 'Unsaved scene authoring changes will be lost.',
        buttons: ['Save', "Don't Save", 'Cancel'],
        defaultId: 0,
        cancelId: 2,
        noLink: true,
      });
      if (choice.response === 2) return { succeeded: false, error: 'Project close cancelled' };
      if (choice.response === 0) {
        const saved = await saveSceneWithDialog(target, scene.activeScenePath);
        if (!saved?.succeeded) return { succeeded: false, error: saved?.error || 'Scene save failed' };
      }
    }
    await stopWindowsLivePlay();
    await stopLivePlayContentServer();
    livePlayBaselines?.clear();
    const result = await projectService?.close();
    if (result?.succeeded) {
      recoveryService?.stop(true);
      buildService?.watchProject();
    }
    return result;
  });
  ipcMain.handle('project:create', (_event, request: ArcCreateProjectRequest) => projectService?.create(request));
  ipcMain.handle('project:launchMatchingEngine', (_event, candidate: string) =>
    projectService?.launchMatchingEngine(candidate),
  );
  ipcMain.handle('project:clone', (_event, request: ArcCloneProjectRequest) => projectService?.clone(request));
  ipcMain.handle('project:removeRecent', (_event, descriptorPath: string) =>
    projectService?.removeRecent(descriptorPath),
  );
  ipcMain.handle('project:delete', (_event, descriptorPath: string) =>
    projectService?.deleteProject(descriptorPath, (projectRoot) => shell.trashItem(projectRoot)),
  );
  ipcMain.handle('project:readText', (_event, relativePath: string) => {
    const target = resolveProjectFile(relativePath);
    const stats = fs.statSync(target);
    if (!stats.isFile() || stats.size > 8 * 1024 * 1024)
      throw new Error('Project text file is unavailable or too large');
    return {
      path: relativePath.replaceAll('\\', '/'),
      text: fs.readFileSync(target, 'utf8'),
      modifiedAt: stats.mtime.toISOString(),
    };
  });
  ipcMain.handle('project:writeText', (_event, relativePath: string, text: string) => {
    if (!projectService?.active()?.writable) throw new Error('The active project is read-only');
    if (Buffer.byteLength(text, 'utf8') > 8 * 1024 * 1024) throw new Error('Project text file is too large');
    const target = resolveProjectFile(relativePath);
    const temporary = `${target}.tmp-${process.pid}`;
    fs.writeFileSync(temporary, text, 'utf8');
    fs.renameSync(temporary, target);
    livePlayContentPublication?.materialSaved(target);
    return { succeeded: true };
  });
  ipcMain.handle('project:createAsset', async (_event, request: { path?: unknown; text?: unknown; kind?: unknown }) => {
    if (!projectService?.active()?.writable) throw new Error('The active project is read-only');
    if (typeof request?.path !== 'string' || typeof request?.text !== 'string')
      throw new Error('Asset creation request is invalid');
    if (!['material', 'materialInstance', 'materialFunction', 'flow', 'shader'].includes(String(request.kind)))
      throw new Error('Asset creation kind is unsupported');
    if (Buffer.byteLength(request.text, 'utf8') > 8 * 1024 * 1024) throw new Error('Authored asset is too large');

    const target = resolveProjectFile(request.path);
    if (fs.existsSync(target)) throw new Error(`An asset already exists at ${request.path}`);
    const temporary = `${target}.tmp-${process.pid}-${Date.now()}`;
    let created = false;
    try {
      fs.writeFileSync(temporary, request.text, { encoding: 'utf8', flag: 'wx' });
      fs.renameSync(temporary, target);
      created = true;

      const scan = await hostClient?.command('asset.scan');
      if (!scan?.succeeded) throw new Error(scan?.error || 'The native asset scan failed');
      const response = await hostClient?.query('project.assets');
      if (!response?.succeeded) throw new Error(response?.error || 'The asset registry is unavailable');
      const payload = response.payload as {
        assets?: Array<{
          guid?: string;
          path?: string;
          sourcePath?: string;
          kind?: string;
          typeId?: string;
          importerId?: string;
          scope?: string;
          readOnly?: boolean;
          state?: string;
        }>;
      };
      const normalized = request.path.replaceAll('\\', '/').replace(/^\.\//, '').toLocaleLowerCase();
      const registered = payload.assets?.find(
        (asset) =>
          asset.guid &&
          asset.kind === request.kind &&
          (asset.sourcePath ?? asset.path ?? '').replaceAll('\\', '/').replace(/^\.\//, '').toLocaleLowerCase() ===
            normalized,
      );
      if (!registered?.guid) throw new Error('The created asset could not be registered');
      return registered;
    } catch (error) {
      if (fs.existsSync(temporary)) fs.rmSync(temporary, { force: true });
      if (created) {
        fs.rmSync(target, { force: true });
        fs.rmSync(`${target}.arcmeta`, { force: true });
        await hostClient?.command('asset.scan').catch(() => undefined);
      }
      throw error;
    }
  });
  ipcMain.handle('build:snapshot', () => buildService?.snapshot() ?? null);
  ipcMain.handle('buildMonitor:snapshot', () => {
    buildMonitorProject();
    return buildMonitor.snapshot();
  });
  ipcMain.handle('buildMonitor:history', (_event, offset?: number, limit?: number) => {
    buildMonitorProject();
    return buildMonitor.historyPage(offset, limit);
  });
  ipcMain.handle('buildMonitor:historyDetails', (_event, id: string, logCursor?: number, eventCursor?: number) => {
    buildMonitorProject();
    return buildMonitor.historyDetails(id, logCursor, eventCursor);
  });
  ipcMain.handle('buildMonitor:clearHistory', () => {
    buildMonitorProject();
    buildMonitor.clearHistory();
  });
  ipcMain.handle('buildMonitor:revealArtifact', async (_event, runId: string, artifactPath: string) => {
    // Only a path recorded by the current project's persisted run can be
    // opened. Never let renderer-supplied paths turn into arbitrary shell access.
    const project = projectService?.active();
    if (!project || typeof runId !== 'string' || typeof artifactPath !== 'string')
      throw new Error('No active project artifact');
    buildMonitorProject();
    const detail = buildMonitor.historyDetails(runId);
    if (!detail) throw new Error('Build run not found for this project');
    const resolved = resolveBuildArtifactPath(project.projectRoot, detail.run.artifacts, artifactPath);
    if (fs.statSync(resolved).isDirectory()) return shell.openPath(resolved);
    shell.showItemInFolder(resolved);
    return '';
  });
  ipcMain.handle('workflow:cookOptions', () => buildService?.workflows.options() ?? null);
  ipcMain.handle('workflow:execute', (_event, request: WorkflowRequest, authority?: string) => {
    if (!buildService) throw new Error('Build service unavailable');
    return buildService.workflows.execute(request, authority);
  });
  ipcMain.handle('workflow:snapshot', () => buildService?.workflows.snapshot() ?? null);
  ipcMain.handle('workflow:cancel', (_event, requestId: string) => {
    if (typeof requestId !== 'string') throw new Error('Invalid workflow request ID');
    buildService?.workflows.cancel(requestId);
  });
  ipcMain.handle('build:plan', (_event, request: WorkflowRequest) => {
    if (!buildService) throw new Error('Project build service is unavailable');
    return buildService.plan(request);
  });
  ipcMain.handle('build:execute', (_event, request: ArcBuildRequest) => buildService?.execute(request));
  ipcMain.handle('build:openDiagnostic', async (_event, file: string) => {
    const project = projectService?.active();
    if (!project || typeof file !== 'string' || !file.trim()) throw new Error('Build diagnostic path is invalid');
    const root = fs.realpathSync(project.projectRoot);
    const candidate = path.isAbsolute(file) ? path.normalize(file) : path.resolve(root, file);
    const relative = path.relative(root, candidate);
    if (!relative || relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative))
      throw new Error('Build diagnostic path escapes the active project');
    if (!fs.statSync(candidate).isFile()) throw new Error('Build diagnostic file does not exist');
    return shell.openPath(candidate);
  });
  ipcMain.handle('settings:openAndroidSdkManager', async () => {
    const sdkValidation = settingsService?.snapshot().pathValidation?.[androidToolchainSettingKeys.sdkPath];
    if (!sdkValidation?.valid || !sdkValidation.resolvedPath)
      return { succeeded: false, error: 'Android SDK is not validated' };

    const launcher = resolveAndroidSdkManagerLauncher(sdkValidation.resolvedPath);
    if (!launcher)
      return {
        succeeded: false,
        error: 'Android SDK Manager was not found. Install Android SDK Command-line Tools or Android Studio.',
      };

    if (launcher.kind === 'gui') {
      const error = await shell.openPath(launcher.command);
      return error ? { succeeded: false, error } : { succeeded: true, error: '' };
    }

    if (process.platform !== 'win32')
      return {
        succeeded: false,
        error: 'Opening the command-line Android SDK Manager is currently supported on Windows hosts.',
      };

    try {
      const quote = (value: string) => `"${value.replaceAll('"', '""')}"`;
      const commandLine = `call ${[launcher.command, ...launcher.args].map(quote).join(' ')}`;
      const terminal = spawn(process.env.ComSpec ?? 'cmd.exe', ['/D', '/K', commandLine], {
        cwd: launcher.cwd,
        detached: true,
        stdio: 'ignore',
        windowsHide: false,
      });
      terminal.unref();
      return { succeeded: true, error: '' };
    } catch (error) {
      return { succeeded: false, error: error instanceof Error ? error.message : String(error) };
    }
  });
  ipcMain.handle('settings:snapshot', () => settingsService?.snapshot() ?? null);
  const androidTargets = () => {
    if (!androidTargetService) throw new Error('Android target service is unavailable');
    return androidTargetService;
  };
  ipcMain.handle('android:list-targets', () => androidTargets().listTargets());
  ipcMain.handle('android:open-device-manager', () => openAndroidDeviceManager());
  ipcMain.handle('android:start-emulator', (_event, target: AndroidTargetReference) =>
    androidTargets().startEmulator(target),
  );
  ipcMain.handle('android:resolve-target', (_event, target: AndroidTargetReference) =>
    androidTargets().resolveTarget(target),
  );
  ipcMain.handle(
    'settings:update',
    (_event, scope: 'user' | 'project', changes: Record<string, unknown>, expectedRevision: number) => {
      const updated = settingsService?.update(scope, changes, expectedRevision);
      if (Object.hasOwn(changes, 'extensions.allowProjectExtensions')) extensionService?.invalidate();
      return updated;
    },
  );
  ipcMain.handle('vcs:snapshot', () => sourceControlService?.snapshot());
  ipcMain.handle('vcs:diff', (_event, filePath: string, staged = false) =>
    sourceControlService?.diff(filePath, staged),
  );
  ipcMain.handle('vcs:stage', (_event, paths: string[]) => sourceControlService?.stage(paths));
  ipcMain.handle('vcs:unstage', (_event, paths: string[]) => sourceControlService?.unstage(paths));
  ipcMain.handle('vcs:discard', async (_event, paths: string[]) => {
    const target = activeWindow();
    if (!target) throw new Error('No active editor window');
    const confirmation = await dialog.showMessageBox(target, {
      type: 'warning',
      title: 'Discard local changes?',
      message: `Discard changes in ${paths.length} file(s)?`,
      detail: 'This operation cannot be undone by ARC.',
      buttons: ['Discard', 'Cancel'],
      defaultId: 1,
      cancelId: 1,
      noLink: true,
    });
    return confirmation.response === 0
      ? sourceControlService?.discard(paths)
      : { succeeded: false, output: '', error: 'Discard cancelled' };
  });
  ipcMain.handle('vcs:checkout', async (_event, reference: string) => {
    const target = activeWindow();
    if (!target) throw new Error('No active editor window');
    const confirmation = await dialog.showMessageBox(target, {
      type: 'question',
      title: 'Switch Git reference?',
      message: `Checkout '${reference}'?`,
      detail: 'Unsaved working tree changes may prevent or complicate the checkout.',
      buttons: ['Checkout', 'Cancel'],
      defaultId: 1,
      cancelId: 1,
      noLink: true,
    });
    return confirmation.response === 0
      ? sourceControlService?.checkout(reference)
      : { succeeded: false, output: '', error: 'Checkout cancelled' };
  });
  ipcMain.handle('vcs:pull', () => sourceControlService?.pull());
  ipcMain.handle('vcs:push', () => sourceControlService?.push());
  ipcMain.handle('vcs:commit', (_event, message: string) => sourceControlService?.commit(message));
  ipcMain.handle(
    'recovery:snapshot',
    (_event, projectGuid?: string, projectRoot?: string) => recoveryService?.snapshot(projectGuid, projectRoot) ?? null,
  );
  ipcMain.handle('recovery:restore', (_event, id: string) => recoveryService?.restore(id));
  ipcMain.handle('recovery:discard', (_event, id: string) => recoveryService?.discard(id) ?? false);
  ipcMain.handle('extensions:snapshot', (_event, force = false) => extensionService?.snapshot(force) ?? null);
  ipcMain.handle('extensions:executeCommand', (_event, id: string, arguments_: unknown[] = []) => {
    if (!extensionService) throw new Error('Extension service is unavailable');
    if (typeof id !== 'string' || !Array.isArray(arguments_)) throw new Error('Extension command request is invalid');
    return extensionService.executeCommand(id, ...arguments_);
  });
  ipcMain.handle('dialog:openProject', async () => {
    const target = activeWindow();
    if (!target) throw new Error('No active editor window');
    const result = await dialog.showOpenDialog(target, {
      title: 'Open ARC Project',
      buttonLabel: 'Open Project',
      properties: ['openFile'],
      filters: [{ name: 'ARC Project', extensions: ['arcproject'] }],
    });
    return result.canceled || !result.filePaths.length ? null : result.filePaths[0];
  });
  ipcMain.handle('dialog:projectDestination', async (_event, title = 'Select Project Destination') => {
    const target = activeWindow();
    if (!target) throw new Error('No active editor window');
    const result = await dialog.showOpenDialog(target, {
      title,
      buttonLabel: 'Select Folder',
      properties: ['openDirectory', 'createDirectory'],
    });
    return result.canceled || !result.filePaths.length ? null : result.filePaths[0];
  });

  ipcMain.handle('host:query', (_event, type: string, payload: Record<string, unknown> = {}) =>
    hostClient?.query(type, payload),
  );
  ipcMain.handle('host:reconnect', async () => {
    sharedViewportTargets.clear();
    sharedViewportPresented.clear();
    sharedViewportFailures.clear();
    hostClient?.restart();
    const project = projectService?.active() ?? null;
    if (!hostClient?.connected) {
      return {
        appVersion: app.getVersion(),
        engineHostConnected: false,
        viewportMode: 'unavailable',
        hostError: hostClient?.error || 'Native editor host is unavailable',
        activeProject: project,
      };
    }
    if (project) {
      const reopened = await projectService?.open(project.descriptorPath, { readOnly: !project.writable });
      if (!reopened?.succeeded) {
        return {
          appVersion: app.getVersion(),
          engineHostConnected: false,
          viewportMode: 'unavailable',
          hostError: reopened?.error || 'Native host could not reopen the active project',
          activeProject: project,
        };
      }
    }
    return {
      appVersion: app.getVersion(),
      engineHostConnected: true,
      viewportMode: connectedViewportMode(),
      hostError: '',
      activeProject: project,
    };
  });
  ipcMain.handle(
    'host:command',
    (_event, type: string, payload: Record<string, unknown>, edit?: Record<string, unknown>) =>
      hostClient?.command(type, payload, edit),
  );
  ipcMain.handle('ai-gateway:status', () => aiGateway?.status() ?? null);
  ipcMain.handle('ai-gateway:approve', (_event, requestId: string) => agentHarness?.approveEdit(requestId) ?? false);
  ipcMain.handle('ai-gateway:deny', (_event, requestId: string) => agentHarness?.denyEdit(requestId) ?? false);
  ipcMain.handle('ai-gateway:revoke', async (_event, clientId: string) => {
    await agentHarness?.revokeClient(clientId);
  });
  ipcMain.handle('ai-gateway:cancelEdit', async (_event, sessionId: string, clientId: string) =>
    agentHarness?.invoke('edit.cancel', { editSessionId: sessionId }, clientId),
  );
  ipcMain.handle('ai-gateway:undoLastEdit', async () => agentHarness?.undoLastCommittedEdit());
  ipcMain.handle('dialog:openScene', async (_event, options: OpenSceneDialogOptions = {}) => {
    const target = activeWindow();
    if (!target) {
      throw new Error('No active editor window');
    }
    const result = await dialog.showOpenDialog(target, {
      title: options.append ? 'Import Scene Into Current' : 'Open Scene',
      buttonLabel: options.append ? 'Import' : 'Open',
      properties: ['openFile'],
      filters: [
        { name: 'Scene Assets', extensions: ['arcscene', 'glb', 'gltf', 'fbx', 'obj', 'scene'] },
        { name: 'All Files', extensions: ['*'] },
      ],
    });
    if (result.canceled || result.filePaths.length === 0) {
      return { canceled: true };
    }

    const filePath = result.filePaths[0];
    const response = await hostClient?.command('scene.open', {
      path: filePath,
      append: Boolean(options.append),
    });
    return {
      canceled: false,
      filePath,
      response,
    };
  });
  ipcMain.handle('dialog:saveScene', async () => {
    const target = activeWindow();
    if (!target) throw new Error('No active editor window');
    const result = await dialog.showSaveDialog(target, {
      title: 'Save ARC Scene',
      buttonLabel: 'Save',
      defaultPath: 'Untitled.arcscene',
      filters: [{ name: 'ARC Scene', extensions: ['arcscene'] }],
    });
    if (result.canceled || !result.filePath) return { canceled: true };
    const response = await hostClient?.command('scene.saveAs', { path: result.filePath });
    return { canceled: false, filePath: result.filePath, response };
  });
  ipcMain.handle('dialog:createPrefab', async (_event, entity: { index: number; generation: number }) => {
    const target = activeWindow();
    if (!target) throw new Error('No active editor window');
    const result = await dialog.showSaveDialog(target, {
      title: 'Create ARC Prefab',
      buttonLabel: 'Create Prefab',
      defaultPath: 'NewPrefab.arcprefab',
      filters: [{ name: 'ARC Prefab', extensions: ['arcprefab'] }],
    });
    if (result.canceled || !result.filePath) return { canceled: true };
    const response = await hostClient?.command('prefab.create', { entity, path: result.filePath });
    return { canceled: false, filePath: result.filePath, response };
  });
  ipcMain.handle('dialog:instantiatePrefab', async (_event, parent?: { index: number; generation: number }) => {
    const target = activeWindow();
    if (!target) throw new Error('No active editor window');
    const result = await dialog.showOpenDialog(target, {
      title: 'Instantiate ARC Prefab',
      buttonLabel: 'Instantiate',
      properties: ['openFile'],
      filters: [{ name: 'ARC Prefab', extensions: ['arcprefab'] }],
    });
    if (result.canceled || result.filePaths.length === 0) return { canceled: true };
    const filePath = result.filePaths[0];
    const response = await hostClient?.command('prefab.instantiate', {
      path: filePath,
      ...(parent ? { parent } : {}),
    });
    return { canceled: false, filePath, response };
  });
  ipcMain.handle('viewport:attach', async (event, bounds: NativeViewportBounds) => {
    if (isCiSmoke) return { skipped: true, reason: 'ci-smoke' };
    const target = BrowserWindow.fromWebContents(event.sender);
    if (!target) {
      throw new Error('No active editor window');
    }
    const scaled = scaleViewportBounds(target, bounds);
    const fallbackReason = sharedViewportFailures.get(scaled.viewportId);
    const response = await hostClient?.command('viewport.attach', {
      nativeHandle: nativeWindowHandleNumber(target),
      ...scaled,
    });
    if (fallbackReason && response?.succeeded) {
      sharedViewportTargets.delete(scaled.viewportId);
      sharedViewportPresented.delete(scaled.viewportId);
      sharedViewportFailures.delete(scaled.viewportId);
      sendHostLog({
        level: 'warning',
        source: 'viewport.nativeFallback',
        message: `Native viewport fallback '${scaled.viewportId}' is active after shared GPU failure: ${fallbackReason}`,
      });
    } else if (fallbackReason && response?.succeeded === false) {
      sendHostLog({
        level: 'error',
        source: 'viewport.nativeFallback',
        message: `Native viewport fallback '${scaled.viewportId}' failed after shared GPU failure '${fallbackReason}': ${response.error || 'unknown native fallback error'}`,
      });
    }
    return response;
  });
  ipcMain.handle('viewport:create', async (event, bounds: NativeViewportBounds) => {
    if (isCiSmoke) return { skipped: true, reason: 'ci-smoke' };
    const target = BrowserWindow.fromWebContents(event.sender);
    if (!target) throw new Error('No active editor window');
    const scaled = scaleViewportBounds(target, bounds, true);
    sharedViewportTargets.set(scaled.viewportId, target.webContents.id);
    sharedViewportFailures.delete(scaled.viewportId);
    try {
      const response = await hostClient?.command('viewport.create', {
        viewportId: scaled.viewportId,
        output: 'sharedTexture',
        consumerProcessId: process.pid,
        width: scaled.width,
        height: scaled.height,
      });
      if (response?.succeeded === false) {
        const reason = response.error || 'Unknown shared-texture error';
        sharedViewportFailures.set(scaled.viewportId, reason);
        sendHostLog({
          level: 'error',
          source: 'viewport.sharedTexture',
          message: `Shared GPU viewport '${scaled.viewportId}' failed: ${reason}. Native fallback requires explicit confirmation in the viewport.`,
        });
      }
      return response;
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      sharedViewportFailures.set(scaled.viewportId, reason);
      sendHostLog({
        level: 'error',
        source: 'viewport.sharedTexture',
        message: `Shared GPU viewport '${scaled.viewportId}' failed: ${reason}. Native fallback requires explicit confirmation in the viewport.`,
      });
      throw error;
    }
  });
  ipcMain.handle('viewport:resize', (event, bounds: NativeViewportBounds) => {
    if (isCiSmoke) return { skipped: true, reason: 'ci-smoke' };
    const target = BrowserWindow.fromWebContents(event.sender);
    if (!target) {
      throw new Error('No active editor window');
    }
    return hostClient?.command(
      'viewport.resize',
      scaleViewportBounds(target, bounds, sharedViewportTargets.has(bounds.viewportId)),
    );
  });
  ipcMain.handle('viewport:detach', (_event, viewportId: string) => {
    sharedViewportTargets.delete(viewportId);
    sharedViewportPresented.delete(viewportId);
    sharedViewportFailures.delete(viewportId);
    return hostClient?.command('viewport.detach', { viewportId });
  });
  ipcMain.handle('viewport:setVisibility', (_event, viewportId: string, visible: boolean) =>
    hostClient?.command('viewport.setVisibility', { viewportId, visible }),
  );
  ipcMain.handle('viewport:cameraInput', (_event, input: CameraInput) =>
    hostClient?.command('viewport.cameraInput', input),
  );
  ipcMain.handle('viewport:pointer', (_event, input: Record<string, unknown>) =>
    hostClient?.command('viewport.pointer', input),
  );
  ipcMain.handle('viewport:key', (_event, input: Record<string, unknown>) =>
    hostClient?.command('viewport.key', input),
  );

  ipcMain.handle('nativeWindow:minimize', () => activeWindow()?.minimize());
  ipcMain.handle('nativeWindow:toggleMaximize', () => {
    const target = activeWindow();
    if (!target) {
      return false;
    }

    if (target.isMaximized()) {
      target.unmaximize();
      return false;
    }

    target.maximize();
    return true;
  });
  ipcMain.handle('nativeWindow:close', () => activeWindow()?.close());
  ipcMain.on('nativeWindow:closeResponse', (_event, choice: unknown) => {
    if (choice !== 'save' && choice !== 'discard' && choice !== 'cancel') return;
    const resolve = closeChoiceResolve;
    closeChoiceResolve = null;
    resolve?.(choice);
  });
  ipcMain.handle('nativeWindow:isMaximized', () => activeWindow()?.isMaximized() ?? false);

  createMainWindow();

  powerMonitor.on('suspend', () => setAllSharedViewportsVisible(false));
  powerMonitor.on('lock-screen', () => setAllSharedViewportsVisible(false));
  const restoreViewportVisibility = () => {
    const target = activeWindow();
    if (!target || target.isMinimized() || !target.isVisible()) return;
    setWindowSharedViewportsVisible(target, true);
  };
  powerMonitor.on('resume', restoreViewportVisibility);
  powerMonitor.on('unlock-screen', restoreViewportVisibility);

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createMainWindow();
    }
  });
});

app.on('window-all-closed', () => {
  if (isCiSmoke) return;
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('before-quit', (event) => {
  if (shutdownComplete) return;
  event.preventDefault();
  if (shutdownPending) return;
  shutdownPending = true;
  void (async () => {
    try {
      const target = activeWindow();
      if (target) await quiesceSharedViewportsForWindow(target);
      await stopWindowsLivePlay();
      await stopLivePlayContentServer();
      livePlayBaselines?.clear();
      await aiGateway?.stop();
    } finally {
      disposeBuiltInAgentIpc?.();
      disposeBuiltInAgentIpc = null;
      await builtInAgentAdapter?.dispose();
      builtInAgentAdapter = null;
      aiGateway = null;
      agentHarness = null;
      projectService = null;
      settingsService = null;
      androidTargetService?.dispose();
      androidTargetService = null;
      sourceControlService = null;
      recoveryService?.stop(true);
      recoveryService = null;
      extensionService = null;
      buildService?.dispose();
      livePlaySession = null;
      livePlayBaselines = null;
      buildService = null;
      hostClient?.stop();
      hostClient = null;
      shutdownComplete = true;
      app.quit();
    }
  })();
});
