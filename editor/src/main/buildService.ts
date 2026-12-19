import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

import type { ArcBuildDiagnostic, ArcBuildRequest, ArcBuildRun, ArcBuildSnapshot } from '../common/buildTypes';
import type { ArcProjectCandidate } from '../common/projectTypes';
import type { WorkflowRequest, WorkflowPlan } from '../common/projectWorkflowTypes';
import { queryProjectWorkflowPlan } from './projectWorkflowPlanner';
import { CookWorkflowService } from './cookWorkflowService';
import type { WorkflowExecutionSnapshot } from '../common/projectWorkflowTypes';
import type { WindowsBuildEnvironment } from './windowsBuildWorkflow';
import { EditorCommandTargetGraph } from './editorCommandTargetGraph';
import { beginNinjaCompileTrace } from './ninjaCompileTasks';
import { enrichCompileTrace } from './compileTaskAttribution';
import { beginMsbuildCompileTrace } from './msbuildCompileTasks';

type HostBridge = {
  command(
    type: string,
    payload?: Record<string, unknown>,
  ): Promise<{ succeeded: boolean; error?: string; payload?: unknown }>;
};

const diagnosticPattern =
  /^(.*?)(?:\((\d+)(?:,(\d+))?\)|:(\d+)(?::(\d+))?):\s*(?:(fatal error|error|warning)\s*(?:[A-Z]+\d+)?:?\s*)?(.*)$/i;

export class BuildService {
  readonly workflows: CookWorkflowService;
  private snapshotValue: ArcBuildSnapshot = {
    revision: 1,
    state: 'idle',
    configuration: 'RelWithDebInfo',
    buildRequired: false,
    reloadRequired: false,
    restartRequired: false,
    diagnostics: [],
    history: [],
  };
  private process: ChildProcessWithoutNullStreams | null = null;
  private sourceWatcher: fs.FSWatcher | null = null;
  private buildWatcher: fs.FSWatcher | null = null;
  private sequence = 0;
  private nextRunId = 0;
  private projectEpoch = 0;
  private legacyOperation = false;
  private cancelledProcesses = new WeakSet<ChildProcessWithoutNullStreams>();
  private stopCompilePolling: (() => void) | null = null;

  constructor(
    private readonly activeProject: () => ArcProjectCandidate | null,
    private readonly projectTool: () => string,
    private readonly host: HostBridge,
    private readonly publish: (snapshot: ArcBuildSnapshot) => void,
    publishWorkflow: (snapshot: WorkflowExecutionSnapshot) => void = () => {},
    buildEnvironment: (configuration: string) => WindowsBuildEnvironment | undefined = () => undefined,
    private readonly settingsBusy: () => boolean = () => false,
    private readonly onRawOutput: (
      project: ArcProjectCandidate,
      runId: string,
      stream: 'stdout' | 'stderr',
      text: string,
    ) => void = () => {},
  ) {
    this.workflows = new CookWorkflowService(
      activeProject,
      projectTool,
      () => this.legacyOperation || this.settingsBusy(),
      publishWorkflow,
      undefined,
      buildEnvironment,
      this.onRawOutput,
    );
  }

  snapshot(): ArcBuildSnapshot {
    return structuredClone(this.snapshotValue);
  }

  isBusy(): boolean {
    return this.legacyOperation || this.workflows.isBusy();
  }

  watchProject(): void {
    this.stopCompilePolling?.();
    this.workflows.invalidate();
    ++this.projectEpoch;
    this.sourceWatcher?.close();
    this.buildWatcher?.close();
    this.sourceWatcher = this.buildWatcher = null;
    const project = this.activeProject();
    this.update({
      history: [],
      runId: undefined,
      compileTrace: undefined,
      targetGraph: undefined,
      state: 'idle',
      diagnostics: [],
      buildRequired: false,
      reloadRequired: false,
      restartRequired: false,
    });
    if (!project) return;
    const sourceRoot = path.join(project.projectRoot, project.descriptor.paths.source);
    if (fs.existsSync(sourceRoot)) {
      this.sourceWatcher = fs.watch(sourceRoot, { recursive: true }, (_event, file) => {
        if (!file || !/\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx)$/i.test(file)) return;
        this.update({ buildRequired: true, reloadRequired: false });
        this.append('info', `C++ changes detected: ${file}`, 'codegen');
      });
    }
    const editorState = path.join(project.projectRoot, project.descriptor.paths.saved, 'Editor');
    fs.mkdirSync(editorState, { recursive: true });
    this.buildWatcher = fs.watch(editorState, (_event, file) => {
      if (file === 'active-build.json' && !this.process) {
        this.update({ buildRequired: false, reloadRequired: true });
        this.append('info', 'External C++ build detected; module reload required', 'module');
      }
    });
  }

  async plan(request: WorkflowRequest): Promise<WorkflowPlan> {
    const project = this.activeProject();
    if (!project) throw new Error('No project is open');
    const epoch = this.projectEpoch;
    const descriptor = JSON.stringify(project.descriptor);
    const descriptorPath = project.descriptorPath;
    const tool = this.projectTool();
    const plan = await queryProjectWorkflowPlan(tool, descriptorPath, request);
    const current = this.activeProject();
    if (
      epoch !== this.projectEpoch ||
      current?.descriptorPath !== descriptorPath ||
      JSON.stringify(current?.descriptor) !== descriptor ||
      this.projectTool() !== tool ||
      plan.projectGuid !== current.descriptor.guid
    )
      throw new Error('Project or SDK changed while planning; request a new plan');
    return plan;
  }

  async execute(request: ArcBuildRequest): Promise<ArcBuildSnapshot> {
    if (this.settingsBusy()) throw new Error('Project Settings are being applied');
    if (this.workflows.isBusy()) throw new Error('A content workflow is running; cancel it before building code');
    if (request.action === 'cancel') return this.executeLegacy(request);
    if (this.legacyOperation) throw new Error('A project build is already running');
    this.legacyOperation = true;
    try {
      return await this.executeLegacy(request);
    } finally {
      this.legacyOperation = false;
    }
  }

  private async executeLegacy(request: ArcBuildRequest): Promise<ArcBuildSnapshot> {
    if (request.action === 'cancel') {
      this.stopCompilePolling?.();
      if (this.process) {
        this.cancelledProcesses.add(this.process);
        this.process.kill();
      }
      this.process = null;
      this.update({ state: 'cancelled', completedAt: new Date().toISOString() });
      return this.snapshot();
    }
    if (this.process) throw new Error('A project build is already running');
    const project = this.activeProject();
    if (!project) throw new Error('No project is open');
    if (!project.writable) throw new Error('Project build is disabled in read-only mode');
    const configuration = request.configuration ?? this.snapshotValue.configuration;
    if (configuration !== this.snapshotValue.configuration) this.update({ configuration });
    if (request.action === 'reload') {
      await this.reloadModule(project);
      return this.snapshot();
    }
    if (request.action === 'openIde') {
      await this.runTool(
        ['ide', 'generate', '--project', project.descriptorPath, '--ide', request.ide ?? 'vscode'],
        'configuring',
      );
      await this.runTool(
        ['ide', 'launch', '--project', project.descriptorPath, '--ide', request.ide ?? 'vscode'],
        'configuring',
      );
      return this.snapshot();
    }
    if (request.action === 'rebuild') {
      await this.runTool(
        ['build', '--project', project.descriptorPath, '--config', configuration, '--target', 'clean'],
        'cleaning',
      );
      await this.runTool(['configure', '--project', project.descriptorPath, '--config', configuration], 'configuring');
      await this.runTool(['build', '--project', project.descriptorPath, '--config', configuration], 'building');
      await this.reloadAfterBuild(project);
      return this.snapshot();
    }
    const arguments_ =
      request.action === 'configure'
        ? ['configure', '--project', project.descriptorPath, '--config', configuration]
        : request.action === 'clean'
          ? ['build', '--project', project.descriptorPath, '--config', configuration, '--target', 'clean']
          : ['build', '--project', project.descriptorPath, '--config', configuration];
    await this.runTool(
      arguments_,
      request.action === 'clean' ? 'cleaning' : request.action === 'configure' ? 'configuring' : 'building',
    );
    if (request.action === 'build') await this.reloadAfterBuild(project);
    return this.snapshot();
  }

  dispose(): void {
    this.stopCompilePolling?.();
    this.workflows.invalidate();
    this.process?.kill();
    this.sourceWatcher?.close();
    this.buildWatcher?.close();
  }

  private async runTool(arguments_: string[], state: ArcBuildSnapshot['state']): Promise<void> {
    const tool = this.projectTool();
    if (!tool || !fs.existsSync(tool)) throw new Error('ARC project build tool is unavailable');
    const project = this.activeProject();
    if (!project) throw new Error('No project is open');
    const effective = [...arguments_];
    const startedMs = Date.now();
    const runId = randomUUID();
    const kind: ArcBuildRun['kind'] =
      effective[0] === 'ide' ? 'ide' : state === 'cleaning' ? 'clean' : state === 'configuring' ? 'configure' : 'build';
    const configuration = this.snapshotValue.configuration;
    this.snapshotValue.diagnostics = [];
    this.update({
      state,
      runId,
      startedAt: new Date(startedMs).toISOString(),
      completedAt: undefined,
      command: `${tool} ${effective.join(' ')}`,
      targetGraph: undefined,
      compileTrace: undefined,
    });
    const epoch = this.projectEpoch;
    const trackGraph =
      (state === 'configuring' || state === 'building') && effective[0] !== 'ide'
        ? EditorCommandTargetGraph.forProject(project, configuration, (graph) => {
            if (epoch !== this.projectEpoch || this.snapshotValue.runId !== runId) return;
            this.update({ targetGraph: graph });
          })
        : null;
    trackGraph?.prepare();
    // Ninja's log is append-only across incremental invocations. Capture a
    // cursor before spawn to exclude older builds from this run's timeline.
    const finishNinjaTrace = state === 'building' ? beginNinjaCompileTrace(project) : null;
    const msbuildTrace = state === 'building' ? beginMsbuildCompileTrace(project, runId) : null;
    if (msbuildTrace) effective.push(...msbuildTrace.args);
    await new Promise<void>((resolve, reject) => {
      const child = spawn(tool, effective, { cwd: project.projectRoot, shell: false, windowsHide: true });
      this.process = child;
      let compilePoll: ReturnType<typeof setInterval> | undefined;
      const stopPolling = () => {
        if (compilePoll !== undefined) clearInterval(compilePoll);
        compilePoll = undefined;
        if (this.stopCompilePolling === stopPolling) this.stopCompilePolling = null;
      };
      const publishMeasured = (trace: ReturnType<NonNullable<typeof finishNinjaTrace>>, final: boolean) => {
        if (!trace || (!final && !trace.tasks.length && !trace.activeTasks?.length)) return;
        if (epoch !== this.projectEpoch || this.snapshotValue.runId !== runId) return;
        const enriched = enrichCompileTrace(project, trace, this.snapshotValue.targetGraph);
        if (JSON.stringify(enriched) !== JSON.stringify(this.snapshotValue.compileTrace))
          this.update({ compileTrace: enriched });
      };
      if (state === 'building' && (finishNinjaTrace || msbuildTrace)) {
        this.stopCompilePolling = stopPolling;
        compilePoll = setInterval(() => {
          if (this.process !== child) return;
          try {
            publishMeasured(msbuildTrace?.snapshot() ?? finishNinjaTrace?.(), false);
          } catch {
            // Live native observations are best-effort, never build failures.
          }
        }, 750);
      }
      let failedToStart = false;
      // CMake output and the CLI's failure summary can arrive on different
      // pipes. Keep independent partial lines to avoid joining two errors.
      const pending = { info: '', error: '' };
      const consume = (data: Buffer, severity: 'info' | 'error') => {
        try {
          this.onRawOutput(project, runId, severity === 'info' ? 'stdout' : 'stderr', data.toString('utf8'));
        } catch {
          // History storage never interrupts the compiler.
        }
        try {
          trackGraph?.observe(data.toString('utf8'), severity === 'info' ? 'stdout' : 'stderr');
        } catch {
          // Build monitoring never interrupts the native CLI.
        }
        const lines = (pending[severity] + data.toString('utf8')).split(/\r?\n/);
        pending[severity] = lines.pop() ?? '';
        for (const line of lines) if (line.trim()) this.parseLine(line, severity);
      };
      child.stdout.on('data', (data: Buffer) => consume(data, 'info'));
      child.stderr.on('data', (data: Buffer) => consume(data, 'error'));
      child.on('error', (error) => {
        failedToStart = true;
        stopPolling();
        msbuildTrace?.finish();
        this.process = null;
        this.append('error', error.message, 'compiler');
        this.recordRun(kind, configuration, startedMs, 'failed');
        this.update({ state: 'failed', buildRequired: true, completedAt: new Date().toISOString() });
        reject(error);
      });
      child.on('close', (code) => {
        if (failedToStart) return;
        stopPolling();
        trackGraph?.finish();
        try {
          const compileTrace = msbuildTrace?.finish() ?? finishNinjaTrace?.();
          publishMeasured(compileTrace, true);
        } catch {
          // Native telemetry must not affect compilation or cancellation.
        }
        if (pending.info.trim()) this.parseLine(pending.info, code === 0 ? 'info' : 'error');
        if (pending.error.trim()) this.parseLine(pending.error, 'error');
        this.process = null;
        if (this.cancelledProcesses.delete(child)) {
          this.recordRun(kind, configuration, startedMs, 'cancelled');
          this.update({ state: 'cancelled', completedAt: new Date().toISOString() });
          reject(new Error('Project build cancelled'));
          return;
        }
        if (code !== 0) {
          const hasError = this.snapshotValue.diagnostics.some((item) => item.severity === 'error');
          if (!hasError) {
            const operation = kind === 'configure' ? 'Configure' : kind === 'clean' ? 'Clean' : 'Build';
            const message = `${operation} failed (exit ${String(code)}). See CMake output and ARC SDK settings.`;
            this.append('error', message, 'compiler');
          }
        }
        this.recordRun(kind, configuration, startedMs, code === 0 ? 'succeeded' : 'failed');
        if (code === 0) {
          this.update({ state: 'succeeded', buildRequired: false, completedAt: new Date().toISOString() });
          resolve();
        } else {
          this.update({ state: 'failed', buildRequired: true, completedAt: new Date().toISOString() });
          reject(new Error(`Project build exited with code ${String(code)}`));
        }
      });
    });
  }

  private recordRun(
    kind: ArcBuildRun['kind'],
    configuration: string,
    startedMs: number,
    result: ArcBuildRun['result'],
  ): void {
    const diagnostics = this.snapshotValue.diagnostics;
    const run: ArcBuildRun = {
      id: ++this.nextRunId,
      runId: this.snapshotValue.runId,
      kind,
      configuration,
      startedAt: new Date(startedMs).toISOString(),
      durationMs: Math.max(0, Date.now() - startedMs),
      result,
      warningCount: diagnostics.filter((item) => item.severity === 'warning').length,
      errorCount: diagnostics.filter((item) => item.severity === 'error').length,
    };
    this.update({ history: [...(this.snapshotValue.history ?? []).slice(-11), run] });
  }

  private async reloadAfterBuild(project: ArcProjectCandidate): Promise<void> {
    try {
      await this.reloadModule(project);
    } catch (error) {
      this.update({ state: 'failed', reloadRequired: true, completedAt: new Date().toISOString() });
      throw error;
    }
  }

  private async reloadModule(project: ArcProjectCandidate): Promise<void> {
    const activeBuildPath = path.join(
      project.projectRoot,
      project.descriptor.paths.saved,
      'Editor',
      'active-build.json',
    );
    const activeBuild = JSON.parse(fs.readFileSync(activeBuildPath, 'utf8')) as { moduleManifest?: string };
    if (!activeBuild.moduleManifest) throw new Error('Build completed without a module manifest');
    const manifest = JSON.parse(
      fs.readFileSync(path.resolve(project.projectRoot, activeBuild.moduleManifest), 'utf8'),
    ) as {
      modules?: Array<{ id?: string; path?: string }>;
    };
    const moduleId = project.descriptor.modules.find((module) => module.kind === 'editor' && module.enabled)?.id;
    const module = manifest.modules?.find((candidate) => candidate.id === moduleId);
    if (!moduleId || !module?.path) throw new Error('Build manifest does not contain the project editor module');
    const response = await this.host.command('project.reloadModule', {
      path: module.path,
      engineVersion: project.descriptor.engineVersion,
      projectGuid: project.descriptor.guid,
      moduleId,
    });
    if (!response.succeeded) {
      this.update({ reloadRequired: true });
      this.append('error', response.error ?? 'Project module reload failed', 'module');
      throw new Error(response.error ?? 'Project module reload failed');
    }
    const payload = response.payload as { classification?: string } | undefined;
    const restartRequired = payload?.classification === 'nativeHostRestartRequired';
    this.update({
      reloadRequired: restartRequired,
      restartRequired,
    });
    this.append('info', `Module reload: ${payload?.classification ?? 'complete'}`, 'module');
  }

  private parseLine(line: string, fallback: ArcBuildDiagnostic['severity']): void {
    const match = diagnosticPattern.exec(line);
    // CMake and Ninja errors often lack a file:line diagnostic. Preserve
    // their severity instead of presenting a CMake error as informational.
    const errorLine = /\b(?:cmake error|fatal error|error(?:\s+[A-Z]+\d+)?\s*:|ninja:\s*error)/i.test(line);
    const warningLine = /\b(?:cmake warning|warning(?:\s+[A-Z]+\d+)?\s*:)/i.test(line);
    let severity: ArcBuildDiagnostic['severity'] = fallback;
    if (warningLine || /warning/i.test(match?.[6] ?? '')) severity = 'warning';
    if (errorLine || /error/i.test(match?.[6] ?? '')) severity = 'error';
    this.snapshotValue.diagnostics.push({
      sequence: ++this.sequence,
      severity,
      message: match?.[7]?.trim() || line.trim(),
      file: match?.[1] && /[\\/]|\.[a-z]+$/i.test(match[1]) ? match[1] : undefined,
      line: Number(match?.[2] ?? match?.[4]) || undefined,
      column: Number(match?.[3] ?? match?.[5]) || undefined,
      category: /link|LNK\d+/i.test(line) ? 'linker' : /reflection|codegen/i.test(line) ? 'codegen' : 'compiler',
    });
    this.publish(this.snapshot());
  }

  private append(
    severity: ArcBuildDiagnostic['severity'],
    message: string,
    category: ArcBuildDiagnostic['category'],
  ): void {
    this.snapshotValue.diagnostics.push({ sequence: ++this.sequence, severity, message, category });
    this.publish(this.snapshot());
  }

  private update(changes: Partial<ArcBuildSnapshot>): void {
    this.snapshotValue = { ...this.snapshotValue, ...changes, revision: this.snapshotValue.revision + 1 };
    this.publish(this.snapshot());
  }
}
