import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { expect, it, vi } from 'vitest';
import type { EditorSettingsSnapshot } from '../common/editorWorkflowTypes';
import type { ArcProjectCandidate } from '../common/projectTypes';
import { CookWorkflowService } from './cookWorkflowService';
import { resolveWindowsBuildEnvironment } from './windowsBuildWorkflow';
import { selectWindowsLivePlayProfile } from './windowsLivePlayProfile';
import { resolvePublishedWindowsLivePlay, WindowsLivePlaySession } from './windowsLivePlaySession';
import { LivePlaySceneBaselineStore } from './livePlaySceneBaseline';
import { LivePlayContentPublication } from './livePlayContentPublication';
import { EditorCookedContentServer } from './editorCookedContentServer';
import { windowsToolchainSettingKeys } from './windowsToolchain';
import { WindowsPlayPreparation } from './windowsPlayPreparation';
import { runWorkflowProcess } from './workflowProcess';

const sdk = process.env.ARC_WINDOWS_BUILD_TEST_SDK;
const cmake = process.env.ARC_WINDOWS_BUILD_TEST_CMAKE;
const studio = process.env.ARC_WINDOWS_BUILD_TEST_VS;
const captureHost = process.env.ARC_WINDOWS_PLAY_TEST_HOST;
const captureArtifacts = process.env.ARC_WINDOWS_PLAY_TEST_ARTIFACTS;

type FirstFrame = { frameIndex: number; geometryPixels: number; centroid: number[]; position: number[] };
type WorkflowResult = Awaited<ReturnType<CookWorkflowService['execute']>>;

it.skipIf(process.platform !== 'win32' || !sdk || !cmake || !studio)(
  'publishes a fresh installed-SDK Development client through the editor Build workflow',
  async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'arc-development-build-'));
    if (captureHost && captureArtifacts) {
      fs.mkdirSync(captureArtifacts, { recursive: true });
      fs.rmSync(path.join(captureArtifacts, 'result.json'), { force: true });
    }
    vi.stubEnv('ARC_DEVELOPMENT_SDK', undefined);
    try {
      const tool = path.join(sdk!, 'bin', 'arc-project.exe');
      const cooker = path.join(sdk!, 'bin', 'arc-cook.exe');
      const metadata = JSON.parse(fs.readFileSync(path.join(sdk!, 'arc-development-sdk.json'), 'utf8'));
      const settings = {
        pathValidation: {
          [windowsToolchainSettingKeys.cmakePath]: { valid: true, resolvedPath: cmake },
          [windowsToolchainSettingKeys.visualStudioPath]: { valid: true, resolvedPath: studio },
        },
      } as unknown as EditorSettingsSnapshot;
      const projectRoot = path.join(root, 'Game');
      await runWorkflowProcess({
        executable: tool,
        args: [
          'create',
          '--name',
          'Game',
          '--destination',
          projectRoot,
          '--template',
          'blank-3d',
          '--templates',
          path.join(sdk!, 'share', 'arc', 'templates'),
          '--engine',
          metadata.engineVersion,
        ],
        cwd: root,
        signal: new AbortController().signal,
      });
      const descriptorPath = path.join(projectRoot, 'Game.arcproject');
      const authoredDescriptor = fs.readFileSync(descriptorPath, 'utf8');
      const authoredCMake = fs.readFileSync(path.join(projectRoot, 'CMakeLists.txt'), 'utf8');
      const descriptor = JSON.parse(authoredDescriptor);
      const project = { descriptorPath, projectRoot, descriptor, writable: true } as ArcProjectCandidate;
      const selected = selectWindowsLivePlayProfile(descriptor, 'x86_64');
      const service = new CookWorkflowService(
        () => project,
        () => tool,
        () => false,
        () => {},
        () => cooker,
        (configuration) => resolveWindowsBuildEnvironment(tool, settings, configuration),
      );
      const frames: FirstFrame[] = [];
      const scene = path.join(projectRoot, 'Content', 'Scenes', 'Startup.arcscene');
      const savedScene = fs.readFileSync(scene);
      const launchBaseline = async (build: WorkflowResult, offset: number) => {
        if (!captureHost) return;
        const frame = await captureFirstFrame(project, build, cooker, offset);
        expect(frame.frameIndex).toBe(1);
        expect(frame.geometryPixels).toBeGreaterThan(32);
        expect(frame.position[0]).toBe(offset);
        expect(fs.readFileSync(scene).equals(savedScene)).toBe(true);
        frames.push(frame);
      };
      const result = await new WindowsPlayPreparation().run({
        workflows: service,
        request: {
          action: 'build',
          profile: selected.profile.id,
          targetId: selected.targetId,
          destination: 'none',
          sessionId: '',
        },
        isCurrent: () => true,
        preparing: () => {},
        cleanup: async () => {},
        launch: async (assertCurrent, build) => {
          assertCurrent();
          await launchBaseline(build, 0);
          return build;
        },
      });
      expect(result.state, [result.error, ...service.snapshot().output].join('\n')).toBe('succeeded');
      const published = resolvePublishedWindowsLivePlay(
        projectRoot,
        result.plan.packageOutput,
        descriptor.guid,
        selected.profile.id,
        selected.targetId,
        result.plan,
      );
      expect(fs.statSync(published.executable).isFile()).toBe(true);
      expect(published.buildId).not.toBe('');
      expect(result.plan.configuration).toBe('RelWithDebInfo');
      expect(fs.readFileSync(descriptorPath, 'utf8')).toBe(authoredDescriptor);
      expect(fs.readFileSync(path.join(projectRoot, 'CMakeLists.txt'), 'utf8')).toBe(authoredCMake);

      const packageRoot = result.artifacts.find((artifact) => artifact.kind === 'package')!.path;
      const distribution = JSON.parse(fs.readFileSync(path.join(packageRoot, 'arc-distribution.json'), 'utf8'));
      const cooked = JSON.parse(fs.readFileSync(path.join(packageRoot, distribution.content.cookManifests[0]), 'utf8'));
      const codeRoot = path.join(projectRoot, descriptor.paths.build, 'RuntimeCode');
      const codeDirectory = path.join(codeRoot, fs.readdirSync(codeRoot)[0]);
      for (const mismatch of [{ configuration: 'shipping' }, { name: 'another-profile' }]) {
        const stale = path.join(root, 'stale.arccookmanifest');
        fs.writeFileSync(stale, JSON.stringify({ ...cooked, target: { ...cooked.target, ...mismatch } }));
        await expect(
          runWorkflowProcess({
            executable: tool,
            args: [
              'package',
              '--project',
              descriptorPath,
              '--profile',
              selected.profile.id,
              '--build-manifest',
              path.join(codeDirectory, 'arc-runtime-RelWithDebInfo.json'),
              '--runtime-config',
              path.join(projectRoot, descriptor.settings.renderer),
              '--cook-manifest',
              stale,
              '--output',
              path.join(root, 'rejected-package'),
            ],
            cwd: projectRoot,
            signal: new AbortController().signal,
          }),
        ).rejects.toThrow(/Cooked target is incompatible/);
        expect(fs.existsSync(path.join(root, 'rejected-package'))).toBe(false);
      }
      if (captureHost) {
        // Stop/repeat after a descriptor reordering, retaining the correct profile.
        descriptor.cookProfiles.reverse();
        fs.writeFileSync(descriptorPath, JSON.stringify(descriptor));
        expect(selectWindowsLivePlayProfile(descriptor, 'x86_64').profile.id).toBe(selected.profile.id);
        for (let repeat = 0; repeat < 2; ++repeat) {
          await new WindowsPlayPreparation().run({
            workflows: service,
            request: {
              action: 'build',
              profile: selected.profile.id,
              targetId: selected.targetId,
              destination: 'none',
              sessionId: '',
            },
            isCurrent: () => true,
            preparing: () => {},
            cleanup: async () => {},
            launch: async (assertCurrent, build) => {
              assertCurrent();
              await launchBaseline(build, 2);
            },
          });
        }
        expect(Math.abs(frames[1].centroid[0] - frames[0].centroid[0])).toBeGreaterThan(10);
        expect(frames[2].centroid[0]).toBeCloseTo(frames[1].centroid[0], 0);
        if (captureArtifacts) {
          fs.writeFileSync(
            path.join(captureArtifacts, 'result.json'),
            JSON.stringify(
              {
                status: 'passed',
                firstVisibleFrameVerified: true,
                sourceUnchanged: true,
                freshBuildAndRepeatedPlayVerified: true,
                profileReorderingVerified: true,
                sdk: JSON.parse(
                  fs.readFileSync(
                    path.join(sdk!, 'share', 'arc', 'sdk', 'RelWithDebInfo', 'build-manifest.json'),
                    'utf8',
                  ),
                ),
                frames,
              },
              null,
              2,
            ),
          );
        }
      }
    } finally {
      vi.unstubAllEnvs();
      fs.rmSync(root, { recursive: true, force: true });
    }
  },
  600_000,
);

/** Exercise the actual editor services and native host command implementation,
 * without launching Electron or controlling a user's running editor. */
async function captureFirstFrame(project: ArcProjectCandidate, build: WorkflowResult, cooker: string, offset: number) {
  const plan = build.plan;
  const published = resolvePublishedWindowsLivePlay(
    project.projectRoot,
    plan.packageOutput,
    plan.projectGuid,
    plan.profile,
    plan.targetId,
    plan,
  );
  const authority = {
    projectGuid: plan.projectGuid,
    buildId: published.buildId,
    targetProfile: plan.profile,
    sessionId: randomUUID(),
    instanceId: randomUUID(),
  };
  const profile = selectWindowsLivePlayProfile(project.descriptor, 'x86_64').profile;
  const captures = path.join(
    captureArtifacts ?? path.dirname(project.projectRoot),
    `first-frame-${offset}-${authority.sessionId}`,
  );
  fs.mkdirSync(captures, { recursive: true });
  const store = new LivePlaySceneBaselineStore({
    command: async (type, payload) => {
      expect(type).toBe('scene.autosave');
      const destination = String(payload.path);
      await runWorkflowProcess({
        executable: captureHost!,
        args: [
          project.projectRoot,
          plan.projectGuid,
          plan.engineVersion,
          '--capture-baseline',
          destination,
          String(offset),
        ],
        cwd: project.projectRoot,
        signal: new AbortController().signal,
      });
      const response = JSON.parse(fs.readFileSync(`${destination}.response.json`, 'utf8'));
      fs.unlinkSync(`${destination}.response.json`);
      return response;
    },
  });
  const session = new WindowsLivePlaySession();
  let server: EditorCookedContentServer | undefined;
  let publication: LivePlayContentPublication | undefined;
  try {
    const baseline = await store.prepare({ ...authority, projectRoot: project.projectRoot });
    server = new EditorCookedContentServer({
      projectRoot: project.projectRoot,
      sessionRoot: baseline.directory,
      projectGuid: authority.projectGuid,
      runtimeBuildId: authority.buildId,
      sessionId: authority.sessionId,
      instanceId: authority.instanceId,
    });
    await server.start();
    publication = new LivePlayContentPublication({
      baseline,
      projectGuid: authority.projectGuid,
      projectRoot: project.projectRoot,
      descriptorPath: project.descriptorPath,
      assetRoots: project.descriptor.assetRoots,
      cooker,
      profile: profile.id,
      target: { platform: profile.platform, architecture: profile.architecture, renderer: profile.renderer },
      textureFamilies: profile.textures.outputs,
      engineVersion: plan.engineVersion,
      server,
      isCurrent: () => true,
    });
    const cooked = await publication.start();
    vi.stubEnv('ARC_CI_SMOKE_CAPTURE_DIR', captures);
    await session.start({
      executable: published.executable,
      cwd: published.cwd,
      args: ['--ci-first-frame-smoke'],
      context: {
        authority,
        schemaHash: createHash('sha256').update('arc.live-play/v1').digest('hex'),
        capabilities: ['session.observe', 'content.observe', 'entity.inspect'],
        content: {
          origin: server.snapshot().origin!,
          token: server.issueClientToken(),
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
    let frame: FirstFrame | undefined;
    await expect
      .poll(
        () => {
          const state = session.snapshot();
          if (state.state !== 'connected') throw new Error(state.error ?? 'Development client disconnected');
          try {
            frame = JSON.parse(fs.readFileSync(path.join(captures, 'first-frame.json'), 'utf8'));
            return true;
          } catch {
            return false;
          }
        },
        { timeout: 120_000, interval: 100 },
      )
      .toBe(true);
    return frame!;
  } finally {
    await session.stop();
    expect(session.snapshot().state).toBe('stopped');
    await publication?.cancel();
    await server?.stop();
    store.clear();
    expect(store.current()).toBeNull();
  }
}
