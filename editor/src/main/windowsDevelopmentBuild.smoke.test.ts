import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { expect, it, vi } from 'vitest';
import type { EditorSettingsSnapshot } from '../common/editorWorkflowTypes';
import type { ArcProjectCandidate } from '../common/projectTypes';
import { CookWorkflowService } from './cookWorkflowService';
import { resolveWindowsBuildEnvironment } from './windowsBuildWorkflow';
import { selectWindowsLivePlayProfile } from './windowsLivePlayProfile';
import { resolvePublishedWindowsLivePlay } from './windowsLivePlaySession';
import { windowsToolchainSettingKeys } from './windowsToolchain';
import { runWorkflowProcess } from './workflowProcess';

const sdk = process.env.ARC_WINDOWS_BUILD_TEST_SDK;
const cmake = process.env.ARC_WINDOWS_BUILD_TEST_CMAKE;
const studio = process.env.ARC_WINDOWS_BUILD_TEST_VS;

it.skipIf(process.platform !== 'win32' || !sdk || !cmake || !studio)(
  'publishes a fresh installed-SDK Development client through the editor Build workflow',
  async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'arc-development-build-'));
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
      const result = await service.execute({
        action: 'build',
        profile: selected.profile.id,
        targetId: selected.targetId,
        destination: 'none',
        sessionId: '',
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
    } finally {
      vi.unstubAllEnvs();
      fs.rmSync(root, { recursive: true, force: true });
    }
  },
  300_000,
);
