import { createHash, randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { expect, it, vi } from 'vitest';
import type { ArcProjectDescriptor } from '../common/projectTypes';
import { EditorCookedContentServer } from './editorCookedContentServer';
import { LivePlayContentPublication } from './livePlayContentPublication';
import { LivePlaySceneBaselineStore } from './livePlaySceneBaseline';
import { WindowsLivePlaySession } from './windowsLivePlaySession';

const projectRoot = process.env.ARC_OFFLINE_MATERIAL_PROJECT;
const distributionRoot = process.env.ARC_OFFLINE_MATERIAL_DISTRIBUTION;
const cooker = process.env.ARC_OFFLINE_MATERIAL_COOKER;
const artifacts = process.env.ARC_OFFLINE_MATERIAL_ARTIFACTS;

type MaterialStatus = { activeGeneration: number; attemptedGeneration: number; rejectedGenerations: number };
type Image = { width: number; height: number; pixels: Buffer };

function readJson<T>(file: string): T | null {
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8')) as T;
  } catch {
    return null;
  }
}

function readImage(file: string): Image {
  const bytes = fs.readFileSync(file);
  const first = bytes.indexOf(10),
    second = bytes.indexOf(10, first + 1),
    third = bytes.indexOf(10, second + 1);
  expect(bytes.subarray(0, first).toString('ascii')).toBe('P6');
  expect(bytes.subarray(second + 1, third).toString('ascii')).toBe('255');
  const [width, height] = bytes
    .subarray(first + 1, second)
    .toString('ascii')
    .split(' ')
    .map(Number);
  const pixels = bytes.subarray(third + 1);
  expect(pixels.length).toBe(width * height * 3);
  return { width, height, pixels };
}

function patchDifference(first: Image, second: Image, centroid: readonly number[]) {
  expect([first.width, first.height]).toEqual([second.width, second.height]);
  const x0 = Math.round(centroid[0]),
    y0 = Math.round(centroid[1]);
  let absolute = 0,
    changed = 0,
    samples = 0;
  for (let y = y0 - 10; y <= y0 + 10; ++y)
    for (let x = x0 - 10; x <= x0 + 10; ++x) {
      expect(x >= 0 && x < first.width && y >= 0 && y < first.height).toBe(true);
      let pixelDifference = 0;
      for (let channel = 0; channel < 3; ++channel) {
        const offset = (y * first.width + x) * 3 + channel;
        const difference = Math.abs(first.pixels[offset] - second.pixels[offset]);
        absolute += difference;
        pixelDifference = Math.max(pixelDifference, difference);
        ++samples;
      }
      if (pixelDifference > 5) ++changed;
    }
  return { meanAbsolute: absolute / samples, changedPixels: changed };
}

// This test is launched by tools/offline_client_acceptance.py after compiling
// a real external project against an installed SDK. Normal CI unit runs skip it.
it.skipIf(process.platform !== 'win32' || !projectRoot || !distributionRoot || !cooker || !artifacts)(
  'TOOLS-1 updates material pixels in one running packaged client and preserves the last good generation',
  async () => {
    const descriptorPath = path.join(projectRoot!, 'OfflineFixture.arcproject');
    const descriptor = JSON.parse(fs.readFileSync(descriptorPath, 'utf8')) as ArcProjectDescriptor;
    const distributionBytes = fs.readFileSync(path.join(distributionRoot!, 'arc-distribution.json'));
    const buildId = createHash('sha256').update(distributionBytes).digest('hex');
    const distribution = JSON.parse(distributionBytes.toString('utf8')) as {
      projectGuid: string;
      engineVersion: string;
      entrypoint: { kind: string; value: string };
      target: { cookProfile: string; configuration: string };
    };
    expect(distribution.target.configuration).not.toBe('Shipping');
    expect(distribution.projectGuid).toBe(descriptor.guid);
    const profile = descriptor.cookProfiles.find((item) => item.id === distribution.target.cookProfile)!;
    expect(profile).toBeDefined();
    expect(distribution.entrypoint.kind).toBe('executable');
    const executable =
      process.env.ARC_OFFLINE_MATERIAL_CLIENT ?? path.join(distributionRoot!, distribution.entrypoint.value);
    const scene = path.join(projectRoot!, 'Content', 'Scenes', 'Startup.arcscene');
    const originalScene = fs.readFileSync(scene);
    const sceneDocument = JSON.parse(originalScene.toString('utf8')) as { scene: { id: string } };
    const material = path.join(projectRoot!, 'Content', 'OfflineVisual', 'Tinted.arcmatinst');
    const originalMaterial = fs.readFileSync(material);
    const texture = path.join(projectRoot!, 'Content', 'OfflineVisual', 'Checker.bmp');
    const originalTexture = fs.readFileSync(texture);
    const captures = path.join(artifacts!, 'captures');
    fs.mkdirSync(captures, { recursive: true });
    for (const name of ['result.json', 'failure.txt']) fs.rmSync(path.join(artifacts!, name), { force: true });
    for (const name of [
      'first-frame.json',
      'material-status.json',
      'material-capture.txt',
      ...Array.from({ length: 6 }, (_, index) => `frame-${index + 1}.ppm`),
      ...Array.from({ length: 6 }, (_, index) => `material-frame-${index + 1}.json`),
    ])
      fs.rmSync(path.join(captures, name), { force: true });
    fs.writeFileSync(path.join(captures, 'material-iteration.txt'), 'TOOLS-1\n');
    const authority = {
      projectGuid: descriptor.guid,
      buildId,
      targetProfile: profile.id,
      sessionId: randomUUID(),
      instanceId: randomUUID(),
    };
    // The harness supplies a trusted saved-scene capture. Production performs
    // the same sealed-baseline operation through the native authoring host.
    const store = new LivePlaySceneBaselineStore({
      command: async (type, payload) => {
        expect(type).toBe('scene.autosave');
        fs.writeFileSync(String(payload.path), originalScene);
        return {
          succeeded: true,
          sceneRevision: 1,
          payload: { sceneGuid: sceneDocument.scene.id, historyRevision: 1, sourceScenePath: scene },
        };
      },
    });
    const session = new WindowsLivePlaySession();
    const errors: string[] = [];
    let server: EditorCookedContentServer | undefined;
    let publication: LivePlayContentPublication | undefined;
    let current = true;
    const statusFile = path.join(captures, 'material-status.json');
    const connected = () => {
      const state = session.snapshot();
      if (state.state !== 'connected') throw new Error(state.error ?? 'Material iteration client disconnected');
    };
    const waitActive = async (generation: number) => {
      await expect
        .poll(
          () => {
            connected();
            return readJson<MaterialStatus>(statusFile)?.activeGeneration;
          },
          { timeout: 120_000, interval: 100 },
        )
        .toBe(generation);
    };
    const capture = async (index: number, generation: number) => {
      fs.writeFileSync(path.join(captures, 'material-capture.txt'), String(index));
      await expect
        .poll(
          () => {
            connected();
            return readJson<MaterialStatus>(path.join(captures, `material-frame-${index}.json`))?.activeGeneration;
          },
          { timeout: 30_000, interval: 100 },
        )
        .toBe(generation);
      expect(
        readJson<{ antiAliasing: number }>(path.join(captures, `material-frame-${index}.json`))?.antiAliasing,
      ).toBe(1); // render::anti_aliasing_method::disabled
      return readImage(path.join(captures, `frame-${index}.ppm`));
    };
    const saveTint = (tint: number[]) => {
      const source = JSON.parse(originalMaterial.toString('utf8')) as {
        parameterOverrides: Array<{ parameterId: string; value: number[] }>;
      };
      const parameter = source.parameterOverrides.find((item) => item.parameterId === '2182421657251318348');
      expect(parameter).toBeDefined();
      parameter!.value = tint;
      fs.writeFileSync(material, JSON.stringify(source, null, 2) + '\n');
      expect(publication!.materialSaved(material)).toBe(true);
    };
    try {
      const baseline = await store.prepare({ ...authority, projectRoot: projectRoot! });
      server = new EditorCookedContentServer({
        projectRoot: projectRoot!,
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
        projectRoot: projectRoot!,
        descriptorPath,
        assetRoots: descriptor.assetRoots,
        cooker: cooker!,
        profile: profile.id,
        target: { platform: profile.platform, architecture: profile.architecture, renderer: profile.renderer },
        textureFamilies: profile.textures.outputs,
        engineVersion: distribution.engineVersion,
        server,
        isCurrent: () => current,
        onMaterialUpdateError: (message) => errors.push(message),
      });
      const cooked = await publication.start();
      vi.stubEnv('ARC_CI_SMOKE_CAPTURE_DIR', captures);
      await session.start({
        executable,
        cwd: distributionRoot!,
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
      const pid = session.snapshot().pid;
      await waitActive(1);
      await expect.poll(() => readJson(path.join(captures, 'first-frame.json')), { timeout: 30_000 }).not.toBeNull();
      const firstFrame = readJson<{ centroid: number[]; importedMaterialInstanceVerified: boolean }>(
        path.join(captures, 'first-frame.json'),
      )!;
      expect(firstFrame.importedMaterialInstanceVerified).toBe(true);
      const initial = readImage(path.join(captures, 'frame-1.ppm'));

      saveTint([1, 0.12, 0.2, 1]);
      await waitActive(2);
      const red = await capture(2, 2);
      const redChange = patchDifference(initial, red, firstFrame.centroid);
      expect(redChange.changedPixels).toBeGreaterThan(64);
      expect(redChange.meanAbsolute).toBeGreaterThan(3);

      fs.writeFileSync(material, '{ invalid material source');
      expect(publication.materialSaved(material)).toBe(true);
      await expect.poll(() => errors.length, { timeout: 120_000, interval: 100 }).toBe(1);
      expect(server.snapshot().profiles[0].generation).toBe(2);
      expect(readJson<MaterialStatus>(statusFile)?.activeGeneration).toBe(2);
      const afterCookFailure = await capture(3, 2);
      const cookFailureChange = patchDifference(red, afterCookFailure, firstFrame.centroid);
      expect(cookFailureChange.meanAbsolute).toBeLessThan(2);

      saveTint([0.1, 0.3, 1, 1]);
      await waitActive(3);
      const blue = await capture(4, 3);
      const blueChange = patchDifference(red, blue, firstFrame.centroid);
      expect(blueChange.changedPixels).toBeGreaterThan(64);

      // This is valid cooked content, but the scoped live path intentionally
      // rejects nonmaterial artifact replacements before activating any change.
      const changedTexture = Buffer.from(originalTexture);
      changedTexture[54] ^= 0xff;
      fs.writeFileSync(texture, changedTexture);
      saveTint([0.4, 1, 0.2, 1]);
      await expect
        .poll(
          () => {
            connected();
            const status = readJson<MaterialStatus>(statusFile);
            return (
              status?.attemptedGeneration === 4 && status.activeGeneration === 3 && status.rejectedGenerations >= 1
            );
          },
          { timeout: 120_000, interval: 100 },
        )
        .toBe(true);
      expect(readJson<MaterialStatus>(statusFile)?.activeGeneration).toBe(3);
      expect(readJson<MaterialStatus>(statusFile)!.rejectedGenerations).toBeGreaterThanOrEqual(1);
      const afterRuntimeFailure = await capture(5, 3);
      const runtimeFailureChange = patchDifference(blue, afterRuntimeFailure, firstFrame.centroid);
      expect(runtimeFailureChange.meanAbsolute).toBeLessThan(2);

      fs.writeFileSync(texture, originalTexture);
      saveTint([0.15, 1, 0.2, 1]);
      await waitActive(5);
      const recovered = await capture(6, 5);
      const recoveryChange = patchDifference(blue, recovered, firstFrame.centroid);
      expect(recoveryChange.changedPixels).toBeGreaterThan(64);
      expect(session.snapshot().pid).toBe(pid);
      expect(fs.readFileSync(baseline.scenePath)).toEqual(originalScene);
      expect(fs.readFileSync(scene)).toEqual(originalScene);
      expect(errors).toHaveLength(1);
      fs.writeFileSync(
        path.join(artifacts!, 'result.json'),
        JSON.stringify(
          {
            status: 'passed',
            task: 'TOOLS-1',
            buildId,
            projectGuid: descriptor.guid,
            processId: pid,
            captures: 6,
            activeGenerations: [1, 2, 3, 5],
            rejectedGeneration: 4,
            cookFailures: errors.length,
            sameProcess: true,
            sameSceneBaseline: true,
            redChange,
            blueChange,
            cookFailureChange,
            runtimeFailureChange,
            recoveryChange,
          },
          null,
          2,
        ),
      );
    } catch (error) {
      fs.writeFileSync(
        path.join(artifacts!, 'failure.txt'),
        error instanceof Error ? (error.stack ?? error.message) : String(error),
      );
      throw error;
    } finally {
      current = false;
      await publication?.cancel();
      await session.stop();
      fs.writeFileSync(
        path.join(artifacts!, 'runtime-diagnostics.json'),
        JSON.stringify(session.diagnosticsSnapshot(), null, 2),
      );
      fs.writeFileSync(path.join(artifacts!, 'publication-errors.json'), JSON.stringify(errors, null, 2));
      await server?.stop();
      store.clear();
      fs.writeFileSync(material, originalMaterial);
      fs.writeFileSync(texture, originalTexture);
      vi.unstubAllEnvs();
    }
  },
  15 * 60_000,
);
