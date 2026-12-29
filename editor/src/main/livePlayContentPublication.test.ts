import { createHash } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { EditorCookedContentServer } from './editorCookedContentServer';
import {
  LivePlayContentPublication,
  selectLivePlayTextureFamily,
  type LivePlayContentPublicationInput,
} from './livePlayContentPublication';
import type { LivePlayRemoteRelease } from './livePlayRemoteRelease';
import type { LivePlaySceneBaseline } from './livePlaySceneBaseline';
import type { WorkflowProcessRequest } from './workflowProcess';

const projectGuid = '11111111-2222-4333-8444-555555555555';
const sceneGuid = '22222222-2222-2222-2222-222222222222';
const sceneAssetGuid = '33333333-3333-3333-3333-333333333333';
const sha256 = (value: Buffer | string) => createHash('sha256').update(value).digest('hex');

const roots: string[] = [];
const servers: EditorCookedContentServer[] = [];
const publications: LivePlayContentPublication[] = [];
afterEach(async () => {
  await Promise.all(publications.splice(0).map((publication) => publication.cancel()));
  await Promise.all(servers.splice(0).map((server) => server.stop()));
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

function writeMaterial(input: LivePlayContentPublicationInput, name: string, guid: string): string {
  const file = path.resolve(input.projectRoot, name);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, '{}');
  fs.writeFileSync(
    file + '.arcmeta',
    JSON.stringify({
      format: 'arc.asset-meta',
      formatVersion: 1,
      guid,
      type: file.endsWith('.arcmatinst')
        ? 'a7ca55e7-0000-0001-0000-00000000000e'
        : 'a7ca55e7-0000-0001-0000-000000000003',
    }),
  );
  return file;
}

async function feed(f: ReturnType<typeof fixture>, token: string) {
  const response = await fetch(f.server.snapshot().origin + '/sessions/' + f.baseline.sessionId + '/changes?after=0', {
    headers: { Authorization: 'Bearer ' + token },
  });
  expect(response.status).toBe(200);
  return (await response.json()) as {
    currentGeneration: number;
    events: Array<{ generation: number; changed: string[]; removed: string[] }>;
  };
}

function fixture(families: readonly string[] = ['bc']) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'arc-c9-4b-publish-'));
  roots.push(root);
  const projectRoot = path.join(root, 'project');
  const contentRoot = path.join(projectRoot, 'Content');
  const sessionRoot = path.join(root, 'private');
  fs.mkdirSync(contentRoot, { recursive: true });
  fs.mkdirSync(sessionRoot);
  const scene = path.join(contentRoot, 'Scene.arcscene');
  fs.writeFileSync(scene, JSON.stringify({ format: 'arc.scene', scene: { id: sceneGuid }, entities: [] }));
  fs.writeFileSync(
    scene + '.arcmeta',
    JSON.stringify({
      format: 'arc.asset-meta',
      formatVersion: 1,
      guid: sceneAssetGuid,
      type: 'a7ca55e7-0000-0001-0000-000000000001',
    }),
  );
  const authoring = JSON.stringify({
    format: 'arc.scene',
    scene: { id: sceneGuid },
    entities: [{ guid: '44444444-4444-4444-4444-444444444444', transform: { position: [1, 2, 3] } }],
  });
  const scenePath = path.join(sessionRoot, 'initial-scene.arcscene');
  fs.writeFileSync(scenePath, authoring);
  const descriptorPath = path.join(projectRoot, 'Game.arcproject');
  fs.writeFileSync(descriptorPath, '{}');
  const cooker = path.join(root, 'arc-cook');
  fs.writeFileSync(cooker, '');
  const baseline: LivePlaySceneBaseline = {
    projectGuid,
    buildId: 'runtime-build-1',
    targetProfile: 'windows-x64-vulkan',
    sessionId: 'session-test-1',
    instanceId: 'instance-test-1',
    sceneGuid,
    sceneName: 'Scene',
    sourceScenePath: scene,
    sceneRevision: 7,
    historyRevision: 5,
    entityCount: 1,
    sha256: sha256(authoring),
    byteLength: Buffer.byteLength(authoring),
    scenePath,
    directory: sessionRoot,
  };
  const server = new EditorCookedContentServer({
    projectRoot,
    sessionRoot,
    projectGuid,
    runtimeBuildId: baseline.buildId,
    sessionId: baseline.sessionId,
    instanceId: baseline.instanceId,
  });
  servers.push(server);
  let current = true;
  const input: LivePlayContentPublicationInput = {
    baseline,
    projectGuid,
    projectRoot,
    descriptorPath,
    assetRoots: ['Content'],
    cooker,
    profile: baseline.targetProfile,
    target: { platform: 'windows', architecture: 'x86_64', renderer: 'vulkan' },
    textureFamilies: families,
    engineVersion: '0.1.0',
    server,
    isCurrent: () => current,
  };
  const cookedPayload = Buffer.from('binary cooked scene payload');
  const packaged = Buffer.alloc(4096 + cookedPayload.length);
  Buffer.from('ARCPAK1\0').copy(packaged);
  cookedPayload.copy(packaged, 4096);
  const chunkName = 'startup-' + sha256(packaged) + '.arcpak';
  const dependencies = new Map<string, string>();
  const calls: WorkflowProcessRequest[] = [];
  const run = vi.fn(async (request: WorkflowProcessRequest) => {
    calls.push(request);
    const arg = (name: string) => request.args[request.args.indexOf(name) + 1];
    if (request.args[0] === 'cook') {
      const variants = families.map((family) => {
        const manifest = path.join(arg('--output'), family + '.arccookmanifest');
        fs.writeFileSync(
          manifest,
          JSON.stringify({
            format: 'arc.cook-manifest',
            version: 1,
            buildId: 'cook-build-1',
            roots: [sceneAssetGuid],
            target: {
              name: baseline.targetProfile,
              platform: 'windows',
              architecture: 'x86_64',
              renderer: 'vulkan',
              configuration: 'development',
              textures: family,
            },
            artifacts: [],
          }),
        );
        return { family, manifest };
      });
      return JSON.stringify({ event: 'cook.complete', variants });
    }
    if (request.args[0] === 'verify') return 'verified';
    if (request.args[0] === 'package') {
      const manifest = arg('--manifest');
      const output = arg('--output');
      const data = JSON.parse(fs.readFileSync(manifest, 'utf8')) as Record<string, unknown>;
      const records = [{ asset: sceneAssetGuid, payload: cookedPayload, type: 'a7ca55e7-0000-0001-0000-000000000001' }];
      for (const relative of fs.readdirSync(contentRoot, { recursive: true })) {
        const file = path.join(contentRoot, String(relative));
        if (!/\.arcmat(?:inst)?$/u.test(file)) continue;
        const identity = JSON.parse(fs.readFileSync(file + '.arcmeta', 'utf8')) as { guid: string; type: string };
        records.push({ asset: identity.guid, type: identity.type, payload: fs.readFileSync(file) });
      }
      for (const [asset, content] of dependencies)
        records.push({ asset, type: 'a7ca55e7-0000-0001-0000-000000000002', payload: Buffer.from(content) });
      const packageBytes = Buffer.concat([packaged.subarray(0, 4096), ...records.map((record) => record.payload)]);
      const packageName = 'startup-' + sha256(packageBytes) + '.arcpak';
      let offset = 4096;
      data.artifacts = records.map((record) => {
        const artifact = {
          asset: record.asset,
          type: record.type,
          name: record.asset === sceneAssetGuid ? 'scene' : 'runtime',
          schemaVersion: 1,
          schema: 'a7ca55e7-0000-0003-0000-000000000001',
          hash: sha256(record.payload),
          chunk: packageName,
          offset,
          size: record.payload.length,
          storedSize: record.payload.length,
          compressed: false,
        };
        offset += record.payload.length;
        return artifact;
      });
      const packedManifest = path.join(output, 'windows-x64-vulkan.arccookmanifest');
      fs.writeFileSync(packedManifest, JSON.stringify(data));
      fs.writeFileSync(path.join(output, packageName), packageBytes);
      return JSON.stringify({ event: 'package.complete', manifest: packedManifest });
    }
    throw new Error('Unexpected cooker operation');
  });
  return {
    root,
    input,
    baseline,
    server,
    run,
    calls,
    chunkName,
    packaged,
    dependencies,
    getCurrent: () => current,
    changeProject: () => {
      current = false;
    },
  };
}

describe('C9.4b editor live-play publication orchestration', () => {
  it('cooks an unsaved scene, seals C9.1 release and exposes only verified HTTP objects', async () => {
    const f = fixture();
    await f.server.start();
    const token = f.server.issueClientToken();
    const publication = new LivePlayContentPublication(f.input, f.run);
    const result = await publication.start();
    expect(result).toMatchObject({
      projectGuid,
      profile: 'windows-x64-vulkan',
      textureFamily: 'bc',
      sceneGuid,
      sceneAssetGuid,
      generation: 1,
      objectCount: 2,
    });
    expect(result.descriptorSha256).toMatch(/^[a-f0-9]{64}$/u);
    expect(f.calls.map((call) => call.args[0])).toEqual(['cook', 'verify', 'package', 'verify']);
    expect(f.calls[0].args).toContain(f.baseline.scenePath);
    expect(f.calls[0].args).toContain('--ephemeral-asset-guid');
    const origin = f.server.snapshot().origin!;
    const response = await fetch(origin + '/releases/' + projectGuid + '/windows-x64-vulkan/current.json', {
      headers: { Authorization: 'Bearer ' + token },
    });
    expect(response.status).toBe(200);
    const metadata = (await response.json()) as {
      target: { cookProfile: string; textureFamily: string };
      chunks: Array<{ sha256: string }>;
      cookManifest: { sha256: string };
      baseBuildId: string;
      cookBuildId: string;
    };
    expect(metadata.target).toEqual({
      platform: 'windows',
      architecture: 'x86_64',
      renderer: 'vulkan',
      cookProfile: 'windows-x64-vulkan',
      textureFamily: 'bc',
    });
    expect(metadata.baseBuildId).toBe('runtime-build-1');
    expect(metadata.cookBuildId).toBe('cook-build-1');
    expect(metadata.chunks).toHaveLength(1);
    const chunk = await fetch(origin + '/objects/sha256/' + metadata.chunks[0].sha256, {
      headers: { Authorization: 'Bearer ' + token },
    });
    expect(chunk.status).toBe(200);
    expect(Buffer.from(await chunk.arrayBuffer())).toEqual(f.packaged);
    expect(fs.readFileSync(f.baseline.sourceScenePath, 'utf8')).not.toContain('[1,2,3]');
    expect(fs.readFileSync(f.baseline.scenePath, 'utf8')).toContain('[1,2,3]');
    expect(() => publication.start()).toThrow(/already started/);
    await publication.cancel();
  });

  it('rejects a damaged package without exposing half-cooked releases', async () => {
    const f = fixture();
    await f.server.start();
    const broken = async (request: WorkflowProcessRequest) => {
      const result = await f.run(request);
      if (request.args[0] === 'package') {
        const file = path.join(request.args[request.args.indexOf('--output') + 1], f.chunkName);
        const damaged = Buffer.from(fs.readFileSync(file));
        damaged[4096] ^= 0xff;
        fs.writeFileSync(file, damaged);
      }
      return result;
    };
    const publication = new LivePlayContentPublication(f.input, broken);
    await expect(publication.start()).rejects.toThrow(/artifact hash mismatch/);
    expect(f.server.snapshot().profiles).toEqual([]);
  });

  it('cancels in-progress cook on Stop without publishing or leaving a pending task', async () => {
    const f = fixture();
    await f.server.start();
    let started!: () => void;
    const didStart = new Promise<void>((resolve) => {
      started = resolve;
    });
    const runner = vi.fn((request: WorkflowProcessRequest): Promise<string> => {
      started();
      return new Promise<string>((_resolve, reject) => {
        if (request.signal.aborted) reject(new Error('Cook aborted'));
        else request.signal.addEventListener('abort', () => reject(new Error('Cook aborted')), { once: true });
      });
    });
    const publication = new LivePlayContentPublication(f.input, runner);
    const pending = publication.start();
    const rejected = expect(pending).rejects.toThrow(/Cook aborted/);
    await didStart;
    await publication.cancel();
    await rejected;
    expect(f.server.snapshot().profiles).toHaveLength(0);
    expect(fs.readdirSync(f.baseline.directory).sort()).toEqual(['initial-scene.arcscene']);
    expect(() => publication.start()).toThrow(/cancelled/);
  });

  it('rejects stale projects while cooking and never promotes their private release', async () => {
    const f = fixture();
    await f.server.start();
    const runner = async (request: WorkflowProcessRequest) => {
      const result = await f.run(request);
      if (request.args[0] === 'cook') f.changeProject();
      return result;
    };
    await expect(new LivePlayContentPublication(f.input, runner).start()).rejects.toThrow(/session changed/);
    expect(f.server.snapshot().profiles).toHaveLength(0);
  });

  it('fails closed on ambiguous and mismatched texture-family selection', async () => {
    const release = {
      variants: [
        { family: 'bc', descriptorPath: '', descriptorSha256: '', cookedBuildId: '', chunkCount: 1 },
        { family: 'portable', descriptorPath: '', descriptorSha256: '', cookedBuildId: '', chunkCount: 1 },
      ],
    } satisfies Pick<LivePlayRemoteRelease, 'variants'>;
    expect(selectLivePlayTextureFamily(release, ['bc'])).toBe('bc');
    expect(() => selectLivePlayTextureFamily(release, ['astc'])).toThrow(/No cooked texture family/);
    expect(() => selectLivePlayTextureFamily(release, ['bc', 'portable'])).toThrow(/Multiple compatible/);
    expect(() => selectLivePlayTextureFamily(release, ['BC'])).toThrow(/invalid texture-family/);
    expect(() => selectLivePlayTextureFamily(release, [])).toThrow(/invalid texture-family/);
    const f = fixture(['bc', 'portable']);
    await f.server.start();
    const publication = new LivePlayContentPublication(f.input, f.run);
    await expect(publication.start()).rejects.toThrow(/explicit target texture-family/);
    expect(f.server.snapshot().profiles).toHaveLength(0);
  });

  it('rejects identity mismatches and never invokes the cooker', async () => {
    const f = fixture();
    await f.server.start();
    const publication = new LivePlayContentPublication({ ...f.input, projectGuid: sceneGuid }, f.run);
    await expect(publication.start()).rejects.toThrow(/matching trusted session/);
    expect(f.run).not.toHaveBeenCalled();
    expect(f.server.snapshot().profiles).toHaveLength(0);
  });
});

describe('TOOLS-1 saved material publication', () => {
  const materialGuid = '44444444-4444-4444-4444-444444444444';
  const instanceGuid = '55555555-5555-5555-5555-555555555555';

  it('coalesces saved materials into one increasing generation and retains the sealed scene baseline', async () => {
    const f = fixture();
    await f.server.start();
    const token = f.server.issueClientToken();
    const errors = vi.fn();
    const publication = new LivePlayContentPublication(
      { ...f.input, materialDebounceMs: 10, onMaterialUpdateError: errors },
      f.run,
    );
    publications.push(publication);
    const initial = await publication.start();
    const sealed = fs.readFileSync(f.baseline.scenePath);
    const material = writeMaterial(f.input, 'Content/Surface.arcmat', materialGuid);
    const instance = writeMaterial(f.input, 'Content/Surface.arcmatinst', instanceGuid);
    expect(publication.materialSaved(material)).toBe(true);
    expect(publication.materialSaved(material)).toBe(true);
    expect(publication.materialSaved(instance)).toBe(true);
    await vi.waitFor(() => expect(f.server.snapshot().profiles[0].generation).toBe(2));
    expect(f.calls.filter((call) => call.args[0] === 'cook')).toHaveLength(2);
    expect((await feed(f, token)).events[1]).toMatchObject({
      generation: 2,
      changed: [materialGuid, instanceGuid],
      removed: [],
    });
    expect(fs.readFileSync(f.baseline.scenePath)).toEqual(sealed);
    expect(
      f.calls.filter((call) => call.args[0] === 'cook').every((call) => call.args.includes(f.baseline.scenePath)),
    ).toBe(true);
    const previous = await fetch(f.server.snapshot().origin + '/objects/sha256/' + initial.descriptorSha256, {
      headers: { Authorization: 'Bearer ' + token },
    });
    expect(previous.status).toBe(200);
    expect(errors).not.toHaveBeenCalled();
  });

  it('serializes saves arriving during a cook into one follow-up generation', async () => {
    const f = fixture();
    await f.server.start();
    let release!: () => void;
    const blocked = new Promise<void>((resolve) => {
      release = resolve;
    });
    let cooking = 0,
      maximum = 0,
      cooks = 0;
    const runner = async (request: WorkflowProcessRequest) => {
      if (request.args[0] !== 'cook') return f.run(request);
      maximum = Math.max(maximum, ++cooking);
      if (++cooks === 2) await blocked;
      try {
        return await f.run(request);
      } finally {
        --cooking;
      }
    };
    const publication = new LivePlayContentPublication({ ...f.input, materialDebounceMs: 1 }, runner);
    publications.push(publication);
    await publication.start();
    const material = writeMaterial(f.input, 'Content/Surface.arcmat', materialGuid);
    const instance = writeMaterial(f.input, 'Content/Surface.arcmatinst', instanceGuid);
    expect(publication.materialSaved(material)).toBe(true);
    await vi.waitFor(() => expect(cooks).toBe(2));
    expect(publication.materialSaved(instance)).toBe(true);
    expect(publication.materialSaved(instance)).toBe(true);
    expect(publication.materialSaved(material)).toBe(true);
    expect(cooks).toBe(2);
    release();
    await vi.waitFor(() => expect(f.server.snapshot().profiles[0].generation).toBe(3));
    expect(cooks).toBe(3);
    expect(maximum).toBe(1);
  });

  it('reports actual dependency changes and removals without marking identical repacked assets changed', async () => {
    const f = fixture();
    await f.server.start();
    const token = f.server.issueClientToken();
    const textureGuid = '66666666-6666-6666-6666-666666666666';
    const removedGuid = '77777777-7777-7777-7777-777777777777';
    const material = writeMaterial(f.input, 'Content/Surface.arcmat', materialGuid);
    f.dependencies.set(textureGuid, 'original texture');
    f.dependencies.set(removedGuid, 'unused dependency');
    const publication = new LivePlayContentPublication({ ...f.input, materialDebounceMs: 1 }, f.run);
    publications.push(publication);
    await publication.start();
    f.dependencies.set(textureGuid, 'changed texture');
    f.dependencies.delete(removedGuid);
    // A successful save triggers recooking, even when the saved material bytes
    // are unchanged. The manifest, rather than the save queue, owns the diff.
    publication.materialSaved(material);
    await vi.waitFor(() => expect(f.server.snapshot().profiles[0].generation).toBe(2));
    expect((await feed(f, token)).events[1]).toMatchObject({
      changed: [textureGuid],
      removed: [removedGuid],
    });
    publication.materialSaved(material);
    await vi.waitFor(() => expect(f.server.snapshot().profiles[0].generation).toBe(3));
    expect((await feed(f, token)).events[2]).toMatchObject({ changed: [], removed: [] });
  });

  it('keeps the last published inventory when verification rejects a candidate', async () => {
    const f = fixture();
    await f.server.start();
    const token = f.server.issueClientToken();
    const textureGuid = '66666666-6666-6666-6666-666666666666';
    const material = writeMaterial(f.input, 'Content/Surface.arcmat', materialGuid);
    f.dependencies.set(textureGuid, 'original texture');
    let damage = false;
    const runner = async (request: WorkflowProcessRequest) => {
      const result = await f.run(request);
      if (damage && request.args[0] === 'package') {
        const manifest = JSON.parse(result).manifest as string;
        const data = JSON.parse(fs.readFileSync(manifest, 'utf8')) as { artifacts: Array<{ chunk: string }> };
        const chunk = path.join(path.dirname(manifest), data.artifacts[0].chunk);
        const bytes = fs.readFileSync(chunk);
        bytes[4096] ^= 0xff;
        fs.writeFileSync(chunk, bytes);
      }
      return result;
    };
    const errors = vi.fn();
    const publication = new LivePlayContentPublication(
      { ...f.input, materialDebounceMs: 1, onMaterialUpdateError: errors },
      runner,
    );
    publications.push(publication);
    await publication.start();
    damage = true;
    f.dependencies.set(textureGuid, 'changed texture');
    publication.materialSaved(material);
    await vi.waitFor(() => expect(errors).toHaveBeenCalled());
    expect(f.server.snapshot().profiles[0].generation).toBe(1);
    damage = false;
    publication.materialSaved(material);
    await vi.waitFor(() => expect(f.server.snapshot().profiles[0].generation).toBe(2));
    expect((await feed(f, token)).events[1]).toMatchObject({ changed: [textureGuid], removed: [] });
  });

  it('preserves the previous HTTP generation on cook failure and includes failed saves in the next successful batch', async () => {
    const f = fixture();
    await f.server.start();
    const token = f.server.issueClientToken();
    const errors = vi.fn();
    let fail = false;
    const runner = (request: WorkflowProcessRequest) => {
      if (fail && request.args[0] === 'cook') return Promise.reject(new Error('Invalid material graph'));
      return f.run(request);
    };
    const publication = new LivePlayContentPublication(
      { ...f.input, materialDebounceMs: 1, onMaterialUpdateError: errors },
      runner,
    );
    publications.push(publication);
    await publication.start();
    const material = writeMaterial(f.input, 'Content/Surface.arcmat', materialGuid);
    const instance = writeMaterial(f.input, 'Content/Surface.arcmatinst', instanceGuid);
    fail = true;
    publication.materialSaved(material);
    await vi.waitFor(() => expect(errors).toHaveBeenCalledWith('Invalid material graph'));
    expect((await feed(f, token)).currentGeneration).toBe(1);
    fail = false;
    publication.materialSaved(instance);
    await vi.waitFor(() => expect(f.server.snapshot().profiles[0].generation).toBe(2));
    expect((await feed(f, token)).events[1].changed).toEqual([materialGuid, instanceGuid]);
  });

  it('ignores nonmaterials and rejects missing metadata, wrong asset types and sources outside content roots', async () => {
    const f = fixture();
    await f.server.start();
    const errors = vi.fn();
    const publication = new LivePlayContentPublication({ ...f.input, onMaterialUpdateError: errors }, f.run);
    publications.push(publication);
    await publication.start();
    expect(publication.materialSaved(f.baseline.sourceScenePath!)).toBe(false);
    const outside = writeMaterial(f.input, path.join(f.root, 'Outside.arcmat'), materialGuid);
    expect(publication.materialSaved(outside)).toBe(false);
    const material = writeMaterial(f.input, 'Content/Surface.arcmat', materialGuid);
    fs.writeFileSync(
      material + '.arcmeta',
      JSON.stringify({ format: 'arc.asset-meta', formatVersion: 1, guid: materialGuid, type: 'wrong' }),
    );
    expect(publication.materialSaved(material)).toBe(false);
    fs.unlinkSync(material + '.arcmeta');
    expect(publication.materialSaved(material)).toBe(false);
    expect(errors).toHaveBeenCalledTimes(3);
    expect(f.calls.filter((call) => call.args[0] === 'cook')).toHaveLength(1);
  });

  it('cancels active material cooking and drops queued saves without promoting a new generation', async () => {
    const f = fixture();
    await f.server.start();
    let cooks = 0;
    const runner = (request: WorkflowProcessRequest) => {
      if (request.args[0] === 'cook' && ++cooks === 2)
        return new Promise<string>((_resolve, reject) => {
          request.signal.addEventListener('abort', () => reject(new Error('Material cook cancelled')), { once: true });
        });
      return f.run(request);
    };
    const errors = vi.fn();
    const publication = new LivePlayContentPublication(
      { ...f.input, materialDebounceMs: 1, onMaterialUpdateError: errors },
      runner,
    );
    publications.push(publication);
    await publication.start();
    const material = writeMaterial(f.input, 'Content/Surface.arcmat', materialGuid);
    publication.materialSaved(material);
    await vi.waitFor(() => expect(cooks).toBe(2));
    publication.materialSaved(material);
    await publication.cancel();
    expect(f.server.snapshot().profiles[0].generation).toBe(1);
    expect(publication.materialSaved(material)).toBe(false);
    expect(fs.readdirSync(f.baseline.directory).filter((file) => file.startsWith('cooked-'))).toHaveLength(1);
    expect(errors).not.toHaveBeenCalled();
  });
});
