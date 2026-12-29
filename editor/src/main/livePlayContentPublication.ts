import fs from 'node:fs';
import path from 'node:path';
import type { LivePlaySceneBaseline } from './livePlaySceneBaseline';
import { prepareLivePlayCookedStaging, type LivePlayCookInput } from './livePlayEphemeralCook';
import { prepareLivePlayRemoteRelease, type LivePlayRemoteRelease } from './livePlayRemoteRelease';
import type { WorkflowProcessRequest } from './workflowProcess';
import { EditorCookedContentServer } from './editorCookedContentServer';

/**
 * C9.4b: trusted editor-main orchestration for the initial standalone Play
 * generation. The capture is already sealed by L1.3a. The cooker verifies a
 * private package, C9.1 freezes it, and only then C9.4a promotes it over HTTP.
 *
 * Saved material updates reuse this sealed scene and publish new generations.
 * No credentials or authoring paths are returned from this coordinator.
 */
export type LivePlayContentPublicationInput = Readonly<{
  baseline: LivePlaySceneBaseline;
  projectGuid: string;
  projectRoot: string;
  descriptorPath: string;
  assetRoots: readonly string[];
  cooker: string;
  profile: string;
  target: LivePlayCookInput['target'];
  textureFamilies: readonly string[];
  engineVersion: string;
  server: EditorCookedContentServer;
  isCurrent: () => boolean;
  onMaterialUpdateError?: (message: string) => void;
  materialDebounceMs?: number;
}>;

export type LivePlayPublishedContent = Readonly<{
  projectGuid: string;
  profile: string;
  textureFamily: string;
  generation: number;
  sceneGuid: string;
  sceneAssetGuid: string;
  descriptorSha256: string;
  objectCount: number;
}>;

type CookRunner = (request: WorkflowProcessRequest) => Promise<string>;

const materialTypes = new Map([
  ['.arcmat', 'a7ca55e7-0000-0001-0000-000000000003'],
  ['.arcmatinst', 'a7ca55e7-0000-0001-0000-00000000000e'],
]);
const guidPattern = /^[a-f\d]{8}(?:-[a-f\d]{4}){3}-[a-f\d]{12}$/iu;
type SavedMaterial = Readonly<{ file: string; guid: string; revision: number }>;

function inside(root: string, file: string): boolean {
  const relative = path.relative(root, file);
  return relative !== '' && relative !== '..' && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative);
}

/** Resolve the saved source and metadata independently; neither may escape content roots. */
function savedMaterialIdentity(input: LivePlayContentPublicationInput, file: string): { file: string; guid: string } {
  const expectedType = materialTypes.get(path.extname(file).toLowerCase());
  if (!expectedType) throw new Error('Only saved material and material-instance assets support live publication');
  const root = fs.realpathSync(input.projectRoot);
  const source = fs.realpathSync(path.resolve(root, file));
  const metadata = `${source}.arcmeta`;
  const realMetadata = fs.realpathSync(metadata);
  const allowed = input.assetRoots.some((entry) => {
    const content = fs.realpathSync(path.resolve(root, entry));
    return inside(root, content) && inside(content, source) && inside(content, realMetadata);
  });
  if (!allowed || fs.lstatSync(metadata).isSymbolicLink() || path.relative(metadata, realMetadata) !== '')
    throw new Error('Saved material or metadata is outside registered project content');
  const sourceStat = fs.statSync(source);
  const metadataStat = fs.statSync(realMetadata);
  if (
    !sourceStat.isFile() ||
    sourceStat.size > 8 * 1024 * 1024 ||
    !metadataStat.isFile() ||
    metadataStat.size > 1024 * 1024
  )
    throw new Error('Saved material or metadata is unavailable or oversized');
  const identity = JSON.parse(fs.readFileSync(realMetadata, 'utf8')) as {
    format?: unknown;
    formatVersion?: unknown;
    guid?: unknown;
    type?: unknown;
  };
  if (
    identity.format !== 'arc.asset-meta' ||
    identity.formatVersion !== 1 ||
    typeof identity.guid !== 'string' ||
    !guidPattern.test(identity.guid) ||
    identity.guid === '00000000-0000-0000-0000-000000000000' ||
    identity.type !== expectedType
  )
    throw new Error('Saved material has invalid or mismatched asset metadata');
  return { file: source, guid: identity.guid.toLowerCase() };
}

/**
 * A cook profile can advertise several possible texture families. Do not
 * silently publish the first one and misrepresent a target as compatible.
 * Target/device-specific selection for multiple variants arrives in C9.4c.
 */
export function selectLivePlayTextureFamily(
  release: Pick<LivePlayRemoteRelease, 'variants'>,
  configuredFamilies: readonly string[],
): string {
  const familyPattern = /^[a-z0-9_-]{1,32}$/u;
  const allowed = new Set(configuredFamilies);
  if (!allowed.size || [...allowed].some((family) => !familyPattern.test(family)))
    throw new Error('The selected cook profile has an invalid texture-family policy');
  const families = release.variants.map((variant) => variant.family);
  if (new Set(families).size !== families.length || families.some((family) => !familyPattern.test(family)))
    throw new Error('The cooked release contains unsafe or duplicate target variants');
  const compatible = families.filter((family) => allowed.has(family));
  if (compatible.length !== 1)
    throw new Error(
      compatible.length === 0
        ? 'No cooked texture family matches the selected target profile'
        : 'Multiple compatible cooked variants require an explicit target texture-family selection',
    );
  return compatible[0];
}

export class LivePlayContentPublication {
  private readonly controller = new AbortController();
  private pending: Promise<LivePlayPublishedContent> | null = null;
  private published: LivePlayPublishedContent | null = null;
  private publishedInventory: Readonly<Record<string, string>> = {};
  private updating: Promise<void> | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private readonly saved = new Map<string, SavedMaterial>();
  private saveRevision = 0;
  private updateRequested = false;

  constructor(
    private readonly input: LivePlayContentPublicationInput,
    private readonly runCook?: CookRunner,
  ) {}

  /** One initial release per captured session. Material revisions retain that sealed scene. */
  start(): Promise<LivePlayPublishedContent> {
    if (this.pending || this.controller.signal.aborted)
      throw new Error('C9 initial publication already started or cancelled');
    this.pending = this.publish(1).then((published) => {
      this.published = published;
      this.scheduleMaterialUpdate();
      return published;
    });
    return this.pending;
  }

  /** Called only after a successful editor save. It never turns a successful save into a failure. */
  materialSaved(file: string): boolean {
    if (
      !this.pending ||
      this.controller.signal.aborted ||
      !this.input.isCurrent() ||
      !materialTypes.has(path.extname(file).toLowerCase())
    )
      return false;
    try {
      const identity = savedMaterialIdentity(this.input, file);
      if (!this.saved.has(identity.file) && this.saved.size >= 4096)
        throw new Error('Too many saved materials are awaiting live publication');
      this.saved.set(identity.file, { ...identity, revision: ++this.saveRevision });
      this.updateRequested = true;
      // Repeated saves before cooking starts share one quiet-period debounce.
      if (this.timer) clearTimeout(this.timer);
      this.timer = null;
      this.scheduleMaterialUpdate();
      return true;
    } catch (error) {
      this.reportMaterialError(error);
      return false;
    }
  }

  private reportMaterialError(error: unknown): void {
    const message = error instanceof Error ? error.message : 'Unknown live material publication failure';
    try {
      if (this.input.onMaterialUpdateError) this.input.onMaterialUpdateError(message);
      else console.warn(`[arc-live-material] ${message}`);
    } catch {
      // A failed diagnostic sink must not reject the save or background task.
    }
  }

  private scheduleMaterialUpdate(): void {
    if (!this.published || !this.updateRequested || this.updating || this.timer || this.controller.signal.aborted)
      return;
    this.timer = setTimeout(() => {
      this.timer = null;
      this.updating = this.publishSavedMaterials().finally(() => {
        this.updating = null;
        this.scheduleMaterialUpdate();
      });
    }, this.input.materialDebounceMs ?? 150);
  }

  private async publishSavedMaterials(): Promise<void> {
    const saved = [...this.saved.values()];
    this.updateRequested = false;
    try {
      this.assertCurrent();
      const generation = this.published!.generation + 1;
      if (!Number.isSafeInteger(generation)) throw new Error('Live material generation limit reached');
      this.published = await this.publish(generation, saved);
      for (const material of saved)
        if (this.saved.get(material.file)?.revision === material.revision) this.saved.delete(material.file);
    } catch (error) {
      // Keep failed identities for the next save, without repeatedly cooking a
      // malformed source. Saves that arrived during cooking request one follow-up.
      if (!this.controller.signal.aborted && this.input.isCurrent()) this.reportMaterialError(error);
    }
  }

  /** Called BEFORE private staging cleanup on stop, project change or quit. */
  async cancel(): Promise<void> {
    this.controller.abort();
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.updateRequested = false;
    this.saved.clear();
    await Promise.allSettled([this.pending, this.updating]);
  }

  private assertCurrent(): void {
    this.controller.signal.throwIfAborted();
    if (!this.input.isCurrent()) throw new Error('C9 publication session or active project changed');
  }

  private async publish(generation: number, saved: readonly SavedMaterial[] = []): Promise<LivePlayPublishedContent> {
    const input = this.input;
    this.assertCurrent();
    if (
      input.baseline.projectGuid !== input.projectGuid ||
      input.baseline.targetProfile !== input.profile ||
      !input.baseline.sessionId ||
      !input.baseline.instanceId ||
      !input.engineVersion ||
      !input.cooker ||
      !input.textureFamilies.length
    )
      throw new Error('C9 publication requires complete, matching trusted session and target identities');

    const validateSaved = () => {
      for (const material of saved)
        if (savedMaterialIdentity(input, material.file).guid !== material.guid)
          throw new Error('Saved material identity changed during live publication');
    };
    validateSaved();
    const cooked = await prepareLivePlayCookedStaging(
      {
        baseline: input.baseline,
        projectGuid: input.projectGuid,
        projectRoot: input.projectRoot,
        descriptorPath: input.descriptorPath,
        assetRoots: input.assetRoots,
        cooker: input.cooker,
        profile: input.profile,
        target: input.target,
        signal: this.controller.signal,
        isCurrent: () => !this.controller.signal.aborted && input.isCurrent(),
      },
      this.runCook,
    );
    let promoted = false;
    try {
      this.assertCurrent();
      if (
        cooked.runtimeBuildId !== input.baseline.buildId ||
        cooked.sessionId !== input.baseline.sessionId ||
        cooked.instanceId !== input.baseline.instanceId
      )
        throw new Error('The cooked C9 generation does not belong to this Live Play session');

      const release = await prepareLivePlayRemoteRelease({
        staged: cooked,
        engineVersion: input.engineVersion,
        generation,
        signal: this.controller.signal,
        isCurrent: () => !this.controller.signal.aborted && input.isCurrent(),
      });
      this.assertCurrent();
      const family = selectLivePlayTextureFamily(release, input.textureFamilies);
      const variant = release.variants.find((value) => value.family === family);
      if (!variant) throw new Error('The compatible cooked release descriptor is missing');
      const inventory = variant.assetInventory;
      const changes = {
        changed: Object.keys(inventory)
          .filter((guid) => this.publishedInventory[guid] !== inventory[guid])
          .sort(),
        removed: Object.keys(this.publishedInventory)
          .filter((guid) => !Object.hasOwn(inventory, guid))
          .sort(),
      };

      // Do not promote before the final session check; C9.4a independently
      // verifies the sealed descriptor and all manifest/chunk SHA-256 objects.
      validateSaved();
      await input.server.publish(release, input.profile, family, generation === 1 ? undefined : changes, () =>
        this.assertCurrent(),
      );
      promoted = true;
      this.publishedInventory = inventory;
      this.assertCurrent();
      return Object.freeze({
        projectGuid: release.projectGuid,
        profile: input.profile,
        textureFamily: family,
        generation: release.generation,
        sceneGuid: release.sceneGuid,
        sceneAssetGuid: release.sceneAssetGuid,
        descriptorSha256: variant.descriptorSha256,
        objectCount: variant.chunkCount + 1,
      });
    } catch (error) {
      // Successful generations remain immutable while HTTP readers and replay
      // entries can reference them. Failed unpublished candidates can be removed.
      if (!promoted) fs.rmSync(cooked.directory, { recursive: true, force: true });
      throw error;
    }
  }
}
