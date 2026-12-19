import type { ArcProjectDescriptor } from '../common/projectTypes';

/** Resolve an authored client profile without depending on descriptor order. */
export function selectWindowsLivePlayProfile(
  descriptor: ArcProjectDescriptor,
  architecture = process.arch === 'arm64' ? 'arm64' : 'x86_64',
  selection: { profile?: string; configuration?: string } = {},
) {
  if (!descriptor.modules.some((module) => module.enabled && module.kind === 'runtime'))
    throw new Error('Windows standalone Play requires an enabled runtime module');
  const renderer = descriptor.renderer.backend;
  const targetId = `windows-${architecture === 'x86_64' ? 'x64' : architecture}-${renderer}`;
  if (renderer !== 'vulkan' || !descriptor.targetPlatforms.some((target) => target.enabled && target.id === targetId))
    throw new Error('Enable the Windows Vulkan client target matching this computer before standalone Play');
  const candidates = descriptor.cookProfiles.filter(
    (profile) =>
      profile.platform === 'windows' &&
      profile.architecture === architecture &&
      profile.renderer === renderer &&
      ['RelWithDebInfo', 'Debug'].includes(profile.configuration) &&
      descriptor.buildConfigurations.includes(profile.configuration) &&
      (!selection.profile || profile.id === selection.profile) &&
      (!selection.configuration || profile.configuration === selection.configuration),
  );
  const preferred = candidates.some((profile) => profile.configuration === 'RelWithDebInfo')
    ? candidates.filter((profile) => profile.configuration === 'RelWithDebInfo')
    : candidates;
  if (preferred.length !== 1)
    throw new Error(
      preferred.length
        ? 'Windows standalone Play has multiple matching Development profiles; keep one matching client profile in Project Settings'
        : 'Add a Windows Vulkan RelWithDebInfo client cook profile in Project Settings and build it before standalone Play',
    );
  return { profile: preferred[0], targetId };
}
