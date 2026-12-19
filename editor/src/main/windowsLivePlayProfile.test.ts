import fs from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { ArcProjectDescriptor } from '../common/projectTypes';
import { selectWindowsLivePlayProfile } from './windowsLivePlayProfile';

function descriptor(template = 'blank-3d'): ArcProjectDescriptor {
  return JSON.parse(
    fs.readFileSync(new URL(`../../../templates/${template}/__PROJECT__.arcproject`, import.meta.url), 'utf8'),
  ) as ArcProjectDescriptor;
}

describe('Windows Development profile selection', () => {
  it.each(['blank-3d', 'rendering-sample'])('provides separate Shipping and Development profiles in %s', (template) => {
    const project = descriptor(template);
    const before = JSON.stringify(project);
    const selected = selectWindowsLivePlayProfile(project, 'x86_64');
    expect(selected).toMatchObject({ targetId: 'windows-x64-vulkan', profile: { configuration: 'RelWithDebInfo' } });
    expect(
      project.cookProfiles.some((profile) => profile.platform === 'windows' && profile.configuration === 'Shipping'),
    ).toBe(true);
    expect(JSON.stringify(project)).toBe(before);
  });

  it('ignores profile ordering, Shipping, other architectures, and headless profiles', () => {
    const project = descriptor();
    const expected = selectWindowsLivePlayProfile(project, 'x86_64');
    project.cookProfiles.reverse();
    project.cookProfiles.unshift(
      { ...expected.profile, id: 'server', renderer: 'none' },
      { ...expected.profile, id: 'other-machine', architecture: 'arm64' },
    );
    expect(selectWindowsLivePlayProfile(project, 'x86_64')).toEqual(expected);
  });

  it('supports exact profile/configuration selection and rejects ambiguity', () => {
    const project = descriptor();
    const selected = selectWindowsLivePlayProfile(project, 'x86_64');
    project.cookProfiles.push({ ...selected.profile, id: 'second-development' });
    expect(() => selectWindowsLivePlayProfile(project, 'x86_64')).toThrow(/multiple/);
    expect(
      selectWindowsLivePlayProfile(project, 'x86_64', {
        profile: selected.profile.id,
        configuration: 'RelWithDebInfo',
      }),
    ).toEqual(selected);
    expect(() =>
      selectWindowsLivePlayProfile(project, 'x86_64', { profile: selected.profile.id, configuration: 'Debug' }),
    ).toThrow(/Add a Windows/);
  });

  it('keeps existing Shipping-only descriptors intact and explains how to add Development', () => {
    const project = descriptor();
    project.cookProfiles = project.cookProfiles.filter((profile) => profile.configuration === 'Shipping');
    const before = JSON.stringify(project);
    expect(() => selectWindowsLivePlayProfile(project, 'x86_64')).toThrow(/Project Settings/);
    expect(JSON.stringify(project)).toBe(before);
  });

  it.each(['server', 'disabled-target', 'undeclared-configuration'])('rejects %s projects', (invalid) => {
    const project = descriptor();
    if (invalid === 'server') project.modules = project.modules.map((module) => ({ ...module, kind: 'server' }));
    if (invalid === 'disabled-target')
      project.targetPlatforms.forEach((target) => {
        target.enabled = false;
      });
    if (invalid === 'undeclared-configuration') project.buildConfigurations = ['Shipping'];
    expect(() => selectWindowsLivePlayProfile(project, 'x86_64')).toThrow();
  });
});
