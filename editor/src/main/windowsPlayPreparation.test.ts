import { describe, expect, it, vi } from 'vitest';
import type { WorkflowRun, WorkflowRequest } from '../common/projectWorkflowTypes';
import { WindowsPlayPreparation } from './windowsPlayPreparation';

const request: WorkflowRequest = {
  action: 'build',
  profile: 'windows-development',
  targetId: 'windows-x64-vulkan',
  destination: 'none',
  sessionId: '',
};
function fixture() {
  const coordinator = new WindowsPlayPreparation();
  let finish!: (run: WorkflowRun) => void;
  const workflows = {
    isBusy: () => false,
    snapshot: () => ({ requestId: 'owned-build', planning: false, run: null, output: [], error: null }),
    execute: vi.fn(
      () =>
        new Promise<WorkflowRun>((resolve) => {
          finish = resolve;
        }),
    ),
    cancel: vi.fn(),
  };
  const options = {
    workflows,
    request,
    isCurrent: () => true,
    preparing: vi.fn(),
    launch: vi.fn(async (assertCurrent: () => void) => {
      assertCurrent();
      return 'attached';
    }),
    cleanup: vi.fn(async () => {}),
  };
  return { coordinator, options, finish: (state: WorkflowRun['state']) => finish({ state } as WorkflowRun) };
}

describe('standalone Build and Play preparation', () => {
  it('builds before resolving/launching a fresh project and permits repeat sessions', async () => {
    const f = fixture();
    for (let repeat = 0; repeat < 2; ++repeat) {
      const pending = f.coordinator.run(f.options);
      expect(f.options.preparing).toHaveBeenCalledTimes(repeat + 1);
      expect(f.options.launch).toHaveBeenCalledTimes(repeat);
      expect(f.options.workflows.execute).toHaveBeenLastCalledWith(request);
      f.finish('succeeded');
      await expect(pending).resolves.toBe('attached');
    }
  });

  it.each(['failed', 'cancelled'] as const)('never launches an old publication after a %s build', async (state) => {
    const f = fixture();
    const pending = f.coordinator.run(f.options);
    f.finish(state);
    await expect(pending).rejects.toThrow('Development build');
    expect(f.options.launch).not.toHaveBeenCalled();
    expect(f.options.cleanup).toHaveBeenCalledOnce();
  });

  it('rejects duplicate Play and stops only its own build', async () => {
    const f = fixture();
    const pending = f.coordinator.run(f.options);
    await expect(f.coordinator.run(f.options)).rejects.toThrow('already in progress');
    const stopped = f.coordinator.cancel();
    expect(f.options.workflows.cancel).toHaveBeenCalledWith('owned-build');
    f.finish('succeeded');
    await expect(pending).rejects.toThrow('cancelled');
    await stopped;
    expect(f.options.launch).not.toHaveBeenCalled();
  });

  it('rejects a project change after the build', async () => {
    const f = fixture();
    let current = true;
    f.options.isCurrent = () => current;
    const pending = f.coordinator.run(f.options);
    current = false;
    f.finish('succeeded');
    await expect(pending).rejects.toThrow('project changed');
    expect(f.options.launch).not.toHaveBeenCalled();
  });

  it('cancels during scene preparation and waits for cleanup', async () => {
    const f = fixture();
    let release!: () => void;
    const captured = new Promise<void>((resolve) => {
      release = resolve;
    });
    f.options.launch = vi.fn(async (assertCurrent) => {
      await captured;
      assertCurrent();
      return 'attached';
    });
    const pending = f.coordinator.run(f.options);
    f.finish('succeeded');
    await Promise.resolve();
    expect(f.options.launch).toHaveBeenCalledOnce();
    const stopped = f.coordinator.cancel();
    release();
    await expect(pending).rejects.toThrow('cancelled');
    await stopped;
    expect(f.options.cleanup).toHaveBeenCalledOnce();
  });

  it('cleans up a launched child when baseline activation fails', async () => {
    const f = fixture();
    f.options.launch.mockRejectedValue(new Error('baseline activation failed'));
    const pending = f.coordinator.run(f.options);
    f.finish('succeeded');
    await expect(pending).rejects.toThrow('baseline activation failed');
    expect(f.options.cleanup).toHaveBeenCalledOnce();
  });

  it('leaves an unrelated build alone', async () => {
    const f = fixture();
    f.options.workflows.isBusy = () => true;
    await expect(f.coordinator.run(f.options)).rejects.toThrow('current project workflow');
    await f.coordinator.cancel();
    expect(f.options.workflows.cancel).not.toHaveBeenCalled();
    expect(f.options.cleanup).not.toHaveBeenCalled();
  });

  it('aborts private cooking before waiting for preparation and waits even if child stop fails', async () => {
    const f = fixture();
    let release!: () => void;
    const cooking = new Promise<void>((resolve) => {
      release = resolve;
    });
    f.options.launch = vi.fn(async (assertCurrent) => {
      await cooking;
      assertCurrent();
      return 'attached';
    });
    const pending = f.coordinator.run(f.options);
    const rejected = expect(pending).rejects.toThrow('cancelled');
    f.finish('succeeded');
    await Promise.resolve();
    const stopContent = vi.fn(async () => {
      release();
    });
    const stopped = f.coordinator.stop(async () => {
      throw new Error('child stop failed');
    }, stopContent);
    expect(stopContent).toHaveBeenCalledOnce();
    await expect(stopped).rejects.toThrow('child stop failed');
    await rejected;
    expect(f.options.cleanup).toHaveBeenCalledOnce();
  });
});
