import type { WorkflowRequest } from '../common/projectWorkflowTypes';
import type { CookWorkflowService } from './cookWorkflowService';

type Workflows = Pick<CookWorkflowService, 'execute' | 'snapshot' | 'cancel' | 'isBusy'>;

/** Own the entire Build/Play attempt, including time before a child process exists. */
export class WindowsPlayPreparation {
  private pending?: { cancelled: boolean; cancelBuild: () => void; settled: Promise<void> };

  async run<T>(options: {
    workflows: Workflows;
    request: WorkflowRequest;
    isCurrent: () => boolean;
    preparing: () => void;
    launch: (assertCurrent: () => void, build: Awaited<ReturnType<Workflows['execute']>>) => Promise<T>;
    cleanup: () => Promise<void>;
  }): Promise<T> {
    if (this.pending) throw new Error('Standalone Build and Play is already in progress');
    if (options.workflows.isBusy()) throw new Error('Wait for the current project workflow before starting Play');
    let settle!: () => void;
    const attempt = {
      cancelled: false,
      cancelBuild: () => {},
      settled: new Promise<void>((resolve) => {
        settle = resolve;
      }),
    };
    this.pending = attempt;
    const assertCurrent = () => {
      if (attempt.cancelled || !options.isCurrent()) throw new Error('Standalone Play cancelled or project changed');
    };
    try {
      assertCurrent();
      options.preparing();
      // Always run the incremental build: a previous publication alone does
      // not prove that the executable matches the current project sources.
      const build = options.workflows.execute(options.request);
      const requestId = options.workflows.snapshot().requestId;
      attempt.cancelBuild = () => {
        if (requestId) options.workflows.cancel(requestId);
      };
      const result = await build;
      assertCurrent();
      if (result.state !== 'succeeded') throw new Error(result.error || 'Development build did not succeed');
      return await options.launch(assertCurrent, result);
    } catch (error) {
      await options.cleanup();
      throw error;
    } finally {
      this.pending = undefined;
      settle();
    }
  }

  /** Cancel only this attempt's build, then let the caller stop any child before awaiting cleanup. */
  cancel(): Promise<void> {
    const attempt = this.pending;
    if (!attempt) return Promise.resolve();
    attempt.cancelled = true;
    attempt.cancelBuild();
    return attempt.settled;
  }

  async stop<T>(stopSession: () => Promise<T>, stopContent: () => Promise<void>): Promise<T> {
    const pending = this.cancel();
    try {
      // Abort cooking before waiting for the attempt, and attach rejection
      // handlers to both shutdown operations before either can complete.
      const [session, content] = await Promise.allSettled([stopSession(), stopContent()]);
      if (session.status === 'rejected') throw session.reason;
      if (content.status === 'rejected') throw content.reason;
      return session.value;
    } finally {
      await pending;
    }
  }
}
