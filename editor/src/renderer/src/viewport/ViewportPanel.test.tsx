// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react';
import { StrictMode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ViewportPanel } from './ViewportPanel';

class TestResizeObserver {
  observe() {}
  disconnect() {}
  unobserve() {}
}

let nextAnimationFrame: FrameRequestCallback | null = null;

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', TestResizeObserver);
  vi.stubGlobal(
    'requestAnimationFrame',
    vi.fn((callback: FrameRequestCallback) => {
      nextAnimationFrame = callback;
      return 1;
    }),
  );
  vi.stubGlobal('cancelAnimationFrame', vi.fn());
  Object.defineProperty(HTMLElement.prototype, 'setPointerCapture', {
    configurable: true,
    value: vi.fn(),
  });
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
    x: 0,
    y: 0,
    top: 0,
    left: 0,
    right: 640,
    bottom: 480,
    width: 640,
    height: 480,
    toJSON: () => ({}),
  });
});

afterEach(() => {
  nextAnimationFrame = null;
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('ViewportPanel', () => {
  it.each(['success', 'failure', 'rejection'] as const)(
    'retries after a detached attachment completes with %s during StrictMode initialization',
    async (completion) => {
      let finishCreate!: (value: { succeeded: boolean; error?: string }) => void;
      let rejectCreate!: (reason: Error) => void;
      const create = vi
        .fn()
        .mockImplementationOnce(
          () =>
            new Promise((resolve, reject) => {
              finishCreate = resolve;
              rejectCreate = reject;
            }),
        )
        .mockResolvedValue({ succeeded: true });
      const detach = vi.fn();
      let poll!: () => Promise<void>;
      vi.spyOn(window, 'setInterval').mockImplementation((callback, delay) => {
        if (delay === 500) poll = callback as () => Promise<void>;
        return 1 as unknown as ReturnType<typeof window.setInterval>;
      });
      const now = vi.spyOn(Date, 'now').mockReturnValue(10_000);
      Object.defineProperty(window, 'arc', {
        configurable: true,
        value: {
          host: {
            command: vi.fn().mockResolvedValue({ succeeded: true }),
            query: vi.fn().mockResolvedValue({ succeeded: true, payload: { submitted: true, frameIndex: 0 } }),
          },
          viewport: {
            create,
            resize: vi.fn().mockResolvedValue({ succeeded: true }),
            detach,
            registerSurface: vi.fn(),
            unregisterSurface: vi.fn(),
            setVisibility: vi.fn(),
          },
        },
      });
      render(
        <StrictMode>
          <ViewportPanel
            project={null}
            startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'streamed' }}
            onCommand={vi.fn()}
            onReconnect={vi.fn().mockResolvedValue(undefined)}
          />
        </StrictMode>,
      );
      await waitFor(() => expect(detach).toHaveBeenCalledTimes(1));
      expect(create).toHaveBeenCalledTimes(1);
      await act(async () => {
        if (completion === 'rejection') rejectCreate(new Error('Detached surface'));
        else finishCreate({ succeeded: completion === 'success', error: 'Detached surface' });
      });
      now.mockReturnValue(15_000);
      await act(async () => {
        await poll();
      });
      expect(create).toHaveBeenCalledTimes(2);
      now.mockReturnValue(20_000);
      await act(async () => {
        await poll();
      });
      expect(create).toHaveBeenCalledTimes(2);
    },
  );

  it('does not recreate an initializing or attached surface while its first frame is zero', async () => {
    let finishCreate!: (value: { succeeded: boolean }) => void;
    const create = vi.fn().mockImplementation(
      () =>
        new Promise<{ succeeded: boolean }>((resolve) => {
          finishCreate = resolve;
        }),
    );
    let poll!: () => Promise<void>;
    vi.spyOn(window, 'setInterval').mockImplementation((callback, delay) => {
      if (delay === 500) poll = callback as () => Promise<void>;
      return 1 as unknown as ReturnType<typeof window.setInterval>;
    });
    const now = vi.spyOn(Date, 'now').mockReturnValue(10_000);
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          command: vi.fn().mockResolvedValue({ succeeded: true }),
          query: vi.fn().mockResolvedValue({ succeeded: true, payload: { submitted: true, frameIndex: 0 } }),
        },
        viewport: {
          create,
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn(),
          registerSurface: vi.fn(),
          unregisterSurface: vi.fn(),
          setVisibility: vi.fn(),
        },
      },
    });
    render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'streamed' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    now.mockReturnValue(15_000);
    await act(async () => {
      void poll();
    });
    expect(create).toHaveBeenCalledTimes(1);
    await act(async () => {
      finishCreate({ succeeded: true });
    });
    now.mockReturnValue(20_000);
    await act(async () => {
      await poll();
    });
    expect(create).toHaveBeenCalledTimes(1);
  });

  it('pauses a hidden viewport without detaching or recreating its host surface', async () => {
    const create = vi.fn().mockResolvedValue({ succeeded: true });
    const detach = vi.fn().mockResolvedValue({ succeeded: true });
    const setVisibility = vi.fn().mockResolvedValue({ succeeded: true });
    const startupState = { appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'streamed' as const };
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          command: vi.fn().mockResolvedValue({ succeeded: true }),
          query: vi.fn().mockResolvedValue({ succeeded: true, payload: { submitted: true, frameIndex: 1 } }),
        },
        viewport: {
          create,
          attach: vi.fn(),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach,
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
          registerSurface: vi.fn(),
          unregisterSurface: vi.fn(),
          setVisibility,
        },
      },
    });

    const props = {
      project: null,
      startupState,
      onCommand: vi.fn(),
      onReconnect: vi.fn().mockResolvedValue(undefined),
    };
    const view = render(<ViewportPanel {...props} active />);
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    view.rerender(<ViewportPanel {...props} active={false} />);
    await waitFor(() => expect(setVisibility).toHaveBeenCalledWith('viewport-1', false));
    expect(detach).not.toHaveBeenCalled();

    view.rerender(<ViewportPanel {...props} active />);
    await waitFor(() => expect(setVisibility).toHaveBeenLastCalledWith('viewport-1', true));
    expect(create).toHaveBeenCalledTimes(1);
    view.unmount();
    expect(detach).toHaveBeenCalledTimes(1);
  });

  it('uses a DOM canvas and shared viewport transport when streaming is available', async () => {
    const create = vi.fn().mockResolvedValue({ succeeded: true });
    const registerSurface = vi.fn();
    const pointer = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 1280,
              height: 960,
              fps: 60,
              frameTimeMs: 1,
              drawCalls: 1,
              frameIndex: 2,
              submitted: true,
            },
          }),
        },
        viewport: {
          create,
          attach: vi.fn(),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
          pointer,
          key: vi.fn(),
          registerSurface,
          unregisterSurface: vi.fn(),
          setVisibility: vi.fn(),
        },
      },
    });

    const view = render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'streamed' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await waitFor(() => expect(create).toHaveBeenCalled());
    expect(registerSurface).toHaveBeenCalledWith('viewport-1', expect.stringContaining('viewport-1'));
    expect(view.getByText('GPU Shared')).toBeInTheDocument();
    const canvas = view.getByLabelText('ARC 3D viewport');
    expect(canvas).toBeInstanceOf(HTMLCanvasElement);
    fireEvent.pointerMove(canvas.parentElement!, { clientX: 320, clientY: 240, pointerId: 1 });
    await waitFor(() => expect(pointer).toHaveBeenCalledWith(expect.objectContaining({ phase: 'move' })));
  });

  it('requires explicit confirmation before falling back from shared GPU rendering', async () => {
    const create = vi.fn().mockResolvedValue({ succeeded: false, error: 'D3D12 shared handle import failed' });
    const attach = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 640,
              height: 480,
              fps: 0,
              frameTimeMs: 0,
              drawCalls: 0,
              frameIndex: 0,
              submitted: false,
            },
          }),
        },
        viewport: {
          create,
          attach,
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
          pointer: vi.fn().mockResolvedValue({ succeeded: true }),
          key: vi.fn().mockResolvedValue({ succeeded: true }),
          registerSurface: vi.fn(),
          unregisterSurface: vi.fn(),
          setVisibility: vi.fn(),
        },
      },
    });

    const view = render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'streamed' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await waitFor(() => expect(view.getByText('Shared GPU viewport failed')).toBeInTheDocument());
    expect(view.getByText('D3D12 shared handle import failed')).toBeInTheDocument();
    expect(attach).not.toHaveBeenCalled();
    expect(view.getByText('GPU Shared')).toHaveAttribute(
      'title',
      expect.stringContaining('D3D12 shared handle import failed'),
    );

    fireEvent.click(view.getByRole('button', { name: 'Use Native Fallback' }));

    await waitFor(() => expect(attach).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(view.getByText('Native Fallback')).toBeInTheDocument());
    expect(view.getByText('Native Fallback')).toHaveAttribute(
      'title',
      expect.stringContaining('D3D12 shared handle import failed'),
    );
  });

  it('keeps the shared viewport backing texture synchronized with the device pixel ratio', async () => {
    vi.stubGlobal('devicePixelRatio', 2);
    const create = vi.fn().mockResolvedValue({ succeeded: true });
    const resize = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 1280,
              height: 960,
              fps: 60,
              frameTimeMs: 1,
              drawCalls: 1,
              frameIndex: 2,
              submitted: true,
            },
          }),
        },
        viewport: {
          create,
          attach: vi.fn(),
          resize,
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
          pointer: vi.fn().mockResolvedValue({ succeeded: true }),
          key: vi.fn(),
          registerSurface: vi.fn(),
          unregisterSurface: vi.fn(),
          setVisibility: vi.fn(),
        },
      },
    });

    render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'streamed' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await waitFor(() =>
      expect(create).toHaveBeenCalledWith(expect.objectContaining({ width: 640, height: 480, devicePixelRatio: 2 })),
    );

    vi.stubGlobal('devicePixelRatio', 1.25);
    nextAnimationFrame?.(16);

    await waitFor(() =>
      expect(resize).toHaveBeenCalledWith(expect.objectContaining({ width: 640, height: 480, devicePixelRatio: 1.25 })),
    );
  });

  it('resizes the native viewport when docking changes its position without changing its size', async () => {
    let left = 40;
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => ({
      x: left,
      y: 80,
      top: 80,
      left,
      right: left + 640,
      bottom: 560,
      width: 640,
      height: 480,
      toJSON: () => ({}),
    }));
    const resize = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 640,
              height: 480,
              fps: 60,
              frameTimeMs: 16.6,
              drawCalls: 1,
              frameIndex: 1,
              submitted: true,
            },
          }),
        },
        viewport: {
          attach: vi.fn().mockResolvedValue({ succeeded: true }),
          resize,
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
        },
      },
    });

    render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'native' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await waitFor(() =>
      expect(window.arc.viewport.attach).toHaveBeenCalledWith(
        expect.objectContaining({ x: 40, y: 80, width: 640, height: 480 }),
      ),
    );
    left = 260;
    nextAnimationFrame?.(16);

    await waitFor(() =>
      expect(resize).toHaveBeenCalledWith(expect.objectContaining({ x: 260, y: 80, width: 640, height: 480 })),
    );
  });

  it('toggles the adaptive grid through the viewport render options', async () => {
    const command = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          command,
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 640,
              height: 480,
              fps: 60,
              frameTimeMs: 16.6,
              drawCalls: 1,
              frameIndex: 1,
              submitted: true,
              renderOptions: {
                renderMode: 'shaded',
                visualization: 'none',
                shadows: true,
                environment: true,
                lighting: true,
                grid: true,
              },
            },
          }),
        },
        viewport: {
          attach: vi.fn().mockResolvedValue({ succeeded: true }),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
        },
      },
    });

    const view = render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'native' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    fireEvent.click(view.getByText('Show'));
    const grid = await view.findByRole('menuitemcheckbox', { name: /Grid/ });
    expect(grid).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(grid);

    await waitFor(() =>
      expect(command).toHaveBeenCalledWith(
        'viewport.setRenderOptions',
        expect.objectContaining({ grid: false, renderMode: 'shaded' }),
      ),
    );
  });

  it('uses clean selection visuals by default and exposes technical overlays as opt-in', async () => {
    const command = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          command,
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: { width: 640, height: 480, fps: 60, frameTimeMs: 16.6, drawCalls: 1, frameIndex: 1 },
          }),
        },
        viewport: {
          attach: vi.fn().mockResolvedValue({ succeeded: true }),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
        },
      },
    });

    const view = render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'native' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    fireEvent.click(view.getByText('Show'));
    expect(await view.findByRole('menuitemcheckbox', { name: /Selection Outline/ })).toHaveAttribute(
      'aria-checked',
      'true',
    );
    expect(view.getByRole('menuitemcheckbox', { name: /Hover Outline/ })).toHaveAttribute('aria-checked', 'true');
    const bounds = view.getByRole('menuitemcheckbox', { name: /Selection Bounds/ });
    expect(bounds).toHaveAttribute('aria-checked', 'false');
    expect(view.getByRole('menuitemcheckbox', { name: /Selection Wireframe/ })).toHaveAttribute(
      'aria-checked',
      'false',
    );

    fireEvent.click(bounds);
    await waitFor(() =>
      expect(command).toHaveBeenCalledWith(
        'viewport.setRenderOptions',
        expect.objectContaining({ selectionBounds: true, overlay: 'none' }),
      ),
    );

    fireEvent.click(view.getByRole('button', { name: 'Show' }));
    const wireframe = await view.findByRole('menuitemcheckbox', { name: /Selection Wireframe/ });
    fireEvent.click(wireframe);
    await waitFor(() =>
      expect(command).toHaveBeenCalledWith(
        'viewport.setRenderOptions',
        expect.objectContaining({ selectionBounds: true, overlay: 'selectedWireframe' }),
      ),
    );
  });

  it('checks the active camera, projection, and visualization menu choices', async () => {
    let visualization = 'standard';
    const command = vi.fn().mockImplementation((method: string, payload: { visualization?: string } = {}) => {
      if (method === 'viewport.setRenderOptions' && payload.visualization) visualization = payload.visualization;
      return Promise.resolve({ succeeded: true });
    });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          command,
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 640,
              height: 480,
              fps: 60,
              frameTimeMs: 16.6,
              drawCalls: 1,
              frameIndex: 1,
              submitted: true,
              renderOptions: {
                renderMode: 'shaded',
                get visualization() {
                  return visualization;
                },
                shadows: true,
                grid: false,
              },
            },
          }),
        },
        viewport: {
          attach: vi.fn().mockResolvedValue({ succeeded: true }),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
        },
      },
    });

    const view = render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'native' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    fireEvent.click(view.getByRole('button', { name: 'Show' }));
    expect(await view.findByRole('menuitemcheckbox', { name: /Grid/ })).toHaveAttribute('aria-checked', 'false');

    fireEvent.click(view.getByRole('button', { name: 'Editor Camera' }));
    let menu = await view.findByRole('menu', { name: 'Editor Camera menu' });
    let selected = within(menu).getByRole('menuitemradio', { name: 'Editor Camera' });
    expect(selected).toHaveAttribute('aria-checked', 'true');
    expect(selected.querySelector('.arc-viewport-menu-check')).toHaveTextContent('✓');

    fireEvent.click(view.getByRole('button', { name: 'Perspective' }));
    menu = await view.findByRole('menu', { name: 'Perspective menu' });
    selected = within(menu).getByRole('menuitemradio', { name: 'Perspective' });
    expect(selected).toHaveAttribute('aria-checked', 'true');
    expect(selected.querySelector('.arc-viewport-menu-check')).toHaveTextContent('✓');

    fireEvent.click(view.getByRole('button', { name: 'Lit' }));
    menu = await view.findByRole('menu', { name: 'Lit menu' });
    selected = within(menu).getByRole('menuitemradio', { name: 'Lit' });
    expect(selected).toHaveAttribute('aria-checked', 'true');
    expect(selected.querySelector('.arc-viewport-menu-check')).toHaveTextContent('✓');
    expect(within(menu).getByRole('menuitemradio', { name: 'Unlit' })).toHaveAttribute('aria-checked', 'false');
    const emission = within(menu).getByRole('menuitemradio', { name: 'Emission' });
    expect(emission).toHaveAttribute('aria-checked', 'false');
    fireEvent.click(emission);
    await waitFor(() =>
      expect(command).toHaveBeenCalledWith(
        'viewport.setRenderOptions',
        expect.objectContaining({ renderMode: 'shaded', visualization: 'emission' }),
      ),
    );
    expect(view.getByRole('button', { name: 'Emission' })).toHaveAttribute('aria-haspopup', 'menu');
  });

  it('selects texture residency debug visualization modes', async () => {
    const command = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          command,
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 640,
              height: 480,
              fps: 60,
              frameTimeMs: 16.6,
              drawCalls: 1,
              frameIndex: 1,
              submitted: true,
              renderOptions: {
                renderMode: 'shaded',
                visualization: 'standard',
                shadows: true,
                environment: true,
                lighting: true,
                grid: true,
              },
            },
          }),
        },
        viewport: {
          attach: vi.fn().mockResolvedValue({ succeeded: true }),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
        },
      },
    });

    const view = render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'native' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    fireEvent.click(view.getByRole('button', { name: 'Lit' }));
    fireEvent.click(await view.findByRole('menuitemradio', { name: 'Texture Desired Mip' }));

    await waitFor(() =>
      expect(command).toHaveBeenCalledWith(
        'viewport.setRenderOptions',
        expect.objectContaining({ renderMode: 'shaded', visualization: 'textureDesiredMip' }),
      ),
    );
    expect(view.getByRole('button', { name: 'Texture Desired Mip' })).toHaveAttribute('aria-haspopup', 'menu');
    expect(view.queryByRole('menu', { name: 'Lit menu' })).not.toBeInTheDocument();
  });

  it('portals viewport menus and dismisses them when focus moves elsewhere', async () => {
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          command: vi.fn().mockResolvedValue({ succeeded: true }),
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 640,
              height: 480,
              fps: 60,
              frameTimeMs: 16.6,
              drawCalls: 1,
              frameIndex: 1,
              submitted: true,
              renderOptions: {
                renderMode: 'shaded',
                visualization: 'standard',
                shadows: true,
                grid: false,
              },
            },
          }),
        },
        viewport: {
          attach: vi.fn().mockResolvedValue({ succeeded: true }),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
        },
      },
    });

    const view = render(
      <div>
        <ViewportPanel
          project={null}
          startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'native' }}
          onCommand={vi.fn()}
          onReconnect={vi.fn().mockResolvedValue(undefined)}
        />
        <button type="button">Outside</button>
      </div>,
    );

    fireEvent.click(view.getByRole('button', { name: 'Show' }));
    const menu = await view.findByRole('menu', { name: 'Show menu' });
    expect(view.container.contains(menu)).toBe(false);
    expect(menu).toHaveClass('ui-context-menu-portal', 'arc-viewport-floating-menu');

    fireEvent.focus(view.getByRole('button', { name: 'Outside' }));
    expect(view.queryByRole('menu', { name: 'Show menu' })).not.toBeInTheDocument();
  });

  it('retries an idle native viewport attachment until rendering starts', async () => {
    const attach = vi.fn().mockResolvedValue({ succeeded: true });
    const resize = vi.fn().mockResolvedValue({ succeeded: true });
    const query = vi.fn().mockResolvedValue({
      succeeded: true,
      payload: {
        width: 640,
        height: 480,
        fps: 0,
        frameTimeMs: 0,
        drawCalls: 0,
        frameIndex: 0,
        submitted: false,
      },
    });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: { query },
        viewport: {
          attach,
          resize,
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
        },
      },
    });

    render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'native' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await waitFor(() => expect(attach).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(attach.mock.calls.length).toBeGreaterThanOrEqual(2), { timeout: 2200 });
  });

  it('latches Alt + left-drag as focused orbit for the complete gesture', async () => {
    const cameraInput = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 640,
              height: 480,
              fps: 60,
              frameTimeMs: 16.6,
              drawCalls: 1,
              frameIndex: 1,
              submitted: true,
            },
          }),
        },
        viewport: {
          attach: vi.fn().mockResolvedValue({ succeeded: true }),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput,
        },
      },
    });

    const view = render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'native' }}
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    const viewport = view.container.querySelector('.arc-viewport-body');
    expect(viewport).not.toBeNull();

    fireEvent.pointerDown(viewport!, { pointerId: 7, button: 0, clientX: 20, clientY: 30, altKey: true });
    fireEvent.pointerMove(viewport!, { pointerId: 7, clientX: 32, clientY: 24, altKey: false });

    await waitFor(() => expect(cameraInput).toHaveBeenCalledWith({ viewportId: 'viewport-1', orbitX: 12, orbitY: -6 }));
    expect(cameraInput).not.toHaveBeenCalledWith(expect.objectContaining({ lookX: expect.any(Number) }));
  });
});

describe('ViewportPanel Play input', () => {
  it('captures gameplay keys on click and releases capture with Escape', async () => {
    let locked: Element | null = null;
    Object.defineProperty(document, 'pointerLockElement', { configurable: true, get: () => locked });
    const requestLock = vi.fn(() => {
      locked = surface;
      document.dispatchEvent(new Event('pointerlockchange'));
      return Promise.resolve();
    });
    const exitLock = vi.fn(() => {
      locked = null;
      document.dispatchEvent(new Event('pointerlockchange'));
    });
    Object.defineProperty(HTMLElement.prototype, 'requestPointerLock', { configurable: true, value: requestLock });
    Object.defineProperty(document, 'exitPointerLock', { configurable: true, value: exitLock });
    const pointer = vi.fn().mockResolvedValue({ succeeded: true });
    const key = vi.fn().mockResolvedValue({ succeeded: true });
    Object.defineProperty(window, 'arc', {
      configurable: true,
      value: {
        host: {
          query: vi.fn().mockResolvedValue({
            succeeded: true,
            payload: {
              width: 640,
              height: 480,
              fps: 60,
              frameTimeMs: 16,
              drawCalls: 1,
              frameIndex: 1,
              submitted: true,
            },
          }),
          command: vi.fn().mockResolvedValue({ succeeded: true }),
        },
        viewport: {
          create: vi.fn().mockResolvedValue({ succeeded: true }),
          attach: vi.fn(),
          resize: vi.fn().mockResolvedValue({ succeeded: true }),
          detach: vi.fn().mockResolvedValue({ succeeded: true }),
          cameraInput: vi.fn().mockResolvedValue({ succeeded: true }),
          pointer,
          key,
          registerSurface: vi.fn(),
          unregisterSurface: vi.fn(),
          setVisibility: vi.fn(),
        },
      },
    });

    const view = render(
      <ViewportPanel
        project={null}
        startupState={{ appVersion: '0.1.0', engineHostConnected: true, viewportMode: 'streamed' }}
        playSessionActive
        onCommand={vi.fn()}
        onReconnect={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    const surface = view.getByLabelText('ARC 3D viewport').parentElement!;
    fireEvent.pointerDown(surface, { pointerId: 1, button: 0, clientX: 20, clientY: 20 });
    fireEvent.keyDown(surface, { key: 'w', code: 'KeyW' });
    await waitFor(() => expect(key).toHaveBeenCalledWith(expect.objectContaining({ key: 'w', down: true })));

    fireEvent.keyDown(surface, { key: 'Escape', code: 'Escape' });
    await waitFor(() => expect(pointer).toHaveBeenCalledWith(expect.objectContaining({ phase: 'cancel' })));
    key.mockClear();
    fireEvent.keyDown(surface, { key: 'w', code: 'KeyW' });
    expect(key).not.toHaveBeenCalled();
    expect(requestLock).not.toHaveBeenCalled();

    fireEvent.pointerDown(surface, { pointerId: 2, button: 2 });
    expect(requestLock).toHaveBeenCalledTimes(1);
    // Pointer capture is invalid once Chromium has granted pointer lock.
    expect(surface.setPointerCapture).toHaveBeenCalledTimes(1);
    const move = new MouseEvent('pointermove', { bubbles: true });
    Object.defineProperties(move, { movementX: { value: -8 }, movementY: { value: 5 } });
    fireEvent(surface, move);
    await waitFor(() =>
      expect(pointer).toHaveBeenCalledWith(expect.objectContaining({ phase: 'relativeMove', x: -8, y: 5 })),
    );
    fireEvent.keyDown(surface, { key: 'Escape', code: 'Escape' });
    expect(exitLock).toHaveBeenCalled();
    expect(locked).toBeNull();
  });
});
