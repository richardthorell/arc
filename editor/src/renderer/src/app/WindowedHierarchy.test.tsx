// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { WindowedHierarchy } from './WindowedHierarchy';

afterEach(cleanup);

const rows = Array.from({ length: 5000 }, (_, index) => `Row ${index}`);
const renderRows = (values = rows) => (
  <WindowedHierarchy
    rows={values}
    rowKey={(row) => row}
    renderRow={(row) => (
      <div role="treeitem" tabIndex={0}>
        {row}
        <input aria-label={`Rename ${row}`} defaultValue={row} />
      </div>
    )}
  />
);

describe('windowed hierarchy', () => {
  it('supports keyboard travel beyond the mounted range', () => {
    render(renderRows());
    const first = screen.getByText('Row 0');
    act(() => first.focus());
    fireEvent.keyDown(first, { key: 'End' });
    const last = screen.getByText('Row 4999');
    expect(last).toHaveFocus();
    fireEvent.keyDown(last, { key: 'ArrowUp' });
    expect(screen.getByText('Row 4998')).toHaveFocus();
    fireEvent.keyDown(document.activeElement!, { key: 'Home' });
    expect(screen.getByText('Row 0')).toHaveFocus();
    expect(screen.getAllByRole('treeitem').length).toBeLessThan(100);
  });

  it('keeps a focused edit alive across scrolling and leaves text keys alone', () => {
    render(renderRows());
    const input = screen.getByRole('textbox', { name: 'Rename Row 3' });
    act(() => input.focus());
    fireEvent.change(input, { target: { value: 'Uncommitted name' } });
    fireEvent.scroll(screen.getByRole('tree'), { target: { scrollTop: 4000 * 27 } });
    expect(input).toBeInTheDocument();
    expect(input).toHaveFocus();
    expect(input).toHaveValue('Uncommitted name');
    fireEvent.keyDown(input, { key: 'End' });
    expect(input).toHaveFocus();
    act(() => input.blur());
    expect(input).not.toBeInTheDocument();
    expect(screen.getAllByRole('treeitem').length).toBeLessThan(100);
  });

  it('clamps the visible range after the hierarchy shrinks', () => {
    const view = render(renderRows());
    fireEvent.scroll(screen.getByRole('tree'), { target: { scrollTop: 4990 * 27 } });
    view.rerender(renderRows(['Replacement']));
    expect(screen.getByText('Replacement')).toBeInTheDocument();
    expect(screen.getByRole('tree').scrollTop).toBe(0);
  });
});
