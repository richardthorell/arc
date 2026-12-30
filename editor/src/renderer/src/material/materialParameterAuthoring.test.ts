import { describe, expect, it } from 'vitest';

import { createDefaultMaterialGraph, createMaterialNode } from './materialGraphTypes';
import { materialAuthoringParameters, materialParameterGroups } from './materialParameterAuthoring';

describe('material parameter authoring metadata', () => {
  it('provides deterministic defaults for existing exposed parameters', () => {
    const graph = createDefaultMaterialGraph();

    expect(
      materialAuthoringParameters(graph).map(({ name, group, sortOrder }) => ({ name, group, sortOrder })),
    ).toEqual([
      { name: 'Ambient Occlusion Texture', group: 'Parameters', sortOrder: 0 },
      { name: 'Base Color Texture', group: 'Parameters', sortOrder: 0 },
      { name: 'Base Color Tint', group: 'Parameters', sortOrder: 0 },
      { name: 'Clear Coat', group: 'Parameters', sortOrder: 0 },
      { name: 'Clear Coat Roughness', group: 'Parameters', sortOrder: 0 },
      { name: 'Clear Coat Texture', group: 'Parameters', sortOrder: 0 },
      { name: 'Emissive Color', group: 'Parameters', sortOrder: 0 },
      { name: 'Emissive Strength', group: 'Parameters', sortOrder: 0 },
      { name: 'Emissive Texture', group: 'Parameters', sortOrder: 0 },
      { name: 'Metallic', group: 'Parameters', sortOrder: 0 },
      { name: 'Metallic Roughness Texture', group: 'Parameters', sortOrder: 0 },
      { name: 'Normal Texture', group: 'Parameters', sortOrder: 0 },
      { name: 'Roughness', group: 'Parameters', sortOrder: 0 },
    ]);
  });

  it('normalizes presentation metadata and orders parameters by group, order, name, then stable node id', () => {
    const graph = createDefaultMaterialGraph();
    const roughness = graph.nodes.find((node) => node.parameter?.name === 'Roughness');
    const metallic = graph.nodes.find((node) => node.parameter?.name === 'Metallic');
    expect(roughness?.parameter).toBeDefined();
    expect(metallic?.parameter).toBeDefined();

    Object.assign(roughness!.parameter!, {
      group: ' Surface ',
      description: '  Microsurface response  ',
      sortOrder: 20,
    });
    Object.assign(metallic!.parameter!, { group: 'Surface', sortOrder: 10 });

    const detail = createMaterialNode('constant', [200, 200], { value: 1 });
    detail.parameter = { exposed: true, name: 'Detail' };
    Object.assign(detail.parameter, { group: 'Detail', sortOrder: Number.NaN });
    graph.nodes.push(detail);
    const output = graph.nodes.find((node) => node.type === 'output');
    expect(output).toBeDefined();
    graph.connections.push({
      id: 'detail-output',
      from: { nodeId: detail.id, pin: 'value' },
      to: { nodeId: output!.id, pin: 'opacity' },
    });

    expect(
      materialAuthoringParameters(graph).map(({ name, group, description, sortOrder }) => ({
        name,
        group,
        description,
        sortOrder,
      })),
    ).toEqual([
      { name: 'Detail', group: 'Detail', description: undefined, sortOrder: 0 },
      { name: 'Ambient Occlusion Texture', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Base Color Texture', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Base Color Tint', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Clear Coat', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Clear Coat Roughness', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Clear Coat Texture', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Emissive Color', group: 'Parameters', description: undefined, sortOrder: 0 },
      {
        name: 'Emissive Strength',
        group: 'Parameters',
        description: expect.stringContaining('1 nit (cd/m²)'),
        sortOrder: 0,
      },
      { name: 'Emissive Texture', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Metallic Roughness Texture', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Normal Texture', group: 'Parameters', description: undefined, sortOrder: 0 },
      { name: 'Metallic', group: 'Surface', description: undefined, sortOrder: 10 },
      { name: 'Roughness', group: 'Surface', description: 'Microsurface response', sortOrder: 20 },
    ]);
  });

  it('groups parameters without changing compiler-owned type metadata', () => {
    const graph = createDefaultMaterialGraph();
    for (const node of graph.nodes) {
      if (node.parameter)
        Object.assign(node.parameter, {
          group: node.parameter.name.startsWith('Base Color')
            ? 'Color'
            : node.parameter.name.startsWith('Emissive')
              ? 'Emission'
              : 'Surface',
        });
    }

    expect(
      materialParameterGroups(graph).map((group) => ({
        name: group.name,
        parameters: group.parameters.map((parameter) => ({ name: parameter.name, type: parameter.type })),
      })),
    ).toEqual([
      {
        name: 'Color',
        parameters: [
          { name: 'Base Color Texture', type: 'texture2d' },
          { name: 'Base Color Tint', type: 'vec4' },
        ],
      },
      {
        name: 'Emission',
        parameters: [
          { name: 'Emissive Color', type: 'vec4' },
          { name: 'Emissive Strength', type: 'float' },
          { name: 'Emissive Texture', type: 'texture2d' },
        ],
      },
      {
        name: 'Surface',
        parameters: [
          { name: 'Ambient Occlusion Texture', type: 'texture2d' },
          { name: 'Clear Coat', type: 'float' },
          { name: 'Clear Coat Roughness', type: 'float' },
          { name: 'Clear Coat Texture', type: 'texture2d' },
          { name: 'Metallic', type: 'float' },
          { name: 'Metallic Roughness Texture', type: 'texture2d' },
          { name: 'Normal Texture', type: 'texture2d' },
          { name: 'Roughness', type: 'float' },
        ],
      },
    ]);
  });
});
