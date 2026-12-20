#pragma once

/** @namespace arc::render
 * @brief Backend-neutral rendering resources, graphs, packets, and execution contracts.
 */

/**
 * @file arc/render/render.h
 * @brief Aggregate include for ARC rendering APIs.
 */

#include <arc/render/events.h>
#include <arc/render/fluid_surface.h>
#include <arc/render/gpu_driven.h>
#include <arc/render/gpu_scene.h>
#include <arc/render/handles.h>
#include <arc/render/lighting.h>
#include <arc/render/lighting_scene.h>
#include <arc/render/material.h>
#include <arc/render/material_abi.h>
#include <arc/render/material_pass.h>
#include <arc/render/mesh.h>
#include <arc/render/primitives.h>
#include <arc/render/render_backend.h>
#include <arc/render/render_graph.h>
#include <arc/render/render_world.h>
#include <arc/render/renderer.h>
#include <arc/render/renderer_profile.h>
#include <arc/render/resources.h>
#include <arc/render/shader.h>
#include <arc/render/shadow.h>
#include <arc/render/texture.h>
#include <arc/render/ui.h>
#include <arc/render/texture_artifact.h>
#include <arc/render/texture_streaming.h>
#include <arc/render/texture_streaming_io.h>
#include <arc/render/terrain.h>
#include <arc/render/virtual_mesh.h>
#include <arc/render/virtual_geometry.h>
#include <arc/render/virtual_geometry_artifact.h>
#include <arc/render/virtual_shadow.h>
#include <arc/render/water_material.h>
