#pragma once

/** @namespace arc::scene
 * @brief Scene components, authoring helpers, and extraction into render packets.
 */

/**
 * @file arc/scene/scene.h
 * @brief Aggregate include for ARC scene and ECS APIs.
 */

#include <arc/scene/camera.h>
#include <arc/scene/components.h>
#include <arc/scene/environment.h>
#include <arc/scene/hierarchy.h>
#include <arc/scene/irradiance_probe_asset.h>
#include <arc/scene/irradiance_probe_bake.h>
#include <arc/scene/persistence.h>
#include <arc/scene/photometric_asset.h>
#include <arc/scene/query.h>
#include <arc/scene/render_scene.h>
#include <arc/scene/ui_canvas.h>
#include <arc/scene/world_overlay.h>
#include <arc/scene/terrain.h>
#include <arc/scene/terrain_artifacts.h>
#include <arc/scene/terrain_asset.h>
#include <arc/scene/terrain_asset_bridge.h>
#include <arc/scene/terrain_asset_io.h>
#include <arc/scene/terrain_evaluator.h>
#include <arc/scene/terrain_region_seams.h>
#include <arc/scene/terrain_render_geometry.h>
#include <arc/scene/terrain_render_regions.h>
#include <arc/scene/terrain_runtime_journal.h>
#include <arc/scene/terrain_surface_ir.h>
#include <arc/scene/transforms.h>
#include <arc/scene/water_asset_bridge.h>
