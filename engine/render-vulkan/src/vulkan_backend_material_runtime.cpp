#include "vulkan_backend_internal.h"

#include "builtin_shaders.h"
#include "vulkan_sky_constants.h"

#include <chrono>

namespace arc::render::vulkan::backend_detail
{
namespace
{
std::optional<shader_parameter_type> material_texture_resource_type(std::string_view name) noexcept
{
    if (name == "arcMaterialTextures2D") return shader_parameter_type::texture_2d;
    if (name == "arcMaterialTexturesCube") return shader_parameter_type::texture_cube;
    if (name == "arcMaterialTextures3D") return shader_parameter_type::texture_3d;
    return std::nullopt;
}

texture_dimension material_texture_dimension(shader_parameter_type type) noexcept
{
    switch (type)
    {
        case shader_parameter_type::texture_cube:
            return texture_dimension::cube;
        case shader_parameter_type::texture_3d:
            return texture_dimension::texture_3d;
        default:
            return texture_dimension::texture_2d;
    }
}

bool is_forward_scene_resource(const shader_resource_descriptor& resource) noexcept
{
    if (resource.set != 2u) return false;
    return resource.name == "arcForwardLighting" || resource.name == "arcForwardDirectionalShadowMap" ||
           resource.name == "arcForwardDirectionalShadowSampler" || resource.name == "arcForwardLocalShadowAtlas" ||
           resource.name == "arcForwardLocalShadowSampler" || resource.name == "arcForwardSceneColor" ||
           resource.name == "arcForwardSceneColorSampler" || resource.name == "arcForwardShadows" ||
           resource.name == "arcForwardScene" || resource.name == "arcForwardClusterWords" ||
           resource.name == "arcForwardLtcLookup" || resource.name == "arcForwardLightShaping" ||
           resource.name == "arcForwardLightShapingSampler" || resource.name == "arcVirtualShadowAddresses" ||
           resource.name == "arcVirtualShadowViews" || resource.name == "arcVirtualShadowPages" ||
           resource.name == "arcVirtualShadowStaticAtlas" || resource.name == "arcVirtualShadowDynamicAtlas" ||
           resource.name == "arcVirtualShadowSampler";
}

std::string_view material_texture_type_name(shader_parameter_type type) noexcept
{
    switch (type)
    {
        case shader_parameter_type::texture_cube:
            return "TextureCube";
        case shader_parameter_type::texture_3d:
            return "Texture3D";
        default:
            return "Texture2D";
    }
}
} // namespace

bool vulkan_render_backend::ensure_forward_scene_resources()
{
    const auto fail = [](std::string_view stage)
    {
        arc::diagnostics::warn("render.vulkan", "Forward scene resource setup failed: " + std::string(stage));
        return false;
    };
    const auto frame_count = frame_resource_count();
    const auto* directional = active_directional_shadow_light();
    auto shadow_settings_value =
        directional ? directional->shadow : shadow_settings{.enabled = false, .resolution = 2048};
    shadow_settings_value.resolution = std::min(std::bit_ceil(std::max(shadow_settings_value.resolution, 1u)),
                                                resolved_config_.directional_shadow_resolution);
    if (!ensure_shadow_resources(shadow_settings_value)) return fail("directional shadow resources");
    if (!ensure_local_shadow_resources()) return fail("local shadow resources");
    if (!ensure_shadow_uniform_buffers()) return fail("shadow uniforms");
    if (!ensure_ltc_lookup_buffer()) return fail("LTC lookup");

    if (forward_scene_descriptor_set_layout_ != VK_NULL_HANDLE &&
        forward_scene_descriptor_sets_.size() == frame_count && forward_scene_uniform_buffers_.size() == frame_count &&
        forward_scene_color_.width == viewport_width_ && forward_scene_color_.height == viewport_height_)
    {
        return true;
    }

    wait_for_in_flight_frames();
    destroy_forward_scene_resources();

    const VkDescriptorSetLayoutCreateInfo empty_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    if (vkCreateDescriptorSetLayout(device_, &empty_layout, nullptr, &forward_empty_descriptor_set_layout_) !=
        VK_SUCCESS)
        return fail("empty descriptor layout");

    const std::array bindings{
        VkDescriptorSetLayoutBinding{0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{1u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{2u, VK_DESCRIPTOR_TYPE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{3u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{4u, VK_DESCRIPTOR_TYPE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{5u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{6u, VK_DESCRIPTOR_TYPE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{7u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{8u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{16u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{17u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{18u, VK_DESCRIPTOR_TYPE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{10u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{11u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{12u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{13u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{14u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        VkDescriptorSetLayoutBinding{15u, VK_DESCRIPTOR_TYPE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    const VkDescriptorSetLayoutCreateInfo layout{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u,
        capabilities_.virtual_shadow_sampling ? static_cast<std::uint32_t>(bindings.size()) : 13u, bindings.data()};
    if (vkCreateDescriptorSetLayout(device_, &layout, nullptr, &forward_scene_descriptor_set_layout_) != VK_SUCCESS)
        return fail("scene descriptor layout");

    const std::array pool_sizes{VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, frame_count * 6u},
                                VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, frame_count * 6u},
                                VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLER, frame_count * 5u},
                                VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frame_count * 2u}};
    const VkDescriptorPoolCreateInfo pool{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,          0u, frame_count,
        static_cast<std::uint32_t>(pool_sizes.size()), pool_sizes.data()};
    if (vkCreateDescriptorPool(device_, &pool, nullptr, &forward_scene_descriptor_pool_) != VK_SUCCESS)
        return fail("descriptor pool");

    forward_scene_descriptor_sets_.resize(frame_count);
    std::vector<VkDescriptorSetLayout> layouts(frame_count, forward_scene_descriptor_set_layout_);
    const VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                                                 forward_scene_descriptor_pool_, frame_count, layouts.data()};
    if (vkAllocateDescriptorSets(device_, &allocation, forward_scene_descriptor_sets_.data()) != VK_SUCCESS)
        return fail("descriptor sets");

    forward_scene_uniform_buffers_.resize(frame_count);
    for (auto& buffer : forward_scene_uniform_buffers_)
        if (!create_buffer(sizeof(forward_scene_uniform_data), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           VMA_MEMORY_USAGE_CPU_TO_GPU, buffer))
            return fail("scene uniform buffer");

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = VK_FILTER_LINEAR;
    sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = 0.0f;
    if (vkCreateSampler(device_, &sampler, nullptr, &forward_scene_sampler_) != VK_SUCCESS)
        return fail("scene sampler");

    if (!ensure_graph_image(forward_scene_color_, viewport_width_, viewport_height_, scene_color_format_,
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT))
        return fail("scene color image");

    update_forward_scene_resources();
    return true;
}

void vulkan_render_backend::update_forward_scene_resources()
{
    const auto slot = current_frame_slot();
    if (slot >= forward_scene_descriptor_sets_.size() || slot >= forward_scene_uniform_buffers_.size() ||
        slot >= shadow_uniform_buffers_.size() || light_buffer_.buffer == VK_NULL_HANDLE ||
        clustered_light_buffer_.buffer == VK_NULL_HANDLE || ltc_lookup_buffer_.buffer == VK_NULL_HANDLE ||
        shadow_atlas_.array_view == VK_NULL_HANDLE || shadow_atlas_.sampler == VK_NULL_HANDLE ||
        local_shadow_atlas_.view == VK_NULL_HANDLE || local_shadow_atlas_.sampler == VK_NULL_HANDLE ||
        forward_scene_color_.view == VK_NULL_HANDLE || forward_scene_sampler_ == VK_NULL_HANDLE)
        return;

    forward_scene_uniform_data scene{};
    scene.camera_position_viewport_width[0] = frame_camera_.position[0];
    scene.camera_position_viewport_width[1] = frame_camera_.position[1];
    scene.camera_position_viewport_width[2] = frame_camera_.position[2];
    scene.camera_position_viewport_width[3] = static_cast<float>(viewport_width_);
    if (frame_environment_.fog.enabled)
    {
        scene.fog_color_density[0] = frame_environment_.fog.color[0];
        scene.fog_color_density[1] = frame_environment_.fog.color[1];
        scene.fog_color_density[2] = frame_environment_.fog.color[2];
        scene.fog_color_density[3] = frame_environment_.fog.density;
        scene.fog_params_viewport_height[0] = frame_environment_.fog.start_distance;
        scene.fog_params_viewport_height[1] = frame_environment_.fog.height_falloff;
        scene.fog_params_viewport_height[2] = frame_environment_.fog.max_opacity;
    }
    scene.fog_params_viewport_height[3] = static_cast<float>(viewport_height_);

    void* mapped{};
    auto& scene_buffer = forward_scene_uniform_buffers_[slot];
    if (vmaMapMemory(allocator_, scene_buffer.allocation, &mapped) == VK_SUCCESS)
    {
        std::memcpy(mapped, &scene, sizeof(scene));
        vmaFlushAllocation(allocator_, scene_buffer.allocation, 0, sizeof(scene));
        vmaUnmapMemory(allocator_, scene_buffer.allocation);
    }

    const VkDescriptorBufferInfo light_info{light_buffer_.buffer, 0u, sizeof(scene_lighting_data)};
    const VkDescriptorImageInfo directional_image{VK_NULL_HANDLE, shadow_atlas_.array_view,
                                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo directional_sampler{shadow_atlas_.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorImageInfo local_image{VK_NULL_HANDLE, local_shadow_atlas_.view,
                                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo local_sampler{local_shadow_atlas_.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorImageInfo scene_image{VK_NULL_HANDLE, forward_scene_color_.view,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo scene_sampler{forward_scene_sampler_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorBufferInfo shadow_info{shadow_uniform_buffers_[slot].buffer, 0u, sizeof(shadow_uniform_data)};
    const VkDescriptorBufferInfo scene_info{scene_buffer.buffer, 0u, sizeof(forward_scene_uniform_data)};
    const VkDescriptorBufferInfo clustered_info{clustered_light_buffer_.buffer, 0u, VK_WHOLE_SIZE};

    const VkDescriptorBufferInfo ltc_info{ltc_lookup_buffer_.buffer, 0u, VK_WHOLE_SIZE};

    // Unavailable VSM resources still receive valid descriptors. Per-light routing
    // remains conventional until the real tables and depth tiles are usable.
    const auto& vsm = virtual_shadow_resources_;
    const std::array vsm_buffers{
        VkDescriptorBufferInfo{vsm.address_spaces.buffer ? vsm.address_spaces.buffer : light_buffer_.buffer, 0,
                               VK_WHOLE_SIZE},
        VkDescriptorBufferInfo{vsm.views.buffer ? vsm.views.buffer : light_buffer_.buffer, 0, VK_WHOLE_SIZE},
        VkDescriptorBufferInfo{vsm.page_table.buffer ? vsm.page_table.buffer : light_buffer_.buffer, 0, VK_WHOLE_SIZE}};
    const std::array vsm_images{
        VkDescriptorImageInfo{VK_NULL_HANDLE, vsm.static_view ? vsm.static_view : local_shadow_atlas_.view,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
        VkDescriptorImageInfo{VK_NULL_HANDLE, vsm.dynamic_view ? vsm.dynamic_view : local_shadow_atlas_.view,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL}};
    const VkDescriptorImageInfo vsm_sampler{vsm.sampler ? vsm.sampler : local_shadow_atlas_.sampler, VK_NULL_HANDLE,
                                            VK_IMAGE_LAYOUT_UNDEFINED};
    std::array<VkWriteDescriptorSet, 19> writes{};
    const auto set = forward_scene_descriptor_sets_[slot];
    for (std::uint32_t binding = 0u; binding < writes.size(); ++binding)
    {
        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[binding].dstSet = set;
        writes[binding].dstBinding = binding < 10u ? binding : (binding < 13u ? binding + 6u : binding - 3u);
        writes[binding].descriptorCount = 1u;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &light_info;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[1].pImageInfo = &directional_image;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    writes[2].pImageInfo = &directional_sampler;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[3].pImageInfo = &local_image;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    writes[4].pImageInfo = &local_sampler;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[5].pImageInfo = &scene_image;
    writes[6].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    writes[6].pImageInfo = &scene_sampler;
    writes[7].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[7].pBufferInfo = &shadow_info;
    writes[8].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[8].pBufferInfo = &scene_info;
    writes[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[9].pBufferInfo = &clustered_info;
    writes[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[10].pBufferInfo = &ltc_info;
    const VkDescriptorImageInfo shaping{VK_NULL_HANDLE, light_shaping_atlas_.view,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo shaping_sampler{light_shaping_sampler_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    writes[11].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[11].pImageInfo = &shaping;
    writes[12].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    writes[12].pImageInfo = &shaping_sampler;
    for (std::size_t index = 0; index < vsm_buffers.size(); ++index)
    {
        writes[13 + index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[13 + index].pBufferInfo = &vsm_buffers[index];
    }
    for (std::size_t index = 0; index < vsm_images.size(); ++index)
    {
        writes[16 + index].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[16 + index].pImageInfo = &vsm_images[index];
    }
    writes[18].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    writes[18].pImageInfo = &vsm_sampler;
    vkUpdateDescriptorSets(device_,
                           capabilities_.virtual_shadow_sampling ? static_cast<std::uint32_t>(writes.size()) : 13u,
                           writes.data(), 0u, nullptr);
}

VkDescriptorSet vulkan_render_backend::current_forward_scene_descriptor_set() const noexcept
{
    const auto slot = current_frame_slot();
    return slot < forward_scene_descriptor_sets_.size() ? forward_scene_descriptor_sets_[slot] : VK_NULL_HANDLE;
}

void vulkan_render_backend::destroy_forward_scene_resources() noexcept
{
    for (auto& buffer : forward_scene_uniform_buffers_)
        destroy_buffer(buffer);
    forward_scene_uniform_buffers_.clear();
    forward_scene_descriptor_sets_.clear();
    destroy_graph_image(forward_scene_color_);
    if (forward_scene_sampler_ != VK_NULL_HANDLE) vkDestroySampler(device_, forward_scene_sampler_, nullptr);
    if (forward_scene_descriptor_pool_ != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(device_, forward_scene_descriptor_pool_, nullptr);
    if (forward_scene_descriptor_set_layout_ != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device_, forward_scene_descriptor_set_layout_, nullptr);
    forward_scene_sampler_ = VK_NULL_HANDLE;
    forward_scene_descriptor_pool_ = VK_NULL_HANDLE;
    forward_scene_descriptor_set_layout_ = VK_NULL_HANDLE;
    if (forward_empty_descriptor_set_layout_ != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device_, forward_empty_descriptor_set_layout_, nullptr);
    forward_empty_descriptor_set_layout_ = VK_NULL_HANDLE;
}

bool vulkan_render_backend::capture_forward_scene_color(VkCommandBuffer command_buffer)
{
    if (!ensure_forward_scene_resources() || scene_color_.image == VK_NULL_HANDLE ||
        forward_scene_color_.image == VK_NULL_HANDLE)
        return false;

    transition_shadow_atlas(command_buffer, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    transition_local_shadow_atlas(command_buffer, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    transition_graph_image(command_buffer, scene_color_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition_graph_image(command_buffer, forward_scene_color_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    const VkImageCopy copy{{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u},
                           {0, 0, 0},
                           {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u},
                           {0, 0, 0},
                           {viewport_width_, viewport_height_, 1u}};
    vkCmdCopyImage(command_buffer, scene_color_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, forward_scene_color_.image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copy);
    transition_graph_image(command_buffer, forward_scene_color_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition_graph_image(command_buffer, scene_color_, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    return true;
}

vulkan_render_backend::gpu_material_pipeline::~gpu_material_pipeline()
{
    if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
    if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, layout, nullptr);
}

bool vulkan_render_backend::reuse_runtime_material_pipeline(gpu_material& material, material_pass pass)
{
    auto& runtime = pass == material_pass::shadow ? material.shadow_runtime : material.runtime;
    std::erase_if(shared_material_pipelines_, [](const auto& pipeline) { return pipeline.expired(); });
    for (const auto& cached : shared_material_pipelines_)
    {
        auto pipeline = cached.lock();
        if (!pipeline || !pipeline->program || !material.data.runtime_program ||
            pipeline->generation != runtime.generation || pipeline->pass != pass ||
            pipeline->alpha_mode != material.data.alpha_mode || pipeline->double_sided != material.data.double_sided ||
            pipeline->color_format != scene_color_format_ || pipeline->depth_format != depth_format_ ||
            pipeline->virtual_shadows != capabilities_.virtual_shadow_sampling)
            continue;
        if (pipeline->program != material.data.runtime_program)
        {
            // Cooked instances can own separate binding tables for the same
            // shader. Compare executable bytes and reflected layouts, never
            // just an asset name or a potentially colliding build hash.
            const auto* current = runtime_material_pass(material, pass);
            const auto* cached_pass =
                find_material_runtime_pass(*pipeline->program, pass, capabilities_.virtual_shadow_sampling);
            if (!current || !cached_pass || current->permutation != cached_pass->permutation ||
                current->compiled.bytecode != cached_pass->compiled.bytecode ||
                !std::ranges::equal(current->compiled.reflection.resources, cached_pass->compiled.reflection.resources,
                                    [](const auto& a, const auto& b)
                                    {
                                        return a.name == b.name && a.kind == b.kind && a.set == b.set &&
                                               a.binding == b.binding && a.count == b.count && a.writable == b.writable;
                                    }))
                continue;
        }
        // Parameter/texture values live in per-material descriptors. Instances
        // with the same executable and reflection have compatible layouts.
        runtime.pipeline_layout = pipeline->layout;
        if (pass == material_pass::gbuffer)
            runtime.gbuffer_pipeline = pipeline->pipeline;
        else if (pass == material_pass::shadow)
            runtime.shadow_pipeline = pipeline->pipeline;
        else
            runtime.forward_pipeline = pipeline->pipeline;
        runtime.shared_pipeline = std::move(pipeline);
        ++last_profile_.compiled_material_pipeline_cache_hits;
        return true;
    }
    return false;
}

void vulkan_render_backend::retain_runtime_material_pipeline(gpu_material& material, material_pass pass)
{
    auto& runtime = pass == material_pass::shadow ? material.shadow_runtime : material.runtime;
    auto pipeline = std::make_shared<gpu_material_pipeline>();
    pipeline->device = device_;
    pipeline->pipeline = pass == material_pass::shadow
                             ? runtime.shadow_pipeline
                             : (pass == material_pass::gbuffer ? runtime.gbuffer_pipeline : runtime.forward_pipeline);
    pipeline->layout = runtime.pipeline_layout;
    pipeline->program = material.data.runtime_program;
    pipeline->generation = runtime.generation;
    pipeline->pass = pass;
    pipeline->alpha_mode = material.data.alpha_mode;
    pipeline->double_sided = material.data.double_sided;
    pipeline->color_format = scene_color_format_;
    pipeline->depth_format = depth_format_;
    pipeline->virtual_shadows = capabilities_.virtual_shadow_sampling;
    runtime.shared_pipeline = pipeline;
    shared_material_pipelines_.push_back(pipeline);
    ++last_profile_.compiled_material_pipeline_creations;
}

void vulkan_render_backend::destroy_material_runtime(gpu_material_runtime& runtime) noexcept
{
    if (!runtime.shared_pipeline)
    {
        if (runtime.gbuffer_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, runtime.gbuffer_pipeline, nullptr);
        if (runtime.shadow_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, runtime.shadow_pipeline, nullptr);
        if (runtime.forward_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, runtime.forward_pipeline, nullptr);
        if (runtime.pipeline_layout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(device_, runtime.pipeline_layout, nullptr);
    }
    runtime.shared_pipeline.reset();
    if (runtime.water_forward_pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(device_, runtime.water_forward_pipeline, nullptr);
    if (runtime.water_pipeline_layout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(device_, runtime.water_pipeline_layout, nullptr);
    if (runtime.descriptor_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, runtime.descriptor_pool, nullptr);
    if (runtime.descriptor_set_layout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device_, runtime.descriptor_set_layout, nullptr);
    for (auto& buffer : runtime.parameter_buffers)
        destroy_buffer(buffer);
    for (auto& buffer : runtime.frame_buffers)
        destroy_buffer(buffer);
    runtime = {};
}

bool vulkan_render_backend::reject_runtime_material(gpu_material& material, std::string reason,
                                                    gpu_material_runtime* state)
{
    auto& runtime = state ? *state : material.runtime;
    const auto generation = material.data.runtime_program ? material.data.runtime_program->generation : 0u;
    destroy_material_runtime(runtime);
    runtime.generation = generation;
    runtime.failed = true;
    arc::diagnostics::warn("render.vulkan",
                           "Compiled Material ABI fallback for '" + material.data.name + "': " + std::move(reason));
    return false;
}

const material_runtime_pass* vulkan_render_backend::runtime_material_pass(const gpu_material& material,
                                                                          material_pass requested) const noexcept
{
    if (!material.data.runtime_program) return nullptr;
    const auto& program = *material.data.runtime_program;
    return find_material_runtime_pass(program, requested, capabilities_.virtual_shadow_sampling);
}

const material_runtime_pass* vulkan_render_backend::runtime_gbuffer_pass(const gpu_material& material) const noexcept
{
    return runtime_material_pass(material, material_pass::gbuffer);
}

bool vulkan_render_backend::update_runtime_parameter_buffer(gpu_buffer& buffer, const material_descriptor& material,
                                                            const material_runtime_program& program)
{
    const auto byte_size = std::max<std::size_t>(program.parameter_block_size, 16u);
    if (buffer.buffer == VK_NULL_HANDLE &&
        !create_buffer(byte_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU, buffer))
        return false;

    void* mapped{};
    if (vmaMapMemory(allocator_, buffer.allocation, &mapped) != VK_SUCCESS) return false;
    std::memset(mapped, 0, byte_size);
    if (!program.parameter_defaults.empty())
        std::memcpy(mapped, program.parameter_defaults.data(), std::min(byte_size, program.parameter_defaults.size()));

    const auto copy_override = [&](const shader_parameter_descriptor& parameter, const material_parameter_value& value)
    {
        if (parameter.offset >= byte_size) return;
        const auto destination = static_cast<std::byte*>(mapped) + parameter.offset;
        const auto available = std::min<std::size_t>(parameter.size, byte_size - parameter.offset);
        const auto copy = [&](const void* source, std::size_t size)
        { std::memcpy(destination, source, std::min(size, available)); };
        switch (parameter.type)
        {
            case shader_parameter_type::boolean:
                if (const auto* typed = std::get_if<bool>(&value))
                {
                    const std::uint32_t packed = *typed ? 1u : 0u;
                    copy(&packed, sizeof(packed));
                }
                break;
            case shader_parameter_type::int32:
                if (const auto* typed = std::get_if<std::int32_t>(&value)) copy(typed, sizeof(*typed));
                break;
            case shader_parameter_type::uint32:
                if (const auto* typed = std::get_if<std::uint32_t>(&value)) copy(typed, sizeof(*typed));
                break;
            case shader_parameter_type::float32:
                if (const auto* typed = std::get_if<float>(&value)) copy(typed, sizeof(*typed));
                break;
            case shader_parameter_type::float2:
                if (const auto* typed = std::get_if<math::vector2f>(&value)) copy(typed->data(), sizeof(float) * 2u);
                break;
            case shader_parameter_type::float3:
                if (const auto* typed = std::get_if<math::vector3f>(&value)) copy(typed->data(), sizeof(float) * 3u);
                break;
            case shader_parameter_type::float4:
                if (const auto* typed = std::get_if<math::vector4f>(&value)) copy(typed->data(), sizeof(float) * 4u);
                break;
            case shader_parameter_type::matrix4x4:
                if (const auto* typed = std::get_if<math::matrix4x4f>(&value)) copy(typed->data(), sizeof(float) * 16u);
                break;
            case shader_parameter_type::texture_2d:
            case shader_parameter_type::texture_cube:
            case shader_parameter_type::texture_3d:
            case shader_parameter_type::sampler:
                break;
        }
    };
    for (const auto& override : material.parameters)
    {
        const auto parameter = std::ranges::find(program.parameters, override.id, &shader_parameter_descriptor::id);
        if (parameter != program.parameters.end()) copy_override(*parameter, override.value);
    }

    vmaFlushAllocation(allocator_, buffer.allocation, 0, byte_size);
    vmaUnmapMemory(allocator_, buffer.allocation);
    return true;
}

bool vulkan_render_backend::update_runtime_frame_buffer(gpu_buffer& buffer)
{
    constexpr VkDeviceSize byte_size = sizeof(float) * 4u;
    if (buffer.buffer == VK_NULL_HANDLE &&
        !create_buffer(byte_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU, buffer))
        return false;
    const std::array<float, 4> frame{static_cast<float>(last_profile_.frame_index) / 60.0f, 0.0f, 0.0f, 0.0f};
    void* mapped{};
    if (vmaMapMemory(allocator_, buffer.allocation, &mapped) != VK_SUCCESS) return false;
    std::memcpy(mapped, frame.data(), sizeof(frame));
    vmaFlushAllocation(allocator_, buffer.allocation, 0, sizeof(frame));
    vmaUnmapMemory(allocator_, buffer.allocation);
    return true;
}

bool vulkan_render_backend::update_runtime_material_buffers(gpu_material& material, material_pass pass)
{
    auto& runtime = pass == material_pass::shadow ? material.shadow_runtime : material.runtime;
    if (!material.data.runtime_program) return false;
    // Once a draw binds this set, rewriting it invalidates commands already
    // recorded with it. All draws sharing a material use the same frame data.
    if (runtime.buffers_updated) return true;
    const auto slot = current_frame_slot();
    if (!runtime.parameter_buffers.empty())
    {
        if (slot >= runtime.parameter_buffers.size() ||
            !update_runtime_parameter_buffer(runtime.parameter_buffers[slot], material.data,
                                             *material.data.runtime_program))
            return false;
    }
    if (!runtime.frame_buffers.empty())
    {
        if (slot >= runtime.frame_buffers.size() || !update_runtime_frame_buffer(runtime.frame_buffers[slot]))
            return false;
    }
    if (material.data.runtime_program->uses_texture_sampling)
    {
        const auto* active_pass = runtime_material_pass(material, runtime.descriptor_pass);
        if (active_pass == nullptr || !update_runtime_texture_descriptors(material, slot, *active_pass)) return false;
    }
    runtime.buffers_updated = true;
    return true;
}

texture_handle vulkan_render_backend::runtime_texture_handle(const gpu_material& material,
                                                             std::uint32_t slot) const noexcept
{
    texture_handle handle{};
    if (slot < material.data.runtime_textures.size()) handle = material.data.runtime_textures[slot];
    if (!material.data.runtime_program) return handle;
    const auto binding = std::ranges::find(material.data.runtime_program->texture_bindings, slot,
                                           &material_runtime_texture_binding::slot);
    if (binding == material.data.runtime_program->texture_bindings.end() ||
        binding->parameter_id.representation() == 0u)
        return handle;
    const auto override =
        std::ranges::find(material.data.parameters, binding->parameter_id, &material_parameter_override::id);
    if (override == material.data.parameters.end()) return handle;
    if (const auto* resource = std::get_if<resource_handle>(&override->value)) return *resource;
    return handle;
}

VkDescriptorType vulkan_render_backend::runtime_descriptor_type(shader_resource_kind kind) const noexcept
{
    switch (kind)
    {
        case shader_resource_kind::constant_buffer:
            return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case shader_resource_kind::sampled_texture:
            return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        case shader_resource_kind::sampler:
            return VK_DESCRIPTOR_TYPE_SAMPLER;
        default:
            return VK_DESCRIPTOR_TYPE_MAX_ENUM;
    }
}

bool vulkan_render_backend::update_runtime_texture_descriptors(gpu_material& material, std::uint32_t frame_slot,
                                                               const material_runtime_pass& pass)
{
    auto& runtime = pass.pass == material_pass::shadow ? material.shadow_runtime : material.runtime;
    if (!material.data.runtime_program || frame_slot >= runtime.descriptor_sets.size()) return false;

    const auto& resources = pass.compiled.reflection.resources;
    std::vector<std::vector<VkDescriptorImageInfo>> image_infos(resources.size());
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(resources.size());

    VkSampler graph_sampler = white_sampler_;
    for (std::uint32_t texture_slot = 0;
         texture_slot < static_cast<std::uint32_t>(material.data.runtime_program->texture_bindings.size());
         ++texture_slot)
    {
        const auto handle = runtime_texture_handle(material, texture_slot);
        if (!handle.valid()) continue;
        const auto found = textures_.find(resource_key(handle));
        if (found != textures_.end() && found->second.sampler != VK_NULL_HANDLE)
        {
            graph_sampler = found->second.sampler;
            break;
        }
    }

    for (std::size_t resource_index = 0; resource_index < resources.size(); ++resource_index)
    {
        const auto& resource = resources[resource_index];
        // Engine-owned forward/VSM textures are updated in set 2, not in the
        // material's set 0. They are not authored material texture bindings.
        if (is_forward_scene_resource(resource)) continue;
        if (resource.kind != shader_resource_kind::sampled_texture && resource.kind != shader_resource_kind::sampler)
            continue;

        auto& infos = image_infos[resource_index];
        infos.resize(resource.kind == shader_resource_kind::sampled_texture ? resource.count : 1u);
        if (resource.kind == shader_resource_kind::sampled_texture)
        {
            const auto expected_type = material_texture_resource_type(resource.name);
            if (!expected_type)
                return reject_runtime_material(
                    material, "unsupported reflected Material ABI texture resource '" + resource.name + "'", &runtime);
            for (std::uint32_t dimension_slot = 0; dimension_slot < resource.count; ++dimension_slot)
            {
                const auto binding = std::ranges::find_if(
                    material.data.runtime_program->texture_bindings,
                    [expected_type, dimension_slot](const material_runtime_texture_binding& value)
                    { return value.type == *expected_type && value.dimension_slot == dimension_slot; });
                if (binding == material.data.runtime_program->texture_bindings.end())
                    return reject_runtime_material(
                        material, "compiled Material ABI texture binding table is incomplete", &runtime);

                VkImageView view = binding->semantic == texture_semantic::normal ? neutral_normal_view_ : white_view_;
                const auto handle = runtime_texture_handle(material, binding->slot);
                if (!handle.valid())
                {
                    if (*expected_type != shader_parameter_type::texture_2d) return false;
                }
                else
                {
                    const auto found = textures_.find(resource_key(handle));
                    if (found == textures_.end() || found->second.view == VK_NULL_HANDLE)
                    {
                        if (*expected_type != shader_parameter_type::texture_2d) return false;
                    }
                    else
                    {
                        if (found->second.data.dimension != material_texture_dimension(*expected_type))
                            return reject_runtime_material(
                                material,
                                std::string(material_texture_type_name(*expected_type)) +
                                    " material binding received a texture with incompatible dimensionality",
                                &runtime);
                        if (binding->semantic != texture_semantic::generic_color &&
                            !valid_texture_color_space(binding->semantic, found->second.data.color_space))
                        {
                            const auto diagnostic_key =
                                resource_key(handle) ^ (static_cast<std::uint64_t>(binding->semantic) << 56u);
                            if (texture_semantic_diagnostics_.insert(diagnostic_key).second)
                                arc::diagnostics::warn(
                                    "render.vulkan",
                                    "Texture '" + found->second.data.name +
                                        "' has a color space incompatible with its compiled material semantic; "
                                        "binding the semantic fallback");
                        }
                        else
                            view = found->second.view;
                    }
                }
                infos[dimension_slot] = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            }
        }
        else
            infos[0] = {graph_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};

        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = runtime.descriptor_sets[frame_slot];
        write.dstBinding = resource.binding;
        write.descriptorCount = static_cast<std::uint32_t>(infos.size());
        write.descriptorType = runtime_descriptor_type(resource.kind);
        write.pImageInfo = infos.data();
        writes.push_back(write);
    }
    if (!writes.empty())
        vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    return true;
}

bool vulkan_render_backend::create_runtime_material_descriptors(gpu_material& material,
                                                                const material_runtime_pass& pass)
{
    auto& runtime = pass.pass == material_pass::shadow ? material.shadow_runtime : material.runtime;
    runtime.descriptor_pass = pass.pass;
    const auto& reflection = pass.compiled.reflection;
    std::vector<const shader_resource_descriptor*> resources;
    resources.reserve(reflection.resources.size());
    for (const auto& resource : reflection.resources)
    {
        if (is_forward_scene_resource(resource)) continue;
        if (resource.set != 0u)
            return reject_runtime_material(
                material, "compiled Material ABI contains an unsupported engine resource set", &runtime);
        const auto descriptor_type = runtime_descriptor_type(resource.kind);
        if (descriptor_type == VK_DESCRIPTOR_TYPE_MAX_ENUM)
            return reject_runtime_material(
                material, "unsupported reflected Material ABI resource '" + resource.name + "'", &runtime);
        const bool supported_name =
            (resource.kind == shader_resource_kind::constant_buffer &&
             (resource.name == "arcMaterialParameters" || resource.name == "arcFrame")) ||
            (resource.kind == shader_resource_kind::sampled_texture &&
             material_texture_resource_type(resource.name).has_value()) ||
            (resource.kind == shader_resource_kind::sampler && resource.name == "arcMaterialSampler");
        if (!supported_name)
            return reject_runtime_material(
                material, "unsupported reflected Material ABI resource '" + resource.name + "'", &runtime);
        resources.push_back(&resource);
    }
    if (resources.empty()) return true;

    std::ranges::sort(resources, {}, [](const shader_resource_descriptor* resource) { return resource->binding; });
    for (std::size_t index = 1; index < resources.size(); ++index)
        if (resources[index - 1]->binding == resources[index]->binding)
            return reject_runtime_material(
                material, "compiled Material ABI reflection contains duplicate descriptor bindings", &runtime);

    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.reserve(resources.size());
    for (const auto* resource : resources)
        bindings.push_back({resource->binding, runtime_descriptor_type(resource->kind), resource->count,
                            VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout.bindingCount = static_cast<std::uint32_t>(bindings.size());
    layout.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &layout, nullptr, &runtime.descriptor_set_layout) != VK_SUCCESS)
        return reject_runtime_material(material, "failed to create reflected Material ABI descriptor layout", &runtime);

    const auto frame_count = frame_resource_count();
    std::array<std::uint32_t, 3> descriptor_counts{};
    for (const auto* resource : resources)
    {
        const auto count = resource->count * frame_count;
        switch (runtime_descriptor_type(resource->kind))
        {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                descriptor_counts[0] += count;
                break;
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                descriptor_counts[1] += count;
                break;
            case VK_DESCRIPTOR_TYPE_SAMPLER:
                descriptor_counts[2] += count;
                break;
            default:
                break;
        }
    }
    std::vector<VkDescriptorPoolSize> pool_sizes;
    if (descriptor_counts[0]) pool_sizes.push_back({VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptor_counts[0]});
    if (descriptor_counts[1]) pool_sizes.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, descriptor_counts[1]});
    if (descriptor_counts[2]) pool_sizes.push_back({VK_DESCRIPTOR_TYPE_SAMPLER, descriptor_counts[2]});
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = frame_count;
    pool.poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size());
    pool.pPoolSizes = pool_sizes.data();
    if (vkCreateDescriptorPool(device_, &pool, nullptr, &runtime.descriptor_pool) != VK_SUCCESS)
        return reject_runtime_material(material, "failed to create reflected Material ABI descriptor pool", &runtime);

    runtime.descriptor_sets.resize(frame_count);
    std::vector<VkDescriptorSetLayout> layouts(frame_count, runtime.descriptor_set_layout);
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = runtime.descriptor_pool;
    allocate.descriptorSetCount = frame_count;
    allocate.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(device_, &allocate, runtime.descriptor_sets.data()) != VK_SUCCESS)
        return reject_runtime_material(material, "failed to allocate reflected Material ABI descriptor sets", &runtime);

    const bool needs_parameters =
        std::ranges::any_of(resources, [](const auto* resource) { return resource->name == "arcMaterialParameters"; });
    const bool needs_frame =
        std::ranges::any_of(resources, [](const auto* resource) { return resource->name == "arcFrame"; });
    if (needs_parameters) runtime.parameter_buffers.resize(frame_count);
    if (needs_frame) runtime.frame_buffers.resize(frame_count);

    for (std::uint32_t slot = 0; slot < frame_count; ++slot)
    {
        if (needs_parameters && !update_runtime_parameter_buffer(runtime.parameter_buffers[slot], material.data,
                                                                 *material.data.runtime_program))
            return reject_runtime_material(material, "failed to allocate Material ABI parameter buffer", &runtime);
        if (needs_frame && !update_runtime_frame_buffer(runtime.frame_buffers[slot]))
            return reject_runtime_material(material, "failed to allocate Material ABI frame buffer", &runtime);

        std::vector<VkDescriptorBufferInfo> infos;
        std::vector<VkWriteDescriptorSet> writes;
        infos.reserve(resources.size());
        writes.reserve(resources.size());
        for (const auto* resource : resources)
        {
            if (resource->kind != shader_resource_kind::constant_buffer) continue;
            const bool parameters = resource->name == "arcMaterialParameters";
            const auto& buffer = parameters ? runtime.parameter_buffers[slot] : runtime.frame_buffers[slot];
            const auto range = parameters ? static_cast<VkDeviceSize>(std::max<std::size_t>(
                                                material.data.runtime_program->parameter_block_size, 16u))
                                          : static_cast<VkDeviceSize>(sizeof(float) * 4u);
            infos.push_back({buffer.buffer, 0u, range});
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = runtime.descriptor_sets[slot];
            write.dstBinding = resource->binding;
            write.descriptorCount = 1u;
            write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            write.pBufferInfo = &infos.back();
            writes.push_back(write);
        }
        if (!writes.empty())
            vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);
        if (!update_runtime_texture_descriptors(material, slot, pass))
            return reject_runtime_material(material, "failed to update Material ABI texture descriptors", &runtime);
    }
    return true;
}

bool vulkan_render_backend::create_runtime_gbuffer_pipeline(gpu_material& material, const material_runtime_pass& pass)
{
    if (reuse_runtime_material_pipeline(material, material_pass::gbuffer)) return true;
    VkShaderModule vert = create_shader_module(builtin::gbuffer_vert_spv, std::size(builtin::gbuffer_vert_spv));
    VkShaderModule frag = create_shader_module(pass.compiled.bytecode);
    if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE)
    {
        if (vert != VK_NULL_HANDLE) vkDestroyShaderModule(device_, vert, nullptr);
        if (frag != VK_NULL_HANDLE) vkDestroyShaderModule(device_, frag, nullptr);
        return reject_runtime_material(material, "failed to create compiled Material ABI shader module");
    }

    VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u,
                             sizeof(mesh_push_constants)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    if (material.runtime.descriptor_set_layout != VK_NULL_HANDLE)
    {
        layout.setLayoutCount = 1u;
        layout.pSetLayouts = &material.runtime.descriptor_set_layout;
    }
    layout.pushConstantRangeCount = 1u;
    layout.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout, nullptr, &material.runtime.pipeline_layout) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, vert, nullptr);
        vkDestroyShaderModule(device_, frag, nullptr);
        return reject_runtime_material(material, "failed to create compiled Material ABI pipeline layout");
    }

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    const std::array bindings{VkVertexInputBindingDescription{0u, sizeof(mesh_vertex), VK_VERTEX_INPUT_RATE_VERTEX},
                              VkVertexInputBindingDescription{1u, sizeof(mesh_vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
    const std::array<VkVertexInputAttributeDescription, 6> attributes{
        VkVertexInputAttributeDescription{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, position)},
        VkVertexInputAttributeDescription{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, normal)},
        VkVertexInputAttributeDescription{2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(mesh_vertex, texcoord)},
        VkVertexInputAttributeDescription{3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(mesh_vertex, color)},
        VkVertexInputAttributeDescription{4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(mesh_vertex, tangent)},
        VkVertexInputAttributeDescription{5, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, position)}};
    VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex_input.vertexBindingDescriptionCount = static_cast<std::uint32_t>(bindings.size());
    vertex_input.pVertexBindingDescriptions = bindings.data();
    vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
    vertex_input.pVertexAttributeDescriptions = attributes.data();
    VkPipelineInputAssemblyStateCreateInfo input_assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1u;
    viewport.scissorCount = 1u;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    // Publish unbiased camera depth after the conservative prepass. Cutouts also
    // evaluate graph opacity here because the generic prepass cannot do so.
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    std::array<VkPipelineColorBlendAttachmentState, 6> attachments{};
    for (auto& attachment : attachments)
        attachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo color_blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    color_blend.attachmentCount = static_cast<std::uint32_t>(attachments.size());
    color_blend.pAttachments = attachments.data();
    const std::array<VkDynamicState, 2> dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
    dynamic.pDynamicStates = dynamic_states.data();
    const std::array<VkFormat, 6> color_formats{VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                                                VK_FORMAT_R16G16B16A16_SFLOAT, scene_color_format_,
                                                VK_FORMAT_R16G16_SFLOAT,       VK_FORMAT_R32_UINT};
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = static_cast<std::uint32_t>(color_formats.size());
    rendering.pColorAttachmentFormats = color_formats.data();
    rendering.depthAttachmentFormat = depth_format_;
    VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.pNext = &rendering;
    pipeline.stageCount = static_cast<std::uint32_t>(stages.size());
    pipeline.pStages = stages.data();
    pipeline.pVertexInputState = &vertex_input;
    pipeline.pInputAssemblyState = &input_assembly;
    pipeline.pViewportState = &viewport;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &multisample;
    pipeline.pDepthStencilState = &depth;
    pipeline.pColorBlendState = &color_blend;
    pipeline.pDynamicState = &dynamic;
    pipeline.layout = material.runtime.pipeline_layout;
    const auto pipeline_started = std::chrono::steady_clock::now();
    const auto result = vkCreateGraphicsPipelines(device_, vk_pipeline_cache_, 1u, &pipeline, nullptr,
                                                  &material.runtime.gbuffer_pipeline);
    last_profile_.cpu.compiled_pipeline_creation_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pipeline_started).count();
    vkDestroyShaderModule(device_, vert, nullptr);
    vkDestroyShaderModule(device_, frag, nullptr);
    if (result != VK_SUCCESS)
        return reject_runtime_material(material, "failed to create compiled Material ABI G-buffer pipeline: " +
                                                     describe_vk_result(result));
    retain_runtime_material_pipeline(material, material_pass::gbuffer);
    return true;
}

bool vulkan_render_backend::create_runtime_shadow_pipeline(gpu_material& material, const material_runtime_pass& pass)
{
    auto& runtime = material.shadow_runtime;
    if (reuse_runtime_material_pipeline(material, material_pass::shadow)) return true;
    VkShaderModule vert = create_shader_module(builtin::gbuffer_vert_spv, std::size(builtin::gbuffer_vert_spv));
    VkShaderModule frag = create_shader_module(pass.compiled.bytecode);
    if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE)
    {
        if (vert != VK_NULL_HANDLE) vkDestroyShaderModule(device_, vert, nullptr);
        if (frag != VK_NULL_HANDLE) vkDestroyShaderModule(device_, frag, nullptr);
        return reject_runtime_material(material, "failed to create compiled Material ABI shader module", &runtime);
    }

    VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u,
                             sizeof(mesh_push_constants)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    if (runtime.descriptor_set_layout != VK_NULL_HANDLE)
    {
        layout.setLayoutCount = 1u;
        layout.pSetLayouts = &runtime.descriptor_set_layout;
    }
    layout.pushConstantRangeCount = 1u;
    layout.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout, nullptr, &runtime.pipeline_layout) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, vert, nullptr);
        vkDestroyShaderModule(device_, frag, nullptr);
        return reject_runtime_material(material, "failed to create compiled Material ABI pipeline layout", &runtime);
    }

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    const std::array bindings{VkVertexInputBindingDescription{0u, sizeof(mesh_vertex), VK_VERTEX_INPUT_RATE_VERTEX},
                              VkVertexInputBindingDescription{1u, sizeof(mesh_vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
    const std::array<VkVertexInputAttributeDescription, 6> attributes{
        VkVertexInputAttributeDescription{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, position)},
        VkVertexInputAttributeDescription{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, normal)},
        VkVertexInputAttributeDescription{2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(mesh_vertex, texcoord)},
        VkVertexInputAttributeDescription{3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(mesh_vertex, color)},
        VkVertexInputAttributeDescription{4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(mesh_vertex, tangent)},
        VkVertexInputAttributeDescription{5, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, position)}};
    VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex_input.vertexBindingDescriptionCount = static_cast<std::uint32_t>(bindings.size());
    vertex_input.pVertexBindingDescriptions = bindings.data();
    vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
    vertex_input.pVertexAttributeDescriptions = attributes.data();
    VkPipelineInputAssemblyStateCreateInfo input_assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1u;
    viewport.scissorCount = 1u;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    raster.depthBiasEnable = VK_TRUE;
    raster.depthBiasConstantFactor = 1.25f;
    raster.depthBiasSlopeFactor = 1.75f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    const std::array<VkDynamicState, 2> dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
    dynamic.pDynamicStates = dynamic_states.data();
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.depthAttachmentFormat = depth_format_;
    VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.pNext = &rendering;
    pipeline.stageCount = static_cast<std::uint32_t>(stages.size());
    pipeline.pStages = stages.data();
    pipeline.pVertexInputState = &vertex_input;
    pipeline.pInputAssemblyState = &input_assembly;
    pipeline.pViewportState = &viewport;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &multisample;
    pipeline.pDepthStencilState = &depth;
    pipeline.pDynamicState = &dynamic;
    pipeline.layout = runtime.pipeline_layout;
    const auto result =
        vkCreateGraphicsPipelines(device_, vk_pipeline_cache_, 1u, &pipeline, nullptr, &runtime.shadow_pipeline);
    vkDestroyShaderModule(device_, vert, nullptr);
    vkDestroyShaderModule(device_, frag, nullptr);
    if (result != VK_SUCCESS)
        return reject_runtime_material(
            material, "failed to create compiled Material ABI shadow pipeline: " + describe_vk_result(result),
            &runtime);
    retain_runtime_material_pipeline(material, material_pass::shadow);
    return true;
}

bool vulkan_render_backend::create_runtime_forward_pipeline(gpu_material& material, const material_runtime_pass& pass)
{
    if (reuse_runtime_material_pipeline(material, material_pass::forward)) return true;
    VkShaderModule vert = create_shader_module(builtin::gbuffer_vert_spv, std::size(builtin::gbuffer_vert_spv));
    VkShaderModule frag = create_shader_module(pass.compiled.bytecode);
    if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE)
    {
        if (vert != VK_NULL_HANDLE) vkDestroyShaderModule(device_, vert, nullptr);
        if (frag != VK_NULL_HANDLE) vkDestroyShaderModule(device_, frag, nullptr);
        return reject_runtime_material(material, "failed to create compiled forward Material ABI shader module");
    }

    VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u,
                             sizeof(mesh_push_constants)};
    if (!ensure_forward_scene_resources())
    {
        vkDestroyShaderModule(device_, vert, nullptr);
        vkDestroyShaderModule(device_, frag, nullptr);
        return reject_runtime_material(material, "failed to create forward scene resources");
    }
    const VkDescriptorSetLayout material_layout = material.runtime.descriptor_set_layout != VK_NULL_HANDLE
                                                      ? material.runtime.descriptor_set_layout
                                                      : forward_empty_descriptor_set_layout_;
    const std::array set_layouts{material_layout, forward_empty_descriptor_set_layout_,
                                 forward_scene_descriptor_set_layout_};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = static_cast<std::uint32_t>(set_layouts.size());
    layout.pSetLayouts = set_layouts.data();
    layout.pushConstantRangeCount = 1u;
    layout.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout, nullptr, &material.runtime.pipeline_layout) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, vert, nullptr);
        vkDestroyShaderModule(device_, frag, nullptr);
        return reject_runtime_material(material, "failed to create compiled forward Material ABI pipeline layout");
    }

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    const std::array bindings{VkVertexInputBindingDescription{0u, sizeof(mesh_vertex), VK_VERTEX_INPUT_RATE_VERTEX},
                              VkVertexInputBindingDescription{1u, sizeof(mesh_vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
    const std::array<VkVertexInputAttributeDescription, 6> attributes{
        VkVertexInputAttributeDescription{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, position)},
        VkVertexInputAttributeDescription{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, normal)},
        VkVertexInputAttributeDescription{2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(mesh_vertex, texcoord)},
        VkVertexInputAttributeDescription{3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(mesh_vertex, color)},
        VkVertexInputAttributeDescription{4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(mesh_vertex, tangent)},
        VkVertexInputAttributeDescription{5, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, position)}};
    VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex_input.vertexBindingDescriptionCount = static_cast<std::uint32_t>(bindings.size());
    vertex_input.pVertexBindingDescriptions = bindings.data();
    vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
    vertex_input.pVertexAttributeDescriptions = attributes.data();

    VkPipelineInputAssemblyStateCreateInfo input_assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1u;
    viewport.scissorCount = 1u;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = material.data.double_sided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = material.data.alpha_mode == material_alpha_mode::blend ? VK_FALSE : VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState attachment{};
    attachment.blendEnable = material.data.alpha_mode == material_alpha_mode::blend ? VK_TRUE : VK_FALSE;
    attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    attachment.colorBlendOp = VK_BLEND_OP_ADD;
    attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    attachment.alphaBlendOp = VK_BLEND_OP_ADD;
    attachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo color_blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    color_blend.attachmentCount = 1u;
    color_blend.pAttachments = &attachment;

    const std::array<VkDynamicState, 2> dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
    dynamic.pDynamicStates = dynamic_states.data();

    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1u;
    rendering.pColorAttachmentFormats = &scene_color_format_;
    rendering.depthAttachmentFormat = depth_format_;

    VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.pNext = &rendering;
    pipeline.stageCount = static_cast<std::uint32_t>(stages.size());
    pipeline.pStages = stages.data();
    pipeline.pVertexInputState = &vertex_input;
    pipeline.pInputAssemblyState = &input_assembly;
    pipeline.pViewportState = &viewport;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &multisample;
    pipeline.pDepthStencilState = &depth;
    pipeline.pColorBlendState = &color_blend;
    pipeline.pDynamicState = &dynamic;
    pipeline.layout = material.runtime.pipeline_layout;
    const auto pipeline_started = std::chrono::steady_clock::now();
    const auto result = vkCreateGraphicsPipelines(device_, vk_pipeline_cache_, 1u, &pipeline, nullptr,
                                                  &material.runtime.forward_pipeline);
    last_profile_.cpu.compiled_pipeline_creation_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pipeline_started).count();
    vkDestroyShaderModule(device_, vert, nullptr);
    vkDestroyShaderModule(device_, frag, nullptr);
    if (result != VK_SUCCESS)
        return reject_runtime_material(material, "failed to create compiled Material ABI forward pipeline: " +
                                                     describe_vk_result(result));
    retain_runtime_material_pipeline(material, material_pass::forward);
    return true;
}

bool vulkan_render_backend::ensure_runtime_water_forward_pipeline(gpu_material& material)
{
    if (!ensure_runtime_forward_pipeline(material)) return false;
    if (material.runtime.water_forward_pipeline != VK_NULL_HANDLE &&
        material.runtime.water_pipeline_layout != VK_NULL_HANDLE)
        return true;
    if (water_surface_descriptor_set_layout_ == VK_NULL_HANDLE || !ensure_forward_scene_resources()) return false;

    const auto* pass = runtime_material_pass(material, material_pass::forward);
    if (pass == nullptr || pass->compiled.bytecode.empty()) return false;

    const auto vertex_shader =
        create_shader_module(builtin::water_surface_vert_spv, std::size(builtin::water_surface_vert_spv));
    const auto fragment_shader = create_shader_module(pass->compiled.bytecode);
    if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE)
    {
        if (vertex_shader != VK_NULL_HANDLE) vkDestroyShaderModule(device_, vertex_shader, nullptr);
        if (fragment_shader != VK_NULL_HANDLE) vkDestroyShaderModule(device_, fragment_shader, nullptr);
        return false;
    }

    const VkDescriptorSetLayout material_layout = material.runtime.descriptor_set_layout != VK_NULL_HANDLE
                                                      ? material.runtime.descriptor_set_layout
                                                      : forward_empty_descriptor_set_layout_;
    const std::array set_layouts{material_layout, water_surface_descriptor_set_layout_,
                                 forward_scene_descriptor_set_layout_};
    const VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u,
                                   sizeof(mesh_push_constants)};
    const VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                            nullptr,
                                            0u,
                                            static_cast<std::uint32_t>(set_layouts.size()),
                                            set_layouts.data(),
                                            1u,
                                            &push};
    if (vkCreatePipelineLayout(device_, &layout, nullptr, &material.runtime.water_pipeline_layout) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, vertex_shader, nullptr);
        vkDestroyShaderModule(device_, fragment_shader, nullptr);
        return false;
    }

    const std::array stages{
        VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
                                        VK_SHADER_STAGE_VERTEX_BIT, vertex_shader, "main", nullptr},
        VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
                                        VK_SHADER_STAGE_FRAGMENT_BIT, fragment_shader, "main", nullptr}};
    const VkVertexInputBindingDescription binding{0u, sizeof(mesh_vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const std::array attributes{
        VkVertexInputAttributeDescription{0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, position)},
        VkVertexInputAttributeDescription{1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh_vertex, normal)},
        VkVertexInputAttributeDescription{2u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(mesh_vertex, texcoord)},
        VkVertexInputAttributeDescription{3u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(mesh_vertex, color)},
        VkVertexInputAttributeDescription{4u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(mesh_vertex, tangent)}};
    const VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                                                            nullptr,
                                                            0u,
                                                            1u,
                                                            &binding,
                                                            static_cast<std::uint32_t>(attributes.size()),
                                                            attributes.data()};
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0u, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_FALSE};
    const VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0u, 1u, nullptr, 1u, nullptr};
    const VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                        nullptr,
                                                        0u,
                                                        VK_FALSE,
                                                        VK_FALSE,
                                                        VK_POLYGON_MODE_FILL,
                                                        VK_CULL_MODE_NONE,
                                                        VK_FRONT_FACE_COUNTER_CLOCKWISE,
                                                        VK_FALSE,
                                                        0.0f,
                                                        0.0f,
                                                        0.0f,
                                                        1.0f};
    const VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                                           nullptr,
                                                           0u,
                                                           VK_SAMPLE_COUNT_1_BIT,
                                                           VK_FALSE,
                                                           0.0f,
                                                           nullptr,
                                                           VK_FALSE,
                                                           VK_FALSE};
    const VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                                                      nullptr,
                                                      0u,
                                                      VK_TRUE,
                                                      VK_FALSE,
                                                      VK_COMPARE_OP_LESS_OR_EQUAL,
                                                      VK_FALSE,
                                                      VK_FALSE,
                                                      {},
                                                      {},
                                                      0.0f,
                                                      1.0f};
    const VkPipelineColorBlendAttachmentState color_attachment{VK_TRUE,
                                                               VK_BLEND_FACTOR_SRC_ALPHA,
                                                               VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                                                               VK_BLEND_OP_ADD,
                                                               VK_BLEND_FACTOR_ONE,
                                                               VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                                                               VK_BLEND_OP_ADD,
                                                               VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                                                   VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
    const VkPipelineColorBlendStateCreateInfo color_blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                                          nullptr,
                                                          0u,
                                                          VK_FALSE,
                                                          VK_LOGIC_OP_COPY,
                                                          1u,
                                                          &color_attachment,
                                                          {0.0f, 0.0f, 0.0f, 0.0f}};
    const std::array dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0u,
                                                   static_cast<std::uint32_t>(dynamic_states.size()),
                                                   dynamic_states.data()};
    const VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                                  nullptr,
                                                  0u,
                                                  1u,
                                                  &scene_color_format_,
                                                  depth_format_,
                                                  VK_FORMAT_UNDEFINED};
    const VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                                &rendering,
                                                0u,
                                                static_cast<std::uint32_t>(stages.size()),
                                                stages.data(),
                                                &vertex_input,
                                                &input_assembly,
                                                nullptr,
                                                &viewport,
                                                &raster,
                                                &multisample,
                                                &depth,
                                                &color_blend,
                                                &dynamic,
                                                material.runtime.water_pipeline_layout,
                                                VK_NULL_HANDLE,
                                                0u,
                                                VK_NULL_HANDLE,
                                                -1};
    const auto pipeline_started = std::chrono::steady_clock::now();
    const auto result = vkCreateGraphicsPipelines(device_, vk_pipeline_cache_, 1u, &pipeline, nullptr,
                                                  &material.runtime.water_forward_pipeline);
    last_profile_.cpu.compiled_pipeline_creation_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pipeline_started).count();
    vkDestroyShaderModule(device_, vertex_shader, nullptr);
    vkDestroyShaderModule(device_, fragment_shader, nullptr);
    if (result != VK_SUCCESS)
    {
        vkDestroyPipelineLayout(device_, material.runtime.water_pipeline_layout, nullptr);
        material.runtime.water_pipeline_layout = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool vulkan_render_backend::ensure_runtime_gbuffer_pipeline(gpu_material& material)
{
    const auto* program = material.data.runtime_program.get();
    if (program == nullptr) return false;
    if (material.runtime.failed && material.runtime.generation == program->generation) return false;
    if (material.runtime.gbuffer_pipeline != VK_NULL_HANDLE && material.runtime.generation == program->generation &&
        material.runtime.descriptor_pass == material_pass::gbuffer &&
        (material.runtime.descriptor_set_layout == VK_NULL_HANDLE ||
         material.runtime.descriptor_sets.size() == frame_resource_count()))
        return true;

    if (material.runtime.gbuffer_pipeline != VK_NULL_HANDLE || material.runtime.forward_pipeline != VK_NULL_HANDLE ||
        material.runtime.water_forward_pipeline != VK_NULL_HANDLE ||
        material.runtime.pipeline_layout != VK_NULL_HANDLE ||
        material.runtime.water_pipeline_layout != VK_NULL_HANDLE ||
        material.runtime.descriptor_pool != VK_NULL_HANDLE ||
        material.runtime.descriptor_set_layout != VK_NULL_HANDLE || !material.runtime.parameter_buffers.empty() ||
        !material.runtime.frame_buffers.empty())
    {
        wait_for_in_flight_frames();
        destroy_material_runtime(material.runtime);
    }
    material.runtime.generation = program->generation;

    if (!material_runtime_program_compatible(*program))
        return reject_runtime_material(material, "unsupported compiled Material ABI contract version (got pass " +
                                                     std::to_string(program->contract_version) + " / ABI " +
                                                     std::to_string(program->material_abi) + ", expected pass " +
                                                     std::to_string(material_pass_contract_version) + " / ABI " +
                                                     std::to_string(material_abi_version) + ')');
    if (material.data.alpha_mode == material_alpha_mode::blend)
        return reject_runtime_material(material, "blended compiled materials require the forward pass");
    const auto* pass = runtime_gbuffer_pass(material);
    if (pass == nullptr || pass->compiled.bytecode.empty())
        return reject_runtime_material(material, "compiled material does not provide an executable G-buffer pass");
    if (!create_runtime_material_descriptors(material, *pass)) return false;
    if (!create_runtime_gbuffer_pipeline(material, *pass)) return false;
    arc::diagnostics::debug("render.vulkan",
                            "Using compiled Material ABI G-buffer pass for '" + material.data.name + "'");
    return true;
}

bool vulkan_render_backend::ensure_runtime_shadow_pipeline(gpu_material& material)
{
    auto& runtime = material.shadow_runtime;
    const auto* program = material.data.runtime_program.get();
    if (program == nullptr) return false;
    if (runtime.failed && runtime.generation == program->generation) return false;
    if (runtime.shadow_pipeline != VK_NULL_HANDLE && runtime.generation == program->generation &&
        runtime.descriptor_pass == material_pass::shadow &&
        (runtime.descriptor_set_layout == VK_NULL_HANDLE || runtime.descriptor_sets.size() == frame_resource_count()))
        return true;

    if (runtime.shadow_pipeline != VK_NULL_HANDLE || runtime.forward_pipeline != VK_NULL_HANDLE ||
        runtime.water_forward_pipeline != VK_NULL_HANDLE || runtime.pipeline_layout != VK_NULL_HANDLE ||
        runtime.water_pipeline_layout != VK_NULL_HANDLE || runtime.descriptor_pool != VK_NULL_HANDLE ||
        runtime.descriptor_set_layout != VK_NULL_HANDLE || !runtime.parameter_buffers.empty() ||
        !runtime.frame_buffers.empty())
    {
        wait_for_in_flight_frames();
        destroy_material_runtime(runtime);
    }
    runtime.generation = program->generation;

    if (!material_runtime_program_compatible(*program))
        return reject_runtime_material(material,
                                       "unsupported compiled Material ABI contract version (got pass " +
                                           std::to_string(program->contract_version) + " / ABI " +
                                           std::to_string(program->material_abi) + ", expected pass " +
                                           std::to_string(material_pass_contract_version) + " / ABI " +
                                           std::to_string(material_abi_version) + ')',
                                       &runtime);
    if (material.data.alpha_mode == material_alpha_mode::blend)
        return reject_runtime_material(material, "blended compiled materials require the forward pass", &runtime);
    const auto* pass = runtime_material_pass(material, material_pass::shadow);
    if (pass == nullptr || pass->compiled.bytecode.empty())
        return reject_runtime_material(material, "compiled material does not provide an executable shadow pass",
                                       &runtime);
    if (!create_runtime_material_descriptors(material, *pass)) return false;
    if (!create_runtime_shadow_pipeline(material, *pass)) return false;
    arc::diagnostics::debug("render.vulkan",
                            "Using compiled Material ABI shadow pass for '" + material.data.name + "'");
    return true;
}

bool vulkan_render_backend::ensure_runtime_forward_pipeline(gpu_material& material)
{
    const auto* program = material.data.runtime_program.get();
    if (program == nullptr) return false;
    if (material.runtime.failed && material.runtime.generation == program->generation) return false;
    if (material.runtime.forward_pipeline != VK_NULL_HANDLE && material.runtime.generation == program->generation &&
        material.runtime.descriptor_pass == material_pass::forward &&
        (material.runtime.descriptor_set_layout == VK_NULL_HANDLE ||
         material.runtime.descriptor_sets.size() == frame_resource_count()))
        return true;

    if (material.runtime.gbuffer_pipeline != VK_NULL_HANDLE || material.runtime.forward_pipeline != VK_NULL_HANDLE ||
        material.runtime.water_forward_pipeline != VK_NULL_HANDLE ||
        material.runtime.pipeline_layout != VK_NULL_HANDLE ||
        material.runtime.water_pipeline_layout != VK_NULL_HANDLE ||
        material.runtime.descriptor_pool != VK_NULL_HANDLE ||
        material.runtime.descriptor_set_layout != VK_NULL_HANDLE || !material.runtime.parameter_buffers.empty() ||
        !material.runtime.frame_buffers.empty())
    {
        wait_for_in_flight_frames();
        destroy_material_runtime(material.runtime);
    }
    material.runtime.generation = program->generation;

    if (!material_runtime_program_compatible(*program))
        return reject_runtime_material(material, "unsupported compiled Material ABI contract version");
    const auto* pass = runtime_material_pass(material, material_pass::forward);
    if (pass == nullptr || pass->compiled.bytecode.empty())
        return reject_runtime_material(material, "compiled material does not provide an executable forward pass");
    if (!create_runtime_material_descriptors(material, *pass)) return false;
    if (!create_runtime_forward_pipeline(material, *pass)) return false;
    arc::diagnostics::debug("render.vulkan",
                            "Using compiled Material ABI forward pass for '" + material.data.name + "'");
    return true;
}

material_uniform_data
vulkan_render_backend::build_material_parameters(const material_descriptor* material) const noexcept
{
    material_uniform_data parameters{};
    if (material == nullptr || material->domain == material_domain::terrain) return parameters;

    parameters.emissive_factor[0] = material->emissive_factor[0];
    parameters.emissive_factor[1] = material->emissive_factor[1];
    parameters.emissive_factor[2] = material->emissive_factor[2];
    parameters.emissive_factor[3] = material->emissive_luminance_nits > 0.0f
                                        ? material->emissive_luminance_nits / 100.0f
                                        : material->emissive_strength;
    parameters.material_lobes[0] = material->clear_coat_factor;
    parameters.material_lobes[1] = material->clear_coat_roughness;
    parameters.material_lobes[2] = material->anisotropy_factor;
    parameters.material_lobes[3] = material->transmission_factor;
    parameters.volume_params[0] = static_cast<float>(material->shading_model);
    parameters.volume_params[1] = material->index_of_refraction;
    parameters.volume_params[2] = material->thickness_factor;
    parameters.volume_params[3] = material->attenuation_distance;
    parameters.subsurface_color_factor[0] = material->subsurface_color[0];
    parameters.subsurface_color_factor[1] = material->subsurface_color[1];
    parameters.subsurface_color_factor[2] = material->subsurface_color[2];
    parameters.subsurface_color_factor[3] = material->subsurface_factor;
    parameters.attenuation_color[0] = material->attenuation_color[0];
    parameters.attenuation_color[1] = material->attenuation_color[1];
    parameters.attenuation_color[2] = material->attenuation_color[2];
    parameters.attenuation_color[3] = (texture_ready(material->clear_coat_texture) ? 1.0f : 0.0f) +
                                      (texture_ready(material->clear_coat_roughness_texture) ? 2.0f : 0.0f) +
                                      (texture_ready(material->clear_coat_normal_texture) ? 4.0f : 0.0f) +
                                      (texture_ready(material->anisotropy_texture) ? 8.0f : 0.0f) +
                                      (texture_ready(material->subsurface_texture) ? 16.0f : 0.0f) +
                                      (texture_ready(material->thickness_texture) ? 32.0f : 0.0f) +
                                      (texture_ready(material->transmission_texture) ? 64.0f : 0.0f);
    return parameters;
}

} // namespace arc::render::vulkan::backend_detail
