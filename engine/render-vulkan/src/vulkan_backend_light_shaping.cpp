#include "vulkan_backend_internal.h"
#include "builtin_shaders.h"

namespace arc::render::vulkan::backend_detail
{
void vulkan_render_backend::destroy_light_shaping_atlas() noexcept
{
    if (light_shaping_pool_) vkDestroyDescriptorPool(device_, light_shaping_pool_, nullptr);
    light_shaping_pool_ = {};
    for (const auto view : light_shaping_mip_views_)
        vkDestroyImageView(device_, view, nullptr);
    light_shaping_mip_views_.clear();
    destroy_graph_image(light_shaping_atlas_);
}

bool vulkan_render_backend::rebuild_light_shaping_atlas(const std::vector<light_shaping_source>& sources)
{
    // submit() has retired all readers before this generation is replaced.
    destroy_light_shaping_atlas();
    // Partial allocation/upload failures must be retried, even when the source
    // handles and requested resolution are unchanged on the next submission.
    light_shaping_dirty_ = true;
    const std::uint32_t layers = std::max(1u, static_cast<std::uint32_t>(sources.size()));
    const std::uint32_t resolution =
        sources.empty() ? 1u : (resolved_config_.quality == render_quality_tier::low ? 64u : 256u);
    const auto levels = static_cast<std::uint32_t>(std::bit_width(resolution));
    VkFormatProperties format{};
    vkGetPhysicalDeviceFormatProperties(physical_device_, VK_FORMAT_R16G16B16A16_SFLOAT, &format);
    constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                              VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if ((format.optimalTilingFeatures & required) != required) return false;

    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    image.extent = {resolution, resolution, 1};
    image.mipLevels = levels;
    image.arrayLayers = layers;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    if (vmaCreateImage(allocator_, &image, &allocation, &light_shaping_atlas_.image, &light_shaping_atlas_.allocation,
                       nullptr) != VK_SUCCESS)
        return false;
    light_shaping_atlas_.width = light_shaping_atlas_.height = resolution;
    light_shaping_atlas_.mip_levels = levels;
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = light_shaping_atlas_.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    view.format = image.format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers};
    if (vkCreateImageView(device_, &view, nullptr, &light_shaping_atlas_.view) != VK_SUCCESS) return false;
    for (std::uint32_t mip = 0; mip < levels; ++mip)
    {
        view.subresourceRange.baseMipLevel = mip;
        view.subresourceRange.levelCount = 1;
        VkImageView mip_view{};
        if (vkCreateImageView(device_, &view, nullptr, &mip_view) != VK_SUCCESS) return false;
        light_shaping_mip_views_.push_back(mip_view);
    }
    if (!light_shaping_sampler_)
    {
        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.maxLod = VK_LOD_CLAMP_NONE;
        if (vkCreateSampler(device_, &sampler, nullptr, &light_shaping_sampler_) != VK_SUCCESS) return false;
    }
    if (!light_shaping_pipeline_)
    {
        const std::array bindings{
            VkDescriptorSetLayoutBinding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                                         nullptr},
            VkDescriptorSetLayoutBinding{1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        const VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2,
                                                     bindings.data()};
        if (!light_shaping_layout_ &&
            vkCreateDescriptorSetLayout(device_, &layout, nullptr, &light_shaping_layout_) != VK_SUCCESS)
            return false;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        const VkPipelineLayoutCreateInfo pipeline_layout{
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &light_shaping_layout_, 1, &push};
        if (!light_shaping_pipeline_layout_ &&
            vkCreatePipelineLayout(device_, &pipeline_layout, nullptr, &light_shaping_pipeline_layout_) != VK_SUCCESS)
            return false;
        const auto shader =
            create_shader_module(builtin::light_shaping_copy_comp_spv, std::size(builtin::light_shaping_copy_comp_spv));
        if (!shader) return false;
        VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                          nullptr,
                          0,
                          VK_SHADER_STAGE_COMPUTE_BIT,
                          shader,
                          "main",
                          nullptr};
        pipeline.layout = light_shaping_pipeline_layout_;
        const auto result =
            vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline, nullptr, &light_shaping_pipeline_);
        vkDestroyShaderModule(device_, shader, nullptr);
        if (result != VK_SUCCESS) return false;
    }
    const auto set_count = layers;
    const std::array sizes{VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, set_count},
                           VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, set_count}};
    const VkDescriptorPoolCreateInfo pool{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, set_count, 2, sizes.data()};
    if (vkCreateDescriptorPool(device_, &pool, nullptr, &light_shaping_pool_) != VK_SUCCESS) return false;
    std::vector<VkDescriptorSetLayout> layouts(set_count, light_shaping_layout_);
    std::vector<VkDescriptorSet> sets(set_count);
    const VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                                               light_shaping_pool_, set_count, layouts.data()};
    if (vkAllocateDescriptorSets(device_, &allocate, sets.data()) != VK_SUCCESS) return false;

    VkCommandPool commands{};
    const VkCommandPoolCreateInfo command_pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                               VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, graphics_queue_family_};
    if (vkCreateCommandPool(device_, &command_pool, nullptr, &commands) != VK_SUCCESS) return false;
    const auto finish = [&](bool success)
    {
        vkDestroyCommandPool(device_, commands, nullptr);
        return success;
    };
    VkCommandBuffer command{};
    const VkCommandBufferAllocateInfo command_allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                                       commands, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if (vkAllocateCommandBuffers(device_, &command_allocate, &command) != VK_SUCCESS) return finish(false);
    const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                         VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    if (vkBeginCommandBuffer(command, &begin) != VK_SUCCESS) return finish(false);
    // Texture uploads also feed compute readers, not only material fragments.
    const VkMemoryBarrier uploaded{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &uploaded,
                         0, nullptr, 0, nullptr);
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = light_shaping_atlas_.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.dstAccessMask = sources.empty() ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         sources.empty() ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);
    if (sources.empty())
    {
        const VkClearColorValue white{{1.0f, 1.0f, 1.0f, 1.0f}};
        vkCmdClearColorImage(command, light_shaping_atlas_.image, VK_IMAGE_LAYOUT_GENERAL, &white, 1,
                             &barrier.subresourceRange);
    }
    else
    {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, light_shaping_pipeline_);
        for (std::uint32_t layer = 0; layer < sources.size(); ++layer)
        {
            const auto& texture = textures_.at(resource_key(sources[layer].handle));
            const VkDescriptorImageInfo source{light_shaping_sampler_, texture.view,
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            // Resample once, then filter the atlas itself. Source assets may have
            // no mips (IES/imported images), so resampling each level would alias.
            {
                const VkDescriptorImageInfo target{VK_NULL_HANDLE, light_shaping_mip_views_[0],
                                                   VK_IMAGE_LAYOUT_GENERAL};
                const auto set = sets[layer];
                const std::array writes{
                    VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
                                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &source, nullptr, nullptr},
                    VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1,
                                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &target, nullptr, nullptr}};
                vkUpdateDescriptorSets(device_, 2, writes.data(), 0, nullptr);
                vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, light_shaping_pipeline_layout_, 0, 1,
                                        &set, 0, nullptr);
                const std::array<std::uint32_t, 2> constants{layer, sources[layer].ies ? 1u : 0u};
                vkCmdPushConstants(command, light_shaping_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8,
                                   constants.data());
                const auto groups = (resolution + 7u) / 8u;
                vkCmdDispatch(command, std::max(groups, 1u), std::max(groups, 1u), 1);
                // Each view spans all layers; make ownership explicit even though
                // dispatches write disjoint layer/mip regions.
                const VkMemoryBarrier written{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                                              VK_ACCESS_SHADER_WRITE_BIT};
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &written, 0, nullptr, 0, nullptr);
            }
        }
        const VkMemoryBarrier sampled{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                             &sampled, 0, nullptr, 0, nullptr);
        for (std::uint32_t mip = 1; mip < levels; ++mip)
        {
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, layers};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, layers};
            const auto source_size = static_cast<std::int32_t>(resolution >> (mip - 1));
            const auto target_size = static_cast<std::int32_t>(resolution >> mip);
            blit.srcOffsets[1] = {source_size, source_size, 1};
            blit.dstOffsets[1] = {target_size, target_size, 1};
            vkCmdBlitImage(command, light_shaping_atlas_.image, VK_IMAGE_LAYOUT_GENERAL, light_shaping_atlas_.image,
                           VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
            const VkMemoryBarrier filtered{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                 &filtered, 0, nullptr, 0, nullptr);
        }
    }
    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    if (!sources.empty()) barrier.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    if (vkEndCommandBuffer(command) != VK_SUCCESS) return finish(false);
    const bool success = submit_upload_commands(command);
    if (success) light_shaping_atlas_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return finish(success);
}

bool vulkan_render_backend::prepare_light_shaping()
{
    last_profile_.light_shaping = {};
    auto& profile = last_profile_.light_shaping;
    std::vector<light_shaping_source> sources;
    const auto resolve = [&](std::uint32_t index, std::uint32_t generation, bool ies, bool supported)
    {
        const texture_handle handle{index, generation};
        if (!handle.valid()) return 0u;
        if (!supported)
        {
            profile.diagnostics.push_back("Point-light 2D cookies are unsupported; the light remains unmasked");
            return 0u;
        }
        const auto found = textures_.find(resource_key(handle));
        if (found == textures_.end() || !found->second.view)
        {
            profile.diagnostics.push_back(ies ? "IES texture is missing or stale; using the unassigned distribution"
                                              : "Cookie texture is missing or stale; using the unassigned mask");
            return 0u;
        }
        const auto& texture = found->second;
        if (texture.data.dimension != texture_dimension::texture_2d || texture.data.array_layers != 1u ||
            (ies && texture.data.color_space != texture_color_space::linear))
        {
            profile.diagnostics.push_back("Light shaping requires a 2D texture; IES data must also be linear");
            return 0u;
        }
        if (ies)
            ++profile.ies_profiles;
        else
            ++profile.cookies;
        light_shaping_source source{handle, texture.view, ies};
        const auto existing = std::find(sources.begin(), sources.end(), source);
        if (existing != sources.end()) return static_cast<std::uint32_t>(existing - sources.begin()) + 1u;
        sources.push_back(source);
        return static_cast<std::uint32_t>(sources.size());
    };
    const auto bind = [&](light_shaping_data& shape, bool cookies)
    {
        const auto ids = shape.resources;
        shape.resources = {resolve(ids[0], ids[1], false, cookies), 0u, resolve(ids[2], ids[3], true, true), 0u};
    };
    for (std::uint32_t i = 0; i < frame_lighting_.directional_count; ++i)
        bind(frame_lighting_.directional_lights[i].shaping, true);
    for (std::uint32_t i = 0; i < frame_lighting_.point_count; ++i)
        bind(frame_lighting_.point_lights[i].shaping, false);
    for (std::uint32_t i = 0; i < frame_lighting_.spot_count; ++i)
        bind(frame_lighting_.spot_lights[i].shaping, true);
    const auto resolution = sources.empty() ? 1u : (resolved_config_.quality == render_quality_tier::low ? 64u : 256u);
    if (sources != light_shaping_sources_ || light_shaping_dirty_ || !light_shaping_atlas_.view ||
        light_shaping_atlas_.width != resolution)
    {
        if (!rebuild_light_shaping_atlas(sources)) return false;
        light_shaping_sources_ = std::move(sources);
        light_shaping_dirty_ = false;
        update_all_material_descriptor_sets();
    }
    profile.resident_layers = static_cast<std::uint32_t>(light_shaping_sources_.size());
    return true;
}
} // namespace arc::render::vulkan::backend_detail
