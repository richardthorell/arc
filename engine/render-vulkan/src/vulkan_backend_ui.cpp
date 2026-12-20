#include "vulkan_backend_internal.h"
#include "builtin_shaders.h"

#include <unordered_set>

namespace arc::render::vulkan::backend_detail
{
bool vulkan_render_backend::prepare_ui_images()
{
    if (!frame_ui_.batches().empty() && ui_descriptor_layout_ == VK_NULL_HANDLE)
    {
        const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                                   VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = 1;
        info.pBindings = &binding;
        if (vkCreateDescriptorSetLayout(device_, &info, nullptr, &ui_descriptor_layout_) != VK_SUCCESS) return false;
    }
    std::unordered_set<const ui_image*> used;
    for (const auto& batch : frame_ui_.batches())
    {
        const auto* key = batch.image.get();
        if (!used.insert(key).second || ui_textures_.contains(key)) continue;
        ui_texture texture;
        texture.source = batch.image;
        texture_data pixels;
        pixels.format = texture_format::rgba8_unorm;
        pixels.width = key ? key->width : 1;
        pixels.height = key ? key->height : 1;
        pixels.pixels = key ? key->pixels : std::vector<std::byte>(4, std::byte{255});
        if (!upload_texture_image(pixels, texture.texture)) return false;
        // UI atlases use linear filtering without wrap or anisotropy.
        vkDestroySampler(device_, texture.texture.sampler, nullptr);
        texture.texture.sampler = VK_NULL_HANDLE;
        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 1;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        bool ok = vkCreateSampler(device_, &sampler, nullptr, &texture.texture.sampler) == VK_SUCCESS &&
                  vkCreateDescriptorPool(device_, &pool, nullptr, &texture.pool) == VK_SUCCESS;
        if (ok)
        {
            VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocation.descriptorPool = texture.pool;
            allocation.descriptorSetCount = 1;
            allocation.pSetLayouts = &ui_descriptor_layout_;
            ok = vkAllocateDescriptorSets(device_, &allocation, &texture.descriptor) == VK_SUCCESS;
        }
        if (!ok)
        {
            if (texture.pool) vkDestroyDescriptorPool(device_, texture.pool, nullptr);
            defer_texture_release(std::move(texture.texture));
            return false;
        }
        const VkDescriptorImageInfo image{texture.texture.sampler, texture.texture.view,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = texture.descriptor;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &image;
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
        ui_textures_.emplace(key, std::move(texture));
    }
    for (auto it = ui_textures_.begin(); it != ui_textures_.end();)
    {
        if (used.contains(it->first))
        {
            ++it;
            continue;
        }
        auto retired = std::move(it->second);
        it = ui_textures_.erase(it);
        deferred_releases_.defer(last_profile_.frame_index + frame_resource_count(),
                                 [this, retired = std::move(retired)]() mutable
                                 {
                                     vkDestroyDescriptorPool(device_, retired.pool, nullptr);
                                     destroy_texture(retired.texture);
                                 });
    }
    last_profile_.ui.resident_images = static_cast<std::uint32_t>(ui_textures_.size());
    return true;
}

bool vulkan_render_backend::prepare_ui_buffer()
{
    if (ui_buffers_.size() != frame_resource_count())
    {
        wait_for_in_flight_frames();
        for (auto& buffer : ui_buffers_)
            destroy_buffer(buffer.vertices);
        ui_buffers_.clear();
        ui_buffers_.resize(frame_resource_count());
    }
    auto& target = ui_buffers_[current_frame_slot()];
    target.ready = false;
    if (frame_ui_.vertices().empty()) return true;
    if (!ensure_ui_pipeline()) return false;
    const VkDeviceSize bytes = frame_ui_.vertices().size() * sizeof(ui_vertex);
    if (target.capacity < bytes)
    {
        destroy_buffer(target.vertices);
        target.capacity = std::max<VkDeviceSize>(4096, std::bit_ceil(static_cast<std::uint64_t>(bytes)));
        if (!create_buffer(target.capacity, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU,
                           target.vertices))
        {
            target.capacity = 0;
            return false;
        }
    }
    void* mapped{};
    if (vmaMapMemory(allocator_, target.vertices.allocation, &mapped) != VK_SUCCESS) return false;
    std::memcpy(mapped, frame_ui_.vertices().data(), static_cast<std::size_t>(bytes));
    const auto flushed = vmaFlushAllocation(allocator_, target.vertices.allocation, 0, bytes);
    vmaUnmapMemory(allocator_, target.vertices.allocation);
    target.ready = flushed == VK_SUCCESS;
    return target.ready;
}

void vulkan_render_backend::draw_ui(VkCommandBuffer command_buffer)
{
    if (current_frame_slot() >= ui_buffers_.size() || !ui_buffers_[current_frame_slot()].ready) return;
    const auto& buffer = ui_buffers_[current_frame_slot()];
    // Set an explicit positive-height viewport: top-left UI coordinates do not
    // inherit the scene camera's Vulkan Y inversion.
    const VkViewport viewport{0, 0, static_cast<float>(viewport_width_), static_cast<float>(viewport_height_), 0, 1};
    const VkRect2D scissor{{0, 0}, {viewport_width_, viewport_height_}};
    vkCmdSetViewport(command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(command_buffer, 0, 1, &scissor);
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipeline_);
    const VkDeviceSize offset{};
    vkCmdBindVertexBuffers(command_buffer, 0, 1, &buffer.vertices.buffer, &offset);
    const float inverse_extent[]{1.0f / static_cast<float>(std::max(output_viewport_width_, 1u)),
                                 1.0f / static_cast<float>(std::max(output_viewport_height_, 1u))};
    vkCmdPushConstants(command_buffer, ui_pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(inverse_extent),
                       inverse_extent);
    for (const auto& batch : frame_ui_.batches())
    {
        const auto texture = ui_textures_.find(batch.image.get());
        if (texture == ui_textures_.end())
        {
            last_profile_.ui.failed = true;
            continue;
        }
        vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipeline_layout_, 0, 1,
                                &texture->second.descriptor, 0, nullptr);
        vkCmdDraw(command_buffer, batch.vertex_count, 1, batch.first_vertex, 0);
        ++last_profile_.ui.draw_calls;
        last_profile_.ui.vertices += batch.vertex_count;
    }
}

void vulkan_render_backend::destroy_ui_resources() noexcept
{
    for (auto& [key, texture] : ui_textures_)
    {
        (void)key;
        vkDestroyDescriptorPool(device_, texture.pool, nullptr);
        destroy_texture(texture.texture);
    }
    ui_textures_.clear();
    for (auto& buffer : ui_buffers_)
        destroy_buffer(buffer.vertices);
    ui_buffers_.clear();
    if (ui_pipeline_) vkDestroyPipeline(device_, ui_pipeline_, nullptr);
    if (ui_pipeline_layout_) vkDestroyPipelineLayout(device_, ui_pipeline_layout_, nullptr);
    if (ui_descriptor_layout_) vkDestroyDescriptorSetLayout(device_, ui_descriptor_layout_, nullptr);
    ui_pipeline_ = VK_NULL_HANDLE;
    ui_pipeline_layout_ = VK_NULL_HANDLE;
    ui_descriptor_layout_ = VK_NULL_HANDLE;
}
bool vulkan_render_backend::ensure_ui_pipeline()
{
    if (ui_pipeline_ != VK_NULL_HANDLE) return true;
    VkShaderModule vert = create_shader_module(builtin::ui_vert_spv, std::size(builtin::ui_vert_spv));
    VkShaderModule frag = create_shader_module(builtin::ui_frag_spv, std::size(builtin::ui_frag_spv));
    if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE)
    {
        if (vert != VK_NULL_HANDLE) vkDestroyShaderModule(device_, vert, nullptr);
        if (frag != VK_NULL_HANDLE) vkDestroyShaderModule(device_, frag, nullptr);
        return false;
    }

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    push.size = sizeof(float) * 2u;
    VkPipelineLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &ui_descriptor_layout_;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &push;
    if (ui_pipeline_layout_ == VK_NULL_HANDLE &&
        vkCreatePipelineLayout(device_, &layout, nullptr, &ui_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, vert, nullptr);
        vkDestroyShaderModule(device_, frag, nullptr);
        return false;
    }

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 nullptr,
                 0,
                 VK_SHADER_STAGE_VERTEX_BIT,
                 vert,
                 "main",
                 nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 nullptr,
                 0,
                 VK_SHADER_STAGE_FRAGMENT_BIT,
                 frag,
                 "main",
                 nullptr};
    VkVertexInputBindingDescription binding{0, sizeof(ui_vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const std::array<VkVertexInputAttributeDescription, 3> attributes{
        VkVertexInputAttributeDescription{0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ui_vertex, position)},
        VkVertexInputAttributeDescription{1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ui_vertex, uv)},
        VkVertexInputAttributeDescription{2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ui_vertex, color)}};
    VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &binding;
    vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
    vertex_input.pVertexAttributeDescriptions = attributes.data();
    VkPipelineInputAssemblyStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_FALSE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorBlendOp = VK_BLEND_OP_ADD;
    blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.alphaBlendOp = VK_BLEND_OP_ADD;
    blend.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo color_blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    color_blend.attachmentCount = 1;
    color_blend.pAttachments = &blend;
    const std::array<VkDynamicState, 2> dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
    dynamic.pDynamicStates = dynamic_states.data();

    const auto create_pipeline =
        [&](VkPrimitiveTopology topology, VkFormat color_format, bool depth_test, VkPipeline& destination)
    {
        input.topology = topology;
        depth.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &color_format;
        rendering.depthAttachmentFormat = depth_test ? depth_format_ : VK_FORMAT_UNDEFINED;
        VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pipeline.pNext = &rendering;
        pipeline.stageCount = static_cast<std::uint32_t>(stages.size());
        pipeline.pStages = stages.data();
        pipeline.pVertexInputState = &vertex_input;
        pipeline.pInputAssemblyState = &input;
        pipeline.pViewportState = &viewport;
        pipeline.pRasterizationState = &raster;
        pipeline.pMultisampleState = &multisample;
        pipeline.pDepthStencilState = &depth;
        pipeline.pColorBlendState = &color_blend;
        pipeline.pDynamicState = &dynamic;
        pipeline.layout = ui_pipeline_layout_;
        return vkCreateGraphicsPipelines(device_, vk_pipeline_cache_, 1, &pipeline, nullptr, &destination);
    };

    const auto result = create_pipeline(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, viewport_format_, false, ui_pipeline_);
    vkDestroyShaderModule(device_, vert, nullptr);
    vkDestroyShaderModule(device_, frag, nullptr);
    return result == VK_SUCCESS;
}

} // namespace arc::render::vulkan::backend_detail
