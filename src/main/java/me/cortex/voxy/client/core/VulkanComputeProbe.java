package me.cortex.voxy.client.core;

import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.frontend.FrontendCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuSampler;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import me.cortex.voxy.common.Logger;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.shaderc.Shaderc;
import org.lwjgl.util.vma.Vma;
import org.lwjgl.util.vma.VmaAllocationCreateInfo;
import org.lwjgl.vulkan.*;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.*;

/**
 * Small raw-Vulkan compute probe used to validate the path needed for GPU traversal:
 * a storage buffer, a compute pipeline, and a compute dispatch injected into RenderPearl's
 * current submission. It samples the Hi-Z level and writes the values back to a mapped buffer.
 *
 * <p>This is intentionally debug-only; the traversal itself will replace this probe later.</p>
 */
public final class VulkanComputeProbe implements AutoCloseable {
    private final VulkanDevice device;
    private final long vma;
    private final int width;
    private final int height;
    private final int count;
    private final long allocation;
    private final long buffer;
    private final long mapped;
    private final long descriptorSetLayout;
    private final long pipelineLayout;
    private final long pipeline;
    private final long descriptorPool;
    private final long descriptorSet;
    private boolean closed;

    public VulkanComputeProbe(VulkanDevice device, GpuTextureView source, GpuSampler sourceSampler, int width, int height) {
        this.device = device;
        this.vma = device.vma();
        this.width = width;
        this.height = height;
        this.count = width * height;

        if (!(source instanceof VulkanGpuTextureView sourceView) || !(sourceSampler instanceof VulkanGpuSampler sampler)) {
            throw new IllegalArgumentException("Probe requires Vulkan texture/sampler");
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            //Host-visible storage buffer: the probe writes directly into mapped memory.
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType$Default()
                    .size((long) this.count * Integer.BYTES)
                    .usage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);
            VmaAllocationCreateInfo allocationInfo = VmaAllocationCreateInfo.calloc(stack)
                    .usage(Vma.VMA_MEMORY_USAGE_CPU_TO_GPU)
                    .requiredFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            LongBuffer pBuffer = stack.mallocLong(1);
            org.lwjgl.PointerBuffer pAllocation = stack.mallocPointer(1);
            check(Vma.vmaCreateBuffer(this.vma, bufferInfo, allocationInfo, pBuffer, pAllocation, null),
                    "vmaCreateBuffer probe output");
            //The fields are final; capture locally before assigning through helper state.
            this.buffer = pBuffer.get(0);
            this.allocation = pAllocation.get(0);
            org.lwjgl.PointerBuffer pMapped = stack.mallocPointer(1);
            check(Vma.vmaMapMemory(this.vma, this.allocation, pMapped), "vmaMapMemory probe output");
            this.mapped = pMapped.get(0);
        }

        //Descriptor set layout: 0 = Hi-Z sampler, 1 = output storage buffer.
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorSetLayoutBinding.Buffer bindings = VkDescriptorSetLayoutBinding.calloc(2, stack);
            bindings.get(0).binding(0).descriptorType(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .descriptorCount(1).stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
            bindings.get(1).binding(1).descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .descriptorCount(1).stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
            VkDescriptorSetLayoutCreateInfo layoutInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                    .sType$Default().pBindings(bindings);
            LongBuffer pLayout = stack.mallocLong(1);
            check(vkCreateDescriptorSetLayout(device.vkDevice(), layoutInfo, null, pLayout),
                    "vkCreateDescriptorSetLayout probe");
            this.descriptorSetLayout = pLayout.get(0);
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPushConstantRange.Buffer ranges = VkPushConstantRange.calloc(1, stack);
            ranges.get(0).stageFlags(VK_SHADER_STAGE_COMPUTE_BIT).offset(0).size(16);
            LongBuffer setLayout = stack.mallocLong(1).put(0, this.descriptorSetLayout);
            VkPipelineLayoutCreateInfo layoutInfo = VkPipelineLayoutCreateInfo.calloc(stack)
                    .sType$Default().pSetLayouts(setLayout).pPushConstantRanges(ranges);
            LongBuffer pLayout = stack.mallocLong(1);
            check(vkCreatePipelineLayout(device.vkDevice(), layoutInfo, null, pLayout),
                    "vkCreatePipelineLayout probe");
            this.pipelineLayout = pLayout.get(0);
        }

        byte[] spirv = compileCompute();
        long shaderModule;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer code = MemoryUtil.memAlloc(spirv.length);
            try {
                code.put(spirv).flip();
                VkShaderModuleCreateInfo info = VkShaderModuleCreateInfo.calloc(stack)
                        .sType$Default().pCode(code);
                LongBuffer pModule = stack.mallocLong(1);
                check(vkCreateShaderModule(device.vkDevice(), info, null, pModule), "vkCreateShaderModule probe");
                shaderModule = pModule.get(0);
            } finally {
                MemoryUtil.memFree(code);
            }
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkComputePipelineCreateInfo.Buffer info = VkComputePipelineCreateInfo.calloc(1, stack);
            info.get(0).sType$Default().layout(this.pipelineLayout);
            info.get(0).stage().sType$Default().stage(VK_SHADER_STAGE_COMPUTE_BIT)
                    .module(shaderModule).pName(stack.UTF8("main"));
            LongBuffer pPipeline = stack.mallocLong(1);
            check(vkCreateComputePipelines(device.vkDevice(), VK_NULL_HANDLE, info, null, pPipeline),
                    "vkCreateComputePipelines probe");
            this.pipeline = pPipeline.get(0);
        } finally {
            vkDestroyShaderModule(device.vkDevice(), shaderModule, null);
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorPoolSize.Buffer sizes = VkDescriptorPoolSize.calloc(2, stack);
            sizes.get(0).type(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1);
            sizes.get(1).type(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).descriptorCount(1);
            VkDescriptorPoolCreateInfo poolInfo = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType$Default().maxSets(1).pPoolSizes(sizes);
            LongBuffer pPool = stack.mallocLong(1);
            check(vkCreateDescriptorPool(device.vkDevice(), poolInfo, null, pPool), "vkCreateDescriptorPool probe");
            this.descriptorPool = pPool.get(0);
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer setLayout = stack.mallocLong(1).put(0, this.descriptorSetLayout);
            VkDescriptorSetAllocateInfo allocInfo = VkDescriptorSetAllocateInfo.calloc(stack)
                    .sType$Default().descriptorPool(this.descriptorPool).pSetLayouts(setLayout);
            LongBuffer pSet = stack.mallocLong(1);
            check(vkAllocateDescriptorSets(device.vkDevice(), allocInfo, pSet), "vkAllocateDescriptorSets probe");
            this.descriptorSet = pSet.get(0);

            VkDescriptorImageInfo.Buffer imageInfo = VkDescriptorImageInfo.calloc(1, stack);
            imageInfo.get(0).imageView(sourceView.vkImageView()).sampler(sampler.vkSampler())
                    .imageLayout(VK_IMAGE_LAYOUT_GENERAL);
            VkDescriptorBufferInfo.Buffer bufferInfo = VkDescriptorBufferInfo.calloc(1, stack);
            bufferInfo.get(0).buffer(this.buffer).offset(0).range((long) this.count * Integer.BYTES);
            VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(2, stack);
            writes.get(0).sType$Default().dstSet(this.descriptorSet).dstBinding(0).dstArrayElement(0)
                    .descriptorCount(1).descriptorType(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .pImageInfo(imageInfo);
            writes.get(1).sType$Default().dstSet(this.descriptorSet).dstBinding(1).dstArrayElement(0)
                    .descriptorCount(1).descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .pBufferInfo(bufferInfo);
            vkUpdateDescriptorSets(device.vkDevice(), writes, null);
        }
    }

    private static void check(int result, String what) {
        if (result != VK_SUCCESS) throw new IllegalStateException(what + " failed with VkResult " + result);
    }

    private byte[] compileCompute() {
        String source = """
                #version 450
                layout(local_size_x = 64) in;
                layout(set = 0, binding = 0) uniform sampler2D hiz;
                layout(set = 0, binding = 1, std430) buffer ProbeOutput { uint data[]; } outBuf;
                layout(push_constant) uniform ProbeParams { uint width; uint height; uint count; uint pad; } pc;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    if (i >= pc.count) return;
                    int x = int(i % pc.width);
                    int y = int(i / pc.width);
                    outBuf.data[i] = floatBitsToUint(texelFetch(hiz, ivec2(x, y), 0).r);
                }
                """;
        long compiler = Shaderc.shaderc_compiler_initialize();
        if (compiler == MemoryUtil.NULL) throw new IllegalStateException("shaderc compiler init failed");
        long options = Shaderc.shaderc_compile_options_initialize();
        if (options == MemoryUtil.NULL) {
            Shaderc.shaderc_compiler_release(compiler);
            throw new IllegalStateException("shaderc options init failed");
        }
        long result = MemoryUtil.NULL;
        try {
            Shaderc.shaderc_compile_options_set_target_env(options, Shaderc.shaderc_target_env_vulkan, Shaderc.shaderc_env_version_vulkan_1_1);
            Shaderc.shaderc_compile_options_set_optimization_level(options, Shaderc.shaderc_optimization_level_performance);
            result = Shaderc.shaderc_compile_into_spv(compiler, source, Shaderc.shaderc_glsl_compute_shader, "voxy_probe.comp", "main", options);
            if (result == MemoryUtil.NULL) throw new IllegalStateException("shaderc returned null");
            if (Shaderc.shaderc_result_get_compilation_status(result) != Shaderc.shaderc_compilation_status_success) {
                throw new IllegalStateException("probe shader compile failed: " + Shaderc.shaderc_result_get_error_message(result));
            }
            long length = Shaderc.shaderc_result_get_length(result);
            ByteBuffer bytes = Shaderc.shaderc_result_get_bytes(result);
            byte[] out = new byte[(int) length];
            bytes.duplicate().get(out);
            return out;
        } finally {
            if (result != MemoryUtil.NULL) Shaderc.shaderc_result_release(result);
            Shaderc.shaderc_compile_options_release(options);
            Shaderc.shaderc_compiler_release(compiler);
        }
    }

    /** Injects one compute dispatch into RenderPearl's current submission, then reads it back. */
    public void run() {
        if (this.closed) return;
        FrontendCommandEncoder frontend = (FrontendCommandEncoder) RenderSystem.getDevice().createCommandEncoder();
        VulkanCommandEncoder encoder = (VulkanCommandEncoder) frontend.backend();
        VkCommandBuffer cmd = encoder.allocateAndBeginTransientCommandBuffer();
        try (MemoryStack stack = MemoryStack.stackPush()) {
            //Make the previous Hi-Z render passes' writes visible to this compute dispatch.
            VkMemoryBarrier.Buffer barrier = VkMemoryBarrier.calloc(1, stack);
            barrier.get(0).sType$Default()
                    .srcAccessMask(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
                    .dstAccessMask(VK_ACCESS_SHADER_READ_BIT);
            vkCmdPipelineBarrier(cmd,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, barrier, null, null);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, this.pipeline);
            LongBuffer set = stack.mallocLong(1).put(0, this.descriptorSet);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, this.pipelineLayout,
                    0, set, null);
            ByteBuffer params = stack.malloc(16);
            params.putInt(this.width).putInt(this.height).putInt(this.count).putInt(0);
            params.flip();
            vkCmdPushConstants(cmd, this.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, params);
            vkCmdDispatch(cmd, (this.count + 63) / 64, 1, 1);
        }
        check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer probe");
        encoder.execute(cmd);

        RenderSystem.queueFencedTask(() -> {
            try {
                Vma.vmaInvalidateAllocation(this.vma, this.allocation, 0, (long) this.count * Integer.BYTES);
                ByteBuffer data = MemoryUtil.memByteBuffer(this.mapped, this.count * Integer.BYTES)
                        .order(java.nio.ByteOrder.nativeOrder());
                float min = Float.POSITIVE_INFINITY, max = Float.NEGATIVE_INFINITY;
                for (int i = 0; i < this.count; i++) {
                    float v = data.getFloat(i * 4);
                    if (v < min) min = v;
                    if (v > max) max = v;
                }
                Logger.info("Voxy native raw compute probe: sampled " + this.width + "x" + this.height
                        + " Hi-Z texels, min=" + min + " max=" + max);
            } catch (Throwable t) {
                Logger.error("Voxy native raw compute probe readback failed", t);
            }
        });
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        if (this.mapped != 0L) Vma.vmaUnmapMemory(this.vma, this.allocation);
        if (this.buffer != 0L) Vma.vmaDestroyBuffer(this.vma, this.buffer, this.allocation);
        if (this.descriptorPool != 0L) vkDestroyDescriptorPool(this.device.vkDevice(), this.descriptorPool, null);
        if (this.descriptorSetLayout != 0L) vkDestroyDescriptorSetLayout(this.device.vkDevice(), this.descriptorSetLayout, null);
        if (this.pipeline != 0L) vkDestroyPipeline(this.device.vkDevice(), this.pipeline, null);
        if (this.pipelineLayout != 0L) vkDestroyPipelineLayout(this.device.vkDevice(), this.pipelineLayout, null);
    }
}
