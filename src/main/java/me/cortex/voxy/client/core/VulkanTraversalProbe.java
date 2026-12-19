package me.cortex.voxy.client.core;

import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuSampler;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import com.mojang.renderpearl.frontend.FrontendCommandEncoder;
import me.cortex.voxy.common.Logger;
import org.lwjgl.PointerBuffer;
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
 * Debug-only prototype of a GPU hierarchy traversal. It consumes a flat node table (built on
 * the CPU from the current built-section tree) and samples the GPU Hi-Z pyramid. Selection is
 * written to a mapped output buffer so it can be compared with the CPU selection.
 *
 * <p>This is the stepping stone for replacing CPU tree traversal with a GPU traversal and,
 * eventually, GPU-generated indirect draw commands.</p>
 */
public final class VulkanTraversalProbe implements AutoCloseable {
    private final VulkanDevice device;
    private final long vma;
    private final int nodeCount;
    private final int maxOutput;
    private final long nodeBuffer;
    private final long nodeAllocation;
    private final long nodeMapped;
    private final long outputBuffer;
    private final long outputAllocation;
    private final long outputMapped;
    private final long commandBuffer;
    private final long commandAllocation;
    private final long commandMapped;
    private final long commandBytes;
    private final GpuBuffer commandGpuBuffer;
    private final long nodeBytes;
    private final long outputBytes;
    private final long descriptorSetLayout;
    private final long descriptorPool;
    private final long descriptorSet;
    private final long pipelineLayout;
    private final long pipeline;
    private final long[] nodeKeys;
    private volatile long[] selectedKeys;
    private boolean closed;

    private record HostBuffer(long buffer, long allocation, long mapped) {}

    public VulkanTraversalProbe(VulkanDevice device, GpuTextureView hiZView, GpuSampler hiZSampler,
                                int[] nodeWords, long[] nodeKeys, int maxOutput) {
        this.device = device;
        this.vma = device.vma();
        this.nodeCount = nodeWords.length / 12;
        this.maxOutput = maxOutput;
        this.nodeKeys = nodeKeys;
        if (this.nodeCount == 0 || nodeKeys.length != this.nodeCount) throw new IllegalArgumentException("Invalid node table");
        if (!(hiZView instanceof VulkanGpuTextureView hizGpu) || !(hiZSampler instanceof VulkanGpuSampler sampler)) {
            throw new IllegalArgumentException("Traversal probe requires Vulkan Hi-Z view/sampler");
        }

        HostBuffer nodes = this.allocHost((long) this.nodeCount * 12L * Integer.BYTES, "Voxy traversal nodes");
        this.nodeBuffer = nodes.buffer;
        this.nodeAllocation = nodes.allocation;
        this.nodeMapped = nodes.mapped;
        this.nodeBytes = (long) this.nodeCount * 12L * Integer.BYTES;
        ByteBuffer nodeView = MemoryUtil.memByteBuffer(this.nodeMapped, (int) this.nodeBytes).order(java.nio.ByteOrder.nativeOrder());
        nodeView.asIntBuffer().put(nodeWords);
        Vma.vmaFlushAllocation(this.vma, this.nodeAllocation, 0, this.nodeBytes);

        HostBuffer out = this.allocHost(4L + (long) this.maxOutput * 4L, "Voxy traversal output");
        this.outputBuffer = out.buffer;
        this.outputAllocation = out.allocation;
        this.outputMapped = out.mapped;
        this.outputBytes = 4L + (long) this.maxOutput * 4L;
        MemoryUtil.memPutInt(this.outputMapped, 0);
        Vma.vmaFlushAllocation(this.vma, this.outputAllocation, 0, this.outputBytes);

        //Four indirect command regions, each nodeCount commands: LOD0 opaque, LOD0 translucent,
        //far opaque, far translucent. Every node writes all four entries each dispatch, so no
        //separate clear or CPU readback of a command count is required.
        this.commandBytes = (long) this.nodeCount * 4L * 20L;
        HostBuffer commands = this.allocHost(this.commandBytes, "Voxy traversal indirect commands",
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        this.commandBuffer = commands.buffer;
        this.commandAllocation = commands.allocation;
        this.commandMapped = commands.mapped;
        this.commandGpuBuffer = new RawVulkanGpuBuffer(this.commandBuffer, GpuBuffer.USAGE_INDIRECT_PARAMETERS, this.commandBytes);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorSetLayoutBinding.Buffer bindings = VkDescriptorSetLayoutBinding.calloc(4, stack);
            bindings.get(0).binding(0).descriptorType(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .descriptorCount(1).stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
            bindings.get(1).binding(1).descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .descriptorCount(1).stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
            bindings.get(2).binding(2).descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .descriptorCount(1).stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
            bindings.get(3).binding(3).descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .descriptorCount(1).stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
            VkDescriptorSetLayoutCreateInfo layoutInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                    .sType$Default().pBindings(bindings);
            LongBuffer pLayout = stack.mallocLong(1);
            check(vkCreateDescriptorSetLayout(device.vkDevice(), layoutInfo, null, pLayout),
                    "vkCreateDescriptorSetLayout traversal");
            this.descriptorSetLayout = pLayout.get(0);
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPushConstantRange.Buffer ranges = VkPushConstantRange.calloc(1, stack);
            ranges.get(0).stageFlags(VK_SHADER_STAGE_COMPUTE_BIT).offset(0).size(128);
            LongBuffer setLayout = stack.mallocLong(1).put(0, this.descriptorSetLayout);
            VkPipelineLayoutCreateInfo layoutInfo = VkPipelineLayoutCreateInfo.calloc(stack)
                    .sType$Default().pSetLayouts(setLayout).pPushConstantRanges(ranges);
            LongBuffer pLayout = stack.mallocLong(1);
            check(vkCreatePipelineLayout(device.vkDevice(), layoutInfo, null, pLayout),
                    "vkCreatePipelineLayout traversal");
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
                check(vkCreateShaderModule(device.vkDevice(), info, null, pModule), "vkCreateShaderModule traversal");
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
                    "vkCreateComputePipelines traversal");
            this.pipeline = pPipeline.get(0);
        } finally {
            vkDestroyShaderModule(device.vkDevice(), shaderModule, null);
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorPoolSize.Buffer sizes = VkDescriptorPoolSize.calloc(2, stack);
            sizes.get(0).type(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1);
            sizes.get(1).type(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).descriptorCount(3);
            VkDescriptorPoolCreateInfo poolInfo = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType$Default().maxSets(1).pPoolSizes(sizes);
            LongBuffer pPool = stack.mallocLong(1);
            check(vkCreateDescriptorPool(device.vkDevice(), poolInfo, null, pPool), "vkCreateDescriptorPool traversal");
            this.descriptorPool = pPool.get(0);
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer setLayout = stack.mallocLong(1).put(0, this.descriptorSetLayout);
            VkDescriptorSetAllocateInfo allocInfo = VkDescriptorSetAllocateInfo.calloc(stack)
                    .sType$Default().descriptorPool(this.descriptorPool).pSetLayouts(setLayout);
            LongBuffer pSet = stack.mallocLong(1);
            check(vkAllocateDescriptorSets(device.vkDevice(), allocInfo, pSet), "vkAllocateDescriptorSets traversal");
            this.descriptorSet = pSet.get(0);

            VkDescriptorImageInfo.Buffer imageInfo = VkDescriptorImageInfo.calloc(1, stack);
            imageInfo.get(0).imageView(hizGpu.vkImageView()).sampler(sampler.vkSampler())
                    .imageLayout(VK_IMAGE_LAYOUT_GENERAL);
            VkDescriptorBufferInfo.Buffer nodeInfo = VkDescriptorBufferInfo.calloc(1, stack);
            nodeInfo.get(0).buffer(this.nodeBuffer).offset(0).range(this.nodeBytes);
            VkDescriptorBufferInfo.Buffer outputInfo = VkDescriptorBufferInfo.calloc(1, stack);
            outputInfo.get(0).buffer(this.outputBuffer).offset(0).range(this.outputBytes);
            VkDescriptorBufferInfo.Buffer commandInfo = VkDescriptorBufferInfo.calloc(1, stack);
            commandInfo.get(0).buffer(this.commandBuffer).offset(0).range(this.commandBytes);
            VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(4, stack);
            writes.get(0).sType$Default().dstSet(this.descriptorSet).dstBinding(0).dstArrayElement(0)
                    .descriptorCount(1).descriptorType(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo(imageInfo);
            writes.get(1).sType$Default().dstSet(this.descriptorSet).dstBinding(1).dstArrayElement(0)
                    .descriptorCount(1).descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo(nodeInfo);
            writes.get(2).sType$Default().dstSet(this.descriptorSet).dstBinding(2).dstArrayElement(0)
                    .descriptorCount(1).descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo(outputInfo);
            writes.get(3).sType$Default().dstSet(this.descriptorSet).dstBinding(3).dstArrayElement(0)
                    .descriptorCount(1).descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo(commandInfo);
            vkUpdateDescriptorSets(device.vkDevice(), writes, null);
        }
    }

    private HostBuffer allocHost(long bytes, String name) {
        return this.allocHost(bytes, name, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }

    private HostBuffer allocHost(long bytes, String name, int vkUsage) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType$Default().size(bytes).usage(vkUsage)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);
            VmaAllocationCreateInfo allocationInfo = VmaAllocationCreateInfo.calloc(stack)
                    .usage(Vma.VMA_MEMORY_USAGE_CPU_TO_GPU).requiredFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            LongBuffer pBuffer = stack.mallocLong(1);
            PointerBuffer pAllocation = stack.mallocPointer(1);
            check(Vma.vmaCreateBuffer(this.vma, bufferInfo, allocationInfo, pBuffer, pAllocation, null),
                    "vmaCreateBuffer " + name);
            PointerBuffer pMapped = stack.mallocPointer(1);
            check(Vma.vmaMapMemory(this.vma, pAllocation.get(0), pMapped), "vmaMapMemory " + name);
            return new HostBuffer(pBuffer.get(0), pAllocation.get(0), pMapped.get(0));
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
                struct GpuNode { ivec4 base; uvec4 meta; uvec4 geo; };
                struct DrawCommand {
                    uint indexCount;
                    uint instanceCount;
                    uint firstIndex;
                    int vertexOffset;
                    uint firstInstance;
                };
                layout(set = 0, binding = 1, std430) readonly buffer NodeBuffer { GpuNode nodes[]; } nodeBuf;
                layout(set = 0, binding = 2, std430) buffer OutputBuffer { uint count; uint indices[]; } outBuf;
                layout(set = 0, binding = 3, std430) buffer CommandBuffer { DrawCommand commands[]; } cmdBuf;
                layout(push_constant) uniform TraversalParams {
                    mat4 mvp;
                    vec4 camPos;
                    vec4 forward;
                    vec4 viewport;
                    vec4 options;
                } pc;

                struct ScreenInfo {
                    bool outside;
                    bool behind;
                    float area;
                    vec2 mn;
                    vec2 mx;
                    float minDepth;
                };

                ScreenInfo calcScreen(GpuNode node) {
                    ScreenInfo si;
                    si.outside = false;
                    si.behind = false;
                    si.area = 0.0;
                    si.mn = vec2(1.0e9);
                    si.mx = vec2(-1.0e9);
                    si.minDepth = 1.0e30;

                    int level = node.base.w;
                    float size = float(32 << level);
                    vec3 origin = vec3(float(node.base.x), float(node.base.y), float(node.base.z)) * size;
                    vec3 relOrigin = origin - pc.camPos.xyz;
                    vec4 sc[8];
                    float vd[8];
                    bool front[8];
                    bool anyFront = false;
                    bool anyBehind = false;
                    bool allLeft = true, allRight = true, allTop = true, allBottom = true;
                    for (int i = 0; i < 8; i++) {
                        vec3 rel = relOrigin + vec3(float(i & 1), float((i >> 1) & 1), float((i >> 2) & 1)) * size;
                        vec4 clip = pc.mvp * vec4(rel, 1.0);
                        vd[i] = dot(pc.forward.xyz, rel);
                        if (clip.w > 0.0) {
                            front[i] = true;
                            anyFront = true;
                            vec2 s = clip.xy / clip.w * 0.5 + 0.5;
                            sc[i] = vec4(s, 0.0, 1.0);
                            allLeft = allLeft && (clip.x < -clip.w);
                            allRight = allRight && (clip.x > clip.w);
                            allTop = allTop && (clip.y > clip.w);
                            allBottom = allBottom && (clip.y < -clip.w);
                        } else {
                            front[i] = false;
                            anyBehind = true;
                        }
                    }
                    if (!anyFront) {
                        si.outside = true;
                        return si;
                    }
                    si.behind = anyBehind;
                    if (anyBehind) {
                        //Conservative: subdivide through the camera plane and skip Hi-Z.
                        si.area = 1.0e30;
                        return si;
                    }
                    if (allLeft || allRight || allTop || allBottom) {
                        si.outside = true;
                        return si;
                    }
                    float area = 0.0;
                    vec2 a = sc[1].xy - sc[0].xy;
                    vec2 b = sc[2].xy - sc[0].xy;
                    vec2 c = sc[4].xy - sc[0].xy;
                    area += abs(a.x * b.y - a.y * b.x);
                    area += abs(a.x * c.y - a.y * c.x);
                    area += abs(c.x * b.y - c.y * b.x);
                    a = sc[6].xy - sc[7].xy;
                    b = sc[5].xy - sc[7].xy;
                    c = sc[3].xy - sc[7].xy;
                    area += abs(a.x * b.y - a.y * b.x);
                    area += abs(a.x * c.y - a.y * c.x);
                    area += abs(c.x * b.y - c.y * b.x);
                    si.area = area * 0.5 * float(max(1, int(pc.viewport.x))) * float(max(1, int(pc.viewport.y)));
                    for (int i = 0; i < 8; i++) {
                        si.mn = min(si.mn, sc[i].xy);
                        si.mx = max(si.mx, sc[i].xy);
                        si.minDepth = min(si.minDepth, vd[i]);
                    }
                    return si;
                }

                bool isVisible(GpuNode node, ScreenInfo si) {
                    if (si.outside) return false;
                    float size = float(32 << node.base.w);
                    vec3 origin = vec3(float(node.base.x), float(node.base.y), float(node.base.z)) * size;
                    vec3 halfSize = vec3(size * 0.5);
                    vec3 center = origin + halfSize;
                    vec3 nearVec = max(abs(center - pc.camPos.xyz) - halfSize, vec3(0.0));
                    float renderRadius = pc.options.y;
                    if (renderRadius > 0.0 && dot(nearVec, nearVec) > renderRadius * renderRadius) return false;
                    float maskRadius = pc.options.x;
                    if (maskRadius > 0.0) {
                        vec2 farXZ = abs(center.xz - pc.camPos.xz) + halfSize.xz;
                        if (dot(farXZ, farXZ) < maskRadius * maskRadius) return false;
                    }
                    if (si.behind) return true;
                    if (pc.options.z > 0.5) return true;
                    vec2 mn = clamp(si.mn, vec2(0.0), vec2(1.0));
                    vec2 mx = clamp(si.mx, vec2(0.0), vec2(1.0));
                    if (mx.x <= mn.x || mx.y <= mn.y) return true;
                    ivec2 hiSize = ivec2(int(pc.viewport.z), int(pc.viewport.w));
                    if (hiSize.x <= 0 || hiSize.y <= 0) return true;
                    ivec2 lo = clamp(ivec2(floor(mn * vec2(hiSize))), ivec2(0), hiSize - ivec2(1));
                    ivec2 hi = clamp(ivec2(ceil(mx * vec2(hiSize))) - ivec2(1), ivec2(0), hiSize - ivec2(1));
                    if (hi.x - lo.x >= 8 || hi.y - lo.y >= 8) return true;
                    float maxDepth = 0.0;
                    for (int x = lo.x; x <= hi.x; x++) {
                        for (int y = lo.y; y <= hi.y; y++) {
                            maxDepth = max(maxDepth, texelFetch(hiz, ivec2(x, y), 0).r);
                        }
                    }
                    //Hi-Z stores the farthest depth in each tile (empty sky is mapped to 1e6).
                    //Only cull if every covered pixel is strictly closer than the node's near side.
                    return !(si.minDepth > maxDepth + 0.01);
                }

                bool hasMesh(GpuNode node) { return (node.meta.z & 1u) != 0u; }

                bool wantDescend(GpuNode node, ScreenInfo si) {
                    uint childMask = node.meta.x & 0xFFu;
                    if (childMask == 0u) return false;
                    if ((node.meta.w & 1u) == 0u) return false;
                    if (!hasMesh(node)) return true;
                    //Match the CPU's persistent expansion hysteresis: previously expanded
                    //nodes need to fall to 65% of the threshold before collapsing.
                    bool wasExpanded = (node.meta.z & 2u) != 0u;
                    float threshold = pc.forward.w * (wasExpanded ? 0.65 : 1.0);
                    return si.area > threshold;
                }

                bool selected(uint index) {
                    GpuNode node = nodeBuf.nodes[index];
                    ScreenInfo si = calcScreen(node);
                    if (!isVisible(node, si)) return false;
                    if (!hasMesh(node)) return false;
                    if (wantDescend(node, si)) return false;
                    uint parent = node.meta.y;
                    for (int i = 0; i < 8 && parent != 0xFFFFFFFFu; i++) {
                        GpuNode p = nodeBuf.nodes[parent];
                        ScreenInfo psi = calcScreen(p);
                        if (!isVisible(p, psi) || !wantDescend(p, psi)) return false;
                        parent = p.meta.y;
                    }
                    return true;
                }

                void main() {
                    uint index = gl_GlobalInvocationID.x;
                    uint nodeCount = uint(nodeBuf.nodes.length());
                    if (index >= nodeCount) return;
                    bool isSelected = selected(index);
                    if (isSelected) {
                        uint slot = atomicAdd(outBuf.count, 1u);
                        if (slot < uint(outBuf.indices.length())) outBuf.indices[slot] = index;
                    }
                    //Every invocation owns the same slot in all four regions. Unused commands
                    //are written with indexCount=0 so no separate clear pass is needed.
                    for (uint region = 0u; region < 4u; region++) {
                        int ci = int(region * nodeCount + index);
                        cmdBuf.commands[ci].indexCount = 0u;
                        cmdBuf.commands[ci].instanceCount = 0u;
                        cmdBuf.commands[ci].firstIndex = 0u;
                        cmdBuf.commands[ci].vertexOffset = 0;
                        cmdBuf.commands[ci].firstInstance = 0u;
                    }
                    if (isSelected) {
                        GpuNode node = nodeBuf.nodes[index];
                        bool lod0 = node.base.w == 0;
                        uint opaqueQuads = node.geo.y;
                        uint translucentQuads = node.geo.w;
                        if (opaqueQuads > 0u) {
                            uint region = lod0 ? 0u : 2u; //LOD0 opaque / far opaque
                            int ci = int(region * nodeCount + index);
                            cmdBuf.commands[ci].indexCount = opaqueQuads * 6u;
                            cmdBuf.commands[ci].instanceCount = 1u;
                            cmdBuf.commands[ci].firstInstance = node.geo.x;
                        }
                        if (translucentQuads > 0u) {
                            uint region = lod0 ? 1u : 3u; //LOD0 translucent / far translucent
                            int ci = int(region * nodeCount + index);
                            cmdBuf.commands[ci].indexCount = translucentQuads * 6u;
                            cmdBuf.commands[ci].instanceCount = 1u;
                            cmdBuf.commands[ci].firstInstance = node.geo.z;
                        }
                    }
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
            result = Shaderc.shaderc_compile_into_spv(compiler, source, Shaderc.shaderc_glsl_compute_shader, "voxy_traversal.comp", "main", options);
            if (result == MemoryUtil.NULL) throw new IllegalStateException("shaderc returned null");
            if (Shaderc.shaderc_result_get_compilation_status(result) != Shaderc.shaderc_compilation_status_success) {
                throw new IllegalStateException("traversal shader compile failed: " + Shaderc.shaderc_result_get_error_message(result));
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

    public void run(float[] mvp, float camX, float camY, float camZ,
                    float forwardX, float forwardY, float forwardZ,
                    int viewportWidth, int viewportHeight, int hiZWidth, int hiZHeight,
                    float thresholdPx, float maskRadius, float maxDistance, int cpuSelectedCount,
                    boolean disableHiZ) {
        if (this.closed) return;
        FrontendCommandEncoder frontend = (FrontendCommandEncoder) RenderSystem.getDevice().createCommandEncoder();
        VulkanCommandEncoder encoder = (VulkanCommandEncoder) frontend.backend();
        VkCommandBuffer cmd = encoder.allocateAndBeginTransientCommandBuffer();
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkMemoryBarrier.Buffer barrier = VkMemoryBarrier.calloc(1, stack);
            barrier.get(0).sType$Default()
                    .srcAccessMask(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT).dstAccessMask(VK_ACCESS_SHADER_READ_BIT);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, barrier, null, null);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, this.pipeline);
            LongBuffer set = stack.mallocLong(1).put(0, this.descriptorSet);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, this.pipelineLayout, 0, set, null);
            ByteBuffer params = stack.malloc(128).order(java.nio.ByteOrder.nativeOrder());
            for (float value : mvp) params.putFloat(value);
            params.putFloat(camX).putFloat(camY).putFloat(camZ).putFloat(forwardX);
            params.putFloat(forwardX).putFloat(forwardY).putFloat(forwardZ).putFloat(thresholdPx);
            params.putFloat(viewportWidth).putFloat(viewportHeight).putFloat(hiZWidth).putFloat(hiZHeight);
            params.putFloat(maskRadius).putFloat(maxDistance).putFloat(disableHiZ ? 1.0f : 0.0f).putFloat(0.0f);
            params.flip();
            vkCmdPushConstants(cmd, this.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, params);
            vkCmdDispatch(cmd, Math.max(1, (this.nodeCount + 63) / 64), 1, 1);
            //The indirect commands are consumed by a later command buffer in this frame's
            //submission, so make the compute shader writes available to indirect draw fetches.
            VkMemoryBarrier.Buffer indirectBarrier = VkMemoryBarrier.calloc(1, stack);
            indirectBarrier.get(0).sType$Default()
                    .srcAccessMask(VK_ACCESS_SHADER_WRITE_BIT).dstAccessMask(VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, indirectBarrier, null, null);
        }
        check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer traversal");
        encoder.execute(cmd);
        RenderSystem.queueFencedTask(() -> {
            try {
                Vma.vmaInvalidateAllocation(this.vma, this.outputAllocation, 0, this.outputBytes);
                int count = MemoryUtil.memGetInt(this.outputMapped);
                int written = Math.min(count, this.maxOutput);
                long[] keys = new long[written];
                for (int i = 0; i < written; i++) {
                    int nodeIndex = MemoryUtil.memGetInt(this.outputMapped + 4L + (long) i * 4L);
                    keys[i] = nodeIndex >= 0 && nodeIndex < this.nodeKeys.length ? this.nodeKeys[nodeIndex] : -1L;
                }
                this.selectedKeys = keys;
                Logger.info("Voxy native GPU traversal debug: nodes=" + this.nodeCount + " selected=" + count
                        + " (written=" + written + ", cpuSelected=" + cpuSelectedCount + ")");
            } catch (Throwable t) {
                Logger.error("Voxy native GPU traversal readback failed", t);
            }
        });
    }

    /** Latest selected node keys from the async readback, or null before the first readback. */
    public long[] getSelectedKeys() {
        return this.selectedKeys;
    }

    public int getNodeCount() {
        return this.nodeCount;
    }

    public GpuBufferSlice getIndirectSlice(int region) {
        long regionBytes = (long) this.nodeCount * 20L;
        return new GpuBufferSlice(this.commandGpuBuffer, (long) region * regionBytes, regionBytes);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        if (this.nodeMapped != 0L) Vma.vmaUnmapMemory(this.vma, this.nodeAllocation);
        if (this.nodeBuffer != 0L) Vma.vmaDestroyBuffer(this.vma, this.nodeBuffer, this.nodeAllocation);
        if (this.outputMapped != 0L) Vma.vmaUnmapMemory(this.vma, this.outputAllocation);
        if (this.outputBuffer != 0L) Vma.vmaDestroyBuffer(this.vma, this.outputBuffer, this.outputAllocation);
        if (this.commandMapped != 0L) Vma.vmaUnmapMemory(this.vma, this.commandAllocation);
        if (this.commandBuffer != 0L) Vma.vmaDestroyBuffer(this.vma, this.commandBuffer, this.commandAllocation);
        if (this.descriptorPool != 0L) vkDestroyDescriptorPool(this.device.vkDevice(), this.descriptorPool, null);
        if (this.descriptorSetLayout != 0L) vkDestroyDescriptorSetLayout(this.device.vkDevice(), this.descriptorSetLayout, null);
        if (this.pipeline != 0L) vkDestroyPipeline(this.device.vkDevice(), this.pipeline, null);
        if (this.pipelineLayout != 0L) vkDestroyPipelineLayout(this.device.vkDevice(), this.pipelineLayout, null);
    }
}
