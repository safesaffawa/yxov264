package me.cortex.voxy.client.core;

import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuBuffer;

/**
 * Exposes a raw VkBuffer (owned by the caller, usually allocated through VMA for compute
 * storage use) to RenderPearl's Vulkan render pass as a GpuBuffer. RenderPearl's backend only
 * needs vkBuffer() for indirect draws and uniform texel buffers; mapping is intentionally not
 * supported here.
 */
public final class RawVulkanGpuBuffer extends VulkanGpuBuffer {
    private boolean closed;

    public RawVulkanGpuBuffer(long vkBuffer, int usage, long size) {
        super(vkBuffer, usage, size);
    }

    @Override
    public boolean isClosed() {
        return this.closed;
    }

    @Override
    public void close() {
        //Ownership stays with the VMA allocation managed by the producer.
        this.closed = true;
    }

    @Override
    public void destroy() {
        this.closed = true;
    }

    @Override
    public GpuBufferSlice.MappedView map(long offset, long length, boolean read, boolean write) {
        throw new UnsupportedOperationException("RawVulkanGpuBuffer is not CPU-mappable through RenderPearl");
    }
}
