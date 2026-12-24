package me.cortex.voxy.client.core.rendering.util;

import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.opengl.GlTextureView;
import me.cortex.voxy.client.core.gl.GlFramebuffer;
import me.cortex.voxy.client.core.gl.GlTexture;
import org.lwjgl.system.MemoryStack;

import static org.lwjgl.opengl.ARBDirectStateAccess.nglClearNamedFramebufferfv;
import static org.lwjgl.opengl.ARBDirectStateAccess.nglClearNamedFramebufferiv;
import static org.lwjgl.opengl.GL11C.GL_DEPTH;
import static org.lwjgl.opengl.GL11C.GL_TEXTURE_2D;
import static org.lwjgl.opengl.GL14.GL_DEPTH_COMPONENT24;
import static org.lwjgl.opengl.GL30C.*;
import static org.lwjgl.opengl.GL43C.glCopyImageSubData;

public class DepthFramebuffer {
    private final int depthType;
    private GlTexture depthBuffer;
    private GpuTexture irisMirrorTexture;
    private GpuTextureView irisMirrorView;
    public final GlFramebuffer framebuffer = new GlFramebuffer();

    public DepthFramebuffer() {
        this(GL_DEPTH_COMPONENT24);
    }

    public DepthFramebuffer(int depthType) {
        this.depthType = depthType;
    }

    public boolean resize(int width, int height) {
        return this.resize(width, height, true);
    }

    public boolean resize(int width, int height, boolean verify) {
        if (this.depthBuffer == null || this.depthBuffer.getWidth() != width || this.depthBuffer.getHeight() != height) {
            if (this.depthBuffer != null) {
                this.depthBuffer.free();
            }
            this.freeIrisMirror();
            this.depthBuffer = new GlTexture().store(this.depthType, 1, width, height);
            //glTextureParameteri(this.depthBuffer.id, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            //glTextureParameteri(this.depthBuffer.id, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            this.framebuffer.bind(this.getDepthAttachmentType(), this.depthBuffer);
            if (verify) {
                this.framebuffer.verify();
            }
            return true;
        }
        return false;
    }

    public int getDepthAttachmentType() {
        return this.depthType == GL_DEPTH24_STENCIL8?GL_DEPTH_STENCIL_ATTACHMENT: GL_DEPTH_ATTACHMENT;
    }

    public void clear(float depth) {
        try (var stack = MemoryStack.stackPush()) {
            nglClearNamedFramebufferfv(this.framebuffer.id, GL_DEPTH, 0, stack.nfloat(depth));
        }
    }

    public void clearStencil(int to) {
        try (var stack = MemoryStack.stackPush()) {
            nglClearNamedFramebufferiv(this.framebuffer.id, GL_STENCIL, 0, stack.nint(to));
        }
    }

    public GlTexture getDepthTex() {
        return this.depthBuffer;
    }

    public void bind() {
        glBindFramebuffer(GL_FRAMEBUFFER, this.framebuffer.id);
    }

    public int getFormat() {
        return this.depthType;
    }

    public void free() {
        this.framebuffer.free();
        this.freeIrisMirror();
        if (this.depthBuffer != null) {
            this.depthBuffer.free();
        }
    }

    private void freeIrisMirror() {
        if (this.irisMirrorView != null) {
            try { this.irisMirrorView.close(); } catch (Throwable ignored) {}
            this.irisMirrorView = null;
        }
        if (this.irisMirrorTexture != null) {
            try { this.irisMirrorTexture.close(); } catch (Throwable ignored) {}
            this.irisMirrorTexture = null;
        }
    }

    private void ensureIrisMirror() {
        if (this.irisMirrorView != null) return;
        if (this.depthBuffer == null) throw new IllegalStateException("Depth framebuffer is not allocated");

        GpuFormat format = switch (this.depthType) {
            case GL_DEPTH24_STENCIL8 -> GpuFormat.D24_UNORM_S8_UINT;
            case GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT32 -> GpuFormat.D32_FLOAT;
            case GL_DEPTH32F_STENCIL8 -> GpuFormat.D32_FLOAT_S8_UINT;
            default -> throw new IllegalStateException("Unsupported depth format for Iris mirror: " + this.depthType);
        };
        var device = RenderSystem.getDevice();
        this.irisMirrorTexture = device.createTexture(() -> "Voxy iris depth mirror",
                GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_COPY_DST,
                format, this.depthBuffer.getWidth(), this.depthBuffer.getHeight(), 1, 1);
        this.irisMirrorView = device.createTextureView(this.irisMirrorTexture);
    }

    public GpuTextureView getIrisView() {
        if (this.depthBuffer == null) return null;
        this.ensureIrisMirror();
        if (!(this.irisMirrorView instanceof GlTextureView mirrorView)) {
            throw new IllegalStateException("Voxy iris mirror is not an OpenGL texture view");
        }
        glCopyImageSubData(this.depthBuffer.id, GL_TEXTURE_2D, 0, 0, 0, 0,
                mirrorView.glId(), GL_TEXTURE_2D, 0, 0, 0, 0,
                this.depthBuffer.getWidth(), this.depthBuffer.getHeight(), 1);
        return this.irisMirrorView;
    }
}
