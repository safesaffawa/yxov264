package me.cortex.voxy.client.core.gl;

import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.backend.opengl.GlDevice;
import com.mojang.renderpearl.backend.opengl.GlStateManager;
import com.mojang.renderpearl.frontend.FrontendGpuDevice;

public final class GlState {
    private GlState() {
    }

    public static GlStateManager get() {
        if (RenderSystem.getDevice() instanceof FrontendGpuDevice frontend && frontend.backend instanceof GlDevice glDevice) {
            return glDevice.stateManager();
        }
        throw new IllegalStateException("Voxy's OpenGL renderer requires the OpenGL backend");
    }
}
