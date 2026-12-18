package me.cortex.voxy.client.mixin.minecraft;

import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import me.cortex.voxy.client.core.NativeLevelProjection;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.ProjectionMatrixBuffer;
import org.joml.Matrix4f;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

@Mixin(GameRenderer.class)
public abstract class MixinGameRenderer {
    @Redirect(
            method = "renderLevel",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/ProjectionMatrixBuffer;getBuffer(Lorg/joml/Matrix4f;)Lcom/mojang/renderpearl/api/buffers/GpuBufferSlice;"
            )
    )
    private GpuBufferSlice voxy$captureLevelProjection(ProjectionMatrixBuffer buffer, Matrix4f projectionMatrix) {
        NativeLevelProjection.set(projectionMatrix);
        return buffer.getBuffer(projectionMatrix);
    }
}
