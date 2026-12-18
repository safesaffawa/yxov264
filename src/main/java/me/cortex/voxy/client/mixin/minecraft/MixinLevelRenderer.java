package me.cortex.voxy.client.mixin.minecraft;

import me.cortex.voxy.client.VoxyClientInstance;
import me.cortex.voxy.client.config.VoxyConfig;
import me.cortex.voxy.client.core.IVoxyRenderSystemHolder;
import me.cortex.voxy.client.core.VoxyRenderSystem;
import me.cortex.voxy.client.core.util.IrisUtil;
import me.cortex.voxy.common.Logger;
import me.cortex.voxy.common.world.WorldEngine;
import me.cortex.voxy.commonImpl.VoxyCommon;
import me.cortex.voxy.commonImpl.WorldIdentifier;
import net.caffeinemc.mods.sodium.client.util.FogParameters;
import net.caffeinemc.mods.sodium.client.util.FogStorage;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.world.level.Level;
import org.jetbrains.annotations.Nullable;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.Objects;

@Mixin(LevelRenderer.class)
public abstract class MixinLevelRenderer implements IVoxyRenderSystemHolder {
    @Unique @Nullable private WorldIdentifier identifier;
    @Unique private @Nullable VoxyRenderSystem renderer;
    @Shadow @Final private GameRenderer gameRenderer;

    @Override
    public VoxyRenderSystem voxy$getRenderSystem() {
        return this.renderer;
    }

    @Inject(method = "close", at = @At("HEAD"))
    private void voxy$injectClose(CallbackInfo ci) {
        this.voxy$shutdownRenderer();
    }

    @Inject(method = "render", at = @At("HEAD"))
    private void voxy$nativePreFrame(CallbackInfo ci) {
        if (this.renderer != null) {
            this.renderer.tickNativeBackend();
            //Sodium's fog parameters for this frame are already populated by FogRenderer.setupFog,
            //which runs before LevelRenderer.render. Use them so the offscreen pass does not lag
            //the vanilla fog by one frame.
            FogParameters fog = this.gameRenderer instanceof FogStorage storage ? storage.sodium$getFogParameters() : null;
            this.renderer.renderNativeOffscreen(fog);
        }
    }

    @Unique private static final java.util.concurrent.atomic.AtomicInteger VOXY_CAPTURE_COUNTER = new java.util.concurrent.atomic.AtomicInteger();

    @Inject(method = "render", at = @At("RETURN"))
    private void voxy$nativeAutoCapture(CallbackInfo ci) {
        if (!Boolean.getBoolean("voxy.nativeVulkan.autoScreenshot")) return;
        boolean allowVanillaCapture = Boolean.getBoolean("voxy.nativeVulkan.allowVanillaCapture");
        if (this.renderer == null && !allowVanillaCapture) return;
        if (this.renderer != null && !this.renderer.isNativeVulkanBackend() && !Boolean.getBoolean("voxy.nativeVulkan.allowOpenGLCapture")) return;
        int frame = VOXY_CAPTURE_COUNTER.incrementAndGet();
        int targetFrame = Integer.getInteger("voxy.nativeVulkan.captureFrame", 240);
        if (frame != targetFrame) return;
        var mc = net.minecraft.client.Minecraft.getInstance();
        {
            var player = mc.player;
            if (player != null) {
                Logger.info("Voxy capture pose: pos=[" + player.getX() + "," + player.getY() + "," + player.getZ()
                        + "] yaw=" + player.getYRot() + " pitch=" + player.getXRot());
            }
            var debug = new java.util.ArrayList<String>();
            if (this.renderer != null) this.renderer.addDebugInfo(debug);
            Logger.info("Voxy capture stats: " + String.join(" | ", debug));
        }
        var temp = mc.gameRenderer.mainRenderTarget();
        int width = temp.width;
        int height = temp.height;
        var buffer = com.mojang.blaze3d.systems.RenderSystem.getDevice().createBuffer(() -> "Voxy native capture", 9, (long) width * height * temp.getColorTexture().getFormat().blockSize());
        com.mojang.blaze3d.systems.RenderSystem.getDevice().createCommandEncoder().copyTextureToBuffer(temp.getColorTexture(), buffer, 0L, 0);
        com.mojang.blaze3d.systems.RenderSystem.queueFencedTask(() -> {
            try (var read = buffer.map(true, false)) {
                var data = read.data();
                var img = new java.awt.image.BufferedImage(width, height, java.awt.image.BufferedImage.TYPE_INT_RGB);
                for (int y = 0; y < height; y++) {
                    int srcRow = y * width;
                    int dstY = height - 1 - y;
                    for (int x = 0; x < width; x++) {
                        int v = data.getInt((srcRow + x) * 4);
                        int argb = (v & 0xFF) << 16 | ((v >>> 8) & 0xFF) << 8 | ((v >>> 16) & 0xFF);
                        img.setRGB(x, dstY, argb);
                    }
                }
                String file = System.getProperty("voxy.nativeVulkan.captureOut", "D:\\voxyfor263\\native-capture.png");
                javax.imageio.ImageIO.write(img, "png", new java.io.File(file));
                me.cortex.voxy.common.Logger.info("Voxy auto capture saved " + file);
            } catch (Throwable t) {
                me.cortex.voxy.common.Logger.error("Voxy auto capture failed", t);
            } finally {
                buffer.close();
            }
        });
    }

    @Override
    public void voxy$shutdownRenderer() {
        if (this.renderer != null) {
            this.renderer.shutdown();
            this.renderer = null;
        }
    }

    /*
    @Override
    public void voxy$reloadRenderer() {
        this.voxy$shutdownRenderer();
        this.voxy$createRenderer();
    }*/

    @Override
    public void voxy$setWorld(Level level) {
        WorldIdentifier identifier = level==null?null:WorldIdentifier.of(level);
        if (Objects.equals(this.identifier, identifier)) return;
        this.voxy$shutdownRenderer();
        this.identifier = identifier;
    }

    @Override
    public void voxy$createRenderer() {
        if (this.renderer != null) throw new IllegalStateException("Cannot have multiple renderers");
        if (!VoxyConfig.CONFIG.enabled) {
            Logger.info("Not creating renderer due to disabled");
            return;
        }
        if (!VoxyConfig.CONFIG.isRenderingEnabled()) {
            Logger.info("Not creating renderer due to disabled rendering");
            return;
        }
        if (this.identifier == null) {
            Logger.info("Not creating renderer due to null identifier");
            return;
        }
        var instance = (VoxyClientInstance)VoxyCommon.getInstance();
        if (instance == null) {
            //This is now legal (e.g. when the instance is disabled)
            Logger.info("Not creating renderer due to null instance");
            return;
        }
        WorldEngine world = this.identifier.getOrCreateEngine(true);
        if (world == null) {
            Logger.warn("Not creating renderer due to null engine");
            return;
        }
        this.voxy$createEngineDirect(world);
    }

    @Unique
    private void voxy$createEngineDirect(WorldEngine world) {
        var instance = world.instanceIn;
        if (instance == null) throw new IllegalStateException();//in theory this could be null if is like in a test suit or something
        try {
            this.renderer = new VoxyRenderSystem(world, instance.getServiceManager());
        } catch (RuntimeException e) {
            if (IrisUtil.irisShaderPackEnabled()) {
                IrisUtil.disableIrisShaders();
            } else {
                throw e;
            }
        }
        instance.updateDedicatedThreads();
    }
}
