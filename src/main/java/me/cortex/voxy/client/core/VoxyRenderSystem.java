package me.cortex.voxy.client.core;

import com.mojang.renderpearl.backend.opengl.GlConst;
import com.mojang.renderpearl.backend.opengl.GlStateManager;
import me.cortex.voxy.client.TimingStatistics;
import me.cortex.voxy.client.VoxyClient;
import me.cortex.voxy.client.config.VoxyConfig;
import me.cortex.voxy.client.core.gl.GlBuffer;
import me.cortex.voxy.client.core.gl.GlState;
import me.cortex.voxy.client.core.gl.GlTexture;
import me.cortex.voxy.client.core.model.ModelBakerySubsystem;
import me.cortex.voxy.client.core.rendering.RenderDistanceTracker;
import me.cortex.voxy.client.core.rendering.Viewport;
import me.cortex.voxy.client.core.rendering.ViewportSelector;
import me.cortex.voxy.client.core.rendering.bounding.BoundRenderer;
import me.cortex.voxy.client.core.rendering.bounding.ColumnStreamedBoundStore;
import me.cortex.voxy.client.core.rendering.bounding.StreamedBoundStore;
import me.cortex.voxy.client.core.rendering.building.RenderGenerationService;
import me.cortex.voxy.client.core.rendering.hierachical.AsyncNodeManager;
import me.cortex.voxy.client.core.rendering.hierachical.HierarchicalOcclusionTraverser;
import me.cortex.voxy.client.core.rendering.hierachical.NodeCleaner;
import me.cortex.voxy.client.core.rendering.section.IUsesMeshlets;
import me.cortex.voxy.client.core.rendering.section.backend.AbstractSectionRenderer;
import me.cortex.voxy.client.core.rendering.section.backend.mdic.MDICSectionRenderer;
import me.cortex.voxy.client.core.rendering.section.geometry.BasicSectionGeometryData;
import me.cortex.voxy.client.core.rendering.section.geometry.IGeometryData;
import me.cortex.voxy.client.core.rendering.util.DownloadStream;
import me.cortex.voxy.client.core.rendering.util.PrintfDebugUtil;
import me.cortex.voxy.client.core.rendering.util.UploadStream;
import me.cortex.voxy.client.core.util.GPUTiming;
import me.cortex.voxy.client.core.util.IrisUtil;
import me.cortex.voxy.common.Logger;
import me.cortex.voxy.common.thread.ServiceManager;
import me.cortex.voxy.common.util.GlobalCleaner;
import me.cortex.voxy.common.world.WorldEngine;
import me.cortex.voxy.commonImpl.VoxyCommon;
import net.caffeinemc.mods.sodium.client.util.FogParameters;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.Component;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix4f;
import org.joml.Matrix4fc;
import org.lwjgl.opengl.GL11;

import java.lang.ref.Cleaner;
import java.util.Arrays;
import java.util.List;

import static org.lwjgl.opengl.ARBDirectStateAccess.glGetTextureLevelParameteri;
import static org.lwjgl.opengl.GL11.glGetIntegerv;
import static org.lwjgl.opengl.GL11C.*;
import static org.lwjgl.opengl.GL30C.*;
import static org.lwjgl.opengl.GL33.glBindSampler;
import static org.lwjgl.opengl.GL43.GL_SHADER_STORAGE_BUFFER;
import static org.lwjgl.opengl.GL43C.GL_SHADER_STORAGE_BUFFER_BINDING;

public class VoxyRenderSystem {
    private final WorldEngine worldIn;

    private final @Nullable ModelBakerySubsystem modelService;
    private final @Nullable RenderGenerationService renderGen;
    private final @Nullable IGeometryData geometryData;
    private final @Nullable AsyncNodeManager nodeManager;
    private final @Nullable NodeCleaner nodeCleaner;
    private final @Nullable HierarchicalOcclusionTraverser traversal;

    private final @Nullable Cleaner.Cleanable geoRef;


    private final @Nullable RenderDistanceTracker renderDistanceTracker;
    private final @Nullable BoundRenderer boundOutlineRenderer;
    public final @Nullable StreamedBoundStore visbleSectionStream;
    private @Nullable ColumnStreamedBoundStore columnStreamedBoundStore;//Only used when FREX is enabled

    private final @Nullable ViewportSelector<?> viewportSelector;

    private final @Nullable AbstractRenderPipeline pipeline;
    private final RenderProperties properties;
    private final @Nullable TexturedNativeVoxyRenderer nativeRenderer;

    private static AbstractSectionRenderer.Factory<?,? extends IGeometryData> getRenderBackendFactory() {
        //TODO: need todo a thing where selects optimal section render based on if supports the pipeline and geometry data type
        return MDICSectionRenderer.FACTORY;
    }

    public VoxyRenderSystem(WorldEngine world, ServiceManager sm) {
        //Keep the world loaded, NOTE: this is done FIRST, to keep and ensure that even if the rest of loading takes more
        // than timeout, we keep the world acquired
        world.acquireRef();
        Logger.info("Creating Voxy render system");
        if (Boolean.getBoolean("voxy.debug.renderStatistics")) {
            me.cortex.voxy.client.RenderStatistics.enabled = true;
        }

        System.gc();

        if (Minecraft.getInstance().options.renderDistance().get()<3) {
            String msg = "Voxy: Having a vanilla render distance of 2 can cause rare culling near the edge of your screen issues, please use 3 or more";
            Logger.warn(msg);
            Minecraft.getInstance().gui.chatListener().handleSystemMessage(Component.literal(msg), false);
        }

        this.worldIn = world;
        this.properties = RenderProperties.getRenderProperties();
        String backendName = com.mojang.blaze3d.systems.RenderSystem.getDevice().getDeviceInfo().backendName();
        if (backendName.equalsIgnoreCase("Vulkan")) {
            ModelBakerySubsystem nativeModels = null;
            RenderGenerationService nativeGen = null;
            try {
                nativeModels = new ModelBakerySubsystem(world.getMapper(), true);
                nativeGen = new RenderGenerationService(world, nativeModels, sm, false);
                this.modelService = nativeModels;
                this.renderGen = nativeGen;
                this.geometryData = null;
                this.nodeManager = null;
                this.nodeCleaner = null;
                this.traversal = null;
                this.geoRef = null;
                this.renderDistanceTracker = null;
                this.boundOutlineRenderer = null;
                this.visbleSectionStream = null;
                this.viewportSelector = null;
                this.pipeline = null;
                TexturedNativeVoxyRenderer nativeVk = new TexturedNativeVoxyRenderer(world, nativeModels, nativeGen);
                this.nativeRenderer = nativeVk;
                nativeGen.setResultConsumer(nativeVk::acceptBuiltSection);
                Arrays.stream(world.getMapper().getBiomeEntries()).forEach(nativeModels::addBiome);
                world.getMapper().setBiomeCallback(nativeModels::addBiome);
                voxy$captureNativeBlockAtlas(nativeModels);
            } catch (RuntimeException e) {
                try { if (nativeGen != null) nativeGen.shutdown(); } catch (Throwable ignored) {}
                try { if (nativeModels != null) nativeModels.shutdown(); } catch (Throwable ignored) {}
                world.releaseRef();
                throw e;
            }
            return;
        }
        this.nativeRenderer = null;

        //Fking HATE EVERYTHING AAAAAAAAAAAAAAAA
        int[] oldBufferBindings = new int[10];
        for (int i = 0; i < oldBufferBindings.length; i++) {
            oldBufferBindings[i] = glGetIntegeri(GL_SHADER_STORAGE_BUFFER_BINDING, i);
        }

        try {
            //wait for opengl to be finished, this should hopefully ensure all memory allocations are free
            glFinish();
            glFinish();

            this.visbleSectionStream = new StreamedBoundStore();
            var backendFactory = getRenderBackendFactory();
            {
                this.modelService = new ModelBakerySubsystem(world.getMapper());
                this.renderGen = new RenderGenerationService(world, this.modelService, sm, IUsesMeshlets.class.isAssignableFrom(backendFactory.clz()));


                this.geometryData = new BasicSectionGeometryData(1<<20, RenderResourceReuse.getOrCreateGeometryBuffer());

                if (((BasicSectionGeometryData)this.geometryData).isExternalGeometryBuffer) {
                    var buffer = ((BasicSectionGeometryData)this.geometryData).getGeometryBuffer();
                    this.geoRef = GlobalCleaner.CLEANER.register(this.geometryData,() -> RenderResourceReuse.giveBackGeometryBuffer(buffer));
                } else {
                    this.geoRef = null;
                }

                this.nodeManager = new AsyncNodeManager(1 << 21, this.geometryData, this.renderGen);
                this.nodeCleaner = new NodeCleaner(this.nodeManager);
                this.traversal = new HierarchicalOcclusionTraverser(this.nodeManager, this.nodeCleaner, this.renderGen);

                world.setDirtyCallback(this.nodeManager::worldEvent);

                Arrays.stream(world.getMapper().getBiomeEntries()).forEach(this.modelService::addBiome);
                world.getMapper().setBiomeCallback(this.modelService::addBiome);

                this.nodeManager.start();
            }

            this.pipeline = RenderPipelineFactory.createPipeline(this.properties, this.nodeManager, this.nodeCleaner, this.traversal, this::frexStillHasWork);
            this.pipeline.setupExtraModelBakeryData(this.modelService);//Configure the model service

            //Late stage traversal compile for shaders with taa
            this.traversal.lateStageCompile(this.pipeline);


            var sectionRenderer = backendFactory.create(this.pipeline, this.modelService.getStore(), this.geometryData);
            this.pipeline.setSectionRenderer(sectionRenderer);
            this.viewportSelector = new ViewportSelector<>(sectionRenderer::createViewport);

            {
                int minSec = Minecraft.getInstance().level.getMinSectionY() >> 5;
                int maxSec = (Minecraft.getInstance().level.getMaxSectionY() - 1) >> 5;

                //Do some very cheeky stuff for MiB
                if (VoxyCommon.IS_MINE_IN_ABYSS) {//TODO: make this somehow configurable
                    minSec = -8;
                    maxSec = 7;
                }

                this.renderDistanceTracker = new RenderDistanceTracker(40,
                        minSec,
                        maxSec,
                        this.nodeManager::addTopLevel,
                        this.nodeManager::removeTopLevel);

                this.setRenderDistance(VoxyConfig.CONFIG.sectionRenderDistance);
            }

            this.boundOutlineRenderer = new BoundRenderer(this.pipeline);

            Logger.info("Voxy render system created with " + this.geometryData.getMaxCapacity() + " geometry capacity, using pipeline '" + this.pipeline.getClass().getSimpleName() + "' with renderer '" + sectionRenderer.getClass().getSimpleName() + "'");
        } catch (RuntimeException e) {
            world.releaseRef();//If something goes wrong, we must release the world first
            throw e;
        }

        for (int i = 0; i < oldBufferBindings.length; i++) {
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, oldBufferBindings[i]);
        }

        var glState = GlState.get();
        for (int i = 0; i < 12; i++) {
            glState._activeTexture(GlConst.GL_TEXTURE0+i);
            glState._bindTexture(0);
            glBindSampler(i, 0);
        }
    }


    private static void voxy$captureNativeBlockAtlas(ModelBakerySubsystem modelService) {
        try {
            var device = com.mojang.blaze3d.systems.RenderSystem.getDevice();
            var atlas = Minecraft.getInstance().getTextureManager()
                    .getTexture(net.minecraft.resources.Identifier.fromNamespaceAndPath("minecraft", "textures/atlas/blocks.png"))
                    .textureView().texture();
            if (atlas.getFormat() != com.mojang.renderpearl.api.GpuFormat.RGBA8_UNORM) {
                throw new IllegalStateException("Block atlas is not RGBA8: " + atlas.getFormat());
            }
            int width = atlas.getWidth(0);
            int height = atlas.getHeight(0);
            com.mojang.renderpearl.api.buffers.GpuBuffer buffer = device.createBuffer(() -> "Voxy native block atlas readback",
                    com.mojang.renderpearl.api.buffers.GpuBuffer.USAGE_MAP_READ | com.mojang.renderpearl.api.buffers.GpuBuffer.USAGE_COPY_DST,
                    (long) width * height * 4L);
            device.createCommandEncoder().copyTextureToBuffer(atlas, buffer, 0L, 0);
            com.mojang.blaze3d.systems.RenderSystem.queueFencedTask(() -> {
                try (var view = buffer.map(true, false)) {
                    var data = view.data();
                    int[] pixels = new int[width * height];
                    for (int i = 0; i < pixels.length; i++) pixels[i] = data.getInt(i * 4);
                    modelService.setNativeAtlasPixels(pixels, width, height);
                    Logger.info("Voxy native Vulkan read block atlas pixels " + width + "x" + height);
                } catch (Throwable t) {
                    Logger.error("Voxy native Vulkan block atlas readback failed", t);
                } finally {
                    buffer.close();
                }
            });
        } catch (Throwable t) {
            Logger.error("Voxy native Vulkan could not schedule block atlas readback", t);
        }
    }

    private static final java.util.concurrent.atomic.AtomicInteger VOXY_PROJECTION_LOGGED = new java.util.concurrent.atomic.AtomicInteger();
    private static final java.util.concurrent.atomic.AtomicBoolean VOXY_DEPTH_WARNING = new java.util.concurrent.atomic.AtomicBoolean();
    private static int DEBUG_FPS_COUNTER;

    public boolean isNativeVulkanBackend() {
        return this.nativeRenderer != null;
    }

    public void tickNativeBackend() {
        if (this.nativeRenderer != null) {
            this.nativeRenderer.tick();
        }
    }

    private FogParameters offscreenFogParameters;
    private int fogCompareCounter;

    public void renderNativeOffscreen(FogParameters currentFog) {
        if (this.nativeRenderer == null || !TexturedNativeVoxyRenderer.offscreenEnabled()) return;
        var mc = Minecraft.getInstance();
        var cameraState = mc.gameRenderer.gameRenderState().levelRenderState.cameraRenderState;
        if (!cameraState.initialized) return;
        var baseProjection = NativeLevelProjection.get(cameraState.projectionMatrix);
        float far = 3000 * 16;
        float near = getVanillaRenderDistance() <= 32.0f ? 8f : 16f;
        near = VoxyClient.disableSodiumChunkRender() ? 0.1f : near;
        var voxyProjection = computeProjectionMat(this.properties, baseProjection, near, far);
        Matrix4f mvp = new Matrix4f(voxyProjection).mul(cameraState.viewRotationMatrix);
        float forwardX = -cameraState.viewRotationMatrix.m02();
        float forwardY = -cameraState.viewRotationMatrix.m12();
        float forwardZ = -cameraState.viewRotationMatrix.m22();
        if (Boolean.getBoolean("voxy.nativeVulkan.debugYawSweep")) {
            //Debug-only synthetic yaw sweep for validating frame-to-frame Hi-Z/command stability.
            //It rotates only Voxy's view (both CPU and GPU paths use the same modified matrices).
            //Drive the debug sweep from the renderer's frame counter so CPU and GPU
            //comparison runs use the same synthetic view at the same capture frame.
            long sweepCounter = this.nativeRenderer.getDebugRenderCalls();
            int yawStep = (int) ((sweepCounter / 60L) % 360L);
            if (yawStep != 0) {
                Matrix4f rotation = new Matrix4f().rotateY((float) Math.toRadians(yawStep));
                Matrix4f rotatedView = new Matrix4f(rotation).mul(cameraState.viewRotationMatrix);
                mvp = new Matrix4f(voxyProjection).mul(rotatedView);
                forwardX = -rotatedView.m02();
                forwardY = -rotatedView.m12();
                forwardZ = -rotatedView.m22();
            }
        }
        double cameraX = cameraState.pos.x, cameraY = cameraState.pos.y, cameraZ = cameraState.pos.z;
        if (VoxyCommon.IS_MINE_IN_ABYSS) {
            int sector = (((int) Math.floor(cameraX) >> 4) + 512) >> 10;
            cameraX -= sector << 14;
            cameraY += (16 + (256 - 32 - sector * 30)) * 16;
        }
        var target = mc.gameRenderer.mainRenderTarget();
        this.offscreenFogParameters = currentFog != null ? currentFog : this.nativeRenderer.getLastFogParameters();
        this.nativeRenderer.renderOffscreen(mvp, cameraX, cameraY, cameraZ, this.offscreenFogParameters,
                baseProjection.m22(), baseProjection.m32(), forwardX, forwardY, forwardZ,
                target.width, target.height, voxyProjection.m11());
        if (Boolean.getBoolean("voxy.nativeVulkan.debugFps") && (++DEBUG_FPS_COUNTER % 600 == 0)) {
            int yawStep = Boolean.getBoolean("voxy.nativeVulkan.debugYawSweep")
                    ? (int) ((this.nativeRenderer.getDebugRenderCalls() / 60L) % 360L) : -1;
            Logger.info("Voxy debug FPS: " + Minecraft.getInstance().getFps()
                    + ", gpuIndirect=" + Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.gpuIndirect", "true"))
                    + ", yawStep=" + yawStep + ", renderCalls=" + this.nativeRenderer.getDebugRenderCalls());
        }
    }

    public void renderNative(net.caffeinemc.mods.sodium.client.render.chunk.ChunkRenderMatrices matrices, FogParameters fogParameters, net.caffeinemc.mods.sodium.client.render.viewport.CameraTransform camera, com.mojang.renderpearl.api.commands.RenderPass pass) {
        if (this.nativeRenderer == null) return;
        if (TexturedNativeVoxyRenderer.offscreenEnabled()) {
            if (Boolean.getBoolean("voxy.nativeVulkan.debugFog")) {
                int compareFrame = ++this.fogCompareCounter;
                if (compareFrame == 1 || compareFrame == 10 || compareFrame == 100
                        || compareFrame == 500 || compareFrame == 1000) {
                    Logger.info("Voxy fog compare #" + compareFrame + ": current=" + this.offscreenFogParameters
                            + " cutout=" + fogParameters
                            + " equal=" + java.util.Objects.equals(this.offscreenFogParameters, fogParameters));
                }
            }
            this.nativeRenderer.renderComposite(pass, matrices.projection().m22(), matrices.projection().m32(), fogParameters);
            return;
        }
        float far = 3000 * 16;
        float near = getVanillaRenderDistance() <= 32.0f ? 8f : 16f;
        near = VoxyClient.disableSodiumChunkRender() ? 0.1f : near;
        var voxyProjection = computeProjectionMat(this.properties, matrices.projection(), near, far);
        if (Boolean.getBoolean("voxy.nativeVulkan.debugProjection") && VOXY_PROJECTION_LOGGED.incrementAndGet() == 40) {
            var rawProj = Minecraft.getInstance().gameRenderer.gameRenderState().levelRenderState.cameraRenderState.projectionMatrix;
            var rawCopy = new Matrix4f(rawProj);
            Logger.info("Voxy projection dbg props=" + this.properties + " zero=" + com.mojang.blaze3d.systems.RenderSystem.getDevice().getDeviceInfo().isZZeroToOne()
                    + " raw=[m00=" + rawCopy.m00() + ",m11=" + rawCopy.m11() + ",m22=" + rawCopy.m22() + ",m23=" + rawCopy.m23() + ",m32=" + rawCopy.m32() + "]"
                    + " base=[m22=" + matrices.projection().m22() + ",m23=" + matrices.projection().m23() + ",m32=" + matrices.projection().m32() + "]"
                    + " voxy=[m00=" + voxyProjection.m00() + ",m11=" + voxyProjection.m11() + ",m22=" + voxyProjection.m22() + ",m23=" + voxyProjection.m23() + ",m32=" + voxyProjection.m32() + "]"
                    + " near=" + near + " far=" + far
                    + " baseDepth=[A=" + matrices.projection().m22() + ",B=" + matrices.projection().m32() + ",C=" + matrices.projection().m23() + "]"
                    + " fwd=[" + (-matrices.modelView().m02()) + "," + (-matrices.modelView().m12()) + "," + (-matrices.modelView().m22()) + "]");
        }
        var mvp = new Matrix4f(voxyProjection).mul(matrices.modelView());
        //Depth compatibility: Voxy renders with a much larger far plane than the shared vanilla depth
        //buffer, so its native depth values are not comparable with Sodium/vanilla depth. We extract
        //the vanilla projection's depth mapping (Vulkan is zero-to-one, reverse-Z) and the camera
        //forward axis so the fragment shader can emit depth in the same scale as the shared buffer.
        var baseProjection = matrices.projection();
        float baseProjM22 = baseProjection.m22();
        float baseProjM32 = baseProjection.m32();
        float baseProjM23 = baseProjection.m23();
        var modelView = matrices.modelView();
        float forwardX = -modelView.m02();
        float forwardY = -modelView.m12();
        float forwardZ = -modelView.m22();
        double cameraX = camera.x, cameraY = camera.y, cameraZ = camera.z;
        if (VoxyCommon.IS_MINE_IN_ABYSS) {
            int sector = (((int) Math.floor(cameraX) >> 4) + 512) >> 10;
            cameraX -= sector << 14;
            cameraY += (16 + (256 - 32 - sector * 30)) * 16;
        }
        if (Math.abs(baseProjM23 + 1.0f) > 1.0e-4f && VOXY_DEPTH_WARNING.compareAndSet(false, true)) {
            Logger.warn("Voxy native depth: unexpected base projection w coefficient C=" + baseProjM23 + " (expected -1), depth compatibility assumes C=-1");
        }
        this.nativeRenderer.render(pass, mvp, cameraX, cameraY, cameraZ, fogParameters,
                baseProjM22, baseProjM32, forwardX, forwardY, forwardZ, voxyProjection.m11());
    }

    public Viewport<?> setupViewport(Matrix4fc vanillaProjection, Matrix4fc modelView, FogParameters fogParameters, int width, int height, double cameraX, double cameraY, double cameraZ) {
        if (this.nativeRenderer != null) {
            return null;
        }
        var viewport = this.getViewport();
        if (viewport == null) {
            return null;
        }

        //Do some very cheeky stuff for MiB
        if (VoxyCommon.IS_MINE_IN_ABYSS) {
            int sector = (((int)Math.floor(cameraX)>>4)+512)>>10;
            cameraX -= sector<<14;//10+4
            cameraY += (16+(256-32-sector*30))*16;
        }

        //cameraY += 100;
        float far = 3000 * 16;
        //dont like this hacky instanceof thing and how this is wired
        //TODO: fixme
        if (this.pipeline instanceof IrisVoxyRenderPipeline ivrp) {
            if (ivrp._getData().useDynamicFarPlane) {
                far  = (VoxyConfig.CONFIG.sectionRenderDistance * 32 + 2) * ((float) Math.sqrt(3)) * 16;
            }
        }

        float near = getVanillaRenderDistance()<=32.0f?8f:16f;
        near = VoxyClient.disableSodiumChunkRender()?0.1f:near;
        var voxyProjection = computeProjectionMat(this.properties, vanillaProjection, near, far);

        /*
        int[] dims = new int[4];
        glGetIntegerv(GL_VIEWPORT, dims);

        int width = dims[2];
        int height = dims[3];
        */

        {//Apply render scaling factor
            var factor = this.pipeline.getRenderScalingFactor();
            if (factor != null) {
                width = (int) (width*factor[0]);
                height = (int) (height*factor[1]);
            }
        }
        if (width == 0 || height == 0) {
            Logger.error("Viewport width or height was zero, this is bad bad bad");
            return null;
        }

        viewport
                .setVanillaProjection(vanillaProjection)
                .setProjection(voxyProjection, near, far)
                .setModelView(new Matrix4f(modelView))
                .setCamera(cameraX, cameraY, cameraZ)
                .setScreenSize(width, height)
                .setFogParameters(fogParameters)
                .update();

        if (VoxyClient.getOcclusionDebugState()==0) {
            viewport.frameId++;
        }

        return viewport;
    }


    public void renderOpaque(Viewport<?> viewport, int sourceDepthTexture, int sourceColourTexture) {
        if (viewport == null) {
            return;
        }

        if (viewport.width <= 0 || viewport.height <= 0) {
            Logger.error("Viewport width or height was zero, this is bad bad bad, exiting frame");
            return;//Only render on valid viewport
        }

        if (sourceDepthTexture == 0) {
            throw new IllegalStateException("Source depth texture cannot be 0");
        }

        TimingStatistics.resetSamplers();

        TimingStatistics.all.start();
        GPUTiming.INSTANCE.marker();//Start marker
        TimingStatistics.main.start();

        //TODO: optimize
        int[] oldBufferBindings = new int[10];
        for (int i = 0; i < oldBufferBindings.length; i++) {
            oldBufferBindings[i] = glGetIntegeri(GL_SHADER_STORAGE_BUFFER_BINDING, i);
        }

        var glState = GlState.get();
        glState._enableDepthTest();
        glState._depthFunc(this.properties.closerEqualDepthCompare());
        glState._depthMask(true);
        glState._disablePolygonOffset();

        int oldFB = GL11.glGetInteger(GL_DRAW_FRAMEBUFFER_BINDING);

        int[] dims = new int[4];
        glGetIntegerv(GL_VIEWPORT, dims);

        //this.autoBalanceSubDivSize();


        glViewport(0, 0, viewport.width, viewport.height);

        int scrWidth  = glGetTextureLevelParameteri(sourceDepthTexture, 0, GL_TEXTURE_WIDTH);
        int scrHeight = glGetTextureLevelParameteri(sourceDepthTexture, 0, GL_TEXTURE_HEIGHT);

        this.pipeline.preSetup(viewport);

        TimingStatistics.E.start();
        if (this.visbleSectionStream != null && (!VoxyClient.disableSodiumChunkRender()) && !IrisUtil.irisShadowActive()) {
            if (VoxyClient.isFrexActive()!=(this.columnStreamedBoundStore!=null)) {
                if (this.columnStreamedBoundStore == null) {
                    this.columnStreamedBoundStore = new ColumnStreamedBoundStore();
                } else {
                    this.columnStreamedBoundStore.free();
                    this.columnStreamedBoundStore = null;
                }
            }
            //viewport.depthBoundingBuffer.framebuffer.bind(GL_COLOR_ATTACHMENT0, sourceColourTexture).verify();
            //If the bound renderer exists, it means we must be in FREX mode
            this.boundOutlineRenderer.render(viewport, this.columnStreamedBoundStore==null?this.visbleSectionStream:this.columnStreamedBoundStore);
        } else {
            viewport.depthBoundingBuffer.clear(this.properties.inverseClearDepth());
        }
        TimingStatistics.E.stop();


        GPUTiming.INSTANCE.marker();
        //The entire rendering pipeline (excluding the chunkbound thing)
        this.pipeline.runPipeline(viewport, sourceDepthTexture, sourceColourTexture, scrWidth, scrHeight);
        GPUTiming.INSTANCE.marker();


        TimingStatistics.main.stop();
        TimingStatistics.postDynamic.start();

        PrintfDebugUtil.tick();

        //As much dynamic runtime stuff here
        {
            //Tick upload stream (this is ok to do here as upload ticking is just memory management)
            UploadStream.INSTANCE.tick();

            while (this.renderDistanceTracker.setCenterAndProcess(viewport.cameraX, viewport.cameraZ) && VoxyClient.isFrexActive());//While FF is active, run until everything is processed
            TimingStatistics.H.start();
            //Done here as is allows less gl state resetup
            do { this.modelService.tick(900_000); } while (VoxyClient.isFrexActive() && !this.modelService.areQueuesEmpty());
            TimingStatistics.H.stop();
        }





        GPUTiming.INSTANCE.marker();
        TimingStatistics.postDynamic.stop();

        GPUTiming.INSTANCE.tick();

        glBindFramebuffer(GlConst.GL_FRAMEBUFFER, oldFB);
        glViewport(dims[0], dims[1], dims[2], dims[3]);

        {//Reset state manager stuffs
            glUseProgram(0);
            glState._enableDepthTest();
            glEnable(GL_DEPTH_TEST);
            glDisable(GL_STENCIL_TEST);

            glBindVertexArray(0);

            glState._activeTexture(GlConst.GL_TEXTURE1);
            for (int i = 0; i < 12; i++) {
                glState._activeTexture(GlConst.GL_TEXTURE0+i);
                glState._bindTexture(0);
                glBindSampler(i, 0);
            }

            IrisUtil.clearIrisSamplers();//Thanks iris (sigh)

            //TODO: should/needto actually restore all of these, not just clear them
            //Clear all the bindings
            for (int i = 0; i < oldBufferBindings.length; i++) {
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, oldBufferBindings[i]);
            }
            glState._blendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            glBlendEquation(GL_FUNC_ADD);
            glState._blendFuncSeparate(0,0, 0, 0);
            glBlendFunc(0, 0);
            glState._disableBlend(0);
            glDisable(GL_BLEND);
            glState._depthFunc(GL_LESS);
            glDepthFunc(GL_LESS);

            //((SodiumShader) Iris.getPipelineManager().getPipelineNullable().getSodiumPrograms().getProgram(DefaultTerrainRenderPasses.CUTOUT).getInterface()).setupState(DefaultTerrainRenderPasses.CUTOUT, fogParameters);
        }

        TimingStatistics.all.stop();

        //TimingStatistics.I.start();
        //glFlush();
        //TimingStatistics.I.stop();

        /*
        TimingStatistics.F.start();
        this.postProcessing.setup(viewport.width, viewport.height, boundFB);
        TimingStatistics.F.stop();

        this.renderer.renderFarAwayOpaque(viewport, this.chunkBoundRenderer.getDepthBoundTexture());


        TimingStatistics.F.start();
        //Compute the SSAO of the rendered terrain, TODO: fix it breaking depth or breaking _something_ am not sure what
        this.postProcessing.computeSSAO(viewport.MVP);
        TimingStatistics.F.stop();

        TimingStatistics.G.start();
        //We can render the translucent directly after as it is the furthest translucent objects
        this.renderer.renderFarAwayTranslucent(viewport, this.chunkBoundRenderer.getDepthBoundTexture());
        TimingStatistics.G.stop();


        TimingStatistics.F.start();
        this.postProcessing.renderPost(viewport, matrices.projection(), boundFB);
        TimingStatistics.F.stop();
         */
    }



    private void autoBalanceSubDivSize() {
        //only increase quality while there are very few mesh queues, this stops,
        // e.g. while flying and is rendering alot of low quality chunks
        boolean canDecreaseSize = this.renderGen.getTaskCount() < 300;
        int MIN_FPS = 55;
        int MAX_FPS = 65;
        float INCREASE_PER_SECOND = 60;
        float DECREASE_PER_SECOND = 30;
        //Auto fps targeting
        if (Minecraft.getInstance().getFps() < MIN_FPS) {
            VoxyConfig.CONFIG.subDivisionSize = Math.min(VoxyConfig.CONFIG.subDivisionSize + INCREASE_PER_SECOND / Math.max(1f, Minecraft.getInstance().getFps()), 256);
        }

        if (MAX_FPS < Minecraft.getInstance().getFps() && canDecreaseSize) {
            VoxyConfig.CONFIG.subDivisionSize = Math.max(VoxyConfig.CONFIG.subDivisionSize - DECREASE_PER_SECOND / Math.max(1f, Minecraft.getInstance().getFps()), 28);
        }
    }

    public static float getVanillaRenderDistance() {
        return Minecraft.getInstance().options.getEffectiveRenderDistance()*16;
    }

    /*
    private static float getGameFoV() {
        var client = Minecraft.getInstance();
        var gameRenderer = client.gameRenderer;
        return gameRenderer.getMainCamera().getFov();
    }

    private static Matrix4f makeProjectionMatrix(float near, float far) {
        //TODO: use the existing projection matrix use mulLocal by the inverse of the projection and then mulLocal our projection

        var projection = new Matrix4f();
        var client = Minecraft.getInstance();
        projection.setPerspective(getGameFoV() * 0.01745329238474369f,
                (float) client.getWindow().getWidth() / (float)client.getWindow().getHeight(),
                near, far);
        return projection;
    }

    //TODO: Make a reverse z buffer
    private static Matrix4f computeProjectionMat(Matrix4fc base) {
        //THis is a wild and insane problem to have
        // at short render distances the vanilla terrain doesnt end up covering the 16f near plane voxy uses
        // meaning that it explodes (due to near plane clipping).. _badly_ with the rastered culling being wrong in rare cases for the immediate
        // sections rendered after the vanilla render distance
        float nearVoxy = getRenderDistance()<=32.0f?8f:16f;
        nearVoxy = VoxyClient.disableSodiumChunkRender()?0.1f:nearVoxy;

        return base.mulLocal(
                Minecraft.getInstance().gameRenderer.getGameRenderState().levelRenderState.cameraRenderState.projectionMatrix.invert(new Matrix4f()),
                new Matrix4f()
        ).mulLocal(makeProjectionMatrix(nearVoxy, 16*3000));
    }*/

    private static Matrix4f computeProjectionMat(RenderProperties properties, Matrix4fc base, float nearPlane, float farPlane) {

        //this jank is to capture the extra crap they inject like viewbobbing
        var rawMCProj = Minecraft.getInstance().gameRenderer.gameRenderState().levelRenderState.cameraRenderState.projectionMatrix;
        var extraProjection = rawMCProj.invert(new Matrix4f()).mul(base);


        float far = farPlane;
        float near = nearPlane;

        /* jank way of just modifying the base raw
        if (true) {
            return new Matrix4f(base)
                    .m22((far + near) / (near - far))
                    .m32((far+far) * near / (near - far));
        }*/

        //Flip near and far on reverse depth
        if (properties.isReverseZ()) {
            float tmp = nearPlane;
            near = far;
            far = tmp;
        }

        return extraProjection.mulLocal(
                new Matrix4f(rawMCProj)
                .m22((properties.isZero2One()?far:(far+near)) / (near - far))
                .m32((properties.isZero2One()?far:(far+far)) * near / (near - far))
        );
    }

    private boolean frexStillHasWork() {
        if (this.nativeRenderer != null) return false;
        if (!VoxyClient.isFrexActive()) {
            return false;
        }
        //If frex is running we must tick everything to ensure correctness
        UploadStream.INSTANCE.tick();
        //Done here as is allows less gl state resetup
        this.modelService.tick(100_000_000);
        GL11.glFinish();
        return this.nodeManager.hasWork() || this.renderGen.getTaskCount()!=0 || !this.modelService.areQueuesEmpty();
    }

    public void setRenderDistance(float renderDistance) {
        if (this.renderDistanceTracker == null) return;
        this.renderDistanceTracker.setRenderDistance((int) Math.ceil(renderDistance+1));//the +1 is to cover the outer ring of chunks when rendering a circle
    }

    public Viewport<?> getViewport() {
        if (this.nativeRenderer != null || IrisUtil.irisShadowActive()) {
            return null;
        }
        return this.viewportSelector.getViewport();
    }

    public void addDebugInfo(List<String> debug) {
        if (this.nativeRenderer != null) {
            this.nativeRenderer.addDebugInfo(debug);
            return;
        }
        debug.add("Buf/Tex [#/Mb]: [" + GlBuffer.getCount() + "/" + (GlBuffer.getTotalSize()/1_000_000) + "],[" + GlTexture.getCount() + "/" + (GlTexture.getEstimatedTotalSize()/1_000_000)+"]");
        {
            this.modelService.addDebugData(debug);
            this.renderGen.addDebugData(debug);
            this.nodeManager.addDebug(debug);
            this.pipeline.addDebug(debug);
        }
        {
            TimingStatistics.update();
            debug.add("Voxy frame runtime (millis): " + TimingStatistics.dynamic.pVal() + ", " + TimingStatistics.main.pVal()+ ", " + TimingStatistics.postDynamic.pVal()+ ", " + TimingStatistics.all.pVal());
            debug.add("Extra time: " + TimingStatistics.A.pVal() + ", " + TimingStatistics.B.pVal() + ", " + TimingStatistics.C.pVal() + ", " + TimingStatistics.D.pVal());
            debug.add("Extra 2 time: " + TimingStatistics.E.pVal() + ", " + TimingStatistics.F.pVal() + ", " + TimingStatistics.G.pVal() + ", " + TimingStatistics.H.pVal() + ", " + TimingStatistics.I.pVal());
        }
        debug.add(GPUTiming.INSTANCE.getDebug());
        PrintfDebugUtil.addToOut(debug);
    }

    public void shutdown() {
        if (this.nativeRenderer != null) {
            try {
                this.worldIn.setDirtyCallback(null);
                this.worldIn.getMapper().setBiomeCallback(null);
                this.worldIn.getMapper().setStateCallback(null);
                this.nativeRenderer.close();
                if (this.renderGen != null) this.renderGen.shutdown();
                if (this.modelService != null) this.modelService.shutdown();
            } catch (Exception e) {
                Logger.error("Error shutting down native Vulkan renderer", e);
            }
            this.worldIn.releaseRef();
            Logger.info("Render shutdown completed");
            return;
        }
        Logger.info("Flushing download stream");
        DownloadStream.INSTANCE.flushWaitClear();
        Logger.info("Shutting down rendering");
        try {
            //Cleanup callbacks
            this.worldIn.setDirtyCallback(null);
            this.worldIn.getMapper().setBiomeCallback(null);
            this.worldIn.getMapper().setStateCallback(null);

            this.nodeManager.stop();

            this.modelService.shutdown();
            this.renderGen.shutdown();
            this.traversal.free();
            this.nodeCleaner.free();
            this.geometryData.free();
            if (this.geoRef != null) {
                this.geoRef.clean();
            }

            this.boundOutlineRenderer.free();
            if (this.visbleSectionStream != null) {
                this.visbleSectionStream.free();
            }
            if (this.columnStreamedBoundStore != null) {
                this.columnStreamedBoundStore.free();
                this.columnStreamedBoundStore = null;
            }

            this.viewportSelector.free();
        } catch (Exception e) {Logger.error("Error shutting down renderer components", e);}
        Logger.info("Shutting down render pipeline");
        try {this.pipeline.free();} catch (Exception e){Logger.error("Error releasing render pipeline", e);}



        Logger.info("Flushing download stream");
        DownloadStream.INSTANCE.flushWaitClear();

        //Release hold on the world
        this.worldIn.releaseRef();
        Logger.info("Render shutdown completed");
    }

    public WorldEngine getEngine() {
        return this.worldIn;
    }
}
