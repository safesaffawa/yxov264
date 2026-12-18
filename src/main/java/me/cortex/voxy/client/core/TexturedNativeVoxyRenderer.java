package me.cortex.voxy.client.core;

import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.api.pipeline.BlendFunction;
import com.mojang.renderpearl.api.pipeline.ColorTargetState;
import com.mojang.renderpearl.api.pipeline.CompareOp;
import com.mojang.renderpearl.api.pipeline.CompiledRenderPipeline;
import com.mojang.renderpearl.api.pipeline.DepthStencilState;
import com.mojang.renderpearl.api.pipeline.IndexType;
import com.mojang.renderpearl.api.pipeline.PolygonMode;
import com.mojang.renderpearl.api.pipeline.PrimitiveTopology;
import com.mojang.renderpearl.api.pipeline.RenderPassLayout;
import com.mojang.renderpearl.api.pipeline.ShaderType;
import com.mojang.renderpearl.api.pipeline.SpvModule;
import com.mojang.renderpearl.api.pipeline.UniformType;
import com.mojang.renderpearl.api.textures.AddressMode;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import me.cortex.voxy.client.core.model.ModelBakerySubsystem;
import me.cortex.voxy.client.core.model.NativeModelStorage;
import me.cortex.voxy.client.core.rendering.building.BuiltSection;
import me.cortex.voxy.client.core.rendering.building.RenderGenerationService;
import me.cortex.voxy.common.Logger;
import me.cortex.voxy.common.world.WorldEngine;
import me.cortex.voxy.common.world.WorldSection;
import net.caffeinemc.mods.sodium.client.util.FogParameters;
import net.minecraft.world.level.CardinalLighting;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.shaderc.Shaderc;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.OptionalDouble;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Native Vulkan terrain renderer that consumes Voxy's real CPU-meshed, model-baked quads and
 * renders them with the baked block model texture atlas on Minecraft's shared VkDevice.
 */
public final class TexturedNativeVoxyRenderer {
    private static final int VERTEX_STRIDE = 32;
    private static final int PIPELINE_PUSH_CONSTANTS = 128;
    private static final int INITIAL_INDEX_QUADS = 65536;
    private static final int MAX_INDEX_QUADS = 1 << 21;
    //Screen-space LOD hysteresis: a node starts subdividing at the GL threshold, but once
    //expanded it only collapses back to its parent after its projected area falls well below
    //that threshold. The fine state is also remembered per node across frames/offscreen to
    //avoid parent/child flapping when the FOV or view edge moves.
    private static final float SCREEN_LOD_COLLAPSE_HYSTERESIS = 0.35f;

    private final WorldEngine world;
    private final ModelBakerySubsystem modelService;
    private final RenderGenerationService renderGen;
    private final NativeModelStorage modelStorage;
    private final GpuDevice device;

    private final ConcurrentHashMap<Long, NativeSectionMesh> meshes = new ConcurrentHashMap<>();
    private final ConcurrentLinkedQueue<BuiltSection> builtQueue = new ConcurrentLinkedQueue<>();
    //Child-existence mask of every requested section whose build result arrived (including empty
    //meshes). Used to drive the LOD2 -> LOD1 refinement tree on the render thread.
    private final java.util.HashMap<Long, Byte> builtChildExistence = new java.util.HashMap<>();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet[] storedByLevel = new it.unimi.dsi.fastutil.longs.LongOpenHashSet[WorldEngine.MAX_LOD_LAYER + 1];
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet[] requestedByLevel = new it.unimi.dsi.fastutil.longs.LongOpenHashSet[WorldEngine.MAX_LOD_LAYER + 1];
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet lodExpanded = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();

    private final ByteBuffer constants = ByteBuffer.allocateDirect(PIPELINE_PUSH_CONSTANTS).order(ByteOrder.nativeOrder());

    private GpuBuffer indexBuffer;
    private int indexBufferQuads;
    private GpuTexture atlasTexture;
    private GpuTextureView atlasView;
    private GpuSampler atlasSampler;
    private CompiledRenderPipeline opaquePipeline;
    private CompiledRenderPipeline translucentPipeline;
    private CompiledRenderPipeline opaqueFillerPipeline;
    private RenderPassLayout.Subpass pipelineSubpass;
    //Optional offscreen path: Voxy is rendered into its own colour/depth target before the
    //main render pass and composited into the main target as a fullscreen draw. This is the
    //only way to get correct Voxy depth ordering beyond the vanilla depth-far plane.
    private RenderPassLayout offscreenLayout;
    private RenderPassLayout.Subpass offscreenSubpass;
    private CompiledRenderPipeline opaqueOffscreenPipeline;
    private CompiledRenderPipeline translucentOffscreenPipeline;
    private CompiledRenderPipeline opaqueFillerOffscreenPipeline;
    private CompiledRenderPipeline compositePipeline;
    private RenderPassLayout.Subpass compositePipelineSubpass;
    private GpuTexture offscreenColorTexture;
    private GpuTextureView offscreenColorView;
    private GpuTexture offscreenLinearDepthTexture;
    private GpuTextureView offscreenLinearDepthView;
    private GpuTexture offscreenDepthTexture;
    private GpuTextureView offscreenDepthView;
    private int offscreenWidth;
    private int offscreenHeight;
    private boolean offscreenRenderedSinceComposite;
    private final ByteBuffer compositeConstants = ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder());
    private FogParameters lastFogParameters = FogParameters.NONE;
    private boolean offscreenLogged;
    private volatile CardinalLighting cardinalLighting = CardinalLighting.DEFAULT;
    private GpuSampler lightmapSampler;
    private boolean fogLogged;
    private boolean failed;
    private volatile boolean closed;

    private final AtomicInteger queuedBuilt = new AtomicInteger();
    private long renderCalls;
    private long decodedSections;
    private long decodedQuads;
    private long uploadedSections;
    private long decodedOpaqueQuads;
    private long decodedTranslucentQuads;
    private final int[] uploadedSectionsByLevel = new int[WorldEngine.MAX_LOD_LAYER + 1];
    private final long[] uploadedQuadsByLevel = new long[WorldEngine.MAX_LOD_LAYER + 1];
    //The world engine invokes onSectionDirty from ingestion/update threads. Queue dirty keys under
    //a lock and drain them on the render thread; also use the event stream to discover sections
    //created after the constructor's one-time storage snapshot.
    private final Object dirtySectionLock = new Object();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet pendingRebuildSections = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet drainingRebuildSections = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet pendingStoredSections = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet drainingStoredSections = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();
    private long lastStoredDiscoverLogNanos;
    private float lastEvictCamX = Float.NaN;
    private float lastEvictCamZ = Float.NaN;
    private long evictedSections;
    private boolean selectionOverlapWarned;
    private boolean vanillaDepthMarginLogged;
    private boolean lod0OccluderLogged;
    private boolean lod3PlusLogged;
    private boolean renderRadiusLogged;
    private boolean screenSpaceLodLogged;
    //Reused by the CPU screen-space LOD test (render thread only).
    private final float[] selectionScreenX8 = new float[8];
    private final float[] selectionScreenY8 = new float[8];

    private static float vanillaDepthMargin() {
        try {
            return Math.max(0.0f, Math.min(1900.0f,
                    Float.parseFloat(System.getProperty("voxy.nativeVulkan.vanillaDepthMargin", "16"))));
        } catch (NumberFormatException e) {
            return 16.0f;
        }
    }

    public TexturedNativeVoxyRenderer(WorldEngine world, ModelBakerySubsystem modelService, RenderGenerationService renderGen) {
        this.world = world;
        this.modelService = modelService;
        this.renderGen = renderGen;
        this.modelStorage = modelService.getNativeStorage();
        this.device = com.mojang.blaze3d.systems.RenderSystem.getDevice();
        if (!this.device.getDeviceInfo().backendName().equalsIgnoreCase("Vulkan")) {
            throw new IllegalStateException("TexturedNativeVoxyRenderer requires Vulkan, got " + this.device.getDeviceInfo().backendName());
        }
        this.indexBuffer = this.createIndexBuffer(INITIAL_INDEX_QUADS);
        this.indexBufferQuads = INITIAL_INDEX_QUADS;
        this.offscreenLayout = createOffscreenLayout();
        this.offscreenSubpass = this.offscreenLayout.subpass(0);
        for (int lvl = 0; lvl <= WorldEngine.MAX_LOD_LAYER; lvl++) {
            this.storedByLevel[lvl] = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();
            this.requestedByLevel[lvl] = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();
        }
        try {
            for (int lvl = 0; lvl <= WorldEngine.MAX_LOD_LAYER; lvl++) {
                var stored = this.storedByLevel[lvl];
                try {
                    this.world.storage.iteratePositions(lvl, stored::add);
                } catch (Throwable t) {
                    Logger.warn("Voxy native could not enumerate stored LOD" + lvl + " sections: " + t);
                }
                int minX = Integer.MAX_VALUE, maxX = Integer.MIN_VALUE;
                int minY = Integer.MAX_VALUE, maxY = Integer.MIN_VALUE;
                int minZ = Integer.MAX_VALUE, maxZ = Integer.MIN_VALUE;
                var iterator = stored.iterator();
                while (iterator.hasNext()) {
                    long key = iterator.nextLong();
                    int x = WorldEngine.getX(key), y = WorldEngine.getY(key), z = WorldEngine.getZ(key);
                    if (x < minX) minX = x; if (x > maxX) maxX = x;
                    if (y < minY) minY = y; if (y > maxY) maxY = y;
                    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
                }
                Logger.info("Voxy native stored LOD" + lvl + " sections: " + stored.size()
                        + " x=[" + minX + "," + maxX + "] y=[" + minY + "," + maxY + "] z=[" + minZ + "," + maxZ + "]");
            }
            Logger.info("Voxy native textured renderer found " + this.storedByLevel[2].size() + " stored LOD2 sections");
        } catch (Throwable t) {
            Logger.warn("Voxy native textured renderer could not enumerate stored sections: " + t);
        }
        this.world.setDirtyCallback(this::onSectionDirty);
        Logger.info("Voxy textured native Vulkan renderer created on shared device " + this.device.getDeviceInfo().name());
    }

    private void onSectionDirty(WorldSection section, int updateFlags, int neighborMask) {
        if (this.closed) return;
        int lvl = section.lvl;
        if (lvl < 0 || lvl > WorldEngine.MAX_LOD_LAYER) return;
        synchronized (this.dirtySectionLock) {
            this.pendingRebuildSections.add(section.key);
            if (lvl >= 2) this.pendingStoredSections.add(section.key);
            if (neighborMask != 0) {
                if ((neighborMask & 0b000001) != 0) this.pendingRebuildSections.add(WorldEngine.getWorldSectionId(lvl, section.x, section.y - 1, section.z));
                if ((neighborMask & 0b000010) != 0) this.pendingRebuildSections.add(WorldEngine.getWorldSectionId(lvl, section.x, section.y + 1, section.z));
                if ((neighborMask & 0b000100) != 0) this.pendingRebuildSections.add(WorldEngine.getWorldSectionId(lvl, section.x - 1, section.y, section.z));
                if ((neighborMask & 0b001000) != 0) this.pendingRebuildSections.add(WorldEngine.getWorldSectionId(lvl, section.x + 1, section.y, section.z));
                if ((neighborMask & 0b010000) != 0) this.pendingRebuildSections.add(WorldEngine.getWorldSectionId(lvl, section.x, section.y, section.z - 1));
                if ((neighborMask & 0b100000) != 0) this.pendingRebuildSections.add(WorldEngine.getWorldSectionId(lvl, section.x, section.y, section.z + 1));
            }
        }
    }

    private void drainDirtySections() {
        synchronized (this.dirtySectionLock) {
            if (this.pendingRebuildSections.isEmpty() && this.pendingStoredSections.isEmpty()) return;
            this.drainingRebuildSections.clear();
            this.drainingRebuildSections.addAll(this.pendingRebuildSections);
            this.pendingRebuildSections.clear();
            this.drainingStoredSections.clear();
            this.drainingStoredSections.addAll(this.pendingStoredSections);
            this.pendingStoredSections.clear();
        }
        int discovered = 0;
        for (var it = this.drainingStoredSections.iterator(); it.hasNext(); ) {
            long key = it.nextLong();
            int lvl = WorldEngine.getLevel(key);
            if (lvl >= 2 && lvl <= WorldEngine.MAX_LOD_LAYER && this.storedByLevel[lvl].add(key)) {
                discovered++;
            }
        }
        if (discovered > 0) {
            long now = System.nanoTime();
            if (now - this.lastStoredDiscoverLogNanos > 1_000_000_000L) {
                this.lastStoredDiscoverLogNanos = now;
                Logger.info("Voxy native discovered " + discovered + " new stored sections (stored LOD2=" + this.storedByLevel[2].size() + ")");
            }
        }
        for (var it = this.drainingRebuildSections.iterator(); it.hasNext(); ) {
            long key = it.nextLong();
            int lvl = WorldEngine.getLevel(key);
            if (lvl < 0 || lvl > WorldEngine.MAX_LOD_LAYER) continue;
            if (this.requestedByLevel[lvl].contains(key)) {
                this.renderGen.enqueueTask(key);
            }
        }
    }

    public void acceptBuiltSection(BuiltSection built) {
        if (built == null) return;
        if (this.closed || this.failed) {
            built.free();
            return;
        }
        this.queuedBuilt.incrementAndGet();
        this.builtQueue.add(built);
    }

    private GpuBuffer createIndexBuffer(int quads) {
        ByteBuffer indices = ByteBuffer.allocateDirect(quads * 6 * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int q = 0; q < quads; q++) {
            int base = q * 4;
            //Must match Voxy's SharedIndexBuffer (generateQuadIndicesShort):
            //corners are (0,0),(0,1),(1,0),(1,1); triangles (1,2,0) and (1,3,2).
            //Using (0,1,2)+(2,3,0) drops the top triangle of every quad and overlaps
            //part of the quad, leaving triangular holes that expose other LODs.
            indices.putInt(base + 1).putInt(base + 2).putInt(base);
            indices.putInt(base + 1).putInt(base + 3).putInt(base + 2);
        }
        indices.flip();
        return this.device.createBuffer(() -> "Voxy native shared quad index buffer", GpuBuffer.USAGE_INDEX, indices);
    }

    private void ensureIndexCapacity(int quads) {
        if (quads <= this.indexBufferQuads) return;
        int newQuads = Math.max(quads, Math.min(MAX_INDEX_QUADS, this.indexBufferQuads * 2));
        if (newQuads <= this.indexBufferQuads) throw new IllegalStateException("Voxy native index buffer capacity exceeded");
        GpuBuffer old = this.indexBuffer;
        this.indexBuffer = this.createIndexBuffer(newQuads);
        this.indexBufferQuads = newQuads;
        if (old != null) old.close();
    }

    private void ensureAtlas() {
        if (this.atlasTexture != null) return;
        this.atlasTexture = this.device.createTexture(() -> "Voxy baked block model atlas", GpuTexture.USAGE_COPY_DST | GpuTexture.USAGE_COPY_SRC | GpuTexture.USAGE_TEXTURE_BINDING,
                GpuFormat.RGBA8_UNORM, NativeModelStorage.ATLAS_WIDTH, NativeModelStorage.ATLAS_HEIGHT, 1, NativeModelStorage.MIP_LEVELS);
        this.atlasView = this.device.createTextureView(this.atlasTexture);
        //Match Voxy's OpenGL atlas sampler: GL_NEAREST_MIPMAP_LINEAR for minification and
        //GL_NEAREST for magnification. The atlas has no texel padding between face/model tiles,
        //so bilinear filtering inside a mip level bleeds neighbouring tiles and produces dark
        //seams/lines on distant terrain. RenderPearl maps NEAREST + maxLod to NEAREST_MIPMAP_LINEAR.
        FilterMode atlasFilter = Boolean.getBoolean("voxy.nativeVulkan.linearAtlasFilter")
                ? FilterMode.LINEAR : FilterMode.NEAREST;
        this.atlasSampler = this.device.createSampler(AddressMode.CLAMP_TO_EDGE, AddressMode.CLAMP_TO_EDGE, atlasFilter, atlasFilter, 1,
                OptionalDouble.of(NativeModelStorage.MIP_LEVELS - 1.0));
    }

    private void uploadDirtyAtlasTiles() {
        var dirty = this.modelStorage.getDirtyModels();
        if (dirty.isEmpty()) return;
        this.ensureAtlas();
        ByteBuffer scratch = MemoryUtil.memAlloc(NativeModelStorage.TILE_WIDTH * NativeModelStorage.TILE_HEIGHT * 4);
        try {
            var encoder = this.device.createCommandEncoder();
            var iterator = dirty.iterator();
            int uploaded = 0;
            while (iterator.hasNext()) {
                int modelId = iterator.nextInt();
                iterator.remove();
                for (int level = 0; level < NativeModelStorage.MIP_LEVELS; level++) {
                    int tileWidth = NativeModelStorage.TILE_WIDTH >> level;
                    int tileHeight = NativeModelStorage.TILE_HEIGHT >> level;
                    int atlasWidth = NativeModelStorage.ATLAS_WIDTH >> level;
                    int tileX = (modelId % NativeModelStorage.ATLAS_COLUMNS) * tileWidth;
                    int tileY = (modelId / NativeModelStorage.ATLAS_COLUMNS) * tileHeight;
                    int[] atlas = this.modelStorage.getAtlas(level);
                    scratch.clear();
                    for (int y = 0; y < tileHeight; y++) {
                        int row = (tileY + y) * atlasWidth + tileX;
                        for (int x = 0; x < tileWidth; x++) {
                            scratch.putInt(atlas[row + x]);
                        }
                    }
                    scratch.flip();
                    encoder.writeToTexture(this.atlasTexture, scratch, level, 0, tileX, tileY, tileWidth, tileHeight);
                }
                uploaded++;
            }
            if (uploaded > 8) Logger.info("Voxy native Vulkan uploaded " + uploaded + " block model tiles to atlas");
        } finally {
            MemoryUtil.memFree(scratch);
        }
    }

    public void tick() {
        if (this.closed || this.failed) return;
        try {
            var level = net.minecraft.client.Minecraft.getInstance().level;
            if (level != null) this.cardinalLighting = level.cardinalLighting();
            this.modelService.tick(0);
            this.uploadDirtyAtlasTiles();
            this.drainDirtySections();
            this.drainBuiltSections();
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy native Vulkan pre-frame tick failed", t);
        }
    }

    private void drainBuiltSections() {
        long deadline = System.nanoTime() + 4_000_000L;
        int processed = 0;
        BuiltSection built;
        while ((built = this.builtQueue.poll()) != null) {
            this.queuedBuilt.decrementAndGet();
            int lvl = WorldEngine.getLevel(built.position);
            if (lvl < 0 || lvl > WorldEngine.MAX_LOD_LAYER || !this.requestedByLevel[lvl].contains(built.position)) {
                //Dirty-callback builds for sections the LOD selection does not use yet; drop them
                //before decoding/uploading to avoid filling VRAM with unused meshes.
                built.free();
                processed++;
                if (processed >= 24 || ((processed & 3) == 0 && System.nanoTime() > deadline)) break;
                continue;
            }
            try {
                this.processBuiltSection(built);
            } catch (Throwable t) {
                Logger.error("Voxy native Vulkan mesh decode/upload failed for " + WorldEngine.pprintPos(built.position), t);
                this.failed = true;
            } finally {
                built.free();
            }
            processed++;
            if (processed >= 24 || ((processed & 3) == 0 && System.nanoTime() > deadline)) break;
        }
    }

    private void processBuiltSection(BuiltSection built) {
        long key = built.position;
        this.builtChildExistence.put(key, built.childExistence);
        NativeQuadDecoder.Decoded decoded = NativeQuadDecoder.decode(built, this.modelStorage, this.cardinalLighting);
        if (decoded.isEmpty()) {
            NativeSectionMesh old = this.meshes.remove(key);
            if (old != null) old.close();
            this.decodedSections++;
            return;
        }
        GpuBuffer opaqueBuffer = null;
        GpuBuffer translucentBuffer = null;
        try {
            if (decoded.opaqueQuads() > 0) {
                opaqueBuffer = this.createVertexBuffer("Voxy native opaque " + WorldEngine.pprintPos(key), decoded.opaqueVertices());
            }
            if (decoded.translucentQuads() > 0) {
                translucentBuffer = this.createVertexBuffer("Voxy native translucent " + WorldEngine.pprintPos(key), decoded.translucentVertices());
            }
        } catch (Throwable t) {
            if (opaqueBuffer != null) opaqueBuffer.close();
            if (translucentBuffer != null) translucentBuffer.close();
            throw t;
        }
        NativeSectionMesh old = this.meshes.put(key, new NativeSectionMesh(key, opaqueBuffer, decoded.opaqueQuads(), translucentBuffer, decoded.translucentQuads()));
        if (old != null) old.close();
        this.decodedSections++;
        this.uploadedSections++;
        this.decodedQuads += decoded.opaqueQuads() + decoded.translucentQuads();
        this.decodedOpaqueQuads += decoded.opaqueQuads();
        this.decodedTranslucentQuads += decoded.translucentQuads();
        int lvl = WorldEngine.getLevel(key);
        this.uploadedSectionsByLevel[lvl]++;
        this.uploadedQuadsByLevel[lvl] += decoded.opaqueQuads() + decoded.translucentQuads();
    }

    private GpuBuffer createVertexBuffer(String name, byte[] bytes) {
        ByteBuffer nativeVertices = MemoryUtil.memAlloc(bytes.length);
        try {
            nativeVertices.put(bytes).flip();
            return this.device.createBuffer(() -> name, GpuBuffer.USAGE_VERTEX, nativeVertices);
        } finally {
            MemoryUtil.memFree(nativeVertices);
        }
    }

    private SpvModule createSpirvModule(String name, byte[] spv, ShaderType type) throws Exception {
        ByteBuffer nativeSpv = MemoryUtil.memAlloc(spv.length);
        nativeSpv.put(spv).flip();
        try {
            return this.device.createSpvModule(name, nativeSpv, type, "main");
        } catch (Throwable t) {
            MemoryUtil.memFree(nativeSpv);
            throw t;
        }
    }

    private CompiledRenderPipeline.Pending compilePipeline(RenderPassLayout.Subpass subpass, boolean translucent, boolean filler, boolean offscreen) throws Exception {
        if (translucent && filler) throw new IllegalArgumentException("Filler pipeline must be opaque");
        String vertexSource = """
                #version 450
                layout(location = 0) in vec3 inPos;
                layout(location = 1) in vec2 inUV;
                layout(location = 2) in vec4 inColor;
                layout(location = 3) in vec4 inTint;
                layout(location = 4) in uint inFlags;
                layout(location = 0) out vec2 vUV;
                layout(location = 1) flat out vec4 vColor;
                layout(location = 2) flat out vec4 vTint;
                layout(location = 3) flat out uint vFlags;
                layout(location = 4) out float vFog;
                layout(location = 5) out float vWorldY;
                layout(location = 6) out float vViewDepth;
                layout(location = 7) out vec3 vRelPos;
                layout(push_constant) uniform VoxyConstants {
                    mat4 mvp;
                    vec4 camPos;      // xyz = camera position, w = camera forward x
                    vec4 fogColor;    // rgb = fog colour, a = camera forward y
                    vec4 fogRange;    // x = fog invDelta, y = fog startDelta, z = max fog amount, w = camera forward z
                    vec4 depthParams; // x = base projection M22, y = base projection M32, z = radial vanilla mask radius, w = packed fade start/end
                } pc;
                void main() {
                    vec3 rel = inPos - pc.camPos.xyz;
                    gl_Position = pc.mvp * vec4(rel, 1.0);
                    vec3 forward = vec3(pc.camPos.w, pc.fogColor.a, pc.fogRange.w);
                    vViewDepth = dot(forward, rel);
                    float dist = length(rel);
                    //Same environmental fog formula as Voxy's OpenGL compositor: linear in view
                    //distance from environmental start to end. The CPU folds FogParameters.alpha
                    //into fogRange, so no extra push-constant slot is needed.
                    float fog = clamp(fma(dist, pc.fogRange.x, pc.fogRange.y), 0.0, pc.fogRange.z);
                    vFog = fog;
                    vUV = inUV;
                    vColor = inColor;
                    vTint = inTint;
                    vFlags = inFlags;
                    vWorldY = inPos.y;
                    vRelPos = rel;
                }
                """;
        String fragmentSource = """
                #version 450
                layout(set = 0, binding = 0) uniform sampler2D blockAtlas;
                layout(set = 0, binding = 1) uniform sampler2D lightmap;
                layout(location = 0) in vec2 vUV;
                layout(location = 1) flat in vec4 vColor;
                layout(location = 2) flat in vec4 vTint;
                layout(location = 3) flat in uint vFlags;
                layout(location = 4) in float vFog;
                layout(location = 5) in float vWorldY;
                layout(location = 6) in float vViewDepth;
                layout(location = 7) in vec3 vRelPos;
                layout(location = 0) out vec4 outColor;
                #ifdef OFFSCREEN_DEPTH
                layout(location = 1) out float outLinearDepth;
                #endif
                layout(push_constant) uniform VoxyConstants {
                    mat4 mvp;
                    vec4 camPos;      // xyz = camera position, w = camera forward x
                    vec4 fogColor;    // rgb = fog colour, a = camera forward y
                    vec4 fogRange;    // x = fog invDelta, y = fog startDelta, z = max fog amount, w = camera forward z
                    vec4 depthParams; // x = base projection M22, y = base projection M32, z = radial vanilla mask radius, w = packed fade start/end
                } pc;
                void main() {
                    //Our projection uses a much larger far plane than the shared vanilla depth buffer.
                    //Write depth in the vanilla projection's scale so depth testing against Sodium's
                    //terrain and other Voxy sections is actually comparable (reverse-Z, 0..1).
                    //The base vanilla projection has a standard w row (C = -1), so depth = B/d - A.
                    float viewDepth = max(vViewDepth, 1e-4);
                #ifdef FILLER_OVERLAP
                    //Coarser LOD parents are drawn as a safety net behind the finer children so
                    //LOD transition seams/cracks do not show background or underground layers.
                    viewDepth = viewDepth * 1.02 + 4.0;
                #endif
                    //The native shared-pass path cannot sample the pre-Voxy vanilla depth buffer,
                    //so the radial mask only approximates Voxy GL's stencil mask. Voxy GL never
                    //draws a Voxy pixel where vanilla already has opaque geometry; shifting Voxy's
                    //depth slightly farther lets vanilla win in the loaded-chunk corner overlap
                    //while still preserving Voxy's internal front-to-back ordering.
                #ifdef OFFSCREEN_DEPTH
                    //Offscreen mode keeps Voxy's own projection depth for internal ordering and
                    //passes the raw linear view depth to the composite pass. The composite maps
                    //that to the shared vanilla depth scale and adds the margin there.
                    outLinearDepth = viewDepth;
                    float compatDepth = 0.0;
                #else
                    viewDepth += VANILLA_DEPTH_MARGIN;
                    //Keep a tiny positive depth for Voxy geometry beyond the vanilla far plane.
                    //The vanilla improved-fog sky is blitted later inside the same main pass as a
                    //fullscreen triangle at depth 0.0 with GEQUAL depth testing; a Voxy pixel at
                    //depth exactly 0 would be overwritten by that sky blit. D32_FLOAT preserves
                    //this epsilon while every nearer vanilla/cloud depth is still much larger.
                    float compatDepth = max(1.0e-9, clamp(pc.depthParams.y / viewDepth - pc.depthParams.x, 0.0, 1.0));
                    gl_FragDepth = compatDepth;
                #endif
                    float maskRadius = pc.depthParams.z;
                    if (maskRadius > 0.0 && length(vRelPos.xz) < maskRadius) discard;
                #ifdef DEBUG_DEPTH
                #ifdef OFFSCREEN_DEPTH
                    outColor = vec4(vec3(clamp(viewDepth / 2048.0, 0.0, 1.0)), 1.0);
                #else
                    outColor = vec4(vec3(compatDepth), 1.0);
                #endif
                    return;
                #endif
                #ifdef DEBUG_HEIGHT
                    outColor = vec4(clamp((vWorldY - 0.0) / 128.0, 0.0, 1.0), clamp((vWorldY - 0.0) / 128.0, 0.0, 1.0), 0.2, 1.0);
                    return;
                #endif
                #ifdef DEBUG_FACE
                    uint dbgFace = (vFlags >> 3) & 7u;
                    vec3 faceCol = vec3(0.0);
                    if (dbgFace == 0u) faceCol = vec3(0.2, 0.2, 1.0);
                    else if (dbgFace == 1u) faceCol = vec3(0.2, 1.0, 0.2);
                    else if (dbgFace == 2u) faceCol = vec3(1.0, 0.2, 0.2);
                    else if (dbgFace == 3u) faceCol = vec3(1.0, 0.2, 1.0);
                    else if (dbgFace == 4u) faceCol = vec3(1.0, 1.0, 0.2);
                    else faceCol = vec3(0.2, 1.0, 1.0);
                    outColor = vec4(faceCol, 1.0);
                    return;
                #endif
                #ifdef DEBUG_LOD
                    uint dbgLod = (vFlags >> 6) & 7u;
                    vec3 lodCol = vec3(1.0, 0.2, 0.2);
                    if (dbgLod == 1u) lodCol = vec3(0.2, 1.0, 0.2);
                    else if (dbgLod == 2u) lodCol = vec3(0.2, 0.3, 1.0);
                    else if (dbgLod == 3u) lodCol = vec3(1.0, 1.0, 0.2);
                    else if (dbgLod >= 4u) lodCol = vec3(1.0, 0.2, 1.0);
                    outColor = vec4(lodCol, 1.0);
                    return;
                #endif
                #ifdef DEBUG_LAYER
                    //Opaque geometry green, translucent geometry magenta.
                #ifdef TRANSLUCENT
                    outColor = vec4(1.0, 0.0, 1.0, 1.0);
                #else
                    outColor = vec4(0.0, 1.0, 0.0, 1.0);
                #endif
                    return;
                #endif
                #ifdef DEBUG_LOD_LAYER
                    //Combined debug: opaque LOD0 red / LOD1 green / LOD2 blue,
                    //translucent LOD0 yellow / LOD1 cyan / LOD2 magenta.
                    uint dbgLl = (vFlags >> 6) & 7u;
                    vec3 dlc = vec3(0.0);
                #ifdef TRANSLUCENT
                    if (dbgLl == 0u) dlc = vec3(1.0, 1.0, 0.0);
                    else if (dbgLl == 1u) dlc = vec3(0.0, 1.0, 1.0);
                    else dlc = vec3(1.0, 0.0, 1.0);
                #else
                    if (dbgLl == 0u) dlc = vec3(1.0, 0.0, 0.0);
                    else if (dbgLl == 1u) dlc = vec3(0.0, 1.0, 0.0);
                    else dlc = vec3(0.0, 0.0, 1.0);
                #endif
                    outColor = vec4(dlc, 1.0);
                    return;
                #endif
                #ifdef DEBUG_FILLER
                    //Only the LOD-overlap filler pipeline defines this: colors where a coarser
                    //parent LOD is actually visible through holes/cracks in the fine geometry.
                    uint dbgFillerLod = (vFlags >> 6) & 7u;
                    vec3 fillerCol = vec3(1.0, 0.0, 1.0);
                    if (dbgFillerLod == 1u) fillerCol = vec3(1.0, 1.0, 0.0);
                    else if (dbgFillerLod == 2u) fillerCol = vec3(0.0, 1.0, 1.0);
                    else if (dbgFillerLod >= 3u) fillerCol = vec3(1.0, 0.5, 0.0);
                    outColor = vec4(fillerCol, 1.0);
                    return;
                #endif
                    //Greedy-merged quads carry block-unit UVs plus a face-tile index instead of a
                    //per-cell atlas UV. Reconstruct the atlas coordinates and compute the mip
                    //derivatives from the continuous block-unit UV so tile boundaries do not
                    //produce huge derivative seams.
                    bool greedyTiled = (vFlags & (1u << 18)) != 0u;
                    vec2 atlasUV = vUV;
                    vec2 atlasDx = dFdx(vUV);
                    vec2 atlasDy = dFdy(vUV);
                    if (greedyTiled) {
                        vec2 atlasSize = vec2(textureSize(blockAtlas, 0));
                        uint tileX = uint(round(vColor.b * 255.0)) & 0x7Fu;
                        uint tileY = (vFlags >> 9) & 0x1FFu;
                        vec2 tileNorm = vec2(16.0) / atlasSize;
                        atlasUV = (vec2(float(tileX), float(tileY)) * 16.0) / atlasSize
                                + fract(vUV) * tileNorm;
                        atlasDx = dFdx(vUV) * tileNorm;
                        atlasDy = dFdy(vUV) * tileNorm;
                    }
                    vec4 tex = textureGrad(blockAtlas, atlasUV, atlasDx, atlasDy);
                #ifdef DEBUG_UV
                    outColor = vec4(fract(vUV.x * 32.0), fract(vUV.y * 256.0), 0.0, 1.0);
                    return;
                #endif
                #ifdef DEBUG_RAW_TEXTURE
                    outColor = vec4(tex.rgb, 1.0);
                    return;
                #endif
                    uint lightIndex = uint(round(vColor.r * 255.0));
                    vec2 lightBase = vec2(float((lightIndex >> 4) & 15u), float(lightIndex & 15u)) / 15.0;
                    vec2 lightUv = clamp(lightBase * (15.0 / 16.0) + (0.5 / 16.0), vec2(8.0 / 256.0), vec2(248.0 / 256.0));
                    vec3 lightRgb = textureLod(lightmap, lightUv, 0.0).rgb;
                    vec3 rgb = tex.rgb * lightRgb * vColor.g;
                    uint tintMode = (vFlags >> 1) & 3u;
                    //Voxy's GL shader tests the tint mask on mip 0; sampling the mip-filtered
                    //colour here can classify distant quads differently at mip boundaries.
                    vec4 tintTest = textureLod(blockAtlas, atlasUV, 0.0);
                    if (tintMode == 2u || (tintMode == 1u && abs(tintTest.r - tintTest.g) < 0.02 && abs(tintTest.g - tintTest.b) < 0.02)) {
                        rgb *= vTint.rgb;
                    }
                #ifdef DEBUG_ALBEDO
                    outColor = vec4(rgb * 1.35, 1.0);
                    return;
                #endif
                #ifdef DEBUG_LIGHT
                    outColor = vec4(lightRgb * vColor.g, 1.0);
                    return;
                #endif
                #ifdef TRANSLUCENT
                    //Voxy samples mip 0 for hard alpha decisions so distant foliage/transparent
                    //texels do not turn into holes or solid blobs at lower mip levels.
                    if (textureLod(blockAtlas, atlasUV, 0.0).a == 0.0) discard;
                    float alpha = tex.a * vColor.a;
                #else
                    if ((vFlags & 1u) != 0u && textureLod(blockAtlas, atlasUV, 0.0).a <= 0.1) discard;
                    float alpha = 1.0;
                #endif
                    rgb = mix(rgb, pc.fogColor.rgb, vFog);
                    //Match Voxy's FOG_AND_FADE/FADE far alpha fade. The GL pipeline applies it in
                    //the final composite from reconstructed view-space distance; do the equivalent
                    //per fragment here. The offscreen opaque output is written premultiplied so the
                    //composite's premultiplied-alpha blend stays correct.
                    uint fadeBits = floatBitsToUint(pc.depthParams.w);
                    if (fadeBits != 0u) {
                        vec2 fade = unpackUnorm2x16(fadeBits) * 65535.0;
                        if (fade.y > fade.x) {
                            vec3 fadeForward = vec3(pc.camPos.w, pc.fogColor.a, pc.fogRange.w);
                            vec3 fadeRight = vec3(fadeForward.z, 0.0, -fadeForward.x);
                            float fadeRightLen = length(fadeRight);
                            fadeRight = fadeRightLen > 1.0e-4 ? fadeRight / fadeRightLen : vec3(1.0, 0.0, 0.0);
                            float fadeLen = length(vec2(dot(vRelPos, fadeRight), dot(vRelPos, fadeForward)));
                            alpha *= 1.0 - clamp((fadeLen - fade.x) / (fade.y - fade.x), 0.0, 1.0);
                        }
                    }
                #if defined(OFFSCREEN_DEPTH) && !defined(TRANSLUCENT)
                    rgb *= alpha;
                #endif
                    outColor = vec4(rgb, alpha);
                }
                """;
        fragmentSource = fragmentSource.replaceFirst("#version 450",
                "#version 450\n#define VANILLA_DEPTH_MARGIN " + String.format(java.util.Locale.ROOT, "%.4f", vanillaDepthMargin()));
        if (offscreen) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define OFFSCREEN_DEPTH");
        if (translucent) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define TRANSLUCENT");
        if (filler) {
            fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define FILLER_OVERLAP");
            if (Boolean.getBoolean("voxy.nativeVulkan.debugFillers")) {
                fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_FILLER");
            }
        }
        if (Boolean.getBoolean("voxy.nativeVulkan.debugRawTexture")) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_RAW_TEXTURE");
        if (Boolean.getBoolean("voxy.nativeVulkan.debugUV")) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_UV");
        if ("albedo".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_ALBEDO");
        if ("light".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_LIGHT");
        if ("height".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_HEIGHT");
        if ("face".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_FACE");
        if ("depth".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_DEPTH");
        if ("lod".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_LOD");
        if ("layer".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_LAYER");
        if ("lodlayer".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_LOD_LAYER");
        byte[] vertexSpv = compileGlsl("voxy_textured.vert", vertexSource, Shaderc.shaderc_glsl_vertex_shader);
        byte[] fragmentSpv = compileGlsl(translucent ? "voxy_textured_translucent.frag" : "voxy_textured.frag", fragmentSource, Shaderc.shaderc_glsl_fragment_shader);
        SpvModule vertexModule = null;
        SpvModule fragmentModule = null;
        try {
            vertexModule = this.createSpirvModule("voxy_textured.vert", vertexSpv, ShaderType.VERTEX);
            fragmentModule = this.createSpirvModule(translucent ? "voxy_textured_translucent.frag" : "voxy_textured.frag", fragmentSpv, ShaderType.FRAGMENT);
            int colorTargets = subpass.colorAttachments().size();
            if (colorTargets <= 0) throw new IllegalStateException("Voxy native pass has no colour attachment");
            List<ColorTargetState> targets = new ArrayList<>(colorTargets);
            for (int i = 0; i < colorTargets; i++) {
                if (offscreen && i > 0) {
                    //The second offscreen target stores the nearest fragment's linear view depth
                    //and must not be alpha-blended.
                    targets.add(ColorTargetState.DEFAULT);
                } else {
                    targets.add(translucent ? new ColorTargetState(BlendFunction.TRANSLUCENT) : ColorTargetState.DEFAULT);
                }
            }
            CompareOp depthCompare = CompareOp.GREATER_THAN_OR_EQUAL;
            String compareOverride = System.getProperty("voxy.nativeVulkan.depthCompare", "");
            if (compareOverride.equalsIgnoreCase("less")) depthCompare = CompareOp.LESS_THAN;
            else if (compareOverride.equalsIgnoreCase("lequal")) depthCompare = CompareOp.LESS_THAN_OR_EQUAL;
            else if (compareOverride.equalsIgnoreCase("greater")) depthCompare = CompareOp.GREATER_THAN;
            var createInfo = new CompiledRenderPipeline.CreateInfo(
                    (offscreen ? "Voxy offscreen " : "Voxy textured native ") +
                            (filler ? "LOD overlap filler" : (translucent ? "translucent" : "opaque")),
                    List.of(vertexModule, fragmentModule),
                    List.of(new CompiledRenderPipeline.CreateInfo.VertexBuffer(0, VERTEX_STRIDE, 0)),
                    List.of(
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 0, 0, GpuFormat.RGB32_FLOAT),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 1, 12, GpuFormat.RG32_FLOAT),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 2, 20, GpuFormat.RGBA8_UNORM),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 3, 24, GpuFormat.RGBA8_UNORM),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 4, 28, GpuFormat.R32_UINT)
                    ),
                    List.of(
                            new CompiledRenderPipeline.CreateInfo.Uniform("blockAtlas", 0, 0, UniformType.COMBINED_IMAGE_SAMPLER, null),
                            new CompiledRenderPipeline.CreateInfo.Uniform("lightmap", 0, 1, UniformType.COMBINED_IMAGE_SAMPLER, null)
                    ),
                    PIPELINE_PUSH_CONSTANTS,
                    //Voxy GL's translucent pass writes depth; when the LOD0 occluder pass is enabled
                    //we rely on LOD0 translucent depth to hide far LOD geometry behind near surfaces.
                    new DepthStencilState(depthCompare, !translucent || lod0OccluderEnabled() || offscreen),
                    PolygonMode.FILL,
                    false,
                    targets,
                    PrimitiveTopology.TRIANGLES,
                    subpass
            );
            return this.device.compilePipeline(createInfo);
        } finally {
            if (vertexModule != null) vertexModule.close();
            if (fragmentModule != null) fragmentModule.close();
        }
    }

    private static byte[] compileGlsl(String name, String source, int kind) {
        long compiler = Shaderc.shaderc_compiler_initialize();
        if (compiler == MemoryUtil.NULL) throw new IllegalStateException("Could not initialize shaderc compiler");
        long options = Shaderc.shaderc_compile_options_initialize();
        if (options == MemoryUtil.NULL) {
            Shaderc.shaderc_compiler_release(compiler);
            throw new IllegalStateException("Could not initialize shaderc options");
        }
        long result = MemoryUtil.NULL;
        try {
            Shaderc.shaderc_compile_options_set_target_env(options, Shaderc.shaderc_target_env_vulkan, Shaderc.shaderc_env_version_vulkan_1_1);
            Shaderc.shaderc_compile_options_set_optimization_level(options, Shaderc.shaderc_optimization_level_performance);
            result = Shaderc.shaderc_compile_into_spv(compiler, source, kind, name, "main", options);
            if (result == MemoryUtil.NULL) throw new IllegalStateException("Shaderc returned no result for " + name);
            int status = Shaderc.shaderc_result_get_compilation_status(result);
            if (status != Shaderc.shaderc_compilation_status_success) {
                throw new IllegalStateException("Failed to compile " + name + ": " + Shaderc.shaderc_result_get_error_message(result));
            }
            long length = Shaderc.shaderc_result_get_length(result);
            if (length <= 0 || (length & 3) != 0) throw new IllegalStateException("Invalid SPIR-V size for " + name + ": " + length);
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

    private void ensurePipelines(RenderPass pass) {
        RenderPassLayout.Subpass subpass = pass.activeSubpass();
        if (this.opaquePipeline != null && this.translucentPipeline != null && this.pipelineSubpass != null && this.pipelineSubpass.equals(subpass)
                && (!lodOverlapFillerEnabled() || this.opaqueFillerPipeline != null)) {
            return;
        }
        if (this.opaquePipeline != null) this.opaquePipeline.close();
        if (this.translucentPipeline != null) this.translucentPipeline.close();
        if (this.opaqueFillerPipeline != null) this.opaqueFillerPipeline.close();
        this.opaquePipeline = null;
        this.translucentPipeline = null;
        this.opaqueFillerPipeline = null;
        try {
            this.ensureAtlas();
            this.opaquePipeline = this.compilePipeline(subpass, false, false, false).finishCompile();
            this.translucentPipeline = this.compilePipeline(subpass, true, false, false).finishCompile();
            if (lodOverlapFillerEnabled()) {
                this.opaqueFillerPipeline = this.compilePipeline(subpass, false, true, false).finishCompile();
            }
            this.pipelineSubpass = subpass;
            Logger.info("Voxy textured native Vulkan pipelines compiled for subpass '" + subpass.name() + "'");
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy textured native Vulkan pipeline creation failed", t);
        }
    }

    private void ensureOffscreenPipelines() {
        if (this.opaqueOffscreenPipeline != null && this.translucentOffscreenPipeline != null) return;
        if (this.opaqueOffscreenPipeline != null) this.opaqueOffscreenPipeline.close();
        if (this.translucentOffscreenPipeline != null) this.translucentOffscreenPipeline.close();
        if (this.opaqueFillerOffscreenPipeline != null) this.opaqueFillerOffscreenPipeline.close();
        this.opaqueOffscreenPipeline = null;
        this.translucentOffscreenPipeline = null;
        this.opaqueFillerOffscreenPipeline = null;
        try {
            this.ensureAtlas();
            this.opaqueOffscreenPipeline = this.compilePipeline(this.offscreenSubpass, false, false, true).finishCompile();
            this.translucentOffscreenPipeline = this.compilePipeline(this.offscreenSubpass, true, false, true).finishCompile();
            if (lodOverlapFillerEnabled()) {
                this.opaqueFillerOffscreenPipeline = this.compilePipeline(this.offscreenSubpass, false, true, true).finishCompile();
            }
            Logger.info("Voxy native offscreen pipelines compiled");
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy native offscreen pipeline creation failed", t);
        }
    }

    private void ensureCompositePipeline(RenderPassLayout.Subpass subpass) {
        if (this.compositePipeline != null && this.compositePipelineSubpass != null && this.compositePipelineSubpass.equals(subpass)) return;
        if (this.compositePipeline != null) this.compositePipeline.close();
        this.compositePipeline = null;
        try {
            String vertexSource = """
                    #version 450
                    void main() {
                        vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0;
                        gl_Position = vec4(p, 0.0, 1.0);
                    }
                    """;
            String fragmentSource = """
                    #version 450
                    layout(set = 0, binding = 0) uniform sampler2D voxyColor;
                    layout(set = 0, binding = 1) uniform sampler2D voxyLinearDepth;
                    layout(push_constant) uniform VoxyCompositeConstants {
                        vec4 baseDepth; // x = base projection M22, y = base M32, z = vanilla margin
                    } pc;
                    layout(location = 0) out vec4 outColor;
                    void main() {
                        ivec2 p = ivec2(gl_FragCoord.xy);
                        vec4 color = texelFetch(voxyColor, p, 0);
                        if (color.a <= 0.0) discard;
                        float d = texelFetch(voxyLinearDepth, p, 0).r;
                        if (d <= 0.0) discard;
                        d += pc.baseDepth.z;
                        //Positive epsilon keeps far Voxy pixels from being overwritten by the
                        //improved-fog sky blit at depth 0 later in the main pass.
                        gl_FragDepth = max(1.0e-9, clamp(pc.baseDepth.y / d - pc.baseDepth.x, 0.0, 1.0));
                        outColor = color;
                    }
                    """;
            byte[] vertexSpv = compileGlsl("voxy_native_composite.vert", vertexSource, Shaderc.shaderc_glsl_vertex_shader);
            byte[] fragmentSpv = compileGlsl("voxy_native_composite.frag", fragmentSource, Shaderc.shaderc_glsl_fragment_shader);
            SpvModule vertexModule = null;
            SpvModule fragmentModule = null;
            try {
                vertexModule = this.createSpirvModule("voxy_native_composite.vert", vertexSpv, ShaderType.VERTEX);
                fragmentModule = this.createSpirvModule("voxy_native_composite.frag", fragmentSpv, ShaderType.FRAGMENT);
                var createInfo = new CompiledRenderPipeline.CreateInfo(
                        "Voxy native offscreen composite",
                        List.of(vertexModule, fragmentModule),
                        List.of(),
                        List.of(),
                        List.of(
                                new CompiledRenderPipeline.CreateInfo.Uniform("voxyColor", 0, 0, UniformType.COMBINED_IMAGE_SAMPLER, null),
                                new CompiledRenderPipeline.CreateInfo.Uniform("voxyLinearDepth", 0, 1, UniformType.COMBINED_IMAGE_SAMPLER, null)
                        ),
                        16,
                        new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, true),
                        PolygonMode.FILL,
                        false,
                        List.of(new ColorTargetState(BlendFunction.TRANSLUCENT_PREMULTIPLIED_ALPHA)),
                        PrimitiveTopology.TRIANGLES,
                        subpass
                );
                this.compositePipeline = this.device.compilePipeline(createInfo).finishCompile();
                this.compositePipelineSubpass = subpass;
                Logger.info("Voxy native offscreen composite pipeline compiled");
            } finally {
                if (vertexModule != null) vertexModule.close();
                if (fragmentModule != null) fragmentModule.close();
            }
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy native offscreen composite pipeline creation failed", t);
        }
    }

    private void ensureOffscreenTarget(int width, int height) {
        if (this.offscreenColorTexture != null && width == this.offscreenWidth && height == this.offscreenHeight) return;
        this.closeOffscreenTarget();
        this.offscreenColorTexture = this.device.createTexture(() -> "Voxy native offscreen colour",
                GpuTexture.USAGE_RENDER_ATTACHMENT | GpuTexture.USAGE_TEXTURE_BINDING,
                GpuFormat.RGBA8_UNORM, width, height, 1, 1);
        this.offscreenColorView = this.device.createTextureView(this.offscreenColorTexture);
        this.offscreenLinearDepthTexture = this.device.createTexture(() -> "Voxy native offscreen linear depth",
                GpuTexture.USAGE_RENDER_ATTACHMENT | GpuTexture.USAGE_TEXTURE_BINDING,
                GpuFormat.R32_FLOAT, width, height, 1, 1);
        this.offscreenLinearDepthView = this.device.createTextureView(this.offscreenLinearDepthTexture);
        this.offscreenDepthTexture = this.device.createTexture(() -> "Voxy native offscreen depth",
                GpuTexture.USAGE_RENDER_ATTACHMENT | GpuTexture.USAGE_TEXTURE_BINDING,
                GpuFormat.D32_FLOAT, width, height, 1, 1);
        this.offscreenDepthView = this.device.createTextureView(this.offscreenDepthTexture);
        this.offscreenWidth = width;
        this.offscreenHeight = height;
    }

    private void closeOffscreenTarget() {
        if (this.offscreenColorView != null) { try { this.offscreenColorView.close(); } catch (Throwable ignored) {} this.offscreenColorView = null; }
        if (this.offscreenLinearDepthView != null) { try { this.offscreenLinearDepthView.close(); } catch (Throwable ignored) {} this.offscreenLinearDepthView = null; }
        if (this.offscreenDepthView != null) { try { this.offscreenDepthView.close(); } catch (Throwable ignored) {} this.offscreenDepthView = null; }
        if (this.offscreenColorTexture != null) { try { this.offscreenColorTexture.close(); } catch (Throwable ignored) {} this.offscreenColorTexture = null; }
        if (this.offscreenLinearDepthTexture != null) { try { this.offscreenLinearDepthTexture.close(); } catch (Throwable ignored) {} this.offscreenLinearDepthTexture = null; }
        if (this.offscreenDepthTexture != null) { try { this.offscreenDepthTexture.close(); } catch (Throwable ignored) {} this.offscreenDepthTexture = null; }
        this.offscreenWidth = 0;
        this.offscreenHeight = 0;
    }

    public FogParameters getLastFogParameters() {
        return this.lastFogParameters;
    }

    public void renderOffscreen(Matrix4f mvp, double cameraX, double cameraY, double cameraZ, FogParameters fog,
                                float baseProjM22, float baseProjM32,
                                float forwardX, float forwardY, float forwardZ, int width, int height,
                                float projectionM11) {
        if (this.closed || this.failed || !offscreenEnabled()) return;
        try {
            if (!this.offscreenLogged) {
                this.offscreenLogged = true;
                Logger.info("Voxy native offscreen path: enabled (" + width + "x" + height + ")");
            }
            this.ensureOffscreenTarget(width, height);
            this.ensureOffscreenPipelines();
            if (this.opaqueOffscreenPipeline == null || this.translucentOffscreenPipeline == null) return;
            var builder = RenderPassDescriptor.builder(this.offscreenLayout);
            builder.withAttachment(this.offscreenColorView, new org.joml.Vector4f(0.0f, 0.0f, 0.0f, 0.0f));
            builder.withAttachment(this.offscreenLinearDepthView, new org.joml.Vector4f(0.0f, 0.0f, 0.0f, 0.0f));
            builder.withAttachment(this.offscreenDepthView, 0.0f);
            try (RenderPass pass = this.device.createCommandEncoder().createRenderPass(builder.build())) {
                this.renderGeometry(pass, mvp, cameraX, cameraY, cameraZ, fog, baseProjM22, baseProjM32,
                        forwardX, forwardY, forwardZ, true, projectionM11);
            }
            this.offscreenRenderedSinceComposite = true;
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy native offscreen render failed", t);
        }
    }

    public void renderComposite(RenderPass pass, float baseProjM22, float baseProjM32, FogParameters fog) {
        if (fog != null) this.lastFogParameters = fog;
        if (this.closed || this.failed || !offscreenEnabled() || !this.offscreenRenderedSinceComposite
                || this.offscreenColorView == null || this.offscreenLinearDepthView == null) {
            return;
        }
        this.ensureCompositePipeline(pass.activeSubpass());
        if (this.compositePipeline == null) return;
        this.compositeConstants.clear();
        this.compositeConstants.putFloat(baseProjM22).putFloat(baseProjM32).putFloat(vanillaDepthMargin()).putFloat(0.0f);
        this.compositeConstants.flip();
        pass.setPipeline(this.compositePipeline);
        pass.pushConstants(this.compositeConstants);
        var nearest = com.mojang.blaze3d.systems.RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST);
        pass.setUniform("voxyColor", this.offscreenColorView, nearest);
        pass.setUniform("voxyLinearDepth", this.offscreenLinearDepthView, nearest);
        pass.draw(3, 1, 0, 0);
        this.offscreenRenderedSinceComposite = false;
    }

    private static boolean lodOverlapFillerEnabled() {
        //Experimental and disabled by default: drawing the coarse LOD parent behind fine
        //geometry makes it visible through alpha-cutout foliage and was reported as dark
        //"shadow" patches on the ground. Opt in only for seam experiments.
        return Boolean.getBoolean("voxy.nativeVulkan.enableLodOverlapFiller")
                && !Boolean.getBoolean("voxy.nativeVulkan.disableLodOverlapFiller");
    }

    private static float subDivisionSizeScale() {
        //Voxy's screen-space hierarchy scales the distance at which a node is refined by
        //1/subDivisionSize. The native renderer still uses distance-based refinement, so apply
        //the same tuning factor to its thresholds as an approximation: default 64 -> 1.0,
        //larger values refine less (coarser), smaller values refine more.
        try {
            float size = me.cortex.voxy.client.config.VoxyConfig.CONFIG.subDivisionSize;
            if (!(size > 0.0f) || !Float.isFinite(size)) return 1.0f;
            return Math.max(0.25f, Math.min(4.0f, 64.0f / size));
        } catch (Throwable ignored) {
            return 1.0f;
        }
    }

    private static float lod1RefineRadius() {
        if (Boolean.getBoolean("voxy.nativeVulkan.disableLod1Refinement")) return 0.0f;
        float radius;
        try {
            radius = Float.parseFloat(System.getProperty("voxy.nativeVulkan.lod1RefineRadius", "256"));
        } catch (Throwable ignored) {
            radius = 256.0f;
        }
        return radius * subDivisionSizeScale();
    }

    private static float lod0RefineRadius() {
        if (Boolean.getBoolean("voxy.nativeVulkan.disableLod0Refinement")) return 0.0f;
        float radius;
        try {
            radius = Float.parseFloat(System.getProperty("voxy.nativeVulkan.lod0RefineRadius", "192"));
        } catch (Throwable ignored) {
            radius = 192.0f;
        }
        return radius * subDivisionSizeScale();
    }

    private static float lod2RefineRadius() {
        if (Boolean.getBoolean("voxy.nativeVulkan.disableLod2Refinement")) return 0.0f;
        float radius;
        try {
            radius = Float.parseFloat(System.getProperty("voxy.nativeVulkan.lod2RefineRadius", "512"));
        } catch (Throwable ignored) {
            radius = 512.0f;
        }
        return radius * subDivisionSizeScale();
    }

    private static float lod3RefineRadius() {
        if (Boolean.getBoolean("voxy.nativeVulkan.disableLod3Refinement")) return 0.0f;
        float radius;
        try {
            radius = Float.parseFloat(System.getProperty("voxy.nativeVulkan.lod3RefineRadius", "1024"));
        } catch (Throwable ignored) {
            radius = 1024.0f;
        }
        return radius * subDivisionSizeScale();
    }

    private static boolean lod3PlusEnabled() {
        //Allow stored LOD3/LOD4 sections to be requested and used as roots, descending from LOD4
        //instead of always starting the tree at LOD2. Enabled by default after normal/zoomed GL
        //parity tests; pass -Dvoxy.nativeVulkan.lod3Plus=false for the old LOD2-root-only mode.
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.lod3Plus", "true"));
    }

    public static boolean offscreenEnabled() {
        //The native path needs its own Voxy depth buffer for correct ordering beyond the vanilla
        //far plane. It has been validated against GL at near, zoomed and >2048 isolated views;
        //pass -Dvoxy.nativeVulkan.offscreen=false to force the old shared-pass fallback.
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.offscreen", "true"));
    }

    private static RenderPassLayout createOffscreenLayout() {
        var builder = RenderPassLayout.builder("Voxy native offscreen");
        var color = builder.withAttachment(GpuFormat.RGBA8_UNORM);
        var linear = builder.withAttachment(GpuFormat.R32_FLOAT);
        var depth = builder.withAttachment(GpuFormat.D32_FLOAT);
        var subpass = builder.withSubpass("main");
        subpass.withColorAttachment(color);
        subpass.withColorAttachment(linear);
        subpass.withDepthAttachment(depth);
        return builder.build();
    }

    private static float nativeRenderRadius() {
        //By default follow Voxy's own LOD range: the menu's displayed chunk distance is
        //sectionRenderDistance*32, i.e. sectionRenderDistance*512 blocks. The offscreen path
        //keeps its own depth buffer, so this is no longer limited by the vanilla far plane.
        //-Dvoxy.nativeVulkan.renderRadius still overrides it explicitly.
        float value;
        String explicit = System.getProperty("voxy.nativeVulkan.renderRadius");
        if (explicit != null) {
            try {
                value = Float.parseFloat(explicit);
            } catch (Throwable ignored) {
                value = 8192.0f;
            }
        } else {
            value = 8192.0f;
            try {
                value = me.cortex.voxy.client.config.VoxyConfig.CONFIG.sectionRenderDistance * 512.0f;
            } catch (Throwable ignored) {
                //Keep Voxy's default 16 sections -> 8192 blocks.
            }
            if (!offscreenEnabled()) {
                //The old shared-pass fallback cannot safely order geometry beyond the vanilla
                //far plane; keep its historic 1536-block cap unless the user overrides it.
                value = Math.min(value, 1536.0f);
            }
        }
        return Math.max(256.0f, Math.min(32768.0f, value));
    }

    private static boolean radialMaskEnabled() {
        return !Boolean.getBoolean("voxy.nativeVulkan.disableRadialMask");
    }

    private static boolean lod0OccluderEnabled() {
        //Voxy GL's hierarchical traversal renders only visible LOD0 sections at close/zoomed views;
        //the native distance tree otherwise draws far LOD1/LOD2 geometry behind near translucent
        //LOD0 surfaces. This is enabled by default; pass -Dvoxy.nativeVulkan.lod0Occluder=false
        //to restore the old draw order for A/B diagnostics.
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.lod0Occluder", "true"));
    }

    private static boolean screenSpaceLodEnabled() {
        //Match Voxy GL's hierarchical traversal: subdivide a node when its projected screen
        //area exceeds subDivisionSize^2 pixels. The old fixed world-space refinement radii
        //were only a low-FOV approximation and made zoomed views use LOD1/LOD2 where GL
        //uses LOD0, which exposed LOD seams against vanilla terrain. Set false to compare
        //against the legacy distance-based tree.
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.screenSpaceLod", "true"));
    }

    private void requestStoredSectionsNear(double cameraX, double cameraZ) {
        //Always scan the stored set: newly ingested sections are added on the render thread
        //by drainDirtySections even when the camera has not moved. With lod3Plus, request
        //stored LOD2/3/4 nodes so the higher-level tree has meshes and child existence data.
        int maxLvl = lod3PlusEnabled() ? WorldEngine.MAX_LOD_LAYER : 2;
        boolean rootOnly = lod3PlusEnabled();
        float radius = nativeRenderRadius();
        int totalRequested = 0;
        int[] requestedByLvl = new int[WorldEngine.MAX_LOD_LAYER + 1];
        for (int lvl = 2; lvl <= maxLvl; lvl++) {
            float half = 16.0f * (1 << lvl);
            float requestRadius = radius + half * 2.0f;
            float radiusSq = requestRadius * requestRadius;
            var iterator = this.storedByLevel[lvl].iterator();
            while (iterator.hasNext()) {
                long key = iterator.nextLong();
                //Only pre-request stored roots. The selection tree requests children on demand
                //when a root is visible/within its refinement radius; this avoids pre-building
                //every stored LOD2/3/4 section when renderRadius is large.
                if (rootOnly && !this.isStoredRoot(key, lvl)) continue;
                float cx = (WorldEngine.getX(key) << (5 + lvl)) + half;
                float cz = (WorldEngine.getZ(key) << (5 + lvl)) + half;
                float dx = cx - (float) cameraX;
                float dz = cz - (float) cameraZ;
                if (dx * dx + dz * dz > radiusSq) continue;
                if (this.requestedByLevel[lvl].add(key)) {
                    this.renderGen.enqueueTask(key);
                    requestedByLvl[lvl]++;
                    totalRequested++;
                }
            }
        }

        if (totalRequested > 0) {
            StringBuilder counts = new StringBuilder();
            for (int lvl = 2; lvl <= maxLvl; lvl++) {
                if (counts.length() > 0) counts.append(", ");
                counts.append("L").append(lvl).append('=').append(requestedByLvl[lvl]);
            }
            Logger.info("Voxy textured native requested " + totalRequested + " stored sections ("
                    + (rootOnly ? "roots; " : "") + counts + ")");
        }
    }

    private void requestSection(long key, int lvl) {
        if (this.requestedByLevel[lvl].add(key)) {
            this.renderGen.enqueueTask(key);
        }
    }

    private static long makeChildPosition(long basePos, int childIdx) {
        int lvl = WorldEngine.getLevel(basePos);
        return WorldEngine.getWorldSectionId(lvl - 1,
                (WorldEngine.getX(basePos) << 1) | (childIdx & 1),
                (WorldEngine.getY(basePos) << 1) | ((childIdx >> 2) & 1),
                (WorldEngine.getZ(basePos) << 1) | ((childIdx >> 1) & 1));
    }

    private boolean isStoredRoot(long key, int lvl) {
        if (lvl >= WorldEngine.MAX_LOD_LAYER) return true;
        long parent = WorldEngine.getWorldSectionId(lvl + 1,
                WorldEngine.getX(key) >> 1, WorldEngine.getY(key) >> 1, WorldEngine.getZ(key) >> 1);
        return !this.storedByLevel[lvl + 1].contains(parent);
    }

    private boolean sectionFullyInsideMask(long key, float camX, float camZ, float maskRadius) {
        if (maskRadius <= 0.0f) return false;
        int lvl = WorldEngine.getLevel(key);
        int cellScale = 1 << lvl;
        float centerX = (WorldEngine.getX(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerZ = (WorldEngine.getZ(key) << (5 + lvl)) + 16.0f * cellScale;
        float half = 16.0f * cellScale;
        float farX = Math.abs(centerX - camX) + half;
        float farZ = Math.abs(centerZ - camZ) + half;
        return farX * farX + farZ * farZ < maskRadius * maskRadius;
    }

    private boolean sectionWithinRefineRadius(long key, float camX, float camZ, float radius) {
        int lvl = WorldEngine.getLevel(key);
        int cellScale = 1 << lvl;
        float centerX = (WorldEngine.getX(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerZ = (WorldEngine.getZ(key) << (5 + lvl)) + 16.0f * cellScale;
        float half = 16.0f * cellScale;
        float nearX = Math.max(0.0f, Math.abs(centerX - camX) - half);
        float nearZ = Math.max(0.0f, Math.abs(centerZ - camZ) - half);
        return nearX * nearX + nearZ * nearZ <= radius * radius;
    }

    private float sectionNearestDistanceSq(long key, float camX, float camY, float camZ) {
        int lvl = WorldEngine.getLevel(key);
        int cellScale = 1 << lvl;
        float centerX = (WorldEngine.getX(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerY = (WorldEngine.getY(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerZ = (WorldEngine.getZ(key) << (5 + lvl)) + 16.0f * cellScale;
        float half = 16.0f * cellScale;
        float dx = Math.max(0.0f, Math.abs(centerX - camX) - half);
        float dy = Math.max(0.0f, Math.abs(centerY - camY) - half);
        float dz = Math.max(0.0f, Math.abs(centerZ - camZ) - half);
        return dx * dx + dy * dy + dz * dz;
    }

    private float sectionNearestHorizontalSq(long key, float camX, float camZ) {
        int lvl = WorldEngine.getLevel(key);
        int cellScale = 1 << lvl;
        float centerX = (WorldEngine.getX(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerZ = (WorldEngine.getZ(key) << (5 + lvl)) + 16.0f * cellScale;
        float half = 16.0f * cellScale;
        float nearX = Math.max(0.0f, Math.abs(centerX - camX) - half);
        float nearZ = Math.max(0.0f, Math.abs(centerZ - camZ) - half);
        return nearX * nearX + nearZ * nearZ;
    }

    private static float cross2(float aX, float aY, float bX, float bY) {
        return Math.abs(aX * bY - aY * bX);
    }

    /**
     * CPU mirror of Voxy GL's hierarchical/screenspace.glsl AABB test.
     *
     * <p>Returns a negative value when the section AABB is entirely outside the left/right/
     * top/bottom frustum planes or behind the camera, {@link Float#POSITIVE_INFINITY} when
     * it crosses the camera/near plane and needs conservative subdivision, otherwise the
     * projected cube area in pixels squared. The area is computed from the 8 projected
     * corners with the same 6-face cross-product formula GL uses, so zooming (which changes
     * the projection matrix, not the viewport) automatically refines farther.</p>
     */
    private float nodeScreenArea(long key, int level, float[] mvp, float camX, float camY, float camZ,
                                 int viewportWidth, int viewportHeight) {
        float half = 16.0f * (1 << level);
        float centerX = (WorldEngine.getX(key) << (5 + level)) + half - camX;
        float centerY = (WorldEngine.getY(key) << (5 + level)) + half - camY;
        float centerZ = (WorldEngine.getZ(key) << (5 + level)) + half - camZ;
        float x0 = centerX - half, x1 = centerX + half;
        float y0 = centerY - half, y1 = centerY + half;
        float z0 = centerZ - half, z1 = centerZ + half;

        //Matrix4f/float[16] is column-major.
        float m00 = mvp[0], m01 = mvp[4], m02 = mvp[8],  m03 = mvp[12];
        float m10 = mvp[1], m11 = mvp[5], m12 = mvp[9],  m13 = mvp[13];
        float m30 = mvp[3], m31 = mvp[7], m32 = mvp[11], m33 = mvp[15];

        float[] sx = this.selectionScreenX8;
        float[] sy = this.selectionScreenY8;
        boolean anyFront = false;
        boolean anyBehind = false;
        boolean allLeft = true, allRight = true, allTop = true, allBottom = true;
        int idx = 0;
        for (int corner = 0; corner < 8; corner++) {
            float x = ((corner & 1) != 0) ? x1 : x0;
            float y = ((corner & 2) != 0) ? y1 : y0;
            float z = ((corner & 4) != 0) ? z1 : z0;
            float clipW = m30 * x + m31 * y + m32 * z + m33;
            if (clipW > 0.0f) {
                anyFront = true;
                float clipX = m00 * x + m01 * y + m02 * z + m03;
                float clipY = m10 * x + m11 * y + m12 * z + m13;
                allLeft &= clipX < -clipW;
                allRight &= clipX > clipW;
                allTop &= clipY > clipW;
                allBottom &= clipY < -clipW;
                float invW = 1.0f / clipW;
                sx[idx] = (clipX * invW) * 0.5f + 0.5f;
                sy[idx] = (clipY * invW) * 0.5f + 0.5f;
            } else {
                anyBehind = true;
            }
            idx++;
        }
        if (!anyFront) return -1.0f;
        //A node straddling the camera plane can project to infinity; subdivide conservatively
        //rather than risk culling visible geometry. It will fall back to its parent if children
        //are unavailable.
        if (anyBehind) return Float.POSITIVE_INFINITY;
        if (allLeft || allRight || allTop || allBottom) return -1.0f;

        //Same 6-face projected area as screenspace.glsl (corner bit order x=bit0,y=bit1,z=bit2).
        float area = 0.0f;
        float aX = sx[1] - sx[0], aY = sy[1] - sy[0]; //p100-p000
        float bX = sx[2] - sx[0], bY = sy[2] - sy[0]; //p010-p000
        float cX = sx[4] - sx[0], cY = sy[4] - sy[0]; //p001-p000
        area += cross2(aX, aY, bX, bY);
        area += cross2(aX, aY, cX, cY);
        area += cross2(cX, cY, bX, bY);
        aX = sx[6] - sx[7]; aY = sy[6] - sy[7]; //p011-p111
        bX = sx[5] - sx[7]; bY = sy[5] - sy[7]; //p101-p111
        cX = sx[3] - sx[7]; cY = sy[3] - sy[7]; //p110-p111
        area += cross2(aX, aY, bX, bY);
        area += cross2(aX, aY, cX, cY);
        area += cross2(cX, cY, bX, bY);
        area *= 0.5f;
        return area * (float) Math.max(1, viewportWidth) * (float) Math.max(1, viewportHeight);
    }

    /**
     * Frees LOD meshes that are beyond the current refinement radii / render radius. Without
     * this, flying around accumulates meshes in VRAM. Evicted nodes are simply requested
     * again through the normal selection tree if the camera returns.
     */
    private void maybeEvictDistantDetail(float camX, float camZ, it.unimi.dsi.fastutil.longs.LongArrayList selected,
                                         it.unimi.dsi.fastutil.longs.LongArrayList fillers,
                                         boolean screenSpaceLod, float projectionM11, int viewportHeight, float subDivisionSize) {
        float dx = camX - this.lastEvictCamX;
        float dz = camZ - this.lastEvictCamZ;
        if (!Float.isNaN(this.lastEvictCamX) && dx * dx + dz * dz < 64.0f * 64.0f && (this.renderCalls % 120) != 0) return;
        this.lastEvictCamX = camX;
        this.lastEvictCamZ = camZ;
        float lod1Radius = lod1RefineRadius();
        float lod0Radius = lod0RefineRadius();
        float lod1Limit = lod1Radius > 0.0f ? lod1Radius + 128.0f : 0.0f;
        if (lod0Radius > 0.0f) lod1Limit = Math.max(lod1Limit, lod0Radius + 64.0f);
        if (lod1Limit > 0.0f) lod1Limit += 64.0f;
        float lod0Limit = lod0Radius > 0.0f ? lod0Radius + 128.0f : 0.0f;
        if (screenSpaceLod && projectionM11 > 0.0f && subDivisionSize > 0.0f) {
            //The legacy eviction radii were tuned for the old fixed-distance tree. Screen-space
            //refinement needs LOD0/1 meshes much farther away (especially with a narrow FOV),
            //so evicting by the old radius makes an edge node lose its fine children and fall
            //back to the parent while turning. Retain them using the live projection scale.
            float pixelScale = 0.5f * Math.max(1, viewportHeight) * Math.abs(projectionM11);
            float collapseScale = (float) Math.sqrt(Math.max(0.25f, 1.0f - SCREEN_LOD_COLLAPSE_HYSTERESIS));
            float retentionMargin = 1.5f;
            float maxRetain = nativeRenderRadius() + 512.0f;
            float screenLod0Limit = Math.min(maxRetain,
                    64.0f * pixelScale / subDivisionSize * retentionMargin / collapseScale);
            float screenLod1Limit = Math.min(maxRetain,
                    128.0f * pixelScale / subDivisionSize * retentionMargin / collapseScale);
            lod0Limit = Math.max(lod0Limit, screenLod0Limit);
            lod1Limit = Math.max(lod1Limit, screenLod1Limit);
        }
        var selectedSet = new it.unimi.dsi.fastutil.longs.LongOpenHashSet(selected);
        for (int i = 0; i < fillers.size(); i++) selectedSet.add(fillers.getLong(i));
        var toRemove = new it.unimi.dsi.fastutil.longs.LongArrayList();
        for (var entry : this.builtChildExistence.entrySet()) {
            long key = entry.getKey();
            int lvl = WorldEngine.getLevel(key);
            float limit = lvl == 0 ? lod0Limit : (lvl == 1 ? lod1Limit : nativeRenderRadius() + 512.0f);
            if (limit > 0.0f && this.sectionNearestHorizontalSq(key, camX, camZ) <= limit * limit) continue;
            if (selectedSet.contains(key)) continue;
            toRemove.add(key);
        }
        for (int i = 0; i < toRemove.size(); i++) {
            long key = toRemove.getLong(i);
            int lvl = WorldEngine.getLevel(key);
            this.builtChildExistence.remove(key);
            this.requestedByLevel[lvl].remove(key);
            this.lodExpanded.remove(key);
            NativeSectionMesh mesh = this.meshes.remove(key);
            if (mesh != null) mesh.close();
            this.evictedSections++;
        }
    }

    /**
     * Recursively collects the sections to draw for one LOD node. Returns true when the node's
     * volume is fully covered by the collected keys (either the node itself or all required
     * children), false when something is still building/unavailable so the parent must render
     * its own coarser mesh as a fallback.
     */
    private boolean collectNode(long key, int level, float camX, float camY, float camZ, float maskRadius,
                                float lod1RefineRadius, float lod0RefineRadius,
                                float[] mvp, int viewportWidth, int viewportHeight,
                                float screenAreaThresholdPx, boolean screenSpaceLod,
                                it.unimi.dsi.fastutil.longs.LongArrayList out,
                                it.unimi.dsi.fastutil.longs.LongArrayList fillers) {
        float screenArea = Float.NaN;
        if (screenSpaceLod) {
            screenArea = this.nodeScreenArea(key, level, mvp, camX, camY, camZ, viewportWidth, viewportHeight);
            if (screenArea < 0.0f) {
                //Outside the lateral/vertical view frustum (or entirely behind the camera).
                //Treat it as covered so a parent is not forced to render just because one
                //of its children is off-screen.
                return true;
            }
        }
        Byte ceObj = this.builtChildExistence.get(key);
        if (ceObj == null) {
            this.requestSection(key, level);
            return false;
        }
        byte ce = ceObj;
        boolean hasMesh = this.meshes.containsKey(key);
        boolean wantDescend = false;
        if (level > 0 && ce != 0) {
            if (!hasMesh) {
                //Voxy semantics: a node without a mesh must try its children.
                wantDescend = true;
            } else if (screenSpaceLod) {
                //Match GL's screenspace.glsl: subdivide while the projected node area is
                //larger than subDivisionSize^2 pixels. This uses the live projection, so
                //FOV/zoom changes naturally choose finer LODs while zoomed. Once expanded,
                //keep the fine state until the area falls well below the threshold. The
                //per-node state is persistent (including while offscreen), otherwise a node
                //at the view edge loses its state every frame and flaps parent/child.
                boolean wasExpanded = this.lodExpanded.contains(key);
                float threshold = screenAreaThresholdPx * (wasExpanded ? 1.0f - SCREEN_LOD_COLLAPSE_HYSTERESIS : 1.0f);
                wantDescend = screenArea > threshold;
            } else {
                float radius = switch (level) {
                    case 4 -> lod3RefineRadius();
                    case 3 -> lod2RefineRadius();
                    case 2 -> lod1RefineRadius;
                    case 1 -> lod0RefineRadius;
                    default -> 0.0f;
                };
                wantDescend = radius > 0.0f && this.sectionWithinRefineRadius(key, camX, camZ, radius);
            }
        }
        if (screenSpaceLod) {
            if (wantDescend) this.lodExpanded.add(key);
            else this.lodExpanded.remove(key);
        }
        if (wantDescend) {
            var children = new it.unimi.dsi.fastutil.longs.LongArrayList();
            boolean allChildrenOk = true;
            for (int i = 0; i < 8; i++) {
                if ((ce & (1 << i)) == 0) continue;
                long child = makeChildPosition(key, i);
                if (this.sectionFullyInsideMask(child, camX, camZ, maskRadius)) continue;
                if (!this.collectNode(child, level - 1, camX, camY, camZ, maskRadius, lod1RefineRadius, lod0RefineRadius,
                        mvp, viewportWidth, viewportHeight, screenAreaThresholdPx, screenSpaceLod, children, fillers)) {
                    allChildrenOk = false;
                }
            }
            if (allChildrenOk) {
                out.addAll(children);
                if (lodOverlapFillerEnabled() && hasMesh) fillers.add(key);
                return true;
            }
        }
        if (hasMesh) {
            out.add(key);
            return true;
        }
        //No mesh and no existing children: the node's volume is empty, which still counts as
        //covered. If children exist but could not be collected, report failure so the parent
        //can fall back to its coarser mesh.
        return ce == 0;
    }

    private void selectSections(float camX, float camY, float camZ,
                                float maxDistance, float vanillaDistanceSq, float maskRadius,
                                float[] mvp, int viewportWidth, int viewportHeight,
                                float screenAreaThresholdPx, boolean screenSpaceLod,
                                it.unimi.dsi.fastutil.longs.LongArrayList selected,
                                it.unimi.dsi.fastutil.longs.LongArrayList fillers) {
        float lod1Radius = lod1RefineRadius();
        float lod0Radius = lod0RefineRadius();
        boolean useHigherRoots = lod3PlusEnabled();
        int maxRootLvl = useHigherRoots ? WorldEngine.MAX_LOD_LAYER : 2;
        for (int rootLvl = maxRootLvl; rootLvl >= 2; rootLvl--) {
            var iterator = this.storedByLevel[rootLvl].iterator();
            while (iterator.hasNext()) {
                long root = iterator.nextLong();
                if (useHigherRoots && !this.isStoredRoot(root, rootLvl)) continue;
                if (!this.shouldDrawSection(root, camX, camY, camZ, maxDistance, vanillaDistanceSq)) continue;
                this.collectNode(root, rootLvl, camX, camY, camZ, maskRadius, lod1Radius, lod0Radius,
                        mvp, viewportWidth, viewportHeight, screenAreaThresholdPx, screenSpaceLod, selected, fillers);
            }
        }
        if (!this.selectionOverlapWarned && !selected.isEmpty()) {
            //Self-check: a selection must never contain both a section and one of its ancestors,
            //otherwise two LOD levels of the same volume would be drawn and z-fight.
            var selectedSet = new it.unimi.dsi.fastutil.longs.LongOpenHashSet(selected);
            //Far-range diagnostics: are stored LOD4 roots beyond 2048 being requested, built and
            //selected at all? This distinguishes selection gaps from draw/composite problems.
            int farRoots = 0, farShould = 0, farBuilt = 0, farMeshed = 0, farSelected = 0;
            for (var it4 = this.storedByLevel[WorldEngine.MAX_LOD_LAYER].iterator(); it4.hasNext(); ) {
                long k = it4.nextLong();
                if (!this.isStoredRoot(k, WorldEngine.MAX_LOD_LAYER)) continue;
                float d2 = this.sectionNearestDistanceSq(k, camX, camY, camZ);
                if (d2 <= 2048.0f * 2048.0f) continue;
                farRoots++;
                if (this.shouldDrawSection(k, camX, camY, camZ, maxDistance, vanillaDistanceSq)) farShould++;
                if (this.builtChildExistence.containsKey(k)) farBuilt++;
                if (this.meshes.containsKey(k)) farMeshed++;
                if (selectedSet.contains(k)) farSelected++;
            }
            this.diagFarRoots = farRoots;
            this.diagFarRootsShould = farShould;
            this.diagFarRootsBuilt = farBuilt;
            this.diagFarRootsMeshed = farMeshed;
            this.diagFarRootsSelected = farSelected;
            int selectedFar = 0; float maxNearest = 0.0f;
            for (int i = 0; i < selected.size(); i++) {
                float d2 = this.sectionNearestDistanceSq(selected.getLong(i), camX, camY, camZ);
                float d = (float) Math.sqrt(d2);
                if (d > 2048.0f) selectedFar++;
                if (d > maxNearest) maxNearest = d;
            }
            this.diagSelectedFar2048 = selectedFar;
            this.diagSelectedMaxNearest = maxNearest;
            outer:
            for (int i = 0; i < selected.size(); i++) {
                long key = selected.getLong(i);
                int lvl = WorldEngine.getLevel(key);
                while (lvl < WorldEngine.MAX_LOD_LAYER) {
                    long parent = WorldEngine.getWorldSectionId(lvl + 1,
                            WorldEngine.getX(key) >> 1, WorldEngine.getY(key) >> 1, WorldEngine.getZ(key) >> 1);
                    if (selectedSet.contains(parent)) {
                        Logger.warn("Voxy native LOD selection overlaps parent " + WorldEngine.pprintPos(parent)
                                + " and child " + WorldEngine.pprintPos(key));
                        this.selectionOverlapWarned = true;
                        break outer;
                    }
                    key = parent;
                    lvl++;
                }
            }
        }
    }

    public void render(RenderPass pass, Matrix4f mvp, double cameraX, double cameraY, double cameraZ, FogParameters fog,
                       float baseProjM22, float baseProjM32,
                       float forwardX, float forwardY, float forwardZ, float projectionM11) {
        this.renderGeometry(pass, mvp, cameraX, cameraY, cameraZ, fog, baseProjM22, baseProjM32,
                forwardX, forwardY, forwardZ, false, projectionM11);
    }

    private void renderGeometry(RenderPass pass, Matrix4f mvp, double cameraX, double cameraY, double cameraZ, FogParameters fog,
                                float baseProjM22, float baseProjM32,
                                float forwardX, float forwardY, float forwardZ, boolean offscreen, float projectionM11) {
        if (this.closed || this.failed) return;
        this.renderCalls++;
        this.requestStoredSectionsNear(cameraX, cameraZ);
        if (this.meshes.isEmpty()) return;
        if (offscreen) {
            this.ensureOffscreenPipelines();
        } else {
            this.ensurePipelines(pass);
        }
        CompiledRenderPipeline opaquePipeline = offscreen ? this.opaqueOffscreenPipeline : this.opaquePipeline;
        CompiledRenderPipeline translucentPipeline = offscreen ? this.translucentOffscreenPipeline : this.translucentPipeline;
        CompiledRenderPipeline opaqueFillerPipeline = offscreen ? this.opaqueFillerOffscreenPipeline : this.opaqueFillerPipeline;
        if (opaquePipeline == null || translucentPipeline == null || this.failed) return;
        if (!this.vanillaDepthMarginLogged) {
            this.vanillaDepthMarginLogged = true;
            Logger.info("Voxy native vanilla overlap depth margin: " + vanillaDepthMargin() + " blocks");
        }
        if (!this.lod0OccluderLogged) {
            this.lod0OccluderLogged = true;
            Logger.info("Voxy native LOD0 occluder pass: " + (lod0OccluderEnabled() ? "enabled" : "disabled"));
        }
        if (!this.lod3PlusLogged) {
            this.lod3PlusLogged = true;
            Logger.info("Voxy native LOD3/4 hierarchy: " + (lod3PlusEnabled() ? "enabled" : "disabled"));
        }
        if (!this.renderRadiusLogged) {
            this.renderRadiusLogged = true;
            Logger.info("Voxy native render radius cap: " + nativeRenderRadius() + " blocks");
        }

        int maxQuads = 0;
        for (NativeSectionMesh m : this.meshes.values()) {
            maxQuads = Math.max(maxQuads, Math.max(m.opaqueQuads, m.translucentQuads));
        }
        this.ensureIndexCapacity(Math.min(maxQuads, MAX_INDEX_QUADS));

        float maxDistance = 14312.0f;
        try {
            maxDistance = Math.max(2048.0f, (me.cortex.voxy.client.config.VoxyConfig.CONFIG.sectionRenderDistance * 32 + 4) * 1.7320508f * 16.0f);
        } catch (Throwable ignored) {
        }
        maxDistance = Math.min(maxDistance, nativeRenderRadius());
        //Match Voxy's OpenGL compositor fog: linear in view distance between the environmental
        //fog start/end, capped at max(vanillaRenderDistance, 320 blocks)*sqrt(3), scaled by alpha.
        var fogMode = me.cortex.voxy.client.config.VoxyConfig.CONFIG.getFogMode();
        float fogInvDelta = 0.0f, fogStartDelta = 0.0f, fogMaxAmount = 0.0f;
        float fr = 0.70f, fg = 0.80f, fb = 0.95f;
        if (fog != null && Float.isFinite(fog.red()) && Float.isFinite(fog.green()) && Float.isFinite(fog.blue())) {
            fr = Math.max(0.0f, Math.min(1.0f, fog.red()));
            fg = Math.max(0.0f, Math.min(1.0f, fog.green()));
            fb = Math.max(0.0f, Math.min(1.0f, fog.blue()));
        }
        if (fog != null && fogMode.hasFog) {
            float fStart = fog.environmentalStart();
            float fEnd = fog.environmentalEnd();
            if (Float.isFinite(fStart) && Float.isFinite(fEnd) && fEnd - fStart > 1.0f) {
                float invDelta = 1.0f / (fEnd - fStart);
                float startDelta = -fStart * invDelta;
                float endDistance = Math.max(VoxyRenderSystem.getVanillaRenderDistance(), 20.0f * 16.0f) * 1.7320508f;
                float maxAmount = Math.max(0.0f, Math.min(1.0f, endDistance * invDelta + startDelta));
                float alpha = Float.isFinite(fog.alpha()) ? Math.max(0.0f, Math.min(1.0f, fog.alpha())) : 1.0f;
                //Folding alpha into all three fog terms is equivalent to multiplying the clamped
                //fog factor by alpha (alpha is in [0,1]); the shader then needs no extra slot.
                fogInvDelta = invDelta * alpha;
                fogStartDelta = startDelta * alpha;
                fogMaxAmount = maxAmount * alpha;
            }
        }
        int fadePacked = 0;
        float fadeStart = 0.0f, fadeEnd = 0.0f;
        if (fogMode.hasFade) {
            try {
                //Same fade range as Voxy's OpenGL final blit (MODE=1, xz distance).
                float rd = me.cortex.voxy.client.config.VoxyConfig.CONFIG.sectionRenderDistance * 16.0f * 32.0f - 32.0f;
                float vanillaRd = VoxyRenderSystem.getVanillaRenderDistance();
                fadeStart = Math.max(vanillaRd, rd * 0.9f);
                fadeEnd = Math.max(vanillaRd, rd);
                if (fadeEnd > fadeStart + 0.5f) {
                    int fs = Math.max(0, Math.min(65535, Math.round(fadeStart)));
                    int fe = Math.max(0, Math.min(65535, Math.round(fadeEnd)));
                    fadePacked = (fs & 0xFFFF) | ((fe & 0xFFFF) << 16);
                }
            } catch (Throwable ignored) {
            }
        }
        if (!this.fogLogged) {
            this.fogLogged = true;
            Logger.info("Voxy native fog params: mode=" + fogMode
                    + " env=[" + (fog == null ? "null" : fog.environmentalStart() + ".." + fog.environmentalEnd())
                    + "] alpha=" + (fog == null ? "null" : fog.alpha()) + " colour=[" + fr + "," + fg + "," + fb
                    + "] invDelta=" + fogInvDelta + " startDelta=" + fogStartDelta + " max=" + fogMaxAmount
                    + " fade=[" + fadeStart + ".." + fadeEnd + "]");
        }

        float[] m = new float[16];
        float vanillaDistance = Math.max(64.0f, net.minecraft.client.Minecraft.getInstance().options.getEffectiveRenderDistance() * 16.0f - 4.0f);
        float vanillaDistanceSq = vanillaDistance * vanillaDistance;
        float radialMaskRadius = radialMaskEnabled() ? vanillaDistance : 0.0f;
        if (this.lightmapSampler == null) {
            this.lightmapSampler = com.mojang.blaze3d.systems.RenderSystem.getSamplerCache().getClampToEdge(FilterMode.LINEAR);
        }
        mvp.get(m);
        int selectionWidth;
        int selectionHeight;
        if (offscreen) {
            selectionWidth = Math.max(1, this.offscreenWidth);
            selectionHeight = Math.max(1, this.offscreenHeight);
        } else {
            var mainTarget = net.minecraft.client.Minecraft.getInstance().gameRenderer.mainRenderTarget();
            selectionWidth = Math.max(1, mainTarget.width);
            selectionHeight = Math.max(1, mainTarget.height);
        }
        float subDivisionSize = 64.0f;
        try {
            float configured = me.cortex.voxy.client.config.VoxyConfig.CONFIG.subDivisionSize;
            if (configured > 0.0f && Float.isFinite(configured)) subDivisionSize = configured;
        } catch (Throwable ignored) {
        }
        boolean screenSpaceLod = screenSpaceLodEnabled();
        float screenAreaThresholdPx = subDivisionSize * subDivisionSize;
        if (!this.screenSpaceLodLogged) {
            this.screenSpaceLodLogged = true;
            Logger.info("Voxy native LOD selection: " + (screenSpaceLod ? "screen-space" : "legacy-distance")
                    + ", subDivisionSize=" + subDivisionSize + ", viewport=" + selectionWidth + "x" + selectionHeight);
        }
        this.constants.clear();
        this.constants.asFloatBuffer().put(m);
        this.constants.position(64);
        this.constants.putFloat((float) cameraX).putFloat((float) cameraY).putFloat((float) cameraZ).putFloat(forwardX);
        this.constants.putFloat(fr).putFloat(fg).putFloat(fb).putFloat(forwardY);
        this.constants.putFloat(fogInvDelta).putFloat(fogStartDelta).putFloat(fogMaxAmount).putFloat(forwardZ);
        this.constants.putFloat(baseProjM22).putFloat(baseProjM32).putFloat(radialMaskRadius).putInt(fadePacked);
        this.constants.position(0);
        this.constants.limit(PIPELINE_PUSH_CONSTANTS);

        float camX = (float) cameraX, camY = (float) cameraY, camZ = (float) cameraZ;
        var lightmapView = net.minecraft.client.Minecraft.getInstance().gameRenderer.lightmap();

        java.util.HashMap<Long, Integer> topY = null;
        if (Boolean.getBoolean("voxy.nativeVulkan.topLayerOnly")) {
            topY = new java.util.HashMap<>();
            for (NativeSectionMesh mesh : this.meshes.values()) {
                long col = ((long) WorldEngine.getX(mesh.key) << 32) ^ (WorldEngine.getZ(mesh.key) & 0xFFFFFFFFL);
                int sy = WorldEngine.getY(mesh.key);
                Integer prev = topY.get(col);
                if (prev == null || sy > prev) topY.put(col, sy);
            }
        }
        final java.util.HashMap<Long, Integer> topFilter = topY;

        var selection = new it.unimi.dsi.fastutil.longs.LongArrayList();
        var fillers = new it.unimi.dsi.fastutil.longs.LongArrayList();
        this.selectSections(camX, camY, camZ, maxDistance, vanillaDistanceSq, radialMaskRadius,
                m, selectionWidth, selectionHeight, screenAreaThresholdPx, screenSpaceLod, selection, fillers);
        this.maybeEvictDistantDetail(camX, camZ, selection, fillers, screenSpaceLod, projectionM11, selectionHeight, subDivisionSize);

        boolean skipLod2 = Boolean.getBoolean("voxy.nativeVulkan.skipLod2Render");
        int maxDrawLod = Math.max(0, Math.min(WorldEngine.MAX_LOD_LAYER, Integer.getInteger("voxy.nativeVulkan.maxDrawLod", WorldEngine.MAX_LOD_LAYER)));
        pass.setIndexBuffer(this.indexBuffer, IndexType.INT);
        long drawnOpaque = 0, drawnTranslucent = 0, drawnQuadsOpaque = 0, drawnQuadsTranslucent = 0;
        long drawnFillers = 0, drawnQuadsFillers = 0;

        //Voxy's GL renderer sorts translucent sections far-to-near (buildtranslucents.comp with
        //1024 distance buckets). Drawing unsorted translucent geometry lets far LOD2 ice/water
        //blend over near LOD0/LOD1 surfaces, producing dark LOD-shaped patches.
        var translucentOrder = new it.unimi.dsi.fastutil.longs.LongArrayList(selection);
        if (!Boolean.getBoolean("voxy.nativeVulkan.disableTranslucentSort")) {
            translucentOrder.sort((long a, long b) -> Float.compare(
                    this.sectionNearestDistanceSq(b, camX, camY, camZ),
                    this.sectionNearestDistanceSq(a, camX, camY, camZ)));
        }

        if (lod0OccluderEnabled()) {
            //Voxy GL's hierarchical traversal does not render hidden far LOD sections behind the
            //visible LOD0 surface (at the fixed test view its stats show only LOD0 visible sections).
            //The native distance tree draws those far LOD1/LOD2 sections; because the near ice is
            //translucent they bled through as white crosses/dark bands. Draw LOD0 first, writing
            //depth for both opaque and translucent LOD0 geometry, then draw far LODs. The far
            //sections still appear where there is no nearer LOD0 depth, but hidden ones are culled.
            //Order: LOD0 opaque -> LOD0 translucent -> far opaque -> far translucent.
            for (int p = 0; p < 4; p++) {
                boolean translucentPass = (p == 1 || p == 3);
                boolean lod0Pass = (p <= 1);
                if (translucentPass) {
                    pass.setPipeline(translucentPipeline);
                } else {
                    pass.setPipeline(opaquePipeline);
                }
                pass.pushConstants(this.constants);
                pass.setUniform("blockAtlas", this.atlasView, this.atlasSampler);
                pass.setUniform("lightmap", lightmapView, this.lightmapSampler);
                var ordered = translucentPass ? translucentOrder : selection;
                for (int si = 0; si < ordered.size(); si++) {
                    long key = ordered.getLong(si);
                    int lvl = WorldEngine.getLevel(key);
                    if ((lvl == 0) != lod0Pass) continue;
                    if (skipLod2 && lvl == 2) continue;
                    if (lvl > maxDrawLod) continue;
                    NativeSectionMesh mesh = this.meshes.get(key);
                    if (mesh == null) continue;
                    if (translucentPass) {
                        if (mesh.translucentQuads <= 0 || mesh.translucentQuads > this.indexBufferQuads) continue;
                    } else {
                        if (mesh.opaqueQuads <= 0 || mesh.opaqueQuads > this.indexBufferQuads) continue;
                    }
                    if (topFilter != null) {
                        long col = ((long) WorldEngine.getX(mesh.key) << 32) ^ (WorldEngine.getZ(mesh.key) & 0xFFFFFFFFL);
                        Integer maxSy = topFilter.get(col);
                        if (maxSy == null || WorldEngine.getY(mesh.key) != maxSy) continue;
                    }
                    if (translucentPass) {
                        pass.setVertexBuffer(0, mesh.translucentBuffer.slice());
                        pass.drawIndexed(mesh.translucentQuads * 6, 1, 0, 0, 0);
                        drawnTranslucent++;
                        drawnQuadsTranslucent += mesh.translucentQuads;
                    } else {
                        pass.setVertexBuffer(0, mesh.opaqueBuffer.slice());
                        pass.drawIndexed(mesh.opaqueQuads * 6, 1, 0, 0, 0);
                        drawnOpaque++;
                        drawnQuadsOpaque += mesh.opaqueQuads;
                    }
                }
            }
        } else {
            pass.setPipeline(opaquePipeline);
            pass.pushConstants(this.constants);
            pass.setUniform("blockAtlas", this.atlasView, this.atlasSampler);
            pass.setUniform("lightmap", lightmapView, this.lightmapSampler);
            for (int si = 0; si < selection.size(); si++) {
                long key = selection.getLong(si);
                NativeSectionMesh mesh = this.meshes.get(key);
                if (mesh == null) continue;
                if (skipLod2 && WorldEngine.getLevel(key) == 2) continue;
                if (WorldEngine.getLevel(key) > maxDrawLod) continue;
                if (mesh.opaqueQuads <= 0 || mesh.opaqueQuads > this.indexBufferQuads) continue;
                if (topFilter != null) {
                    long col = ((long) WorldEngine.getX(mesh.key) << 32) ^ (WorldEngine.getZ(mesh.key) & 0xFFFFFFFFL);
                    Integer maxSy = topFilter.get(col);
                    if (maxSy == null || WorldEngine.getY(mesh.key) != maxSy) continue;
                }
                pass.setVertexBuffer(0, mesh.opaqueBuffer.slice());
                pass.drawIndexed(mesh.opaqueQuads * 6, 1, 0, 0, 0);
                drawnOpaque++;
                drawnQuadsOpaque += mesh.opaqueQuads;
            }

            if (!fillers.isEmpty() && opaqueFillerPipeline != null) {
                //Draw coarser LOD parents behind the fine children. Their depth is biased farther in
                //the fragment shader so they only fill cracks/seams, never overwrite fine surfaces.
                pass.setPipeline(opaqueFillerPipeline);
                pass.pushConstants(this.constants);
                pass.setUniform("blockAtlas", this.atlasView, this.atlasSampler);
                pass.setUniform("lightmap", lightmapView, this.lightmapSampler);
                for (int fi = 0; fi < fillers.size(); fi++) {
                    long key = fillers.getLong(fi);
                    NativeSectionMesh mesh = this.meshes.get(key);
                    if (mesh == null) continue;
                    if (WorldEngine.getLevel(key) > maxDrawLod) continue;
                    if (mesh.opaqueQuads <= 0 || mesh.opaqueQuads > this.indexBufferQuads) continue;
                    if (topFilter != null) {
                        long col = ((long) WorldEngine.getX(mesh.key) << 32) ^ (WorldEngine.getZ(mesh.key) & 0xFFFFFFFFL);
                        Integer maxSy = topFilter.get(col);
                        if (maxSy == null || WorldEngine.getY(mesh.key) != maxSy) continue;
                    }
                    pass.setVertexBuffer(0, mesh.opaqueBuffer.slice());
                    pass.drawIndexed(mesh.opaqueQuads * 6, 1, 0, 0, 0);
                    drawnFillers++;
                    drawnQuadsFillers += mesh.opaqueQuads;
                }
            }

            pass.setPipeline(translucentPipeline);
            pass.pushConstants(this.constants);
            pass.setUniform("blockAtlas", this.atlasView, this.atlasSampler);
            pass.setUniform("lightmap", lightmapView, this.lightmapSampler);
            for (int si = 0; si < translucentOrder.size(); si++) {
                long key = translucentOrder.getLong(si);
                NativeSectionMesh mesh = this.meshes.get(key);
                if (mesh == null) continue;
                if (skipLod2 && WorldEngine.getLevel(key) == 2) continue;
                if (WorldEngine.getLevel(key) > maxDrawLod) continue;
                if (mesh.translucentQuads <= 0 || mesh.translucentQuads > this.indexBufferQuads) continue;
                if (topFilter != null) {
                    long col = ((long) WorldEngine.getX(mesh.key) << 32) ^ (WorldEngine.getZ(mesh.key) & 0xFFFFFFFFL);
                    Integer maxSy = topFilter.get(col);
                    if (maxSy == null || WorldEngine.getY(mesh.key) != maxSy) continue;
                }
                pass.setVertexBuffer(0, mesh.translucentBuffer.slice());
                pass.drawIndexed(mesh.translucentQuads * 6, 1, 0, 0, 0);
                drawnTranslucent++;
                drawnQuadsTranslucent += mesh.translucentQuads;
            }
        }
        this.drawnOpaque = drawnOpaque;
        this.drawnTranslucent = drawnTranslucent;
        this.drawnQuadsOpaque = drawnQuadsOpaque;
        this.drawnQuadsTranslucent = drawnQuadsTranslucent;
        this.drawnFillers = drawnFillers;
        this.drawnQuadsFillers = drawnQuadsFillers;
    }

    private long drawnOpaque, drawnTranslucent, drawnQuadsOpaque, drawnQuadsTranslucent;
    private long drawnFillers, drawnQuadsFillers;
    private int diagFarRoots, diagFarRootsShould, diagFarRootsBuilt, diagFarRootsMeshed, diagFarRootsSelected;
    private int diagSelectedFar2048;
    private float diagSelectedMaxNearest;

    private boolean shouldDrawSection(long key, float camX, float camY, float camZ, float maxDistance, float vanillaDistanceSq) {
        int lvl = WorldEngine.getLevel(key);
        int cellScale = 1 << lvl;
        float centerX = (WorldEngine.getX(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerY = (WorldEngine.getY(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerZ = (WorldEngine.getZ(key) << (5 + lvl)) + 16.0f * cellScale;
        float dx = centerX - camX;
        float dy = centerY - camY;
        float dz = centerZ - camZ;
        float halfExtent = 16.0f * cellScale;
        float nearestX = Math.max(0.0f, Math.abs(dx) - halfExtent);
        float nearestY = Math.max(0.0f, Math.abs(dy) - halfExtent);
        float nearestZ = Math.max(0.0f, Math.abs(dz) - halfExtent);
        if (nearestX * nearestX + nearestY * nearestY + nearestZ * nearestZ > maxDistance * maxDistance) return false;
        if (Boolean.getBoolean("voxy.nativeVulkan.disableVanillaSkip")) return true;
        if (radialMaskEnabled()) {
            //The fragment shader discards anything inside the vanilla render radius, so only skip
            //sections that are completely inside that radius. Sections straddling the boundary
            //must still be drawn, otherwise a wide hole opens up and exposes the underground layers.
            float farX = Math.abs(dx) + halfExtent;
            float farZ = Math.abs(dz) + halfExtent;
            float mask = (float) Math.sqrt(vanillaDistanceSq);
            return farX * farX + farZ * farZ >= mask * mask;
        }
        return nearestX * nearestX + nearestY * nearestY + nearestZ * nearestZ >= vanillaDistanceSq;
    }

    public void addDebugInfo(List<String> debug) {
        StringBuilder levels = new StringBuilder();
        for (int lvl = 0; lvl <= WorldEngine.MAX_LOD_LAYER; lvl++) {
            if (this.uploadedSectionsByLevel[lvl] == 0) continue;
            if (levels.length() > 0) levels.append(' ');
            levels.append('L').append(lvl).append('=').append(this.uploadedSectionsByLevel[lvl]).append('/').append(this.uploadedQuadsByLevel[lvl]).append("q");
        }
        debug.add("[Native Vulkan textured] sections=" + this.meshes.size() + " drawn=" + (this.drawnOpaque + this.drawnTranslucent)
                + " quads=" + (this.drawnQuadsOpaque + this.drawnQuadsTranslucent) + " fillers=" + this.drawnFillers
                + "/" + this.drawnQuadsFillers + "q pendingBuilt=" + this.queuedBuilt.get()
                + " decoded=" + this.decodedSections + " uploaded=" + this.uploadedSections + " evicted=" + this.evictedSections
                + " levels[" + levels + "]"
                + " farRoots[s=" + this.diagFarRoots + ",d=" + this.diagFarRootsShould + ",b=" + this.diagFarRootsBuilt
                + ",m=" + this.diagFarRootsMeshed + ",sel=" + this.diagFarRootsSelected + "]"
                + " selFar2048=" + this.diagSelectedFar2048 + " maxSelDist=" + (int) this.diagSelectedMaxNearest
                + " subDivScale=" + subDivisionSizeScale() + " refine=[l3=" + lod3RefineRadius()
                + ",l2=" + lod2RefineRadius() + ",l1=" + lod1RefineRadius() + ",l0=" + lod0RefineRadius() + "]"
                + " screenLod=" + (screenSpaceLodEnabled() ? "on" : "off")
                + (this.failed ? " FAILED" : ""));
    }

    public void close() {
        if (this.closed) return;
        this.closed = true;
        BuiltSection built;
        while ((built = this.builtQueue.poll()) != null) built.free();
        for (NativeSectionMesh mesh : this.meshes.values()) {
            try { mesh.close(); } catch (Throwable ignored) {}
        }
        this.meshes.clear();
        if (this.indexBuffer != null) { try { this.indexBuffer.close(); } catch (Throwable ignored) {} this.indexBuffer = null; }
        if (this.opaquePipeline != null) { try { this.opaquePipeline.close(); } catch (Throwable ignored) {} this.opaquePipeline = null; }
        if (this.translucentPipeline != null) { try { this.translucentPipeline.close(); } catch (Throwable ignored) {} this.translucentPipeline = null; }
        if (this.opaqueFillerPipeline != null) { try { this.opaqueFillerPipeline.close(); } catch (Throwable ignored) {} this.opaqueFillerPipeline = null; }
        if (this.opaqueOffscreenPipeline != null) { try { this.opaqueOffscreenPipeline.close(); } catch (Throwable ignored) {} this.opaqueOffscreenPipeline = null; }
        if (this.translucentOffscreenPipeline != null) { try { this.translucentOffscreenPipeline.close(); } catch (Throwable ignored) {} this.translucentOffscreenPipeline = null; }
        if (this.opaqueFillerOffscreenPipeline != null) { try { this.opaqueFillerOffscreenPipeline.close(); } catch (Throwable ignored) {} this.opaqueFillerOffscreenPipeline = null; }
        if (this.compositePipeline != null) { try { this.compositePipeline.close(); } catch (Throwable ignored) {} this.compositePipeline = null; }
        this.closeOffscreenTarget();
        if (this.atlasView != null) { try { this.atlasView.close(); } catch (Throwable ignored) {} this.atlasView = null; }
        if (this.atlasSampler != null) { try { this.atlasSampler.close(); } catch (Throwable ignored) {} this.atlasSampler = null; }
        if (this.atlasTexture != null) { try { this.atlasTexture.close(); } catch (Throwable ignored) {} this.atlasTexture = null; }
        Logger.info("Voxy textured native Vulkan renderer closed (uploaded sections: " + this.uploadedSections + ")");
    }

    private static final class NativeSectionMesh {
        final long key;
        final GpuBuffer opaqueBuffer;
        final int opaqueQuads;
        final GpuBuffer translucentBuffer;
        final int translucentQuads;

        NativeSectionMesh(long key, GpuBuffer opaqueBuffer, int opaqueQuads, GpuBuffer translucentBuffer, int translucentQuads) {
            this.key = key;
            this.opaqueBuffer = opaqueBuffer;
            this.opaqueQuads = opaqueQuads;
            this.translucentBuffer = translucentBuffer;
            this.translucentQuads = translucentQuads;
        }

        void close() {
            if (this.opaqueBuffer != null) this.opaqueBuffer.close();
            if (this.translucentBuffer != null) this.translucentBuffer.close();
        }
    }
}
