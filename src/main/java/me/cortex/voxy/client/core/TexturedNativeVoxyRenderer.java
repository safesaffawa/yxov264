package me.cortex.voxy.client.core;

import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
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
    private static final int PIPELINE_PUSH_CONSTANTS = 128;
    private static final int INITIAL_INDEX_QUADS = 65536;
    private static final int MAX_INDEX_QUADS = 1 << 21;
    //Global geometry storage for GPU indirect draws. Quads are RG32_UINT texels (8 bytes each);
    //section headers are three RG32_UINT texels (origin xyz/lod, quad offset/count).
    private static final int GLOBAL_QUAD_CAPACITY = Integer.getInteger("voxy.nativeVulkan.globalQuadCapacityQuads", 1 << 23);
    private static final int GLOBAL_HEADER_CAPACITY = Integer.getInteger("voxy.nativeVulkan.globalHeaderCapacity", 1 << 16);
    //GPU model/colour data layout: [6 cardinal light floats + 2 pad][model 16-word records][65536 colour words].
    private static final int MODEL_DATA_HEADER_WORDS = 8;
    private static final int MODEL_DATA_COLOUR_OFFSET = MODEL_DATA_HEADER_WORDS
            + NativeModelStorage.MAX_MODELS * NativeModelStorage.MODEL_WORDS;
    private static final int MODEL_DATA_WORDS = MODEL_DATA_COLOUR_OFFSET + NativeModelStorage.COLOUR_COUNT;
    //Screen-space LOD hysteresis: a node starts subdividing at the GL threshold, but once
    //expanded it only collapses back to its parent after its projected area falls well below
    //that threshold. The fine state is also remembered per node across frames/offscreen to
    //avoid parent/child flapping when the FOV or view edge moves.
    private static final float SCREEN_LOD_COLLAPSE_HYSTERESIS = 0.35f;
    //GPU traversal samples Hi-Z level 4 (a 16x16 footprint at 854x480). Generating deeper
    //levels is pure per-frame render-pass overhead until adaptive mip selection is wired in.
    private static final int HIZ_MAX_LEVELS = 4;
    private static final int GPU_TRAVERSAL_MAX_NODES = 32768;

    private final WorldEngine world;
    private final ModelBakerySubsystem modelService;
    private final RenderGenerationService renderGen;
    private final NativeModelStorage modelStorage;
    private final GpuDevice device;

    private final it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap<NativeSectionMesh> meshes =
            new it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap<>();
    private final ConcurrentLinkedQueue<BuiltSection> builtQueue = new ConcurrentLinkedQueue<>();
    //Child-existence mask of every requested section whose build result arrived (including empty
    //meshes). Used to drive the LOD2 -> LOD1 refinement tree on the render thread.
    private final it.unimi.dsi.fastutil.longs.Long2ByteOpenHashMap builtChildExistence =
            new it.unimi.dsi.fastutil.longs.Long2ByteOpenHashMap();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet[] storedByLevel = new it.unimi.dsi.fastutil.longs.LongOpenHashSet[WorldEngine.MAX_LOD_LAYER + 1];
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet[] requestedByLevel = new it.unimi.dsi.fastutil.longs.LongOpenHashSet[WorldEngine.MAX_LOD_LAYER + 1];
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet lodExpanded = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();

    private final ByteBuffer constants = ByteBuffer.allocateDirect(PIPELINE_PUSH_CONSTANTS).order(ByteOrder.nativeOrder());

    private GpuBuffer indexBuffer;
    private int indexBufferQuads;
    private GpuBuffer globalQuads;
    private GpuBuffer globalSections;
    private int globalQuadCapacity;
    private int globalHeaderCapacity;
    private int globalQuadNext;
    private int globalHeaderNext;
    private int geometryFrame;
    private final java.util.TreeMap<Long, Integer> freeQuadRanges = new java.util.TreeMap<>();
    private final java.util.ArrayDeque<Integer> freeHeaders = new java.util.ArrayDeque<>();
    private final java.util.ArrayList<GeometryRelease> geometryReleases = new java.util.ArrayList<>();
    private GpuBuffer modelDataBuffer;
    private long uploadedModelDataVersion = Long.MIN_VALUE;
    private final float[] uploadedCardinal = new float[6];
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
    //GPU Hi-Z pyramid (max view-depth reduction). Foundation for GPU traversal/occlusion.
    private RenderPassLayout hiZLayout;
    private RenderPassLayout.Subpass hiZSubpass;
    private CompiledRenderPipeline hiZPipeline;
    private GpuSampler hiZSampler;
    private final GpuTexture[] hiZTextures = new GpuTexture[HIZ_MAX_LEVELS + 1];
    private final GpuTextureView[] hiZViews = new GpuTextureView[HIZ_MAX_LEVELS + 1];
    private int hiZLevels;
    private int hiZWidth, hiZHeight;
    private boolean hiZLogged;
    private boolean hiZDebugScheduled;
    private VulkanComputeProbe computeProbe;
    private boolean computeProbeDone;
    private final float[] lastTraversalMvp = new float[16];
    private float lastTraversalCamX, lastTraversalCamY, lastTraversalCamZ;
    private float lastTraversalForwardX, lastTraversalForwardY, lastTraversalForwardZ;
    private int lastTraversalViewportW, lastTraversalViewportH;
    private float lastTraversalThresholdPx, lastTraversalMaskRadius, lastTraversalMaxDistance;
    private int lastCpuSelectedCount;
    private boolean lastTraversalValid;
    private VulkanTraversalProbe traversalProbe;
    private boolean traversalProbeDone;
    private long[] traversalNodeKeys;
    private long[] lastLoggedGpuKeys;
    private boolean gpuIndirectLogged;
    private VulkanGpuTraversal gpuTraversal;
    private GpuTextureView gpuTraversalView;
    private final java.util.ArrayList<VulkanGpuTraversal> retiredGpuTraversals = new java.util.ArrayList<>();
    private boolean gpuIndirectReady;
    private int gpuTraversalNodeCount;
    private boolean recordGpuNodes;
    private final int[] gpuNodeWordsScratch = new int[GPU_TRAVERSAL_MAX_NODES * 12];
    private final int[] gpuNodeWordsReordered = new int[GPU_TRAVERSAL_MAX_NODES * 12];
    private int gpuNodeCount;
    private boolean gpuNodeOverflow;
    private int gpuCpuSelectedCount;
    private final int[] gpuSortPositions = new int[GPU_TRAVERSAL_MAX_NODES];
    private final float[] gpuSortSelectionDistances = new float[GPU_TRAVERSAL_MAX_NODES];
    private final int[] gpuSortNewOrder = new int[GPU_TRAVERSAL_MAX_NODES];
    private final int[] gpuSortRemap = new int[GPU_TRAVERSAL_MAX_NODES];
    private final boolean[] gpuSortUsed = new boolean[GPU_TRAVERSAL_MAX_NODES];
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
    private final boolean debugTiming = Boolean.getBoolean("voxy.nativeVulkan.debugTiming");
    private long dbgNodeTableNs, dbgPrepareNs, dbgCpuSelectionNs, dbgHiZNs, dbgGpuDrawNs, dbgRenderNs;
    private int dbgTimingFrames;
    private long decodedSections;
    private long decodedQuads;
    private long uploadedSections;
    private long decodedOpaqueQuads;
    private long decodedTranslucentQuads;
    private final int[] uploadedSectionsByLevel = new int[WorldEngine.MAX_LOD_LAYER + 1];
    private final long[] uploadedQuadsByLevel = new long[WorldEngine.MAX_LOD_LAYER + 1];
    private final int[] selectedSectionsByLevel = new int[WorldEngine.MAX_LOD_LAYER + 1];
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
        this.globalQuadCapacity = GLOBAL_QUAD_CAPACITY;
        this.globalHeaderCapacity = GLOBAL_HEADER_CAPACITY;
        this.globalQuads = this.device.createBuffer(() -> "Voxy native global quad buffer",
                GpuBuffer.USAGE_UNIFORM_TEXEL_BUFFER | GpuBuffer.USAGE_COPY_DST | GpuBuffer.USAGE_COPY_SRC,
                (long) this.globalQuadCapacity * 8L);
        this.globalSections = this.device.createBuffer(() -> "Voxy native global section headers",
                GpuBuffer.USAGE_UNIFORM_TEXEL_BUFFER | GpuBuffer.USAGE_COPY_DST | GpuBuffer.USAGE_COPY_SRC,
                (long) this.globalHeaderCapacity * 24L);
        this.offscreenLayout = createOffscreenLayout();
        this.offscreenSubpass = this.offscreenLayout.subpass(0);
        this.hiZLayout = createHiZLayout();
        this.hiZSubpass = this.hiZLayout.subpass(0);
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

    private float[] currentCardinalValues() {
        var c = this.cardinalLighting;
        return new float[] { c.down(), c.up(), c.north(), c.south(), c.west(), c.east() };
    }

    private void uploadModelDataIfNeeded() {
        if (this.closed || this.failed) return;
        float[] cardinal = this.currentCardinalValues();
        long version = this.modelStorage.getDataVersion();
        if (this.modelDataBuffer != null && version == this.uploadedModelDataVersion) {
            boolean same = true;
            for (int i = 0; i < 6; i++) {
                if (this.uploadedCardinal[i] != cardinal[i]) { same = false; break; }
            }
            if (same) return;
        }
        ByteBuffer buffer = MemoryUtil.memAlloc(MODEL_DATA_WORDS * Integer.BYTES).order(ByteOrder.nativeOrder());
        GpuBuffer next = null;
        try {
            for (int i = 0; i < 6; i++) buffer.putFloat(cardinal[i]);
            buffer.putFloat(0.0f).putFloat(0.0f);
            for (int value : this.modelStorage.getModelData()) buffer.putInt(value);
            for (int value : this.modelStorage.getColourData()) buffer.putInt(value);
            buffer.flip();
            next = this.device.createBuffer(() -> "Voxy native compact model data", GpuBuffer.USAGE_UNIFORM_TEXEL_BUFFER, buffer);
        } finally {
            MemoryUtil.memFree(buffer);
        }
        GpuBuffer old = this.modelDataBuffer;
        this.modelDataBuffer = next;
        this.uploadedModelDataVersion = version;
        System.arraycopy(cardinal, 0, this.uploadedCardinal, 0, 6);
        if (old != null) old.close();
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
            this.geometryFrame++;
            this.processGeometryReleases();
            var level = net.minecraft.client.Minecraft.getInstance().level;
            if (level != null) this.cardinalLighting = level.cardinalLighting();
            this.modelService.tick(0);
            this.uploadDirtyAtlasTiles();
            this.uploadModelDataIfNeeded();
            this.drainDirtySections();
            this.drainBuiltSections();
            long hiZStart = this.debugTiming ? System.nanoTime() : 0L;
            this.recordHiZ();
            if (this.debugTiming) this.dbgHiZNs += System.nanoTime() - hiZStart;
            this.runDebugComputeProbe();
            this.runDebugGpuTraversal();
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
        NativeQuadDecoder.Decoded decoded = NativeQuadDecoder.decode(built, this.modelStorage);
        if (decoded.isEmpty()) {
            NativeSectionMesh old = this.meshes.remove(key);
            if (old != null) this.scheduleGeometryRelease(old);
            this.decodedSections++;
            return;
        }
        this.ensureIndexCapacity(Math.min(MAX_INDEX_QUADS,
                Math.max(decoded.opaqueQuadCount(), decoded.translucentQuadCount())));
        GlobalGeometryAllocation opaque = null;
        GlobalGeometryAllocation translucent = null;
        if (decoded.opaqueQuadCount() > 0) {
            opaque = this.uploadGlobalMesh(key, decoded.opaqueQuads());
        }
        if (decoded.translucentQuadCount() > 0) {
            translucent = this.uploadGlobalMesh(key, decoded.translucentQuads());
        }
        NativeSectionMesh old = this.meshes.put(key, new NativeSectionMesh(key, opaque, decoded.opaqueQuadCount(),
                translucent, decoded.translucentQuadCount()));
        if (old != null) this.scheduleGeometryRelease(old);
        this.decodedSections++;
        this.uploadedSections++;
        this.decodedQuads += decoded.opaqueQuadCount() + decoded.translucentQuadCount();
        this.decodedOpaqueQuads += decoded.opaqueQuadCount();
        this.decodedTranslucentQuads += decoded.translucentQuadCount();
        int lvl = WorldEngine.getLevel(key);
        this.uploadedSectionsByLevel[lvl]++;
        this.uploadedQuadsByLevel[lvl] += decoded.opaqueQuadCount() + decoded.translucentQuadCount();
    }

    private record GlobalGeometryAllocation(int headerIndex, int quadOffset) {}

    private static final class GeometryRelease {
        final int releaseFrame;
        final int headerA, offsetA, countA;
        final int headerB, offsetB, countB;

        GeometryRelease(int releaseFrame, int headerA, int offsetA, int countA,
                        int headerB, int offsetB, int countB) {
            this.releaseFrame = releaseFrame;
            this.headerA = headerA;
            this.offsetA = offsetA;
            this.countA = countA;
            this.headerB = headerB;
            this.offsetB = offsetB;
            this.countB = countB;
        }
    }

    private int allocateHeaderIndex() {
        if (!this.freeHeaders.isEmpty()) return this.freeHeaders.poll();
        if (this.globalHeaderNext >= this.globalHeaderCapacity) {
            this.growGlobalSections(this.globalHeaderNext + 1);
        }
        return this.globalHeaderNext++;
    }

    private int allocateQuadRange(int quads) {
        for (var entry : this.freeQuadRanges.entrySet()) {
            int length = entry.getValue();
            if (length >= quads) {
                long start = entry.getKey();
                this.freeQuadRanges.remove(start);
                if (length > quads) this.freeQuadRanges.put(start + quads, length - quads);
                return (int) start;
            }
        }
        if ((long) this.globalQuadNext + quads <= this.globalQuadCapacity) {
            int offset = this.globalQuadNext;
            this.globalQuadNext += quads;
            return offset;
        }
        this.growGlobalQuads(Math.max(this.globalQuadCapacity * 2, this.globalQuadNext + quads));
        int offset = this.globalQuadNext;
        this.globalQuadNext += quads;
        return offset;
    }

    private void releaseQuadRange(int offset, int count) {
        if (offset < 0 || count <= 0) return;
        long start = offset;
        long length = count;
        var floor = this.freeQuadRanges.floorEntry(start);
        if (floor != null && floor.getKey() + floor.getValue() == start) {
            start = floor.getKey();
            length += floor.getValue();
            this.freeQuadRanges.remove(floor.getKey());
        }
        var ceil = this.freeQuadRanges.ceilingEntry(start + length);
        if (ceil != null && start + length == ceil.getKey()) {
            length += ceil.getValue();
            this.freeQuadRanges.remove(ceil.getKey());
        }
        this.freeQuadRanges.put(start, (int) length);
    }

    private void growGlobalQuads(int minCapacity) {
        int newCapacity = Math.max(minCapacity, Math.max(1, this.globalQuadCapacity) * 2);
        if (newCapacity <= this.globalQuadCapacity) newCapacity = this.globalQuadCapacity + 1;
        GpuBuffer old = this.globalQuads;
        GpuBuffer next = this.device.createBuffer(() -> "Voxy native global quad buffer grown",
                GpuBuffer.USAGE_UNIFORM_TEXEL_BUFFER | GpuBuffer.USAGE_COPY_DST | GpuBuffer.USAGE_COPY_SRC,
                (long) newCapacity * 8L);
        long copyBytes = (long) this.globalQuadCapacity * 8L;
        this.device.createCommandEncoder().copyToBuffer(next.slice(0, copyBytes), old.slice(0, copyBytes));
        this.globalQuads = next;
        this.globalQuadCapacity = newCapacity;
        old.close();
        Logger.info("Voxy native global quad buffer grown to " + newCapacity + " quads");
    }

    private void growGlobalSections(int minCapacity) {
        int newCapacity = Math.max(minCapacity, Math.max(1, this.globalHeaderCapacity) * 2);
        if (newCapacity <= this.globalHeaderCapacity) newCapacity = this.globalHeaderCapacity + 1;
        GpuBuffer old = this.globalSections;
        GpuBuffer next = this.device.createBuffer(() -> "Voxy native global section headers grown",
                GpuBuffer.USAGE_UNIFORM_TEXEL_BUFFER | GpuBuffer.USAGE_COPY_DST | GpuBuffer.USAGE_COPY_SRC,
                (long) newCapacity * 24L);
        long copyBytes = (long) this.globalHeaderCapacity * 24L;
        this.device.createCommandEncoder().copyToBuffer(next.slice(0, copyBytes), old.slice(0, copyBytes));
        this.globalSections = next;
        this.globalHeaderCapacity = newCapacity;
        old.close();
        Logger.info("Voxy native global section header table grown to " + newCapacity + " headers");
    }

    private void scheduleGeometryRelease(NativeSectionMesh mesh) {
        if (mesh == null) return;
        int releaseFrame = this.geometryFrame + 4;
        if (mesh.opaqueHeader >= 0 || mesh.translucentHeader >= 0) {
            this.geometryReleases.add(new GeometryRelease(releaseFrame,
                    mesh.opaqueHeader, mesh.opaqueOffset, mesh.opaqueQuads,
                    mesh.translucentHeader, mesh.translucentOffset, mesh.translucentQuads));
        }
    }

    private void processGeometryReleases() {
        if (this.geometryReleases.isEmpty()) return;
        var iterator = this.geometryReleases.iterator();
        while (iterator.hasNext()) {
            GeometryRelease release = iterator.next();
            if (release.releaseFrame > this.geometryFrame) continue;
            iterator.remove();
            if (release.headerA >= 0) this.freeHeaders.add(release.headerA);
            this.releaseQuadRange(release.offsetA, release.countA);
            if (release.headerB >= 0) this.freeHeaders.add(release.headerB);
            this.releaseQuadRange(release.offsetB, release.countB);
        }
    }

    private GlobalGeometryAllocation uploadGlobalMesh(long key, byte[] rawQuads) {
        int quads = rawQuads.length / 8;
        if (quads <= 0) return null;
        int headerIndex = this.allocateHeaderIndex();
        int quadOffset = this.allocateQuadRange(quads);
        int lvl = WorldEngine.getLevel(key);
        float originX = (float) (WorldEngine.getX(key) << (5 + lvl));
        float originY = (float) (WorldEngine.getY(key) << (5 + lvl));
        float originZ = (float) (WorldEngine.getZ(key) << (5 + lvl));
        //Header layout: texel0 = origin XY, texel1 = origin Z + lod, texel2 = quad offset + count.
        ByteBuffer header = MemoryUtil.memAlloc(24).order(ByteOrder.nativeOrder());
        ByteBuffer quadsData = MemoryUtil.memAlloc(rawQuads.length).order(ByteOrder.nativeOrder());
        try {
            header.putFloat(originX).putFloat(originY)
                    .putFloat(originZ).putFloat((float) lvl)
                    .putInt(quadOffset).putInt(quads).flip();
            quadsData.put(rawQuads).flip();
            var encoder = this.device.createCommandEncoder();
            encoder.writeToBuffer(this.globalSections.slice((long) headerIndex * 24L, 24L), header);
            encoder.writeToBuffer(this.globalQuads.slice((long) quadOffset * 8L, rawQuads.length), quadsData);
        } finally {
            MemoryUtil.memFree(header);
            MemoryUtil.memFree(quadsData);
        }
        return new GlobalGeometryAllocation(headerIndex, quadOffset);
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
                //Vertex pulling: one 8-byte Voxy quad per texel (RG32_UINT) and a shared
                //6-index-per-quad buffer. The shader reconstructs all four corners, UVs,
                //model tint, light and LOD flags; no per-vertex buffer is used.
                layout(set = 0, binding = 2) uniform usamplerBuffer voxyQuads;
                layout(set = 0, binding = 3) uniform usamplerBuffer voxyModelData;
                layout(set = 0, binding = 4) uniform usamplerBuffer voxySections;
                layout(location = 0) out vec2 vUV;
                layout(location = 1) flat out vec4 vColor;
                layout(location = 2) flat out vec4 vTint;
                layout(location = 3) flat out uint vFlags;
                layout(location = 4) out float vFog;
                layout(location = 5) out float vWorldY;
                layout(location = 6) out float vViewDepth;
                layout(location = 7) out vec3 vRelPos;
                layout(location = 8) flat out vec2 vAtlasTile;
                layout(location = 9) flat out vec4 vFaceUV;
                layout(push_constant) uniform VoxyConstants {
                    mat4 mvp;
                    vec4 camPos;      // xyz = camera position, w = camera forward x
                    vec4 fogColor;    // rgb = fog colour, a = camera forward y
                    vec4 fogRange;    // x = fog invDelta, y = fog startDelta, z = max fog amount, w = camera forward z
                    vec4 depthParams; // x = base projection M22, y = base projection M32, z = radial vanilla mask radius, w = packed fade start/end
                } pc;

                //Keep these layout constants in sync with NativeModelStorage.
                const uint MODEL_HEADER_WORDS = 8u;
                const uint MODEL_WORDS = 16u;
                const uint MODEL_COUNT = 8192u;
                const uint COLOUR_COUNT = 65536u;
                const uint COLOUR_BASE = MODEL_HEADER_WORDS + MODEL_COUNT * MODEL_WORDS;

                vec3 swizzleData(uint axis, vec3 data) {
                    //Matches NativeQuadDecoder's old CPU swizzle helpers.
                    if (axis == 0u) return vec3(data.x, data.z, data.y);
                    if (axis == 1u) return vec3(data.x, data.y, data.z);
                    return vec3(data.z, data.x, data.y);
                }

                uint modelWord(uint modelId, uint word) {
                    return texelFetch(voxyModelData, int(MODEL_HEADER_WORDS + modelId * MODEL_WORDS + word)).x;
                }

                float cardinalValue(uint face) {
                    return uintBitsToFloat(texelFetch(voxyModelData, int(face)).x);
                }

                void main() {
                    int vertexIndex = gl_VertexIndex;
                    //Each draw passes its section header index as firstInstance; all draws share
                    //one global quad buffer so the same geometry can later be fed by GPU indirect
                    //commands without rebinding a vertex/texel buffer per section.
                    int headerBase = int(uint(gl_InstanceIndex) * 3u);
                    uvec4 header0 = texelFetch(voxySections, headerBase);
                    uvec4 header1 = texelFetch(voxySections, headerBase + 1);
                    uint quadBase = texelFetch(voxySections, headerBase + 2).x;
                    vec3 sectionOrigin = vec3(uintBitsToFloat(header0.x), uintBitsToFloat(header0.y), uintBitsToFloat(header1.x));
                    uint lodLevel = uint(uintBitsToFloat(header1.y) + 0.5);
                    float lodScale = float(1u << lodLevel);

                    uvec2 quad = texelFetch(voxyQuads, int(quadBase + (uint(vertexIndex) >> 2))).xy;
                    uint cornerId = uint(vertexIndex) & 3u;
                    vec2 cornerMask = vec2(float((cornerId >> 1u) & 1u), float(cornerId & 1u));

                    uint face = quad.x & 7u;
                    uint sizeU = ((quad.x >> 3) & 15u) + 1u;
                    uint sizeV = ((quad.x >> 7) & 15u) + 1u;
                    vec3 localPos = vec3(float((quad.x >> 21) & 31u), float((quad.x >> 16) & 31u), float((quad.x >> 11) & 31u));
                    uint modelId = (quad.x >> 26) | ((quad.y & 0x3FFu) << 6);
                    uint biomeId = (quad.y >> 14) & 0x1FFu;
                    uint lightId = (quad.y >> 23) & 0xFFu;

                    uint faceData = modelWord(modelId, face);
                    uint flagsA = modelWord(modelId, 6u);
                    uint tintColour = modelWord(modelId, 7u);
                    uint tintState = (faceData >> 24) & 3u;
                    if ((flagsA & 2u) != 0u) {
                        int colourIndex = int(tintColour) + int(biomeId);
                        tintColour = (colourIndex >= 0 && colourIndex < int(COLOUR_COUNT))
                                ? texelFetch(voxyModelData, int(COLOUR_BASE) + colourIndex).x
                                : 0xFFFFFFFFu;
                    }
                    bool tinted = tintState != 0u && tintColour != 0xFFFFFFFFu;
                    uint tintMode = tinted ? tintState : 0u;
                    vec3 tint = vec3(1.0);
                    if (tinted) {
                        tint = vec3(float((tintColour >> 16) & 255u), float((tintColour >> 8) & 255u), float(tintColour & 255u)) / 255.0;
                    }

                    float offU = float(faceData & 15u) / 16.0 - 0.00005;
                    float endU = (float((faceData >> 4) & 15u) / 16.0 + 0.0625) - offU;
                    float offV = float((faceData >> 8) & 15u) / 16.0 - 0.00005;
                    float endV = (float((faceData >> 12) & 15u) / 16.0 + 0.0625) - offV;
                    uint enc = (faceData >> 16) & 63u;
                    if (enc == 63u) enc = 64u;
                    float depthOffset = float(enc) / 64.0;
                    uint axis = face >> 1;
                    float depth = (face & 1u) == 0u ? depthOffset : 1.0 - depthOffset;

                    bool isTranslucent = (flagsA & 4u) != 0u;
                    bool isShaded = (flagsA & 8u) != 0u;
                    float directional = isShaded ? cardinalValue(face) : cardinalValue(1u);
                    uint directionalByte = uint(clamp(directional * 255.0 + 0.5, 0.0, 255.0));
                    uint alphaDiscard = (faceData >> 22) & 1u;
                    vFlags = alphaDiscard | (tintMode << 1) | (face << 3) | ((lodLevel & 7u) << 6)
                            | ((isShaded && !isTranslucent) ? (1u << 19) : 0u);
                    vColor = vec4(float(lightId) / 255.0, float(directionalByte) / 255.0, 0.0, 1.0);
                    vTint = vec4(tint, 1.0);

                    vec2 quadExtent = vec2(endU + float(sizeU - 1u), endV + float(sizeV - 1u));
                    vec3 basePoint = localPos + swizzleData(axis, vec3(offU, offV, depth));
                    vec3 localPoint = basePoint + swizzleData(axis, vec3(quadExtent * cornerMask, 0.0));
                    vec3 worldPos = sectionOrigin + localPoint * lodScale;

                    vUV = cornerMask * vec2(float(sizeU), float(sizeV));
                    uint faceTileX = (modelId & 31u) * 48u + (face >> 1u) * 16u;
                    uint faceTileY = (modelId >> 5u) * 32u + (face & 1u) * 16u;
                    vAtlasTile = vec2(float(faceTileX) / 1536.0, float(faceTileY) / 8192.0);
                    vFaceUV = vec4(offU, offV, endU, endV);

                    vec3 rel = worldPos - pc.camPos.xyz;
                    gl_Position = pc.mvp * vec4(rel, 1.0);
                    vec3 forward = vec3(pc.camPos.w, pc.fogColor.a, pc.fogRange.w);
                    vViewDepth = dot(forward, rel);
                    float dist = length(rel);
                    //Same environmental fog formula as Voxy's OpenGL compositor: linear in view
                    //distance from environmental start to end. The CPU folds FogParameters.alpha
                    //into fogRange, so no extra push-constant slot is needed.
                    float fog = clamp(fma(dist, pc.fogRange.x, pc.fogRange.y), 0.0, pc.fogRange.z);
                    vFog = fog;
                    vWorldY = worldPos.y;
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
                layout(location = 8) flat in vec2 vAtlasTile;
                layout(location = 9) flat in vec4 vFaceUV;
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
                    //All Voxy quads are compact 8-byte records now. vUV is the continuous
                    //block-unit UV (0..sizeU, 0..sizeV), vFaceUV is the model face sub-rect
                    //(offU, offV, endU, endV), and vAtlasTile is the face-tile origin. Rebuild
                    //the per-cell atlas UV here; this handles both full-face merged quads and
                    //partial-face models without expanding them on the CPU. Derivatives come
                    //from continuous vUV so tile boundaries do not create mip seams.
                    vec2 atlasSize = vec2(textureSize(blockAtlas, 0));
                    vec2 cellUV = fract(vUV);
                    vec2 faceUv = vFaceUV.xy + cellUV * vFaceUV.zw;
                    vec2 atlasUV = vAtlasTile + faceUv * (16.0 / atlasSize);
                    vec2 atlasDx = dFdx(vUV) * vFaceUV.zw * (16.0 / atlasSize);
                    vec2 atlasDy = dFdy(vUV) * vFaceUV.zw * (16.0 / atlasSize);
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
                    List.of(),
                    List.of(),
                    List.of(
                            new CompiledRenderPipeline.CreateInfo.Uniform("blockAtlas", 0, 0, UniformType.COMBINED_IMAGE_SAMPLER, null),
                            new CompiledRenderPipeline.CreateInfo.Uniform("lightmap", 0, 1, UniformType.COMBINED_IMAGE_SAMPLER, null),
                            new CompiledRenderPipeline.CreateInfo.Uniform("voxyQuads", 0, 2, UniformType.TEXEL_BUFFER, GpuFormat.RG32_UINT),
                            new CompiledRenderPipeline.CreateInfo.Uniform("voxyModelData", 0, 3, UniformType.TEXEL_BUFFER, GpuFormat.R32_UINT),
                            new CompiledRenderPipeline.CreateInfo.Uniform("voxySections", 0, 4, UniformType.TEXEL_BUFFER, GpuFormat.RG32_UINT)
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
        long renderTimingStart = this.debugTiming ? System.nanoTime() : 0L;
        try {
            if (!this.offscreenLogged) {
                this.offscreenLogged = true;
                Logger.info("Voxy native offscreen path: enabled (" + width + "x" + height + ")");
            }
            this.ensureOffscreenTarget(width, height);
            this.ensureOffscreenPipelines();
            if (this.opaqueOffscreenPipeline == null || this.translucentOffscreenPipeline == null) return;
            this.gpuIndirectReady = false;
            if (gpuIndirectEnabled()) {
                try {
                    this.prepareGpuTraversal(mvp, cameraX, cameraY, cameraZ,
                            forwardX, forwardY, forwardZ, width, height, projectionM11);
                } catch (Throwable t) {
                    this.gpuIndirectReady = false;
                    Logger.error("Voxy GPU traversal prepare failed; falling back to CPU draw", t);
                }
            }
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
        if (this.debugTiming) {
            this.dbgRenderNs += System.nanoTime() - renderTimingStart;
            this.debugLogTiming();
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

    private static RenderPassLayout createHiZLayout() {
        var builder = RenderPassLayout.builder("Voxy native Hi-Z");
        var color = builder.withAttachment(GpuFormat.R32_FLOAT);
        var subpass = builder.withSubpass("main");
        subpass.withColorAttachment(color);
        return builder.build();
    }

    private static boolean gpuHiZEnabled() {
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.gpuHiZ", "false")) || gpuIndirectEnabled();
    }

    private static boolean gpuIndirectEnabled() {
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.gpuIndirect", "true"));
    }

    /** Debug/benchmark helper: number of offscreen geometry frames submitted so far. */
    public long getDebugRenderCalls() {
        return this.renderCalls;
    }

    private static long timingAvgUs(long ns, int frames) {
        return frames <= 0 ? 0L : ns / ((long) frames * 1000L);
    }

    private void debugLogTiming() {
        this.dbgTimingFrames++;
        if ((this.dbgTimingFrames % 600) != 0) return;
        int frames = 600;
        Logger.info("Voxy timing avg us/frame over " + frames + ": nodeTable="
                + timingAvgUs(this.dbgNodeTableNs, frames)
                + ", prepare=" + timingAvgUs(this.dbgPrepareNs, frames)
                + ", cpuSelection=" + timingAvgUs(this.dbgCpuSelectionNs, frames)
                + ", hiZ=" + timingAvgUs(this.dbgHiZNs, frames)
                + ", gpuDraw=" + timingAvgUs(this.dbgGpuDrawNs, frames)
                + ", renderTotal=" + timingAvgUs(this.dbgRenderNs, frames));
        this.dbgNodeTableNs = 0L;
        this.dbgPrepareNs = 0L;
        this.dbgCpuSelectionNs = 0L;
        this.dbgHiZNs = 0L;
        this.dbgGpuDrawNs = 0L;
        this.dbgRenderNs = 0L;
    }

    private static boolean debugGpuTraversalEnabled() {
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.debugGpuTraversal", "false"));
    }

    private static boolean debugUseGpuTraversalEnabled() {
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.debugUseGpuTraversal", "false"));
    }

    private static boolean debugUseGpuIndirectEnabled() {
        return Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.debugUseGpuIndirect", "false"));
    }

    private void closeHiZ() {
        for (int i = 1; i <= HIZ_MAX_LEVELS; i++) {
            if (this.hiZViews[i] != null) { try { this.hiZViews[i].close(); } catch (Throwable ignored) {} this.hiZViews[i] = null; }
            if (this.hiZTextures[i] != null) { try { this.hiZTextures[i].close(); } catch (Throwable ignored) {} this.hiZTextures[i] = null; }
        }
        this.hiZLevels = 0;
        this.hiZWidth = 0;
        this.hiZHeight = 0;
        this.hiZDebugScheduled = false;
    }

    private void ensureHiZ(int width, int height) {
        if (this.hiZTextures[1] != null && this.hiZWidth == width && this.hiZHeight == height) return;
        this.closeHiZ();
        this.hiZWidth = width;
        this.hiZHeight = height;
        int w = width, h = height;
        int level = 1;
        while (level <= HIZ_MAX_LEVELS) {
            w = Math.max(1, w >> 1);
            h = Math.max(1, h >> 1);
            int l = level;
            GpuTexture texture = this.device.createTexture(() -> "Voxy native Hi-Z L" + l,
                    GpuTexture.USAGE_RENDER_ATTACHMENT | GpuTexture.USAGE_TEXTURE_BINDING | GpuTexture.USAGE_COPY_SRC,
                    GpuFormat.R32_FLOAT, w, h, 1, 1);
            this.hiZTextures[level] = texture;
            this.hiZViews[level] = this.device.createTextureView(texture);
            this.hiZLevels = level;
            if (w == 1 && h == 1) break;
            level++;
        }
    }

    private void ensureHiZPipeline() {
        if (this.hiZPipeline != null) return;
        try {
            if (this.hiZSampler == null) {
                this.hiZSampler = this.device.createSampler(AddressMode.CLAMP_TO_EDGE, AddressMode.CLAMP_TO_EDGE,
                        FilterMode.NEAREST, FilterMode.NEAREST, 1, OptionalDouble.empty());
            }
            String vertexSource = """
                    #version 450
                    void main() {
                        vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0;
                        gl_Position = vec4(p, 0.0, 1.0);
                    }
                    """;
            String fragmentSource = """
                    #version 450
                    layout(set = 0, binding = 0) uniform sampler2D hizSource;
                    layout(location = 0) out vec4 outColor;
                    void main() {
                        ivec2 dst = ivec2(gl_FragCoord.xy);
                        ivec2 srcSize = textureSize(hizSource, 0);
                        ivec2 base = dst * 2;
                        ivec2 last = srcSize - ivec2(1);
                        float d0 = texelFetch(hizSource, min(base, last), 0).r;
                        float d1 = texelFetch(hizSource, min(base + ivec2(1, 0), last), 0).r;
                        float d2 = texelFetch(hizSource, min(base + ivec2(0, 1), last), 0).r;
                        float d3 = texelFetch(hizSource, min(base + ivec2(1, 1), last), 0).r;
                        //0 means empty sky in the linear-depth target; treat it as far away
                        //for occlusion so empty pixels cannot make a node look occluded.
                        if (d0 <= 0.0) d0 = 1000000.0;
                        if (d1 <= 0.0) d1 = 1000000.0;
                        if (d2 <= 0.0) d2 = 1000000.0;
                        if (d3 <= 0.0) d3 = 1000000.0;
                        outColor = vec4(max(max(d0, d1), max(d2, d3)), 0.0, 0.0, 0.0);
                    }
                    """;
            byte[] vertexSpv = compileGlsl("voxy_native_hiz.vert", vertexSource, Shaderc.shaderc_glsl_vertex_shader);
            byte[] fragmentSpv = compileGlsl("voxy_native_hiz.frag", fragmentSource, Shaderc.shaderc_glsl_fragment_shader);
            SpvModule vertexModule = null;
            SpvModule fragmentModule = null;
            try {
                vertexModule = this.createSpirvModule("voxy_native_hiz.vert", vertexSpv, ShaderType.VERTEX);
                fragmentModule = this.createSpirvModule("voxy_native_hiz.frag", fragmentSpv, ShaderType.FRAGMENT);
                var createInfo = new CompiledRenderPipeline.CreateInfo(
                        "Voxy native Hi-Z",
                        List.of(vertexModule, fragmentModule),
                        List.of(),
                        List.of(),
                        List.of(new CompiledRenderPipeline.CreateInfo.Uniform("hizSource", 0, 0,
                                UniformType.COMBINED_IMAGE_SAMPLER, null)),
                        0,
                        new DepthStencilState(CompareOp.ALWAYS_PASS, false),
                        PolygonMode.FILL,
                        false,
                        List.of(ColorTargetState.DEFAULT),
                        PrimitiveTopology.TRIANGLES,
                        this.hiZSubpass
                );
                this.hiZPipeline = this.device.compilePipeline(createInfo).finishCompile();
                Logger.info("Voxy native Hi-Z pipeline compiled");
            } finally {
                if (vertexModule != null) vertexModule.close();
                if (fragmentModule != null) fragmentModule.close();
            }
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy native Hi-Z pipeline creation failed", t);
        }
    }

    private void recordHiZ() {
        if (!gpuHiZEnabled() || this.closed || this.failed) return;
        if (this.offscreenWidth <= 0 || this.offscreenHeight <= 0 || this.offscreenLinearDepthView == null) return;
        try {
            this.ensureHiZ(this.offscreenWidth, this.offscreenHeight);
            this.ensureHiZPipeline();
            if (this.hiZPipeline == null) return;
            if (!this.hiZLogged) {
                this.hiZLogged = true;
                Logger.info("Voxy native Hi-Z: " + this.hiZLevels + " levels from " + this.offscreenWidth + "x" + this.offscreenHeight);
            }
            var encoder = this.device.createCommandEncoder();
            for (int level = 1; level <= this.hiZLevels; level++) {
                GpuTextureView source = level == 1 ? this.offscreenLinearDepthView : this.hiZViews[level - 1];
                var builder = RenderPassDescriptor.builder(this.hiZLayout);
                builder.withAttachment(this.hiZViews[level], new org.joml.Vector4f(0.0f, 0.0f, 0.0f, 0.0f));
                try (RenderPass pass = encoder.createRenderPass(builder.build())) {
                    pass.setPipeline(this.hiZPipeline);
                    pass.setUniform("hizSource", source, this.hiZSampler);
                    pass.draw(3, 1, 0, 0);
                }
            }
            if (Boolean.getBoolean("voxy.nativeVulkan.debugHiZ") && !this.hiZDebugScheduled && this.hiZLevels > 0
                    && this.renderCalls > 600) {
                int dbg = Math.min(4, this.hiZLevels);
                int w = Math.max(1, this.hiZWidth >> dbg);
                int h = Math.max(1, this.hiZHeight >> dbg);
                long bytes = (long) w * h * Integer.BYTES;
                GpuBuffer readback = this.device.createBuffer(() -> "Voxy native Hi-Z readback",
                        GpuBuffer.USAGE_MAP_READ | GpuBuffer.USAGE_COPY_DST, bytes);
                encoder.copyTextureToBuffer(this.hiZTextures[dbg], readback, 0L, 0);
                this.hiZDebugScheduled = true;
                int finalDbg = dbg;
                com.mojang.blaze3d.systems.RenderSystem.queueFencedTask(() -> {
                    try (var read = readback.map(true, false)) {
                        ByteBuffer data = read.data().order(ByteOrder.nativeOrder());
                        int count = data.remaining() >> 2;
                        float min = Float.POSITIVE_INFINITY, max = Float.NEGATIVE_INFINITY;
                        double sum = 0.0;
                        for (int i = 0; i < count; i++) {
                            float v = data.getFloat(i << 2);
                            if (v < min) min = v;
                            if (v > max) max = v;
                            sum += v;
                        }
                        Logger.info("Voxy native Hi-Z debug L" + finalDbg + ": " + w + "x" + h
                                + " min=" + min + " max=" + max + " mean=" + (count == 0 ? 0.0 : sum / count));
                    } catch (Throwable t) {
                        Logger.error("Voxy native Hi-Z readback failed", t);
                    } finally {
                        readback.close();
                    }
                });
            }
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy native Hi-Z recording failed", t);
        }
    }

    private static com.mojang.renderpearl.backend.vulkan.VulkanDevice unwrapVulkanDevice(GpuDevice device) {
        try {
            java.lang.reflect.Field backendField = device.getClass().getDeclaredField("backend");
            backendField.setAccessible(true);
            Object backend = backendField.get(device);
            if (backend instanceof com.mojang.renderpearl.backend.vulkan.VulkanDevice vulkan) return vulkan;
            throw new IllegalStateException("Unexpected RenderPearl backend " + (backend == null ? "null" : backend.getClass().getName()));
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Could not access RenderPearl Vulkan backend", e);
        }
    }

    private void prepareGpuTraversal(Matrix4f mvp, double cameraX, double cameraY, double cameraZ,
                                     float forwardX, float forwardY, float forwardZ,
                                     int width, int height, float projectionM11) {
        if (!screenSpaceLodEnabled()) return;
        if (this.hiZLevels < 4 || this.hiZViews[4] == null || this.hiZSampler == null) return;
        float maxDistance = 14312.0f;
        try {
            maxDistance = Math.max(2048.0f,
                    (me.cortex.voxy.client.config.VoxyConfig.CONFIG.sectionRenderDistance * 32 + 4) * 1.7320508f * 16.0f);
        } catch (Throwable ignored) {
        }
        maxDistance = Math.min(maxDistance, nativeRenderRadius());
        float vanillaDistance = Math.max(64.0f,
                net.minecraft.client.Minecraft.getInstance().options.getEffectiveRenderDistance() * 16.0f - 4.0f);
        float maskRadius = radialMaskEnabled() ? vanillaDistance : 0.0f;
        float subDivisionSize = 64.0f;
        try {
            float configured = me.cortex.voxy.client.config.VoxyConfig.CONFIG.subDivisionSize;
            if (configured > 0.0f && Float.isFinite(configured)) subDivisionSize = configured;
        } catch (Throwable ignored) {
        }
        float thresholdPx = subDivisionSize * subDivisionSize;
        float[] m = new float[16];
        mvp.get(m);
        System.arraycopy(m, 0, this.lastTraversalMvp, 0, 16);
        this.lastTraversalCamX = (float) cameraX;
        this.lastTraversalCamY = (float) cameraY;
        this.lastTraversalCamZ = (float) cameraZ;
        this.lastTraversalForwardX = forwardX;
        this.lastTraversalForwardY = forwardY;
        this.lastTraversalForwardZ = forwardZ;
        this.lastTraversalViewportW = Math.max(1, width);
        this.lastTraversalViewportH = Math.max(1, height);
        this.lastTraversalThresholdPx = thresholdPx;
        this.lastTraversalMaskRadius = maskRadius;
        this.lastTraversalMaxDistance = maxDistance;
        this.lastTraversalValid = true;

        //The CPU selection traversal is the only traversal: while it runs it records the
        //candidate nodes for the GPU hierarchy pass. This avoids a second full tree walk.
        this.requestStoredSectionsNear(cameraX, cameraZ);
        var selection = new it.unimi.dsi.fastutil.longs.LongArrayList();
        var fillers = new it.unimi.dsi.fastutil.longs.LongArrayList();
        var selectedNodeIndices = new it.unimi.dsi.fastutil.ints.IntArrayList();
        this.gpuNodeCount = 0;
        this.gpuNodeOverflow = false;
        this.recordGpuNodes = true;
        long selectionStart = this.debugTiming ? System.nanoTime() : 0L;
        try {
            this.selectSections((float) cameraX, (float) cameraY, (float) cameraZ, maxDistance,
                    vanillaDistance * vanillaDistance, maskRadius, m, Math.max(1, width), Math.max(1, height),
                    thresholdPx, true, selection, fillers, selectedNodeIndices);
            this.maybeEvictDistantDetail((float) cameraX, (float) cameraZ, selection, fillers,
                    true, projectionM11, Math.max(1, height), subDivisionSize);
        } finally {
            this.recordGpuNodes = false;
        }
        if (this.debugTiming) this.dbgCpuSelectionNs += System.nanoTime() - selectionStart;
        this.rememberSelection(selection);
        this.gpuCpuSelectedCount = selection.size();
        this.lastCpuSelectedCount = selection.size();
        //HUD counters are candidates from the CPU selection; the GPU hierarchy pass may cull
        //some of them with Hi-Z, so these are an upper bound rather than exact GPU draw counts.
        int candidateOpaque = 0, candidateTranslucent = 0;
        long candidateQuadsOpaque = 0L, candidateQuadsTranslucent = 0L;
        for (int i = 0; i < selection.size(); i++) {
            NativeSectionMesh mesh = this.meshes.get(selection.getLong(i));
            if (mesh == null) continue;
            if (mesh.opaqueQuads > 0) {
                candidateOpaque++;
                candidateQuadsOpaque += mesh.opaqueQuads;
            }
            if (mesh.translucentQuads > 0) {
                candidateTranslucent++;
                candidateQuadsTranslucent += mesh.translucentQuads;
            }
        }
        if (!this.gpuNodeOverflow && this.gpuNodeCount > 0) {
            this.drawnOpaque = candidateOpaque;
            this.drawnTranslucent = candidateTranslucent;
            this.drawnQuadsOpaque = candidateQuadsOpaque;
            this.drawnQuadsTranslucent = candidateQuadsTranslucent;
            this.drawnFillers = 0L;
            this.drawnQuadsFillers = 0L;
        }
        if (this.gpuNodeOverflow || this.gpuNodeCount <= 0) return;
        int nodeCount = this.gpuNodeCount;
        int[] uploadWords = this.reorderGpuNodeTable(selection, selectedNodeIndices,
                (float) cameraX, (float) cameraY, (float) cameraZ)
                ? this.gpuNodeWordsReordered : this.gpuNodeWordsScratch;

        long prepareStart = this.debugTiming ? System.nanoTime() : 0L;
        if (this.gpuTraversal == null || this.gpuTraversalView != this.hiZViews[4]) {
            if (this.gpuTraversal != null) this.retiredGpuTraversals.add(this.gpuTraversal);
            this.gpuTraversal = new VulkanGpuTraversal(unwrapVulkanDevice(this.device),
                    this.hiZViews[4], this.hiZSampler, GPU_TRAVERSAL_MAX_NODES);
            this.gpuTraversalView = this.hiZViews[4];
        }
        this.gpuTraversal.beginFrame();
        this.gpuTraversal.uploadNodes(uploadWords, nodeCount);
        this.gpuTraversal.dispatch(m, (float) cameraX, (float) cameraY, (float) cameraZ,
                forwardX, forwardY, forwardZ, Math.max(1, width), Math.max(1, height),
                Math.max(1, this.hiZWidth >> 4), Math.max(1, this.hiZHeight >> 4),
                thresholdPx, maskRadius, maxDistance,
                Boolean.parseBoolean(System.getProperty("voxy.nativeVulkan.gpuNoHiZ", "true")));
        this.gpuTraversalNodeCount = nodeCount;
        this.gpuIndirectReady = true;
        if (this.debugTiming) this.dbgPrepareNs += System.nanoTime() - prepareStart;
    }

    private int recordGpuNode(long key, int level, int parent, int ce, boolean hasMesh,
                              boolean wasExpanded, NativeSectionMesh mesh) {
        if (this.gpuNodeCount >= GPU_TRAVERSAL_MAX_NODES) {
            this.gpuNodeOverflow = true;
            return -1;
        }
        int idx = this.gpuNodeCount++;
        int base = idx * 12;
        int[] words = this.gpuNodeWordsScratch;
        words[base] = WorldEngine.getX(key);
        words[base + 1] = WorldEngine.getY(key);
        words[base + 2] = WorldEngine.getZ(key);
        words[base + 3] = level;
        words[base + 4] = ce & 0xFF;
        words[base + 5] = parent;
        words[base + 6] = (hasMesh ? 1 : 0) | (wasExpanded ? 2 : 0);
        words[base + 7] = 0;
        words[base + 8] = mesh == null ? -1 : mesh.opaqueHeader;
        words[base + 9] = mesh == null ? 0 : mesh.opaqueQuads;
        words[base + 10] = mesh == null ? -1 : mesh.translucentHeader;
        words[base + 11] = mesh == null ? 0 : mesh.translucentQuads;
        return idx;
    }

    /**
     * Puts CPU-selected nodes first in far-to-near order so the GPU command slots for the
     * translucent regions inherit the same ordering. Parent pointers are remapped; parent
     * nodes are unselected and therefore move behind their selected descendants, which is fine
     * because the compute shader accesses the node table by index rather than traversal order.
     */
    private boolean reorderGpuNodeTable(it.unimi.dsi.fastutil.longs.LongArrayList selection,
                                        it.unimi.dsi.fastutil.ints.IntArrayList selectedNodeIndices,
                                        float camX, float camY, float camZ) {
        if (Boolean.getBoolean("voxy.nativeVulkan.disableTranslucentSort")) return false;
        int selectedCount = selection.size();
        if (selectedCount <= 0 || selectedNodeIndices.size() != selectedCount) return false;
        int[] positions = this.gpuSortPositions;
        float[] distances = this.gpuSortSelectionDistances;
        int translucentSelected = 0;
        for (int i = 0; i < selectedCount; i++) {
            long key = selection.getLong(i);
            NativeSectionMesh mesh = this.meshes.get(key);
            if (mesh == null || mesh.translucentQuads <= 0) continue;
            positions[translucentSelected] = i;
            distances[i] = this.sectionNearestDistanceSq(key, camX, camY, camZ);
            translucentSelected++;
        }
        if (translucentSelected <= 1) return false;
        it.unimi.dsi.fastutil.ints.IntArrays.quickSort(positions, 0, translucentSelected,
                (a, b) -> Float.compare(distances[b], distances[a]));

        int nodeCount = this.gpuNodeCount;
        int[] newOrder = this.gpuSortNewOrder;
        int[] remap = this.gpuSortRemap;
        boolean[] used = this.gpuSortUsed;
        java.util.Arrays.fill(used, 0, nodeCount, false);
        int out = 0;
        for (int i = 0; i < translucentSelected; i++) {
            int old = selectedNodeIndices.getInt(positions[i]);
            if (old < 0 || old >= nodeCount || used[old]) continue;
            used[old] = true;
            newOrder[out++] = old;
        }
        for (int old = 0; old < nodeCount; old++) {
            if (!used[old]) newOrder[out++] = old;
        }
        for (int i = 0; i < nodeCount; i++) remap[newOrder[i]] = i;
        int[] src = this.gpuNodeWordsScratch;
        int[] dst = this.gpuNodeWordsReordered;
        for (int i = 0; i < nodeCount; i++) {
            int old = newOrder[i];
            int oldBase = old * 12;
            int newBase = i * 12;
            System.arraycopy(src, oldBase, dst, newBase, 12);
            int oldParent = src[oldBase + 5];
            dst[newBase + 5] = oldParent < 0 ? -1 : remap[oldParent];
        }
        return true;
    }

    private int[] buildTraversalNodeTable(boolean needKeys) {
        final int maxNodes = GPU_TRAVERSAL_MAX_NODES;
        var index = new it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap(maxNodes);
        index.defaultReturnValue(-1);
        int[] words = new int[maxNodes * 12];
        long[] keys = needKeys ? new long[maxNodes] : null;
        class Builder {
            int count;

            int add(long key, int level, int parent) {
                int existing = index.get(key);
                if (existing != -1) return existing;
                if (this.count >= maxNodes) return -1;
                int idx = this.count++;
                index.put(key, idx);
                int base = idx * 12;
                words[base] = WorldEngine.getX(key);
                words[base + 1] = WorldEngine.getY(key);
                words[base + 2] = WorldEngine.getZ(key);
                words[base + 3] = level;
                int ce = TexturedNativeVoxyRenderer.this.builtChildExistence.get(key) & 0xFF;
                words[base + 4] = ce;
                words[base + 5] = parent;
                NativeSectionMesh nodeMesh = TexturedNativeVoxyRenderer.this.meshes.get(key);
                boolean hasMesh = nodeMesh != null;
                words[base + 6] = (hasMesh ? 1 : 0)
                        | (TexturedNativeVoxyRenderer.this.lodExpanded.contains(key) ? 2 : 0);
                words[base + 7] = 1;
                words[base + 8] = nodeMesh == null ? -1 : nodeMesh.opaqueHeader;
                words[base + 9] = nodeMesh == null ? 0 : nodeMesh.opaqueQuads;
                words[base + 10] = nodeMesh == null ? -1 : nodeMesh.translucentHeader;
                words[base + 11] = nodeMesh == null ? 0 : nodeMesh.translucentQuads;
                if (keys != null) keys[idx] = key;
                for (int i = 0; i < 8; i++) {
                    if ((ce & (1 << i)) == 0) continue;
                    long child = TexturedNativeVoxyRenderer.makeChildPosition(key, i);
                    //CPU collectNode returns true for a child outside the lateral/vertical view
                    //frustum without needing it built, and skips children fully covered by the
                    //vanilla radial mask. Both count as covered for parent fallback purposes.
                    if (TexturedNativeVoxyRenderer.this.nodeOutsideFrustum(child, level - 1,
                            TexturedNativeVoxyRenderer.this.lastTraversalMvp,
                            TexturedNativeVoxyRenderer.this.lastTraversalCamX,
                            TexturedNativeVoxyRenderer.this.lastTraversalCamY,
                            TexturedNativeVoxyRenderer.this.lastTraversalCamZ)) {
                        continue;
                    }
                    if (TexturedNativeVoxyRenderer.this.sectionFullyInsideMask(child,
                            TexturedNativeVoxyRenderer.this.lastTraversalCamX,
                            TexturedNativeVoxyRenderer.this.lastTraversalCamZ,
                            TexturedNativeVoxyRenderer.this.lastTraversalMaskRadius)) {
                        continue;
                    }
                    if (!TexturedNativeVoxyRenderer.this.builtChildExistence.containsKey(child)) {
                        words[base + 7] = 0;
                        continue;
                    }
                    int childIndex = this.add(child, level - 1, idx);
                    if (childIndex < 0) {
                        words[base + 7] = 0;
                        continue;
                    }
                    //A child is covered either by its own mesh (it can fall back to itself) or
                    //by a fully covered descendant tree. Without this recursive check a node
                    //without a mesh and with a missing grandchild could silently drop the
                    //whole branch instead of forcing the nearest ancestor mesh to render.
                    int childBase = childIndex * 12;
                    if (words[childBase + 6] == 0 && words[childBase + 7] == 0) words[base + 7] = 0;
                }
                return idx;
            }
        }
        Builder builder = new Builder();
        boolean useHigherRoots = lod3PlusEnabled();
        int maxRootLvl = useHigherRoots ? WorldEngine.MAX_LOD_LAYER : 2;
        for (int rootLvl = maxRootLvl; rootLvl >= 2; rootLvl--) {
            var iterator = this.storedByLevel[rootLvl].iterator();
            while (iterator.hasNext()) {
                long root = iterator.nextLong();
                if (useHigherRoots && !this.isStoredRoot(root, rootLvl)) continue;
                if (!this.builtChildExistence.containsKey(root)) continue;
                builder.add(root, rootLvl, -1);
            }
        }
        int length = builder.count * 12;
        int[] out = new int[length];
        System.arraycopy(words, 0, out, 0, length);
        if (needKeys) {
            long[] outKeys = new long[builder.count];
            System.arraycopy(keys, 0, outKeys, 0, builder.count);
            this.traversalNodeKeys = outKeys;
        } else {
            this.traversalNodeKeys = null;
        }
        return out;
    }

    private void runDebugGpuTraversal() {
        if (!debugGpuTraversalEnabled() || this.traversalProbeDone) return;
        if (this.renderCalls <= 600 || !this.lastTraversalValid) return;
        if (this.hiZLevels < 4 || this.hiZViews[4] == null || this.hiZSampler == null) return;
        try {
            int[] nodeWords = this.buildTraversalNodeTable(true);
            if (nodeWords.length == 0) {
                this.traversalProbeDone = true;
                Logger.info("Voxy native GPU traversal debug: no built roots yet");
                return;
            }
            if (this.traversalProbe == null) {
                this.traversalProbe = new VulkanTraversalProbe(unwrapVulkanDevice(this.device),
                        this.hiZViews[4], this.hiZSampler, nodeWords, this.traversalNodeKeys, 16384);
            }
            this.traversalProbe.run(this.lastTraversalMvp,
                    this.lastTraversalCamX, this.lastTraversalCamY, this.lastTraversalCamZ,
                    this.lastTraversalForwardX, this.lastTraversalForwardY, this.lastTraversalForwardZ,
                    this.lastTraversalViewportW, this.lastTraversalViewportH,
                    Math.max(1, this.hiZWidth >> 4), Math.max(1, this.hiZHeight >> 4),
                    this.lastTraversalThresholdPx, this.lastTraversalMaskRadius,
                    this.lastTraversalMaxDistance, this.lastCpuSelectedCount,
                    Boolean.getBoolean("voxy.nativeVulkan.debugTraversalNoHiZ"));
            this.traversalProbeDone = true;
        } catch (Throwable t) {
            this.traversalProbeDone = true;
            Logger.error("Voxy native GPU traversal debug failed", t);
        }
    }

    private void runDebugComputeProbe() {
        if (!Boolean.getBoolean("voxy.nativeVulkan.debugComputeProbe") || this.computeProbeDone) return;
        if (this.renderCalls <= 600 || this.hiZLevels < 5 || this.hiZViews[4] == null || this.hiZSampler == null) return;
        try {
            if (this.computeProbe == null) {
                int w = Math.max(1, this.hiZWidth >> 4);
                int h = Math.max(1, this.hiZHeight >> 4);
                this.computeProbe = new VulkanComputeProbe(unwrapVulkanDevice(this.device),
                        this.hiZViews[4], this.hiZSampler, w, h);
            }
            this.computeProbe.run();
            this.computeProbeDone = true;
        } catch (Throwable t) {
            this.computeProbeDone = true;
            Logger.error("Voxy native raw compute probe failed", t);
        }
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

    private static long parentSectionKey(long key) {
        int lvl = WorldEngine.getLevel(key);
        if (lvl >= WorldEngine.MAX_LOD_LAYER) return Long.MIN_VALUE;
        return WorldEngine.getWorldSectionId(lvl + 1,
                WorldEngine.getX(key) >> 1, WorldEngine.getY(key) >> 1, WorldEngine.getZ(key) >> 1);
    }

    private void compareGpuSelection(it.unimi.dsi.fastutil.longs.LongArrayList cpuSelection, long[] gpuKeys) {
        var gpuSet = new it.unimi.dsi.fastutil.longs.LongOpenHashSet(gpuKeys);
        gpuSet.remove(-1L);
        var cpuSet = new it.unimi.dsi.fastutil.longs.LongOpenHashSet(cpuSelection);
        int cpuOnly = 0, gpuOnly = 0, both = 0;
        for (int i = 0; i < cpuSelection.size(); i++) {
            if (gpuSet.contains(cpuSelection.getLong(i))) both++; else cpuOnly++;
        }
        for (long key : gpuKeys) if (key != -1L && !cpuSet.contains(key)) gpuOnly++;
        int coveredByAncestor = 0, coveredByChild = 0, uncovered = 0;
        StringBuilder examples = new StringBuilder();
        for (int i = 0; i < cpuSelection.size(); i++) {
            long key = cpuSelection.getLong(i);
            if (gpuSet.contains(key)) continue;
            boolean ancestor = false;
            long p = parentSectionKey(key);
            for (int d = 0; d < 8 && p != Long.MIN_VALUE; d++) {
                if (gpuSet.contains(p)) { ancestor = true; break; }
                p = parentSectionKey(p);
            }
            if (ancestor) {
                coveredByAncestor++;
                continue;
            }
            boolean child = false;
            if (WorldEngine.getLevel(key) > 0) {
                for (int c = 0; c < 8 && !child; c++) {
                    long ck = makeChildPosition(key, c);
                    if (gpuSet.contains(ck)) child = true;
                    if (!child && WorldEngine.getLevel(ck) > 0) {
                        for (int g = 0; g < 8; g++) {
                            if (gpuSet.contains(makeChildPosition(ck, g))) { child = true; break; }
                        }
                    }
                }
            }
            if (child) {
                coveredByChild++;
                continue;
            }
            uncovered++;
            if (examples.length() < 400) {
                if (examples.length() > 0) examples.append("; ");
                examples.append("L").append(WorldEngine.getLevel(key)).append('@')
                        .append(WorldEngine.pprintPos(key));
            }
        }
        Logger.info("Voxy GPU selection compare: cpu=" + cpuSelection.size() + " gpu=" + gpuSet.size()
                + " both=" + both + " gpuOnly=" + gpuOnly + " cpuOnly=" + cpuOnly
                + " cpuOnlyCoveredByGpuAncestor=" + coveredByAncestor
                + " cpuOnlyCoveredByGpuChild=" + coveredByChild
                + " cpuOnlyUncovered=" + uncovered
                + (uncovered > 0 ? " examples=[" + examples + "]" : ""));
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
     * Cheap version of the {@code nodeScreenArea(key,...) < 0} test used while building the
     * GPU traversal table. It skips the projected-area cross products because the caller only
     * needs to know whether the node is completely outside the lateral/vertical frustum.
     */
    private boolean nodeOutsideFrustum(long key, int level, float[] mvp, float camX, float camY, float camZ) {
        float half = 16.0f * (1 << level);
        float centerX = (WorldEngine.getX(key) << (5 + level)) + half - camX;
        float centerY = (WorldEngine.getY(key) << (5 + level)) + half - camY;
        float centerZ = (WorldEngine.getZ(key) << (5 + level)) + half - camZ;
        float x0 = centerX - half, x1 = centerX + half;
        float y0 = centerY - half, y1 = centerY + half;
        float z0 = centerZ - half, z1 = centerZ + half;
        float m00 = mvp[0], m01 = mvp[4], m02 = mvp[8],  m03 = mvp[12];
        float m10 = mvp[1], m11 = mvp[5], m12 = mvp[9],  m13 = mvp[13];
        float m30 = mvp[3], m31 = mvp[7], m32 = mvp[11], m33 = mvp[15];
        boolean anyFront = false;
        boolean anyBehind = false;
        boolean allLeft = true, allRight = true, allTop = true, allBottom = true;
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
            } else {
                anyBehind = true;
            }
        }
        if (!anyFront) return true;
        if (anyBehind) return false;
        return allLeft || allRight || allTop || allBottom;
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
        for (var entry : this.builtChildExistence.long2ByteEntrySet()) {
            long key = entry.getLongKey();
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
            if (mesh != null) this.scheduleGeometryRelease(mesh);
            this.evictedSections++;
        }
    }

    private void rememberSelection(it.unimi.dsi.fastutil.longs.LongArrayList selection) {
        java.util.Arrays.fill(this.selectedSectionsByLevel, 0);
        for (int i = 0; i < selection.size(); i++) {
            int lvl = WorldEngine.getLevel(selection.getLong(i));
            if (lvl >= 0 && lvl <= WorldEngine.MAX_LOD_LAYER) this.selectedSectionsByLevel[lvl]++;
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
                                it.unimi.dsi.fastutil.longs.LongArrayList fillers,
                                it.unimi.dsi.fastutil.ints.IntArrayList selectedNodeIndices,
                                int parentNodeIndex) {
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
        if (!this.builtChildExistence.containsKey(key)) {
            this.requestSection(key, level);
            return false;
        }
        int ce = this.builtChildExistence.get(key) & 0xFF;
        NativeSectionMesh nodeMesh = this.meshes.get(key);
        boolean hasMesh = nodeMesh != null;
        boolean wasExpanded = this.lodExpanded.contains(key);
        int nodeIndex = this.recordGpuNodes
                ? this.recordGpuNode(key, level, parentNodeIndex, ce, hasMesh, wasExpanded, nodeMesh)
                : -1;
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
            var childNodeIndices = selectedNodeIndices == null
                    ? null : new it.unimi.dsi.fastutil.ints.IntArrayList();
            boolean allChildrenOk = true;
            for (int i = 0; i < 8; i++) {
                if ((ce & (1 << i)) == 0) continue;
                long child = makeChildPosition(key, i);
                if (this.sectionFullyInsideMask(child, camX, camZ, maskRadius)) continue;
                if (!this.collectNode(child, level - 1, camX, camY, camZ, maskRadius, lod1RefineRadius, lod0RefineRadius,
                        mvp, viewportWidth, viewportHeight, screenAreaThresholdPx, screenSpaceLod, children, fillers,
                        childNodeIndices, nodeIndex)) {
                    allChildrenOk = false;
                }
            }
            if (allChildrenOk) {
                if (nodeIndex >= 0) this.gpuNodeWordsScratch[nodeIndex * 12 + 7] = 1;
                out.addAll(children);
                if (selectedNodeIndices != null) selectedNodeIndices.addAll(childNodeIndices);
                if (lodOverlapFillerEnabled() && hasMesh) fillers.add(key);
                return true;
            }
        }
        if (hasMesh) {
            out.add(key);
            if (selectedNodeIndices != null && nodeIndex >= 0) selectedNodeIndices.add(nodeIndex);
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
                                it.unimi.dsi.fastutil.longs.LongArrayList fillers,
                                it.unimi.dsi.fastutil.ints.IntArrayList selectedNodeIndices) {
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
                        mvp, viewportWidth, viewportHeight, screenAreaThresholdPx, screenSpaceLod, selected, fillers,
                        selectedNodeIndices, -1);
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
        if (!(offscreen && this.gpuIndirectReady)) this.requestStoredSectionsNear(cameraX, cameraZ);
        if (this.meshes.isEmpty()) return;
        this.uploadModelDataIfNeeded();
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

        if (offscreen && this.gpuIndirectReady && this.gpuTraversal != null && this.gpuTraversal.getNodeCount() > 0) {
            pass.setIndexBuffer(this.indexBuffer, IndexType.INT);
            long drawStart = this.debugTiming ? System.nanoTime() : 0L;
            this.drawGpuIndirect(pass, opaquePipeline, translucentPipeline, lightmapView,
                    this.gpuCpuSelectedCount, this.gpuTraversal.getNodeCount(), this.gpuTraversal::getIndirectSlice);
            if (this.debugTiming) this.dbgGpuDrawNs += System.nanoTime() - drawStart;
            return;
        }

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
        long selectionStart = this.debugTiming ? System.nanoTime() : 0L;
        this.selectSections(camX, camY, camZ, maxDistance, vanillaDistanceSq, radialMaskRadius,
                m, selectionWidth, selectionHeight, screenAreaThresholdPx, screenSpaceLod, selection, fillers, null);
        this.maybeEvictDistantDetail(camX, camZ, selection, fillers, screenSpaceLod, projectionM11, selectionHeight, subDivisionSize);
        this.rememberSelection(selection);
        if (this.debugTiming) this.dbgCpuSelectionNs += System.nanoTime() - selectionStart;
        if (debugGpuTraversalEnabled()) {
            System.arraycopy(m, 0, this.lastTraversalMvp, 0, 16);
            this.lastTraversalCamX = camX;
            this.lastTraversalCamY = camY;
            this.lastTraversalCamZ = camZ;
            this.lastTraversalForwardX = forwardX;
            this.lastTraversalForwardY = forwardY;
            this.lastTraversalForwardZ = forwardZ;
            this.lastTraversalViewportW = selectionWidth;
            this.lastTraversalViewportH = selectionHeight;
            this.lastTraversalThresholdPx = screenAreaThresholdPx;
            this.lastTraversalMaskRadius = radialMaskRadius;
            this.lastTraversalMaxDistance = maxDistance;
            this.lastCpuSelectedCount = selection.size();
            this.lastTraversalValid = true;
        }
        if (debugUseGpuTraversalEnabled() && this.traversalProbe != null) {
            long[] gpuKeys = this.traversalProbe.getSelectedKeys();
            if (gpuKeys != null) {
                if (gpuKeys != this.lastLoggedGpuKeys) {
                    this.lastLoggedGpuKeys = gpuKeys;
                    this.compareGpuSelection(selection, gpuKeys);
                }
                selection.clear();
                for (long key : gpuKeys) {
                    if (key != -1L && this.meshes.containsKey(key)) selection.add(key);
                }
            }
        }

        boolean skipLod2 = Boolean.getBoolean("voxy.nativeVulkan.skipLod2Render");
        int maxDrawLod = Math.max(0, Math.min(WorldEngine.MAX_LOD_LAYER, Integer.getInteger("voxy.nativeVulkan.maxDrawLod", WorldEngine.MAX_LOD_LAYER)));
        pass.setIndexBuffer(this.indexBuffer, IndexType.INT);
        if (debugUseGpuIndirectEnabled() && this.traversalProbe != null && this.traversalProbe.getNodeCount() > 0) {
            long drawStart = this.debugTiming ? System.nanoTime() : 0L;
            this.drawGpuIndirect(pass, opaquePipeline, translucentPipeline, lightmapView, selection.size(),
                    this.traversalProbe.getNodeCount(), this.traversalProbe::getIndirectSlice);
            if (this.debugTiming) this.dbgGpuDrawNs += System.nanoTime() - drawStart;
            return;
        }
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
                pass.setUniform("voxyModelData", this.modelDataBuffer);
                pass.setUniform("voxyQuads", this.globalQuads);
                pass.setUniform("voxySections", this.globalSections);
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
                        if (mesh.translucentHeader < 0) continue;
                        pass.drawIndexed(mesh.translucentQuads * 6, 1, 0, 0, mesh.translucentHeader);
                        drawnTranslucent++;
                        drawnQuadsTranslucent += mesh.translucentQuads;
                    } else {
                        if (mesh.opaqueHeader < 0) continue;
                        pass.drawIndexed(mesh.opaqueQuads * 6, 1, 0, 0, mesh.opaqueHeader);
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
            pass.setUniform("voxyModelData", this.modelDataBuffer);
            pass.setUniform("voxyQuads", this.globalQuads);
            pass.setUniform("voxySections", this.globalSections);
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
                if (mesh.opaqueHeader < 0) continue;
                pass.drawIndexed(mesh.opaqueQuads * 6, 1, 0, 0, mesh.opaqueHeader);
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
                pass.setUniform("voxyModelData", this.modelDataBuffer);
                pass.setUniform("voxyQuads", this.globalQuads);
                pass.setUniform("voxySections", this.globalSections);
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
                    if (mesh.opaqueHeader < 0) continue;
                    pass.drawIndexed(mesh.opaqueQuads * 6, 1, 0, 0, mesh.opaqueHeader);
                    drawnFillers++;
                    drawnQuadsFillers += mesh.opaqueQuads;
                }
            }

            pass.setPipeline(translucentPipeline);
            pass.pushConstants(this.constants);
            pass.setUniform("blockAtlas", this.atlasView, this.atlasSampler);
            pass.setUniform("lightmap", lightmapView, this.lightmapSampler);
            pass.setUniform("voxyModelData", this.modelDataBuffer);
            pass.setUniform("voxyQuads", this.globalQuads);
            pass.setUniform("voxySections", this.globalSections);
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
                if (mesh.translucentHeader < 0) continue;
                pass.drawIndexed(mesh.translucentQuads * 6, 1, 0, 0, mesh.translucentHeader);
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

    private void drawGpuIndirect(RenderPass pass, CompiledRenderPipeline opaquePipeline,
                                 CompiledRenderPipeline translucentPipeline, GpuTextureView lightmapView,
                                 int cpuSelectionCount, int nodeCount,
                                 java.util.function.IntFunction<GpuBufferSlice> regionSlices) {
        if (!this.gpuIndirectLogged) {
            this.gpuIndirectLogged = true;
            Logger.info("Voxy native GPU indirect draw path: nodes=" + nodeCount
                    + ", cpuSelected=" + cpuSelectionCount + ", regions=4");
        }
        for (int region = 0; region < 4; region++) {
            boolean translucent = region == 1 || region == 3;
            pass.setPipeline(translucent ? translucentPipeline : opaquePipeline);
            pass.pushConstants(this.constants);
            pass.setUniform("blockAtlas", this.atlasView, this.atlasSampler);
            pass.setUniform("lightmap", lightmapView, this.lightmapSampler);
            pass.setUniform("voxyModelData", this.modelDataBuffer);
            pass.setUniform("voxyQuads", this.globalQuads);
            pass.setUniform("voxySections", this.globalSections);
            pass.drawIndexedIndirect(regionSlices.apply(region), nodeCount);
        }
    }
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
        int[] liveSections = new int[WorldEngine.MAX_LOD_LAYER + 1];
        long[] liveQuads = new long[WorldEngine.MAX_LOD_LAYER + 1];
        for (NativeSectionMesh mesh : this.meshes.values()) {
            int lvl = WorldEngine.getLevel(mesh.key);
            liveSections[lvl]++;
            liveQuads[lvl] += mesh.opaqueQuads + mesh.translucentQuads;
        }
        StringBuilder live = new StringBuilder();
        for (int lvl = 0; lvl <= WorldEngine.MAX_LOD_LAYER; lvl++) {
            if (liveSections[lvl] == 0) continue;
            if (live.length() > 0) live.append(' ');
            live.append('L').append(lvl).append('=').append(liveSections[lvl]).append('/').append(liveQuads[lvl]).append('q');
        }
        StringBuilder selected = new StringBuilder();
        for (int lvl = 0; lvl <= WorldEngine.MAX_LOD_LAYER; lvl++) {
            if (this.selectedSectionsByLevel[lvl] == 0) continue;
            if (selected.length() > 0) selected.append(' ');
            selected.append('L').append(lvl).append('=').append(this.selectedSectionsByLevel[lvl]);
        }
        //F3 draws each list entry as a whole line without wrapping. Keep each entry short enough
        //to fit the overlay instead of relying on the debug screen to clip one very long line.
        debug.add("[Native Vulkan textured] sections=" + this.meshes.size() + " drawn=" + (this.drawnOpaque + this.drawnTranslucent)
                + " quads=" + (this.drawnQuadsOpaque + this.drawnQuadsTranslucent) + " fillers=" + this.drawnFillers
                + "/" + this.drawnQuadsFillers + "q pendingBuilt=" + this.queuedBuilt.get());
        debug.add("decoded=" + this.decodedSections + " uploaded=" + this.uploadedSections + " evicted=" + this.evictedSections);
        if (live.length() > 0) {
            debug.add("live[" + live + "]");
        }
        if (selected.length() > 0) {
            debug.add("selected[" + selected + "]");
        }
        debug.add("farRoots[s=" + this.diagFarRoots + ",d=" + this.diagFarRootsShould + ",b=" + this.diagFarRootsBuilt
                + ",m=" + this.diagFarRootsMeshed + ",sel=" + this.diagFarRootsSelected + "]"
                + " selFar2048=" + this.diagSelectedFar2048 + " maxSelDist=" + (int) this.diagSelectedMaxNearest);
        debug.add("subDivScale=" + subDivisionSizeScale() + " refine=[l3=" + lod3RefineRadius()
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
        if (this.globalQuads != null) { try { this.globalQuads.close(); } catch (Throwable ignored) {} this.globalQuads = null; }
        if (this.globalSections != null) { try { this.globalSections.close(); } catch (Throwable ignored) {} this.globalSections = null; }
        if (this.modelDataBuffer != null) { try { this.modelDataBuffer.close(); } catch (Throwable ignored) {} this.modelDataBuffer = null; }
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
        this.closeHiZ();
        if (this.computeProbe != null) { try { this.computeProbe.close(); } catch (Throwable ignored) {} this.computeProbe = null; }
        if (this.traversalProbe != null) { try { this.traversalProbe.close(); } catch (Throwable ignored) {} this.traversalProbe = null; }
        if (this.gpuTraversal != null) { try { this.gpuTraversal.close(); } catch (Throwable ignored) {} this.gpuTraversal = null; }
        for (VulkanGpuTraversal old : this.retiredGpuTraversals) {
            try { old.close(); } catch (Throwable ignored) {}
        }
        this.retiredGpuTraversals.clear();
        if (this.hiZPipeline != null) { try { this.hiZPipeline.close(); } catch (Throwable ignored) {} this.hiZPipeline = null; }
        if (this.hiZSampler != null) { try { this.hiZSampler.close(); } catch (Throwable ignored) {} this.hiZSampler = null; }
        Logger.info("Voxy textured native Vulkan renderer closed (uploaded sections: " + this.uploadedSections + ")");
    }

    private static final class NativeSectionMesh {
        final long key;
        final int opaqueHeader;
        final int opaqueQuads;
        final int opaqueOffset;
        final int translucentHeader;
        final int translucentQuads;
        final int translucentOffset;

        NativeSectionMesh(long key, GlobalGeometryAllocation opaque, int opaqueQuads,
                          GlobalGeometryAllocation translucent, int translucentQuads) {
            this.key = key;
            this.opaqueHeader = opaque == null ? -1 : opaque.headerIndex;
            this.opaqueOffset = opaque == null ? 0 : opaque.quadOffset;
            this.opaqueQuads = opaqueQuads;
            this.translucentHeader = translucent == null ? -1 : translucent.headerIndex;
            this.translucentOffset = translucent == null ? 0 : translucent.quadOffset;
            this.translucentQuads = translucentQuads;
        }

        void close() {
            //Geometry ranges are released with a deferred allocator release; see
            //scheduleGeometryRelease/processGeometryReleases in the renderer.
        }
    }
}
