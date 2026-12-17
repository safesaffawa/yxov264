package me.cortex.voxy.client.core;

import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.device.GpuDevice;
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
import me.cortex.voxy.common.Logger;
import me.cortex.voxy.common.world.WorldEngine;
import me.cortex.voxy.common.world.WorldSection;
import me.cortex.voxy.common.world.other.Mapper;
import net.caffeinemc.mods.sodium.client.util.FogParameters;
import net.minecraft.world.level.block.state.BlockState;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.shaderc.Shaderc;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Voxy's native Vulkan rendering path. The world data keeps being ingested and stored by Voxy's
 * normal world engine; this class turns the LOD sections into simple coloured meshes on CPU
 * threads and submits them through RenderPearl into Minecraft's own Vulkan command buffer.
 */
public final class NativeVoxyRenderer {
    private static final int PIPELINE_PUSH_CONSTANTS = 128;
    private static final int INITIAL_INDEX_QUADS = 65536;
    private static final int MAX_INDEX_QUADS = 1 << 21;

    private final WorldEngine world;
    private final GpuDevice device;
    private final int workerThreads;

    private final ConcurrentHashMap<Long, Long> dirtyVersions = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Long, Long> appliedVersions = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Long, Long> inFlight = new ConcurrentHashMap<>();
    private final ConcurrentLinkedQueue<MeshResult> completed = new ConcurrentLinkedQueue<>();
    private final ConcurrentHashMap<Long, NativeSectionMesh> meshes = new ConcurrentHashMap<>();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet storedSections = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();
    private final ConcurrentHashMap<Integer, Integer> blockColors = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Integer, Boolean> translucentBlocks = new ConcurrentHashMap<>();
    private final ExecutorService workers;

    private final ByteBuffer constants = ByteBuffer.allocateDirect(PIPELINE_PUSH_CONSTANTS).order(ByteOrder.nativeOrder());

    private GpuBuffer indexBuffer;
    private int indexBufferQuads;
    private CompiledRenderPipeline opaquePipeline;
    private RenderPassLayout.Subpass pipelineSubpass;
    private boolean failed;
    private volatile boolean closed;

    private final AtomicInteger activeWorkers = new AtomicInteger();
    private long renderedSections;
    private long renderedQuads;
    private long uploadedSections;
    private long submittedSections;
    private long emptyResults;
    private long renderCalls;
    private double lastStoredScanX = Double.NaN;
    private double lastStoredScanZ = Double.NaN;

    public NativeVoxyRenderer(WorldEngine world) {
        this.world = world;
        this.device = com.mojang.blaze3d.systems.RenderSystem.getDevice();
        if (!this.device.getDeviceInfo().backendName().equalsIgnoreCase("Vulkan")) {
            throw new IllegalStateException("NativeVoxyRenderer requires the Vulkan backend, got " + this.device.getDeviceInfo().backendName());
        }
        this.workerThreads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors() / 4));
        this.workers = Executors.newFixedThreadPool(this.workerThreads, r -> {
            Thread t = new Thread(r, "Voxy Native Vulkan Mesher");
            t.setDaemon(true);
            return t;
        });
        this.indexBuffer = this.createIndexBuffer(INITIAL_INDEX_QUADS);
        this.indexBufferQuads = INITIAL_INDEX_QUADS;
        try {
            this.world.storage.iteratePositions(2, (long key) -> this.storedSections.add(key));
            Logger.info("Voxy native Vulkan found " + this.storedSections.size() + " stored LOD2 sections");
        } catch (Throwable t) {
            Logger.warn("Voxy native Vulkan could not enumerate stored LOD2 sections: " + t);
        }
        this.world.setDirtyCallback(this::onSectionDirty);
        Logger.info("Voxy native Vulkan renderer created (shared device: " + this.device.getDeviceInfo().name() + ", mesh workers: " + this.workerThreads + ")");
    }

    private void onSectionDirty(WorldSection section, int updateFlags, int neighborMask) {
        if (this.closed) return;
        if (section.lvl != 2) return;
        this.dirtyVersions.merge(section.key, 1L, Long::sum);
    }

    private GpuBuffer createIndexBuffer(int quads) {
        ByteBuffer indices = ByteBuffer.allocateDirect(quads * 6 * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int q = 0; q < quads; q++) {
            int base = q * 4;
            indices.putInt(base).putInt(base + 1).putInt(base + 2);
            indices.putInt(base + 2).putInt(base + 3).putInt(base);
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

    private CompiledRenderPipeline.Pending compilePipeline(RenderPassLayout.Subpass subpass) throws Exception {
        String vertexSource = """
                #version 450
                layout(location = 0) in vec3 inPos;
                layout(location = 1) in vec4 inColor;
                layout(location = 0) out vec4 vColor;
                layout(push_constant) uniform VoxyConstants {
                    mat4 mvp;
                    vec4 camPos;
                    vec4 fogColor;
                    vec4 fogRange;
                } pc;
                void main() {
                    vec3 rel = inPos - pc.camPos.xyz;
                    gl_Position = pc.mvp * vec4(rel, 1.0);
                    float dist = length(rel);
                    float fog = clamp((dist - pc.fogRange.x) / max(pc.fogRange.y - pc.fogRange.x, 1.0), 0.0, 1.0);
                    fog = fog * fog * (3.0 - 2.0 * fog) * pc.fogRange.z;
                    vColor = vec4(mix(inColor.rgb, pc.fogColor.rgb, fog), 1.0);
                }
                """;
        String fragmentSource = """
                #version 450
                layout(location = 0) in vec4 vColor;
                layout(location = 0) out vec4 outColor;
                void main() {
                    outColor = vColor;
                }
                """;
        byte[] vertexSpv = compileGlsl("voxy_native.vert", vertexSource, Shaderc.shaderc_glsl_vertex_shader);
        byte[] fragmentSpv = compileGlsl("voxy_native.frag", fragmentSource, Shaderc.shaderc_glsl_fragment_shader);
        SpvModule vertexModule = null;
        SpvModule fragmentModule = null;
        try {
            vertexModule = this.createSpirvModule("voxy_native.vert", vertexSpv, ShaderType.VERTEX);
            fragmentModule = this.createSpirvModule("voxy_native.frag", fragmentSpv, ShaderType.FRAGMENT);
            int colorTargets = subpass.colorAttachments().size();
            if (colorTargets <= 0) throw new IllegalStateException("Voxy native pass has no colour attachment");
            List<ColorTargetState> targets = new ArrayList<>(colorTargets);
            for (int i = 0; i < colorTargets; i++) targets.add(ColorTargetState.DEFAULT);
            var createInfo = new CompiledRenderPipeline.CreateInfo(
                    "Voxy native Vulkan terrain",
                    List.of(vertexModule, fragmentModule),
                    List.of(new CompiledRenderPipeline.CreateInfo.VertexBuffer(0, 16, 0)),
                    List.of(
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 0, 0, GpuFormat.RGB32_FLOAT),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 1, 12, GpuFormat.RGBA8_UNORM)
                    ),
                    List.of(),
                    PIPELINE_PUSH_CONSTANTS,
                    new DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, true),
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

    private SpvModule createSpirvModule(String name, byte[] spv, ShaderType type) throws Exception {
        // RenderPearl's SPIRVModule takes ownership of a native allocation and frees it in close().
        ByteBuffer nativeSpv = MemoryUtil.memAlloc(spv.length);
        nativeSpv.put(spv).flip();
        try {
            return this.device.createSpvModule(name, nativeSpv, type, "main");
        } catch (Throwable t) {
            MemoryUtil.memFree(nativeSpv);
            throw t;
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

    private void ensurePipeline(RenderPass pass) {
        RenderPassLayout.Subpass subpass = pass.activeSubpass();
        if (this.opaquePipeline != null && this.pipelineSubpass != null && this.pipelineSubpass.equals(subpass)) {
            return;
        }
        if (this.opaquePipeline != null) {
            this.opaquePipeline.close();
            this.opaquePipeline = null;
        }
        try {
            this.opaquePipeline = this.compilePipeline(subpass).finishCompile();
            this.pipelineSubpass = subpass;
            Logger.info("Voxy native Vulkan pipeline compiled for subpass '" + subpass.name() + "'");
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy native Vulkan pipeline creation failed", t);
        }
    }

    private void requestStoredSectionsNear(double cameraX, double cameraZ) {
        if (this.storedSections.isEmpty()) return;
        if (!Double.isNaN(this.lastStoredScanX)) {
            double mx = cameraX - this.lastStoredScanX;
            double mz = cameraZ - this.lastStoredScanZ;
            if (mx * mx + mz * mz < 64.0 * 64.0) return;
        }
        this.lastStoredScanX = cameraX;
        this.lastStoredScanZ = cameraZ;
        float radius = 1536.0f;
        float radiusSq = (radius + 128.0f) * (radius + 128.0f);
        var iterator = this.storedSections.iterator();
        int requested = 0;
        while (iterator.hasNext()) {
            long key = iterator.nextLong();
            if (this.appliedVersions.containsKey(key) || this.inFlight.containsKey(key)) continue;
            int lvl = WorldEngine.getLevel(key);
            if (lvl != 2) continue;
            float cx = (WorldEngine.getX(key) << (5 + lvl)) + 16.0f * (1 << lvl);
            float cz = (WorldEngine.getZ(key) << (5 + lvl)) + 16.0f * (1 << lvl);
            float dx = cx - (float) cameraX;
            float dz = cz - (float) cameraZ;
            if (dx * dx + dz * dz > radiusSq) continue;
            this.dirtyVersions.putIfAbsent(key, 1L);
            requested++;
        }
        if (requested > 0) Logger.info("Voxy native Vulkan requested " + requested + " stored LOD2 sections near camera");
    }

    private void pumpDirtySections() {
        if (this.activeWorkers.get() >= this.workerThreads) return;
        var iterator = this.dirtyVersions.entrySet().iterator();
        int submitted = 0;
        while (iterator.hasNext() && submitted < 64 && this.activeWorkers.get() < this.workerThreads) {
            var entry = iterator.next();
            long key = entry.getKey();
            long version = entry.getValue();
            if (this.inFlight.containsKey(key)) continue;
            if (!this.dirtyVersions.remove(key, version)) continue;
            this.inFlight.put(key, version);
            this.submittedSections++;
            this.activeWorkers.incrementAndGet();
            this.workers.execute(() -> this.meshSection(key, version));
            submitted++;
        }
    }

    private void meshSection(long key, long version) {
        try {
            MeshResult result = this.buildSectionMesh(key, version);
            if (result != null) this.completed.add(result);
        } catch (Throwable t) {
            if (!this.closed) Logger.error("Voxy native meshing failed for section " + WorldEngine.pprintPos(key), t);
            this.completed.add(MeshResult.failed(key, version));
        } finally {
            this.inFlight.remove(key, version);
            this.activeWorkers.decrementAndGet();
        }
    }

    private int colorForBlock(int blockId, int light) {
        int rgb = this.blockColors.computeIfAbsent(blockId, id -> {
            try {
                BlockState state = this.world.getMapper().getBlockStateFromBlockId(id);
                int col = state.getMapColor(null, net.minecraft.core.BlockPos.ZERO).col;
                if ((col & 0xFFFFFF) == 0) col = 0x7F7F7F;
                return col & 0xFFFFFF;
            } catch (Throwable t) {
                return 0xFF00FF;
            }
        });
        int sky = (light >> 4) & 15;
        int block = light & 15;
        float lum = Math.max(sky, block) / 15.0f;
        float lightScale = 0.80f + 0.20f * lum;
        int r = Math.min(255, (int) ((((rgb >> 16) & 255) * 1.35f + 6) * lightScale));
        int g = Math.min(255, (int) ((((rgb >> 8) & 255) * 1.35f + 6) * lightScale));
        int b = Math.min(255, (int) (((rgb & 255) * 1.35f + 6) * lightScale));
        return (r << 16) | (g << 8) | b;
    }

    private boolean isTranslucentBlock(int blockId) {
        Boolean cached = this.translucentBlocks.get(blockId);
        if (cached != null) return cached;
        boolean value;
        try {
            BlockState state = this.world.getMapper().getBlockStateFromBlockId(blockId);
            var block = state.getBlock();
            value = block == net.minecraft.world.level.block.Blocks.WATER
                    || block == net.minecraft.world.level.block.Blocks.ICE
                    || block == net.minecraft.world.level.block.Blocks.GLASS
                    || block == net.minecraft.world.level.block.Blocks.TINTED_GLASS
                    || block == net.minecraft.world.level.block.Blocks.GLASS_PANE;
        } catch (Throwable t) {
            value = false;
        }
        this.translucentBlocks.put(blockId, value);
        return value;
    }

    private MeshResult buildSectionMesh(long key, long version) {
        WorldSection section = this.world.acquireIfExists(key);
        if (section == null) return new MeshResult(key, version, null, 0, false);
        final int[] faceDx = {0, 0, 0, 0, -1, 1};
        final int[] faceDy = {-1, 1, 0, 0, 0, 0};
        final int[] faceDz = {0, 0, -1, 1, 0, 0};
        WorldSection[] neighborSections = new WorldSection[6];
        java.util.HashMap<Long, WorldSection> colorSections = new java.util.HashMap<>();
        java.util.HashSet<Long> missingColorSections = new java.util.HashSet<>();
        try {
            int lvl = section.lvl;
            if (lvl != 2) return new MeshResult(key, version, null, 0, false);
            for (int face = 0; face < 6; face++) {
                long neighborKey = WorldEngine.getWorldSectionId(lvl, section.x + faceDx[face], section.y + faceDy[face], section.z + faceDz[face]);
                neighborSections[face] = this.world.acquireIfExists(neighborKey);
            }
            long[] data = section._unsafeGetRawDataArray();
            int scale = 1 << lvl;
            int ox = section.x << (5 + lvl);
            int oy = section.y << (5 + lvl);
            int oz = section.z << (5 + lvl);
            VertexSink sink = new VertexSink(4096);
            final float[] faceShade = {0.55f, 1.0f, 0.72f, 0.86f, 0.82f, 0.78f};
            for (int y = 0; y < 32; y++) {
                for (int z = 0; z < 32; z++) {
                    for (int x = 0; x < 32; x++) {
                        long id = data[WorldSection.getIndex(x, y, z)];
                        if (Mapper.isAir(id)) continue;
                        int blockId = Mapper.getBlockId(id);
                        if (blockId == 0) continue;
                        int rgb = this.colorForBlock(blockId, Mapper.getLightId(id));
                        boolean translucent = this.isTranslucentBlock(blockId);
                        for (int face = 0; face < 6; face++) {
                            int nx = x + faceDx[face];
                            int ny = y + faceDy[face];
                            int nz = z + faceDz[face];
                            long neighbor = 0L;
                            boolean neighborKnown = true;
                            if (nx >= 0 && nx < 32 && ny >= 0 && ny < 32 && nz >= 0 && nz < 32) {
                                neighbor = data[WorldSection.getIndex(nx, ny, nz)];
                            } else {
                                WorldSection neighborSection = neighborSections[face];
                                if (neighborSection == null || neighborSection.isFreed()) {
                                    neighborKnown = false;
                                } else {
                                    neighbor = neighborSection._unsafeGetRawDataArray()[WorldSection.getIndex(nx & 31, ny & 31, nz & 31)];
                                }
                            }
                            if (neighborKnown && !Mapper.isAir(neighbor)) {
                                int neighborBlock = Mapper.getBlockId(neighbor);
                                if (neighborBlock != 0) {
                                    if (!this.isTranslucentBlock(neighborBlock)) continue;
                                    if (translucent && neighborBlock == blockId) continue;
                                }
                            }
                            if (!neighborKnown) {
                                // A missing neighbour means the edge of the stored LOD data; don't extrude a wall there.
                                continue;
                            }
                            int faceRgb = face == 1 ? this.sampleFineSurfaceColor(section, x, y, z, rgb, colorSections, missingColorSections) : rgb;
                            float shade = faceShade[face];
                            int r = Math.min(255, (int) (((faceRgb >> 16) & 255) * shade));
                            int g = Math.min(255, (int) (((faceRgb >> 8) & 255) * shade));
                            int b = Math.min(255, (int) ((faceRgb & 255) * shade));
                            float x0 = ox + x * scale;
                            float y0 = oy + y * scale;
                            float z0 = oz + z * scale;
                            float x1 = x0 + scale;
                            float y1 = y0 + scale;
                            float z1 = z0 + scale;
                            switch (face) {
                                case 0 -> sink.quad(x0, y0, z0, x0, y0, z1, x1, y0, z1, x1, y0, z0, r, g, b);
                                case 1 -> sink.quad(x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1, r, g, b);
                                case 2 -> sink.quad(x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, r, g, b);
                                case 3 -> sink.quad(x0, y0, z1, x0, y1, z1, x1, y1, z1, x1, y0, z1, r, g, b);
                                case 4 -> sink.quad(x0, y0, z0, x0, y1, z0, x0, y1, z1, x0, y0, z1, r, g, b);
                                default -> sink.quad(x1, y0, z0, x1, y0, z1, x1, y1, z1, x1, y1, z0, r, g, b);
                            }
                        }
                    }
                }
            }
            int quads = sink.size / (16 * 4);
            if (quads == 0) return new MeshResult(key, version, null, 0, true);
            return new MeshResult(key, version, sink.toByteArray(), quads, true);
        } finally {
            for (WorldSection colorSection : colorSections.values()) {
                colorSection.release();
            }
            for (WorldSection neighbor : neighborSections) {
                if (neighbor != null) neighbor.release();
            }
            section.release();
        }
    }

    private int sampleFineSurfaceColor(WorldSection coarse, int x, int y, int z, int fallbackRgb,
                                       java.util.HashMap<Long, WorldSection> cache, java.util.HashSet<Long> missing) {
        int baseX = (coarse.x << 6) + x * 2;
        int baseY = (coarse.y << 6) + y * 2;
        int baseZ = (coarse.z << 6) + z * 2;
        for (int dy = 1; dy >= 0; dy--) {
            for (int dz = 0; dz < 2; dz++) {
                for (int dx = 0; dx < 2; dx++) {
                    int cx = baseX + dx;
                    int cy = baseY + dy;
                    int cz = baseZ + dz;
                    long fineKey = WorldEngine.getWorldSectionId(1, cx >> 5, cy >> 5, cz >> 5);
                    if (missing.contains(fineKey)) continue;
                    WorldSection fine = cache.get(fineKey);
                    if (fine == null) {
                        fine = this.world.acquireIfExists(fineKey);
                        if (fine == null) {
                            missing.add(fineKey);
                            continue;
                        }
                        cache.put(fineKey, fine);
                    }
                    long id = fine._unsafeGetRawDataArray()[WorldSection.getIndex(cx & 31, cy & 31, cz & 31)];
                    if (!Mapper.isAir(id)) {
                        int fineBlock = Mapper.getBlockId(id);
                        if (fineBlock != 0) {
                            return this.colorForBlock(fineBlock, Mapper.getLightId(id));
                        }
                    }
                }
            }
        }
        return fallbackRgb;
    }

    private void processCompleted() {
        MeshResult result;
        int processed = 0;
        while ((result = this.completed.poll()) != null && processed < 256) {
            processed++;
            Long applied = this.appliedVersions.get(result.key);
            if (applied != null && applied >= result.version) continue;
            if (!result.present) {
                this.appliedVersions.put(result.key, result.version);
                NativeSectionMesh old = this.meshes.remove(result.key);
                if (old != null) old.buffer.close();
                continue;
            }
            if (result.vertexBytes == null || result.quads == 0) {
                this.emptyResults++;
                this.appliedVersions.put(result.key, result.version);
                NativeSectionMesh old = this.meshes.remove(result.key);
                if (old != null) old.buffer.close();
                continue;
            }
            ByteBuffer nativeVertices = MemoryUtil.memAlloc(result.vertexBytes.length);
            try {
                nativeVertices.put(result.vertexBytes).flip();
                long resultKey = result.key;
                GpuBuffer buffer = this.device.createBuffer(() -> "Voxy native section " + WorldEngine.pprintPos(resultKey), GpuBuffer.USAGE_VERTEX, nativeVertices);
                this.appliedVersions.put(result.key, result.version);
                NativeSectionMesh old = this.meshes.put(result.key, new NativeSectionMesh(result.key, buffer, result.quads));
                if (old != null) old.buffer.close();
                this.uploadedSections++;
            } catch (Throwable t) {
                Logger.error("Voxy native GPU upload failed for section " + WorldEngine.pprintPos(result.key), t);
                this.failed = true;
            } finally {
                MemoryUtil.memFree(nativeVertices);
            }
        }
    }

    public void render(RenderPass pass, Matrix4f mvp, double cameraX, double cameraY, double cameraZ, FogParameters fog) {
        if (this.closed || this.failed) return;
        this.renderCalls++;
        this.processCompleted();
        this.requestStoredSectionsNear(cameraX, cameraZ);
        this.pumpDirtySections();
        if (this.meshes.isEmpty()) return;
        this.ensurePipeline(pass);
        if (this.opaquePipeline == null || this.failed) return;

        int maxQuads = 0;
        for (NativeSectionMesh m : this.meshes.values()) maxQuads = Math.max(maxQuads, m.quads);
        this.ensureIndexCapacity(Math.min(maxQuads, MAX_INDEX_QUADS));

        float maxDistance = 14312.0f;
        try {
            maxDistance = Math.max(2048.0f, (me.cortex.voxy.client.config.VoxyConfig.CONFIG.sectionRenderDistance * 32 + 4) * 1.7320508f * 16.0f);
        } catch (Throwable ignored) {
        }
        float fogStart = maxDistance * 0.72f;
        float fogEnd = maxDistance;
        float fogStrength = 0.82f;
        float fr = 0.70f, fg = 0.80f, fb = 0.95f;
        if (fog != null && Float.isFinite(fog.red()) && Float.isFinite(fog.green()) && Float.isFinite(fog.blue())) {
            fr = Math.max(0.0f, Math.min(1.0f, fog.red()));
            fg = Math.max(0.0f, Math.min(1.0f, fog.green()));
            fb = Math.max(0.0f, Math.min(1.0f, fog.blue()));
        }

        float[] m = new float[16];
        mvp.get(m);
        this.constants.clear();
        this.constants.asFloatBuffer().put(m);
        this.constants.position(64);
        this.constants.putFloat((float) cameraX).putFloat((float) cameraY).putFloat((float) cameraZ).putFloat(1.0f);
        this.constants.putFloat(fr).putFloat(fg).putFloat(fb).putFloat(1.0f);
        this.constants.putFloat(fogStart).putFloat(fogEnd).putFloat(fogStrength).putFloat(0.0f);
        this.constants.position(0);
        this.constants.limit(PIPELINE_PUSH_CONSTANTS);

        pass.setPipeline(this.opaquePipeline);
        pass.pushConstants(this.constants);
        pass.setIndexBuffer(this.indexBuffer, IndexType.INT);

        long drawn = 0;
        long quads = 0;
        float camX = (float) cameraX, camY = (float) cameraY, camZ = (float) cameraZ;
        float vanillaDistance = Math.max(64.0f, net.minecraft.client.Minecraft.getInstance().options.getEffectiveRenderDistance() * 16.0f - 4.0f);
        float vanillaDistanceSq = vanillaDistance * vanillaDistance;
        for (NativeSectionMesh mesh : this.meshes.values()) {
            if (mesh.quads > this.indexBufferQuads) continue;
            long key = mesh.key;
            int lvl = WorldEngine.getLevel(key);
            int sx = WorldEngine.getX(key);
            int sy = WorldEngine.getY(key);
            int sz = WorldEngine.getZ(key);
            int cellScale = 1 << lvl;
            float centerX = (sx << (5 + lvl)) + 16.0f * cellScale;
            float centerY = (sy << (5 + lvl)) + 16.0f * cellScale;
            float centerZ = (sz << (5 + lvl)) + 16.0f * cellScale;
            float dx = centerX - camX;
            float dy = centerY - camY;
            float dz = centerZ - camZ;
            if (dx * dx + dy * dy + dz * dz > maxDistance * maxDistance) continue;
            float halfExtent = 16.0f * cellScale;
            float nearestX = Math.max(0.0f, Math.abs(dx) - halfExtent);
            float nearestY = Math.max(0.0f, Math.abs(dy) - halfExtent);
            float nearestZ = Math.max(0.0f, Math.abs(dz) - halfExtent);
            if (nearestX * nearestX + nearestY * nearestY + nearestZ * nearestZ < vanillaDistanceSq) continue;
            pass.setVertexBuffer(0, mesh.buffer.slice());
            pass.drawIndexed(mesh.quads * 6, 1, 0, 0, 0);
            drawn++;
            quads += mesh.quads;
        }
        if (drawn > 0) {
            this.renderedSections = drawn;
            this.renderedQuads = quads;
        }
    }

    public void addDebugInfo(List<String> debug) {
        debug.add("[Native Vulkan] calls=" + this.renderCalls + " sections=" + this.meshes.size() + " drawn=" + this.renderedSections + " quads=" + this.renderedQuads
                + " meshing=" + this.activeWorkers.get() + " queued=" + this.dirtyVersions.size() + " submitted=" + this.submittedSections
                + " uploaded=" + this.uploadedSections + " empty=" + this.emptyResults + (this.failed ? " FAILED" : ""));
    }

    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.workers.shutdownNow();
        try {
            this.workers.awaitTermination(2, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        for (NativeSectionMesh mesh : this.meshes.values()) {
            try { mesh.buffer.close(); } catch (Throwable ignored) {}
        }
        this.meshes.clear();
        if (this.indexBuffer != null) {
            try { this.indexBuffer.close(); } catch (Throwable ignored) {}
            this.indexBuffer = null;
        }
        if (this.opaquePipeline != null) {
            try { this.opaquePipeline.close(); } catch (Throwable ignored) {}
            this.opaquePipeline = null;
        }
        Logger.info("Voxy native Vulkan renderer closed (uploaded sections: " + this.uploadedSections + ")");
    }

    private record NativeSectionMesh(long key, GpuBuffer buffer, int quads) {}

    private record MeshResult(long key, long version, byte[] vertexBytes, int quads, boolean present) {
        static MeshResult failed(long key, long version) {
            return new MeshResult(key, version, null, 0, false);
        }
    }

    private static final class VertexSink {
        byte[] data;
        int size;

        VertexSink(int initialCapacity) {
            this.data = new byte[Math.max(256, initialCapacity)];
        }

        private void ensure(int extra) {
            int needed = this.size + extra;
            if (needed <= this.data.length) return;
            int newLength = this.data.length;
            while (newLength < needed) {
                newLength = newLength + (newLength >> 1) + 256;
            }
            this.data = Arrays.copyOf(this.data, newLength);
        }

        private void putFloat(float v) {
            int bits = Float.floatToRawIntBits(v);
            this.data[this.size++] = (byte) bits;
            this.data[this.size++] = (byte) (bits >> 8);
            this.data[this.size++] = (byte) (bits >> 16);
            this.data[this.size++] = (byte) (bits >> 24);
        }

        private void putColor(int r, int g, int b) {
            this.data[this.size++] = (byte) r;
            this.data[this.size++] = (byte) g;
            this.data[this.size++] = (byte) b;
            this.data[this.size++] = (byte) 255;
        }

        private void vertex(float x, float y, float z, int r, int g, int b) {
            this.putFloat(x);
            this.putFloat(y);
            this.putFloat(z);
            this.putColor(r, g, b);
        }

        void quad(float x0, float y0, float z0,
                  float x1, float y1, float z1,
                  float x2, float y2, float z2,
                  float x3, float y3, float z3,
                  int r, int g, int b) {
            this.ensure(64);
            this.vertex(x0, y0, z0, r, g, b);
            this.vertex(x1, y1, z1, r, g, b);
            this.vertex(x2, y2, z2, r, g, b);
            this.vertex(x3, y3, z3, r, g, b);
        }

        byte[] toByteArray() {
            return Arrays.copyOf(this.data, this.size);
        }
    }
}
