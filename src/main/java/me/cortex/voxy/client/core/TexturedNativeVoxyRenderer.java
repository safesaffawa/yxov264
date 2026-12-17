package me.cortex.voxy.client.core;

import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.commands.RenderPass;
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

    private final WorldEngine world;
    private final ModelBakerySubsystem modelService;
    private final RenderGenerationService renderGen;
    private final NativeModelStorage modelStorage;
    private final GpuDevice device;

    private final ConcurrentHashMap<Long, NativeSectionMesh> meshes = new ConcurrentHashMap<>();
    private final ConcurrentLinkedQueue<BuiltSection> builtQueue = new ConcurrentLinkedQueue<>();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet storedSections = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();
    private final it.unimi.dsi.fastutil.longs.LongOpenHashSet requestedStored = new it.unimi.dsi.fastutil.longs.LongOpenHashSet();

    private final ByteBuffer constants = ByteBuffer.allocateDirect(PIPELINE_PUSH_CONSTANTS).order(ByteOrder.nativeOrder());

    private GpuBuffer indexBuffer;
    private int indexBufferQuads;
    private GpuTexture atlasTexture;
    private GpuTextureView atlasView;
    private GpuSampler atlasSampler;
    private CompiledRenderPipeline opaquePipeline;
    private CompiledRenderPipeline translucentPipeline;
    private RenderPassLayout.Subpass pipelineSubpass;
    private volatile CardinalLighting cardinalLighting = CardinalLighting.DEFAULT;
    private boolean failed;
    private volatile boolean closed;

    private final AtomicInteger queuedBuilt = new AtomicInteger();
    private long renderCalls;
    private long decodedSections;
    private long decodedQuads;
    private long uploadedSections;
    private long decodedOpaqueQuads;
    private long decodedTranslucentQuads;
    private long lastStoredScanXBits = Long.MIN_VALUE;
    private long lastStoredScanZBits = Long.MIN_VALUE;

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
        try {
            this.world.storage.iteratePositions(2, (long key) -> this.storedSections.add(key));
            Logger.info("Voxy native textured renderer found " + this.storedSections.size() + " stored LOD2 sections");
        } catch (Throwable t) {
            Logger.warn("Voxy native textured renderer could not enumerate stored LOD2 sections: " + t);
        }
        this.world.setDirtyCallback(this::onSectionDirty);
        Logger.info("Voxy textured native Vulkan renderer created on shared device " + this.device.getDeviceInfo().name());
    }

    private void onSectionDirty(WorldSection section, int updateFlags, int neighborMask) {
        if (this.closed) return;
        if (section.lvl != 2) return;
        this.renderGen.enqueueTask(section.key);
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

    private void ensureAtlas() {
        if (this.atlasTexture != null) return;
        this.atlasTexture = this.device.createTexture(() -> "Voxy baked block model atlas", GpuTexture.USAGE_COPY_DST | GpuTexture.USAGE_COPY_SRC | GpuTexture.USAGE_TEXTURE_BINDING,
                GpuFormat.RGBA8_UNORM, NativeModelStorage.ATLAS_WIDTH, NativeModelStorage.ATLAS_HEIGHT, 1, NativeModelStorage.MIP_LEVELS);
        this.atlasView = this.device.createTextureView(this.atlasTexture);
        this.atlasSampler = this.device.createSampler(AddressMode.CLAMP_TO_EDGE, AddressMode.CLAMP_TO_EDGE, FilterMode.LINEAR, FilterMode.LINEAR, 1,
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
            boolean sawDebugModel = false;
            while (iterator.hasNext()) {
                int modelId = iterator.nextInt();
                iterator.remove();
                if (modelId == 30) sawDebugModel = true;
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
            if (sawDebugModel && !this.debugTileDumped) {
                this.debugTileDumped = true;
                int tileX = (30 % NativeModelStorage.ATLAS_COLUMNS) * NativeModelStorage.TILE_WIDTH;
                int tileY = (30 / NativeModelStorage.ATLAS_COLUMNS) * NativeModelStorage.TILE_HEIGHT;
                GpuBuffer readback = this.device.createBuffer(() -> "Voxy native debug atlas readback", GpuBuffer.USAGE_MAP_READ | GpuBuffer.USAGE_COPY_DST,
                        NativeModelStorage.TILE_WIDTH * NativeModelStorage.TILE_HEIGHT * 4L);
                this.device.createCommandEncoder().copyTextureToBuffer(this.atlasTexture, readback, 0L, 0, tileX, tileY,
                        NativeModelStorage.TILE_WIDTH, NativeModelStorage.TILE_HEIGHT);
                com.mojang.blaze3d.systems.RenderSystem.queueFencedTask(() -> {
                    try (var view = readback.map(true, false)) {
                        var data = view.data();
                        java.awt.image.BufferedImage img = new java.awt.image.BufferedImage(NativeModelStorage.TILE_WIDTH, NativeModelStorage.TILE_HEIGHT, java.awt.image.BufferedImage.TYPE_INT_ARGB);
                        for (int y = 0; y < NativeModelStorage.TILE_HEIGHT; y++) for (int x = 0; x < NativeModelStorage.TILE_WIDTH; x++) {
                            int v = data.getInt((y * NativeModelStorage.TILE_WIDTH + x) * 4);
                            img.setRGB(x, y, ((v & 0xFF) << 16) | (((v >> 8) & 0xFF) << 8) | ((v >> 16) & 0xFF) | (v & 0xFF000000));
                        }
                        javax.imageio.ImageIO.write(img, "png", new java.io.File("D:\\voxyfor263\\native-gpu-tile30.png"));
                    } catch (Throwable t) {
                        Logger.error("Voxy native GPU atlas dump failed", t);
                    } finally {
                        readback.close();
                    }
                });
            }
        } finally {
            MemoryUtil.memFree(scratch);
        }
    }

    private boolean debugTileDumped;

    public void tick() {
        if (this.closed || this.failed) return;
        try {
            var level = net.minecraft.client.Minecraft.getInstance().level;
            if (level != null) this.cardinalLighting = level.cardinalLighting();
            this.modelService.tick(0);
            this.uploadDirtyAtlasTiles();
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
        NativeQuadDecoder.Decoded decoded = NativeQuadDecoder.decode(built, this.modelStorage, this.cardinalLighting);
        long key = built.position;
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

    private CompiledRenderPipeline.Pending compilePipeline(RenderPassLayout.Subpass subpass, boolean translucent) throws Exception {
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
                    vFog = fog * fog * (3.0 - 2.0 * fog) * pc.fogRange.z;
                    vUV = inUV;
                    vColor = inColor;
                    vTint = inTint;
                    vFlags = inFlags;
                    vWorldY = inPos.y;
                }
                """;
        String fragmentSource = """
                #version 450
                layout(set = 0, binding = 0) uniform sampler2D blockAtlas;
                layout(location = 0) in vec2 vUV;
                layout(location = 1) flat in vec4 vColor;
                layout(location = 2) flat in vec4 vTint;
                layout(location = 3) flat in uint vFlags;
                layout(location = 4) in float vFog;
                layout(location = 5) in float vWorldY;
                layout(location = 0) out vec4 outColor;
                layout(push_constant) uniform VoxyConstants {
                    mat4 mvp;
                    vec4 camPos;
                    vec4 fogColor;
                    vec4 fogRange;
                } pc;
                void main() {
                #ifdef DEBUG_DEPTH
                    outColor = vec4(vec3(gl_FragCoord.z), 1.0);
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
                    vec4 tex = texture(blockAtlas, vUV);
                #ifdef DEBUG_UV
                    outColor = vec4(fract(vUV.x * 32.0), fract(vUV.y * 256.0), 0.0, 1.0);
                    return;
                #endif
                #ifdef DEBUG_RAW_TEXTURE
                    outColor = vec4(tex.rgb, 1.0);
                    return;
                #endif
                    vec3 rgb = tex.rgb * vColor.rgb;
                    uint tintMode = (vFlags >> 1) & 3u;
                    if (tintMode == 2u || (tintMode == 1u && abs(tex.r - tex.g) < 0.02 && abs(tex.g - tex.b) < 0.02)) {
                        rgb *= vTint.rgb;
                    }
                #ifdef DEBUG_ALBEDO
                    outColor = vec4(rgb * 1.35, 1.0);
                    return;
                #endif
                #ifdef DEBUG_LIGHT
                    outColor = vec4(vec3(vColor.r), 1.0);
                    return;
                #endif
                #ifdef TRANSLUCENT
                    float alpha = tex.a * vColor.a;
                #else
                    if ((vFlags & 1u) != 0u && tex.a < 0.1) discard;
                    float alpha = 1.0;
                #endif
                    rgb = mix(rgb, pc.fogColor.rgb, vFog);
                    outColor = vec4(rgb, alpha);
                }
                """;
        if (translucent) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define TRANSLUCENT");
        if (Boolean.getBoolean("voxy.nativeVulkan.debugRawTexture")) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_RAW_TEXTURE");
        if (Boolean.getBoolean("voxy.nativeVulkan.debugUV")) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_UV");
        if ("albedo".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_ALBEDO");
        if ("light".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_LIGHT");
        if ("height".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_HEIGHT");
        if ("face".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_FACE");
        if ("depth".equals(System.getProperty("voxy.nativeVulkan.debugMode"))) fragmentSource = fragmentSource.replaceFirst("#version 450", "#version 450\n#define DEBUG_DEPTH");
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
                targets.add(translucent ? new ColorTargetState(BlendFunction.TRANSLUCENT) : ColorTargetState.DEFAULT);
            }
            CompareOp depthCompare = CompareOp.GREATER_THAN_OR_EQUAL;
            String compareOverride = System.getProperty("voxy.nativeVulkan.depthCompare", "");
            if (compareOverride.equalsIgnoreCase("less")) depthCompare = CompareOp.LESS_THAN;
            else if (compareOverride.equalsIgnoreCase("lequal")) depthCompare = CompareOp.LESS_THAN_OR_EQUAL;
            else if (compareOverride.equalsIgnoreCase("greater")) depthCompare = CompareOp.GREATER_THAN;
            var createInfo = new CompiledRenderPipeline.CreateInfo(
                    translucent ? "Voxy textured native translucent" : "Voxy textured native opaque",
                    List.of(vertexModule, fragmentModule),
                    List.of(new CompiledRenderPipeline.CreateInfo.VertexBuffer(0, VERTEX_STRIDE, 0)),
                    List.of(
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 0, 0, GpuFormat.RGB32_FLOAT),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 1, 12, GpuFormat.RG32_FLOAT),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 2, 20, GpuFormat.RGBA8_UNORM),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 3, 24, GpuFormat.RGBA8_UNORM),
                            new CompiledRenderPipeline.CreateInfo.AttribBinding(0, 4, 28, GpuFormat.R32_UINT)
                    ),
                    List.of(new CompiledRenderPipeline.CreateInfo.Uniform("blockAtlas", 0, 0, UniformType.COMBINED_IMAGE_SAMPLER, null)),
                    PIPELINE_PUSH_CONSTANTS,
                    new DepthStencilState(depthCompare, !translucent),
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
        if (this.opaquePipeline != null && this.translucentPipeline != null && this.pipelineSubpass != null && this.pipelineSubpass.equals(subpass)) {
            return;
        }
        if (this.opaquePipeline != null) this.opaquePipeline.close();
        if (this.translucentPipeline != null) this.translucentPipeline.close();
        this.opaquePipeline = null;
        this.translucentPipeline = null;
        try {
            this.ensureAtlas();
            this.opaquePipeline = this.compilePipeline(subpass, false).finishCompile();
            this.translucentPipeline = this.compilePipeline(subpass, true).finishCompile();
            this.pipelineSubpass = subpass;
            Logger.info("Voxy textured native Vulkan pipelines compiled for subpass '" + subpass.name() + "'");
        } catch (Throwable t) {
            this.failed = true;
            Logger.error("Voxy textured native Vulkan pipeline creation failed", t);
        }
    }

    private void requestStoredSectionsNear(double cameraX, double cameraZ) {
        if (this.storedSections.isEmpty()) return;
        long xBits = Double.doubleToLongBits(cameraX);
        long zBits = Double.doubleToLongBits(cameraZ);
        if (xBits == this.lastStoredScanXBits && zBits == this.lastStoredScanZBits) return;
        this.lastStoredScanXBits = xBits;
        this.lastStoredScanZBits = zBits;
        float radius = 1536.0f;
        float radiusSq = (radius + 128.0f) * (radius + 128.0f);
        var iterator = this.storedSections.iterator();
        int requested = 0;
        while (iterator.hasNext()) {
            long key = iterator.nextLong();
            if (!this.requestedStored.add(key)) continue;
            float cx = (WorldEngine.getX(key) << 7) + 64.0f;
            float cz = (WorldEngine.getZ(key) << 7) + 64.0f;
            float dx = cx - (float) cameraX;
            float dz = cz - (float) cameraZ;
            if (dx * dx + dz * dz <= radiusSq) {
                this.renderGen.enqueueTask(key);
                requested++;
            }
        }
        if (requested > 0) Logger.info("Voxy textured native requested " + requested + " stored LOD2 sections");
    }

    public void render(RenderPass pass, Matrix4f mvp, double cameraX, double cameraY, double cameraZ, FogParameters fog) {
        if (this.closed || this.failed) return;
        this.renderCalls++;
        this.requestStoredSectionsNear(cameraX, cameraZ);
        if (this.meshes.isEmpty()) return;
        this.ensurePipelines(pass);
        if (this.opaquePipeline == null || this.translucentPipeline == null || this.failed) return;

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

        float camX = (float) cameraX, camY = (float) cameraY, camZ = (float) cameraZ;
        float vanillaDistance = Math.max(64.0f, net.minecraft.client.Minecraft.getInstance().options.getEffectiveRenderDistance() * 16.0f - 4.0f);
        float vanillaDistanceSq = vanillaDistance * vanillaDistance;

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

        pass.setIndexBuffer(this.indexBuffer, IndexType.INT);
        long drawnOpaque = 0, drawnTranslucent = 0, drawnQuadsOpaque = 0, drawnQuadsTranslucent = 0;

        pass.setPipeline(this.opaquePipeline);
        pass.pushConstants(this.constants);
        pass.setUniform("blockAtlas", this.atlasView, this.atlasSampler);
        for (NativeSectionMesh mesh : this.meshes.values()) {
            if (mesh.opaqueQuads <= 0 || mesh.opaqueQuads > this.indexBufferQuads) continue;
            if (!this.shouldDrawSection(mesh.key, camX, camY, camZ, maxDistance, vanillaDistanceSq)) continue;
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

        pass.setPipeline(this.translucentPipeline);
        pass.pushConstants(this.constants);
        pass.setUniform("blockAtlas", this.atlasView, this.atlasSampler);
        for (NativeSectionMesh mesh : this.meshes.values()) {
            if (mesh.translucentQuads <= 0 || mesh.translucentQuads > this.indexBufferQuads) continue;
            if (!this.shouldDrawSection(mesh.key, camX, camY, camZ, maxDistance, vanillaDistanceSq)) continue;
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
        this.drawnOpaque = drawnOpaque;
        this.drawnTranslucent = drawnTranslucent;
        this.drawnQuadsOpaque = drawnQuadsOpaque;
        this.drawnQuadsTranslucent = drawnQuadsTranslucent;
    }

    private long drawnOpaque, drawnTranslucent, drawnQuadsOpaque, drawnQuadsTranslucent;

    private boolean shouldDrawSection(long key, float camX, float camY, float camZ, float maxDistance, float vanillaDistanceSq) {
        int lvl = WorldEngine.getLevel(key);
        int cellScale = 1 << lvl;
        float centerX = (WorldEngine.getX(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerY = (WorldEngine.getY(key) << (5 + lvl)) + 16.0f * cellScale;
        float centerZ = (WorldEngine.getZ(key) << (5 + lvl)) + 16.0f * cellScale;
        float dx = centerX - camX;
        float dy = centerY - camY;
        float dz = centerZ - camZ;
        if (dx * dx + dy * dy + dz * dz > maxDistance * maxDistance) return false;
        float halfExtent = 16.0f * cellScale;
        float nearestX = Math.max(0.0f, Math.abs(dx) - halfExtent);
        float nearestY = Math.max(0.0f, Math.abs(dy) - halfExtent);
        float nearestZ = Math.max(0.0f, Math.abs(dz) - halfExtent);
        return nearestX * nearestX + nearestY * nearestY + nearestZ * nearestZ >= vanillaDistanceSq;
    }

    public void addDebugInfo(List<String> debug) {
        debug.add("[Native Vulkan textured] sections=" + this.meshes.size() + " drawn=" + (this.drawnOpaque + this.drawnTranslucent)
                + " quads=" + (this.drawnQuadsOpaque + this.drawnQuadsTranslucent) + " pendingBuilt=" + this.queuedBuilt.get()
                + " decoded=" + this.decodedSections + " uploaded=" + this.uploadedSections + (this.failed ? " FAILED" : ""));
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
