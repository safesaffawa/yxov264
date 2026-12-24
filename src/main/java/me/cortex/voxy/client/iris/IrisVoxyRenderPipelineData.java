package me.cortex.voxy.client.iris;

import com.google.common.collect.ImmutableSet;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.opengl.GlBuffer;
import com.mojang.renderpearl.backend.opengl.GlTextureView;
import it.unimi.dsi.fastutil.ints.Int2ObjectLinkedOpenHashMap;
import it.unimi.dsi.fastutil.ints.Int2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectFunction;
import me.cortex.voxy.client.core.IrisVoxyRenderPipeline;
import me.cortex.voxy.client.core.rendering.util.LightMapHelper;
import me.cortex.voxy.client.mixin.iris.IrisRenderingPipelineAccessor;
import me.cortex.voxy.common.Logger;
import net.irisshaders.iris.backend.IrisImage;
import net.irisshaders.iris.gl.buffer.ShaderStorageBufferHolder;
import net.irisshaders.iris.gl.image.ImageHolder;
import net.irisshaders.iris.gl.sampler.SamplerHolder;
import net.irisshaders.iris.gl.texture.InternalTextureFormat;
import net.irisshaders.iris.pipeline.IrisRenderingPipeline;
import net.irisshaders.iris.targets.RenderTarget;
import net.irisshaders.iris.targets.RenderTargets;
import net.irisshaders.iris.targets.WorldRenderTargets;
import net.irisshaders.iris.uniforms.buffer.FrameUniforms;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.util.*;
import java.util.function.IntConsumer;
import java.util.function.LongConsumer;
import java.util.function.Supplier;
import java.util.stream.Collectors;

import static org.lwjgl.opengl.ARBDirectStateAccess.glBindTextureUnit;
import static org.lwjgl.opengl.ARBUniformBufferObject.glBindBufferBase;
import static org.lwjgl.opengl.GL33C.glBindSampler;
import static org.lwjgl.opengl.GL43C.GL_SHADER_STORAGE_BUFFER;

public class IrisVoxyRenderPipelineData {
    public IrisVoxyRenderPipeline thePipeline;
    public int[] opaqueDrawTargets;
    public int[] translucentDrawTargets;
    private final IrisRenderingPipeline irisPipeline;
    private final int[] opaqueTargetIndices;
    private final int[] translucentTargetIndices;
    private final String opaquePatch;
    private final String translucentPatch;
    private final StructLayout uniforms;
    private final Runnable blendingSetup;
    private final ImageSet imageSet;
    private final SSBOSet ssboSet;
    public final boolean renderToVanillaDepth;
    public final float[] resolutionScale;
    public final String TAA;
    public final boolean useViewportDims;
    public final boolean deferTranslucency;
    public final boolean skipShaderDepthHackFix;
    public final boolean useDynamicFarPlane;

    private IrisVoxyRenderPipelineData(IrisShaderPatch patch, IrisRenderingPipeline irisPipeline, int[] opaqueTargetIndices, int[] translucentTargetIndices, int[] opaqueDrawTargets, int[] translucentDrawTargets, StructLayout uniformSet, Runnable blendingSetup, ImageSet imageSet, SSBOSet ssboSet) {
        this.irisPipeline = irisPipeline;
        this.opaqueTargetIndices = opaqueTargetIndices;
        this.translucentTargetIndices = translucentTargetIndices;
        this.opaqueDrawTargets = opaqueDrawTargets;
        this.translucentDrawTargets = translucentDrawTargets;
        this.opaquePatch = patch.getPatchOpaqueSource();
        this.translucentPatch = patch.getPatchTranslucentSource();
        this.uniforms = uniformSet;
        this.blendingSetup = blendingSetup;
        this.imageSet = imageSet;
        this.ssboSet = ssboSet;
        this.renderToVanillaDepth = patch.emitToVanillaDepth();
        this.TAA = patch.getTAAShift();
        this.resolutionScale = patch.getRenderScale();
        this.useViewportDims = patch.useViewportDims();
        this.deferTranslucency = patch.deferedTranslucentRendering();
        this.skipShaderDepthHackFix = patch.skipShaderDepthHackFix();
        this.useDynamicFarPlane = patch.useDynamicFarPlane();
    }

    public SSBOSet getSsboSet() {
        return this.ssboSet;
    }

    public ImageSet getImageSet() {
        return this.imageSet;
    }

    public StructLayout getUniforms() {
        return this.uniforms;
    }
    public Runnable getBlender() {
        return this.blendingSetup;
    }
    public String opaqueFragPatch() {
        return this.opaquePatch;
    }
    public String translucentFragPatch() {
        return this.translucentPatch;
    }


    public static IrisVoxyRenderPipelineData buildPipeline(IrisRenderingPipeline ipipe, IrisShaderPatch patch, ShaderStorageBufferHolder ssboHolder) {
        var uniforms = createUniformLayoutStructAndUpdater(createUniformSet(ipipe.getFrameUniforms(), patch));


        var imageSet = createImageSet(ipipe, patch);

        var ssboSet = createSSBOLayouts(patch.getSSBOs(), ssboHolder);

        int[] opaqueTargetIndices = patch.getOpqaueTargets();
        int[] translucentTargetIndices = patch.getTranslucentTargets();
        var opaqueDrawTargets = getDrawBuffers(opaqueTargetIndices, ipipe.getFlippedAfterPrepare(), ((IrisRenderingPipelineAccessor)ipipe).getRenderTargets());
        var translucentDrawTargets = getDrawBuffers(translucentTargetIndices, ipipe.getFlippedAfterPrepare(), ((IrisRenderingPipelineAccessor)ipipe).getRenderTargets());



        //TODO: need to transform the string patch with the uniform decleration aswell as sampler declerations
        return new IrisVoxyRenderPipelineData(patch, ipipe, opaqueTargetIndices, translucentTargetIndices, opaqueDrawTargets, translucentDrawTargets, uniforms, patch.createBlendSetup(), imageSet, ssboSet);
    }

    /**
     * Iris can recreate render target GPU textures while its pipeline object stays alive (for
     * example when the window or resolution changes). Refresh the cached GL texture names so
     * Voxy's framebuffer attachments do not keep pointing at deleted texture names. Returns
     * whether any draw target changed, allowing the caller to reattach the framebuffers.
     */
    public boolean refreshDrawTargets() {
        RenderTargets renderTargets = ((IrisRenderingPipelineAccessor) this.irisPipeline).getRenderTargets();
        var flipped = this.irisPipeline.getFlippedAfterPrepare();
        int[] opaqueTargets = getDrawBuffers(this.opaqueTargetIndices, flipped, renderTargets);
        int[] translucentTargets = getDrawBuffers(this.translucentTargetIndices, flipped, renderTargets);
        boolean changed = !Arrays.equals(this.opaqueDrawTargets, opaqueTargets)
                || !Arrays.equals(this.translucentDrawTargets, translucentTargets);
        this.opaqueDrawTargets = opaqueTargets;
        this.translucentDrawTargets = translucentTargets;
        return changed;
    }

    private static int[] getDrawBuffers(int[] targets, ImmutableSet<Integer> stageWritesToAlt, RenderTargets rt) {
        int[] targetTextures = new int[targets.length];
        for(int i = 0; i < targets.length; i++) {
            RenderTarget target = rt.getOrCreate(targets[i]);
            boolean alternative = stageWritesToAlt.contains(targets[i]);
            var textureView = target.getTextureView(alternative, false);
            if (!(textureView instanceof GlTextureView glView)) {
                throw new IllegalStateException("Voxy requires OpenGL texture views for Iris render targets");
            }
            targetTextures[i] = glView.glId();
        }
        return targetTextures;
    }


    public boolean shouldDeferTranslucency() {
        return false;
    }

    public record StructLayout(int size, String layout, LongConsumer updater) {}

    private enum LayoutType {
        INT("int", 4, 4),
        FLOAT("float", 4, 4),
        BOOL("bool", 4, 4),
        VEC2("vec2", 8, 8),
        VEC2I("ivec2", 8, 8),
        VEC3("vec3", 12, 16),
        VEC3I("ivec3", 12, 16),
        VEC4("vec4", 16, 16),
        VEC4I("ivec4", 16, 16),
        MAT3("mat3", 48, 16),
        MAT4("mat4", 64, 16);

        final String glsl;
        final int size;
        final int alignment;

        LayoutType(String glsl, int size, int alignment) {
            this.glsl = glsl;
            this.size = size;
            this.alignment = alignment;
        }

        static LayoutType fromGlsl(String glsl) {
            for (var type : values()) {
                if (type.glsl.equals(glsl)) return type;
            }
            return null;
        }
    }

    private static int align(int value, int alignment) {
        return (value + alignment - 1) / alignment * alignment;
    }

    private static StructLayout createUniformLayoutStructAndUpdater(List<UniformWritingHolder> uniforms) {
        if (uniforms.isEmpty()) {
            return null;
        }

        StringBuilder struct = new StringBuilder("{\n");
        LongConsumer[] updaters = new LongConsumer[uniforms.size()];
        int offset = 0;
        int i = 0;
        for (var uniform : uniforms) {
            offset = align(offset, uniform.type.alignment);
            struct.append('\t').append(uniform.type.glsl).append(' ').append(uniform.name).append(";\n");
            updaters[i++] = uniform.writingFactory.get(offset);
            offset += uniform.type.size;
        }
        struct.append('}');
        int size = align(offset, 16);
        final int structSize = size;
        LongConsumer updater = ptr -> {
            for (var writer : updaters) {
                writer.accept(ptr);
            }
        };
        return new StructLayout(structSize, struct.toString(), updater);
    }

    private record UniformWritingHolder(String name, LayoutType type, Long2ObjectFunction<LongConsumer> writingFactory) {
    }

    private static List<UniformWritingHolder> createUniformSet(FrameUniforms frameUniforms, IrisShaderPatch patch) {
        List<UniformWritingHolder> uniforms = new ArrayList<>();
        if (frameUniforms == null) {
            Logger.error("Voxy iris: Iris frame uniforms are unavailable");
            return uniforms;
        }

        Set<String> seenUniforms = new HashSet<>();
        Set<String> missingUniforms = new LinkedHashSet<>();
        var frameLayout = frameUniforms.getLayout().uniforms();
        for (String name : patch.getUniformList()) {
            if (!seenUniforms.add(name)) continue;
            var source = frameLayout.get(name);
            if (source == null) {
                missingUniforms.add(name);
                continue;
            }
            LayoutType type = LayoutType.fromGlsl(source.type().glsl());
            if (type == null || !source.type().dimensions().isEmpty() || source.type().size() != type.size) {
                Logger.error("Voxy iris: unsupported uniform type for " + name + ": " + source.type().glsl());
                continue;
            }
            final long sourceOffset = source.offset();
            final int copyBytes = source.type().size();
            uniforms.add(new UniformWritingHolder(name, type, destinationOffset -> ptr -> {
                ByteBuffer data = frameUniforms.data();
                MemoryUtil.memCopy(MemoryUtil.memAddress(data) + sourceOffset, ptr + destinationOffset, copyBytes);
            }));
        }

        if (!missingUniforms.isEmpty()) {
            Logger.error("The following uniforms could not be found in Iris frame uniforms: ["
                    + missingUniforms.stream().sorted(String::compareToIgnoreCase).collect(Collectors.joining(",")) + "]");
        }
        return uniforms;
    }
    private record TextureWSampler(String name, SamplerHolder.TextureBinding binding, java.util.function.IntSupplier externalTexture) { }
    public record ImageSet(String layout, IntConsumer bindingFunction) {

    }
    private static ImageSet createImageSet(IrisRenderingPipeline ipipe, IrisShaderPatch patch) {
        var samplerDataSet = patch.getSamplerSet();
        if (samplerDataSet == null) return null;
        Set<String> samplerNameSet = new LinkedHashSet<>(samplerDataSet.keySet());
        if (samplerNameSet.isEmpty()) return null;

        Map<String, SamplerHolder.TextureBinding> bindings = new LinkedHashMap<>();
        Map<String, Integer> externalUnits = new LinkedHashMap<>();

        SamplerHolder samplerBuilder = new SamplerHolder() {
            @Override
            public boolean hasSampler(String name) {
                return samplerNameSet.contains(name);
            }

            @Override
            public boolean addTextureSampler(TextureBinding binding, boolean defaultSampler, String... names) {
                boolean used = false;
                for (var name : names) {
                    if (samplerNameSet.contains(name)) {
                        bindings.putIfAbsent(name, binding);
                        used = true;
                    }
                }
                return used;
            }

            @Override
            public void addExternalSampler(int textureUnit, String... names) {
                for (var name : names) {
                    if (samplerNameSet.contains(name)) {
                        externalUnits.putIfAbsent(name, textureUnit);
                    }
                }
            }
        };

        ImageHolder imageBuilder = new ImageHolder() {
            @Override
            public boolean hasImage(String name) {
                return false;
            }

            @Override
            public void addTextureImage(Supplier<GpuTextureView> texture, InternalTextureFormat format, String name) {
            }

            @Override
            public void addImage(Supplier<IrisImage> image, InternalTextureFormat format, String name) {
            }
        };

        ipipe.addGbufferOrShadowSamplers(samplerBuilder, imageBuilder, ipipe::getFlippedAfterPrepare,
                false, true, true, false, WorldRenderTargets.Phase.OPAQUE);

        List<TextureWSampler> samplers = new ArrayList<>();
        for (String name : samplerNameSet) {
            var binding = bindings.get(name);
            if (binding != null) {
                samplers.add(new TextureWSampler(name, binding, null));
            } else if (externalUnits.containsKey(name)) {
                java.util.function.IntSupplier externalTexture = "lightmap".equals(name)
                        ? LightMapHelper::getLightmapTextureId : () -> 0;
                samplers.add(new TextureWSampler(name, null, externalTexture));
            } else {
                Logger.error("Voxy iris: requested sampler was not provided by Iris: " + name);
            }
        }

        if (samplers.size() != samplerNameSet.size()) {
            Logger.error("Did not find all requested samplers. Found ["
                    + samplers.stream().map(TextureWSampler::name).collect(Collectors.joining(", "))
                    + "] expected " + samplerNameSet);
        }

        StringBuilder builder = new StringBuilder();
        int i = 0;
        for (var sampler : samplers) {
            String samplerType = samplerDataSet.get(sampler.name);
            builder.append("layout(binding=(BASE_SAMPLER_BINDING_INDEX+").append(i).append(")) uniform ")
                    .append(samplerType).append(" ").append(sampler.name).append(";\n");
            i++;
        }

        IntConsumer bindingFunction = base -> {
            for (int j = 0; j < samplers.size(); j++) {
                int unit = base + j;
                var sampler = samplers.get(j);
                int textureId = 0;
                int samplerId = 0;
                if (sampler.binding != null) {
                    var view = sampler.binding.texture() == null ? null : sampler.binding.texture().get();
                    if (view instanceof GlTextureView glView) {
                        textureId = glView.glId();
                    }
                    var glSampler = sampler.binding.sampler() == null ? null : sampler.binding.sampler().get();
                    if (glSampler != null) {
                        samplerId = glSampler.getId();
                    }
                } else if (sampler.externalTexture != null) {
                    textureId = sampler.externalTexture.getAsInt();
                }
                glBindTextureUnit(unit, textureId);
                glBindSampler(unit, samplerId);
            }
        };
        return new ImageSet(builder.toString(), bindingFunction);
    }
    public record SSBOSet(String layout, IntConsumer bindingFunction){}
    private record SSBOBinding(int irisIndex, int bindingOffset) {}
    private static SSBOSet createSSBOLayouts(Int2ObjectMap<String> ssbos, ShaderStorageBufferHolder ssboStore) {
        if (ssboStore == null) return null;//If there is no store, there cannot be any ssbos
        if (ssbos.isEmpty()) return null;
        String header = "";
        if (ssbos.containsKey(-1)) header = ssbos.remove(-1);
        StringBuilder builder = new StringBuilder(header);
        builder.append("\n");
        SSBOBinding[] bindings = new SSBOBinding[ssbos.size()];
        int i = 0;
        for (var entry : ssbos.int2ObjectEntrySet()) {
            var val = entry.getValue();
            bindings[i] = new SSBOBinding(entry.getIntKey(), i);
            builder.append("layout(binding = (BUFFER_BINDING_INDEX_BASE+").append(i).append(")) restrict buffer IrisBufferBinding").append(i);
            builder.append(" ").append(val).append(";\n");
            i++;
        }
        //ssboStore.getBufferIndex()
        IntConsumer bindingFunction = base->{
            for (var binding : bindings) {
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, base+binding.bindingOffset,
                        ((GlBuffer) ssboStore.getBuffer(binding.irisIndex).buffer()).handle());
            }
        };
        return new SSBOSet(builder.toString(), bindingFunction);
    }
}
