package me.cortex.voxy.client.iris;

import net.irisshaders.iris.gl.sampler.GlSampler;
import net.irisshaders.iris.gl.sampler.SamplerHolder;
import net.irisshaders.iris.pipeline.IrisRenderingPipeline;
import net.minecraft.client.Minecraft;

public class VoxySamplers {
    public static void addSamplers(IrisRenderingPipeline pipeline, SamplerHolder samplers) {
        var patchData = ((IGetVoxyPatchData) pipeline).voxy$getPatchData();
        if (patchData == null) return;

        samplers.addTextureSampler(new SamplerHolder.TextureBinding("voxy/opaqueDepth",
                        VoxySamplers::getOpaqueDepthView, () -> GlSampler.MIPPED_NEAREST_NEAREST),
                false, "vxDepthTexOpaque");

        samplers.addTextureSampler(new SamplerHolder.TextureBinding("voxy/translucentDepth",
                        VoxySamplers::getTranslucentDepthView, () -> GlSampler.MIPPED_NEAREST_NEAREST),
                false, "vxDepthTexTrans");
    }

    private static com.mojang.blaze3d.pipeline.RenderTarget getMainTarget() {
        return Minecraft.getInstance().gameRenderer.mainRenderTarget();
    }

    private static com.mojang.renderpearl.api.textures.GpuTextureView getOpaqueDepthView() {
        var current = net.irisshaders.iris.Iris.getPipelineManager().getPipelineNullable();
        if (current instanceof IGetIrisVoxyPipelineData pipeline) {
            var data = pipeline.voxy$getPipelineData();
            if (data != null && data.thePipeline != null) {
                var view = data.thePipeline.fb.getIrisView();
                if (view != null) return view;
            }
        }
        var main = getMainTarget();
        return main == null ? null : main.getDepthTextureView();
    }

    private static com.mojang.renderpearl.api.textures.GpuTextureView getTranslucentDepthView() {
        var current = net.irisshaders.iris.Iris.getPipelineManager().getPipelineNullable();
        if (current instanceof IGetIrisVoxyPipelineData pipeline) {
            var data = pipeline.voxy$getPipelineData();
            if (data != null && data.thePipeline != null) {
                var view = data.thePipeline.fbTranslucent.getIrisView();
                if (view != null) return view;
            }
        }
        var main = getMainTarget();
        return main == null ? null : main.getDepthTextureView();
    }
}

