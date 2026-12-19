package me.cortex.voxy.client.mixin.iris;

import com.google.common.collect.ImmutableList;
import me.cortex.voxy.client.config.VoxyConfig;
import me.cortex.voxy.client.core.util.IrisUtil;
import me.cortex.voxy.client.iris.IrisShaderPatch;
import net.irisshaders.iris.shaderpack.include.AbsolutePackPath;
import net.irisshaders.iris.shaderpack.include.IncludeProcessor;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.Locale;

@Mixin(value = IncludeProcessor.class, remap = false)
public class MixinIncludeProcessor {

    /**
     * Voxy's own terrain patch shaders still need the VOXY macro, but giving that macro to the
     * shader pack's standard programs activates Voxy's hook in Photon's deferred pipeline and
     * blackens the first-person hand on Iris 26.4. Only expose the macro while Voxy is loading
     * its own terrain patch files.
     */
    @Inject(method = "getIncludedFile", at = @At("RETURN"), cancellable = true)
    private void voxy$addVoxyDefineForTerrainPatches(AbsolutePackPath path, CallbackInfoReturnable<ImmutableList<String>> cir) {
        if (!IrisUtil.SHADER_SUPPORT || !VoxyConfig.CONFIG.isRenderingEnabled()) {
            return;
        }
        ImmutableList<String> lines = cir.getReturnValue();
        if (lines == null) {
            return;
        }
        String name = path.getPathString().toLowerCase(Locale.ROOT);
        if (!name.endsWith("voxy_opaque.glsl") && !name.endsWith("voxy_translucent.glsl") && !name.endsWith("voxy_taa.glsl")) {
            return;
        }
        ImmutableList.Builder<String> builder = ImmutableList.builder();
        builder.add("#ifndef VOXY");
        builder.add("#define VOXY " + IrisShaderPatch.SHADER_DEFINE_VERSION);
        builder.add("#endif");
        builder.addAll(lines);
        cir.setReturnValue(builder.build());
    }
}
