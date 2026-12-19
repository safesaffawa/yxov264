package me.cortex.voxy.client.mixin.iris;

import me.cortex.voxy.client.core.util.IrisUtil;
import net.irisshaders.iris.Iris;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(value = Iris.class, remap = false)
public class MixinIrisShaderPackLoad {

    @Inject(method = "loadExternalShaderpack", at = @At("HEAD"))
    private static void voxy$selectShaderPackCompatibilityMode(String name, CallbackInfoReturnable<Boolean> cir) {
        IrisUtil.setCurrentShaderPackName(name);
    }
}
