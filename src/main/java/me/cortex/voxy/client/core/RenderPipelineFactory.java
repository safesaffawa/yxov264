package me.cortex.voxy.client.core;

import me.cortex.voxy.client.core.rendering.hierachical.AsyncNodeManager;
import me.cortex.voxy.client.core.rendering.hierachical.HierarchicalOcclusionTraverser;
import me.cortex.voxy.client.core.rendering.hierachical.NodeCleaner;
import me.cortex.voxy.client.core.util.IrisUtil;
import me.cortex.voxy.client.iris.IGetIrisVoxyPipelineData;
import me.cortex.voxy.client.mixin.iris.IrisRenderingPipelineAccessor;
import me.cortex.voxy.common.Logger;
import net.irisshaders.iris.Iris;

import java.util.function.BooleanSupplier;

public class RenderPipelineFactory {
    public static AbstractRenderPipeline createPipeline(RenderProperties properties, AsyncNodeManager nodeManager, NodeCleaner nodeCleaner, HierarchicalOcclusionTraverser traversal, BooleanSupplier frexSupplier) {
        //Note this is where will choose/create e.g. IrisRenderPipeline or normal pipeline
        AbstractRenderPipeline pipeline = null;
        if (IrisUtil.IRIS_INSTALLED && IrisUtil.SHADER_SUPPORT) {
            pipeline = createIrisPipeline(properties, nodeManager, nodeCleaner, traversal, frexSupplier);
        }
        if (pipeline == null) {
            pipeline = new NormalRenderPipeline(properties, nodeManager, nodeCleaner, traversal, frexSupplier);
        }
        return pipeline;
    }

    private static AbstractRenderPipeline createIrisPipeline(RenderProperties properties, AsyncNodeManager nodeManager, NodeCleaner nodeCleaner, HierarchicalOcclusionTraverser traversal, BooleanSupplier frexSupplier) {
        var irisPipe = Iris.getPipelineManager().getPipelineNullable();
        if (irisPipe == null) {
            return null;
        }
        if (irisPipe instanceof IGetIrisVoxyPipelineData getVoxyPipeData) {
            var pipeData = getVoxyPipeData.voxy$getPipelineData();
            if (pipeData == null) {
                return null;
            }
            if (irisPipe instanceof IrisRenderingPipelineAccessor accessor && accessor.isDestroyed()) {
                Logger.warn("Voxy iris pipeline creation skipped: Iris pipeline is being destroyed; using normal pipeline");
                return null;
            }
            if (pipeData.thePipeline != null) {
                Logger.warn("Voxy iris pipeline data is already bound; using normal pipeline");
                return null;
            }
            Logger.info("Creating voxy iris render pipeline");
            IrisVoxyRenderPipeline pipeline = null;
            try {
                //Iris may have recreated its render targets since the Voxy pipeline data was built.
                pipeData.refreshDrawTargets();
                pipeline = new IrisVoxyRenderPipeline(properties, pipeData, nodeManager, nodeCleaner, traversal, frexSupplier);
                pipeline.initFramebuffers();
                return pipeline;
            } catch (Exception e) {
                if (pipeline != null) {
                    try {
                        pipeline.free();
                    } catch (Exception cleanupError) {
                        Logger.warn("Failed to clean up incomplete Voxy iris pipeline", cleanupError);
                    }
                }
                Logger.warn("Failed to create iris render pipeline, using normal pipeline", e);
                return null;
            }
        }
        return null;
    }
}
