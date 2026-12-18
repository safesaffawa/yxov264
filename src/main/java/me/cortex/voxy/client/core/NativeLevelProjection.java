package me.cortex.voxy.client.core;

import org.joml.Matrix4f;
import org.joml.Matrix4fc;

/**
 * Holds the final level projection matrix that GameRenderer hands to RenderSystem for the
 * current frame, including view-bobbing, hurt/tilt and portal/nausea screen effects. The
 * offscreen Voxy pass runs at LevelRenderer HEAD, before Sodium constructs its matrices, so
 * it needs this captured projection to line up with vanilla/Sodium geometry.
 */
public final class NativeLevelProjection {
    private static final Matrix4f LEVEL_PROJECTION = new Matrix4f();
    private static boolean valid;

    private NativeLevelProjection() {
    }

    public static void set(Matrix4fc matrix) {
        LEVEL_PROJECTION.set(matrix);
        valid = true;
    }

    public static Matrix4f get(Matrix4fc fallback) {
        return valid ? new Matrix4f(LEVEL_PROJECTION) : new Matrix4f(fallback);
    }
}
