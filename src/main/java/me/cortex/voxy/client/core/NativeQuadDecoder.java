package me.cortex.voxy.client.core;

import me.cortex.voxy.client.core.model.NativeModelStorage;
import me.cortex.voxy.client.core.rendering.building.BuiltSection;
import org.lwjgl.system.MemoryUtil;

import java.util.Arrays;

/**
 * Splits Voxy's compact 8-byte CPU-built quads into opaque/translucent GPU buffers without
 * expanding them into full vertices. The vertex shader reconstructs positions, UVs, lighting
 * and tint from the raw quad plus the GPU model/colour data (the same idea as Voxy's 26.3
 * quad_format.glsl + vertex pulling pipeline).
 */
public final class NativeQuadDecoder {
    public record Decoded(byte[] opaqueQuads, int opaqueQuadCount, byte[] translucentQuads, int translucentQuadCount) {
        public static final Decoded EMPTY = new Decoded(null, 0, null, 0);
        public boolean isEmpty() {
            return this.opaqueQuadCount == 0 && this.translucentQuadCount == 0;
        }
    }

    private NativeQuadDecoder() {}

    public static Decoded decode(BuiltSection built, NativeModelStorage storage) {
        if (built == null || built.isEmpty() || built.geometryBuffer == null) return Decoded.EMPTY;
        int[] modelData = storage.getModelData();
        QuadSink opaque = new QuadSink(8192);
        QuadSink translucent = new QuadSink(2048);
        long address = built.geometryBuffer.address;
        long byteSize = built.geometryBuffer.size;
        for (long offset = 0; offset + 8 <= byteSize; offset += 8) {
            long quad = MemoryUtil.memGetLong(address + offset);
            if (quad == 0L) continue;
            int face = (int) (quad & 7L);
            if (face > 5) continue;
            int modelId = (int) ((quad >> 26) & 0xFFFFL);
            if (modelId <= 0 || modelId >= NativeModelStorage.MAX_MODELS) continue;
            int modelBase = modelId * NativeModelStorage.MODEL_WORDS;
            int faceData = modelData[modelBase + face];
            if (faceData == -1) continue;
            boolean isTranslucent = (modelData[modelBase + 6] & 4) != 0;
            (isTranslucent ? translucent : opaque).putLong(quad);
        }
        return new Decoded(opaque.toByteArray(), opaque.size / 8,
                translucent.toByteArray(), translucent.size / 8);
    }

    private static final class QuadSink {
        byte[] data;
        int size;

        QuadSink(int initialCapacity) {
            this.data = new byte[Math.max(64, initialCapacity)];
        }

        private void ensure(int extra) {
            int needed = this.size + extra;
            if (needed <= this.data.length) return;
            int newLength = this.data.length;
            while (newLength < needed) newLength = newLength + (newLength >> 1) + 64;
            this.data = Arrays.copyOf(this.data, newLength);
        }

        void putLong(long value) {
            this.ensure(8);
            for (int i = 0; i < 8; i++) {
                this.data[this.size++] = (byte) (value >> (i << 3));
            }
        }

        byte[] toByteArray() {
            return this.size == 0 ? null : Arrays.copyOf(this.data, this.size);
        }
    }
}
