package me.cortex.voxy.client.core;

import me.cortex.voxy.client.core.model.NativeModelStorage;
import me.cortex.voxy.client.core.rendering.building.BuiltSection;
import me.cortex.voxy.common.world.WorldEngine;
import net.minecraft.world.level.CardinalLighting;
import org.lwjgl.system.MemoryUtil;

import java.util.Arrays;

/** Decodes Voxy's compact CPU-built quads into GPU-friendly textured vertices. */
public final class NativeQuadDecoder {
    public record Decoded(byte[] opaqueVertices, int opaqueQuads, byte[] translucentVertices, int translucentQuads) {
        public static final Decoded EMPTY = new Decoded(null, 0, null, 0);
        public boolean isEmpty() {
            return this.opaqueQuads == 0 && this.translucentQuads == 0;
        }
    }

    private static final float EPSILON = 0.00005f;
    private static final java.util.concurrent.atomic.AtomicBoolean DEBUG_DECODE = new java.util.concurrent.atomic.AtomicBoolean();

    private NativeQuadDecoder() {}

    public static Decoded decode(BuiltSection built, NativeModelStorage storage, CardinalLighting cardinal) {
        if (built == null || built.isEmpty() || built.geometryBuffer == null) return Decoded.EMPTY;
        int lvl = WorldEngine.getLevel(built.position);
        int sectionX = WorldEngine.getX(built.position);
        int sectionY = WorldEngine.getY(built.position);
        int sectionZ = WorldEngine.getZ(built.position);
        float scale = 1 << lvl;
        float originX = (sectionX << (5 + lvl));
        float originY = (sectionY << (5 + lvl));
        float originZ = (sectionZ << (5 + lvl));
        int[] modelData = storage.getModelData();
        int[] colourData = storage.getColourData();
        VertexSink opaque = new VertexSink(8192);
        VertexSink translucent = new VertexSink(2048);
        long address = built.geometryBuffer.address;
        long byteSize = built.geometryBuffer.size;
        boolean debugThis = DEBUG_DECODE.compareAndSet(false, true);
        int debugCount = 0;
        for (long offset = 0; offset + 8 <= byteSize; offset += 8) {
            long quad = MemoryUtil.memGetLong(address + offset);
            if (quad == 0L) continue;
            int face = (int) (quad & 7L);
            if (face > 5) continue;
            int sizeU = (int) ((quad >> 3) & 15L) + 1;
            int sizeV = (int) ((quad >> 7) & 15L) + 1;
            float posX = (quad >> 21) & 31L;
            float posY = (quad >> 16) & 31L;
            float posZ = (quad >> 11) & 31L;
            int modelId = (int) ((quad >> 26) & 0xFFFFL);
            if (modelId <= 0 || modelId >= NativeModelStorage.MAX_MODELS) continue;
            int modelBase = modelId * 16;
            int faceData = modelData[modelBase + face];
            if (faceData == -1) continue;
            int flagsA = modelData[modelBase + 6];
            boolean isTranslucent = (flagsA & 4) != 0;
            boolean isShaded = (flagsA & 8) != 0;
            boolean alphaDiscard = ((faceData >> 22) & 1) != 0;

            float offU = (faceData & 15) / 16.0f - EPSILON;
            float endU = (((faceData >> 4) & 15) / 16.0f + 1.0f / 16.0f) - offU;
            float offV = ((faceData >> 8) & 15) / 16.0f - EPSILON;
            float endV = (((faceData >> 12) & 15) / 16.0f + 1.0f / 16.0f) - offV;
            int enc = (faceData >> 16) & 63;
            if (enc == 63) enc = 64;
            float depthOffset = enc / 64.0f;
            int axis = face >> 1;
            float depth = (face & 1) == 0 ? depthOffset : 1.0f - depthOffset;

            float baseX = posX + swizzleX(axis, offU, offV, depth);
            float baseY = posY + swizzleY(axis, offU, offV, depth);
            float baseZ = posZ + swizzleZ(axis, offU, offV, depth);

            int tintState = (faceData >> 24) & 3;
            int tintColour = modelData[modelBase + 7];
            if ((flagsA & 2) != 0) {
                int biomeId = (int) ((quad >> 46) & 0x1FFL);
                int idx = tintColour + biomeId;
                tintColour = idx >= 0 && idx < colourData.length ? colourData[idx] : 0xFFFFFFFF;
            }
            boolean tinted = tintState != 0 && tintColour != -1;
            int tintR = 255, tintG = 255, tintB = 255;
            if (tinted) {
                tintR = (tintColour >> 16) & 255;
                tintG = (tintColour >> 8) & 255;
                tintB = tintColour & 255;
            }

            int light = (int) ((quad >> 55) & 0xFFL);
            float lum = Math.max((light >> 4) & 15, light & 15) / 15.0f;
            float directional = isShaded ? faceTint(cardinal, face) : cardinal.up();
            float brightness = Math.min(1.0f, (0.38f + 0.62f * lum) * directional);
            int lightByte = Math.max(0, Math.min(255, (int) (brightness * 255.0f)));
            int tintMode = tinted ? tintState : 0;
            int vertexFlags = (alphaDiscard ? 1 : 0) | (tintMode << 1) | (face << 3);
            if (debugThis && debugCount++ < 12) {
                me.cortex.voxy.common.Logger.info("Voxy native quad dbg: model=" + modelId + " face=" + face + " fd=0x" + Integer.toHexString(faceData)
                        + " size=" + sizeU + "x" + sizeV + " pos=" + (int) posX + "," + (int) posY + "," + (int) posZ
                        + " offU=" + offU + " endU=" + endU + " offV=" + offV + " endV=" + endV + " depth=" + depth
                        + " flagsA=0x" + Integer.toHexString(flagsA) + " tint=0x" + Integer.toHexString(tintColour)
                        + " light=0x" + Integer.toHexString(light) + " vflags=" + vertexFlags + " trans=" + isTranslucent);
            }

            int atlasTileX = (modelId % NativeModelStorage.ATLAS_COLUMNS) * NativeModelStorage.TILE_WIDTH;
            int atlasTileY = (modelId / NativeModelStorage.ATLAS_COLUMNS) * NativeModelStorage.TILE_HEIGHT;
            float faceTileX = atlasTileX + (face >> 1) * 16;
            float faceTileY = atlasTileY + (face & 1) * 16;

            for (int cellU = 0; cellU < sizeU; cellU++) {
                for (int cellV = 0; cellV < sizeV; cellV++) {
                    VertexSink sink = isTranslucent ? translucent : opaque;
                    sink.ensure(128);
                    for (int corner = 0; corner < 4; corner++) {
                        float u = (corner >> 1) & 1;
                        float v = corner & 1;
                        float localX = baseX + swizzleX(axis, cellU + endU * u, cellV + endV * v, 0.0f);
                        float localY = baseY + swizzleY(axis, cellU + endU * u, cellV + endV * v, 0.0f);
                        float localZ = baseZ + swizzleZ(axis, cellU + endU * u, cellV + endV * v, 0.0f);
                        float worldX = originX + localX * scale;
                        float worldY = originY + localY * scale;
                        float worldZ = originZ + localZ * scale;
                        float texelU = (offU + endU * u) * 16.0f;
                        float texelV = (offV + endV * v) * 16.0f;
                        float atlasU = (faceTileX + texelU) / NativeModelStorage.ATLAS_WIDTH;
                        float atlasV = (faceTileY + texelV) / NativeModelStorage.ATLAS_HEIGHT;
                        if (debugThis && corner == 0 && debugCount <= 4) {
                            me.cortex.voxy.common.Logger.info("Voxy native quad uv dbg: model=" + modelId + " face=" + face + " world=" + worldX + "," + worldY + "," + worldZ
                                    + " texel=" + texelU + "," + texelV + " atlasUV=" + atlasU + "," + atlasV
                                    + " faceTile=" + faceTileX + "," + faceTileY);
                        }
                        sink.vertex(worldX, worldY, worldZ, atlasU, atlasV, lightByte, tintR, tintG, tintB, vertexFlags);
                    }
                }
            }
        }
        return new Decoded(opaque.toByteArray(), opaque.size / (32 * 4),
                translucent.toByteArray(), translucent.size / (32 * 4));
    }

    private static float faceTint(CardinalLighting lighting, int face) {
        return switch (face) {
            case 0 -> lighting.down();
            case 1 -> lighting.up();
            case 2 -> lighting.north();
            case 3 -> lighting.south();
            case 4 -> lighting.west();
            default -> lighting.east();
        };
    }

    private static float swizzleX(int axis, float a, float b, float c) {
        if (axis == 0) return a;
        if (axis == 1) return a;
        return c;
    }

    private static float swizzleY(int axis, float a, float b, float c) {
        if (axis == 0) return c;
        if (axis == 1) return b;
        return a;
    }

    private static float swizzleZ(int axis, float a, float b, float c) {
        if (axis == 0) return b;
        if (axis == 1) return c;
        return b;
    }

    private static final class VertexSink {
        byte[] data;
        int size;

        VertexSink(int initialCapacity) {
            this.data = new byte[Math.max(256, initialCapacity)];
        }

        void ensure(int extra) {
            int needed = this.size + extra;
            if (needed <= this.data.length) return;
            int newLength = this.data.length;
            while (newLength < needed) newLength = newLength + (newLength >> 1) + 256;
            this.data = Arrays.copyOf(this.data, newLength);
        }

        private void putFloat(float value) {
            int bits = Float.floatToRawIntBits(value);
            this.data[this.size++] = (byte) bits;
            this.data[this.size++] = (byte) (bits >> 8);
            this.data[this.size++] = (byte) (bits >> 16);
            this.data[this.size++] = (byte) (bits >> 24);
        }

        void vertex(float x, float y, float z, float u, float v, int light, int tintR, int tintG, int tintB, int flags) {
            this.putFloat(x);
            this.putFloat(y);
            this.putFloat(z);
            this.putFloat(u);
            this.putFloat(v);
            this.data[this.size++] = (byte) light;
            this.data[this.size++] = (byte) light;
            this.data[this.size++] = (byte) light;
            this.data[this.size++] = (byte) 255;
            this.data[this.size++] = (byte) tintR;
            this.data[this.size++] = (byte) tintG;
            this.data[this.size++] = (byte) tintB;
            this.data[this.size++] = (byte) 255;
            this.data[this.size++] = (byte) flags;
            this.data[this.size++] = (byte) (flags >> 8);
            this.data[this.size++] = (byte) (flags >> 16);
            this.data[this.size++] = (byte) (flags >> 24);
        }

        byte[] toByteArray() {
            return this.size == 0 ? null : Arrays.copyOf(this.data, this.size);
        }
    }
}
