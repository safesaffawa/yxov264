package me.cortex.voxy.client.core.model;

import it.unimi.dsi.fastutil.ints.IntOpenHashSet;
import org.lwjgl.system.MemoryUtil;

/**
 * CPU-side mirror of Voxy's baked model data used by the native Vulkan renderer.
 * ModelFactory fills it on the render thread; the Vulkan renderer turns the model tiles into a
 * GpuTexture and the CPU quad decoder reads the same model words as Voxy's GLSL shaders.
 */
public final class NativeModelStorage {
    public static final int ATLAS_COLUMNS = 32;
    public static final int MAX_MODELS = 8192;
    public static final int TILE_WIDTH = ModelFactory.MODEL_TEXTURE_SIZE * 3;
    public static final int TILE_HEIGHT = ModelFactory.MODEL_TEXTURE_SIZE * 2;
    public static final int ATLAS_WIDTH = ATLAS_COLUMNS * TILE_WIDTH;
    public static final int ATLAS_HEIGHT = (MAX_MODELS / ATLAS_COLUMNS) * TILE_HEIGHT;
    public static final int MODEL_WORDS = ModelStore.MODEL_SIZE / 4;
    public static final int COLOUR_COUNT = 1 << 16;

    public static final int MIP_LEVELS = 5;

    private final int[] modelData = new int[MODEL_WORDS * MAX_MODELS];
    private final int[] colourData = new int[COLOUR_COUNT];
    private volatile long dataVersion;
    private final int[][] atlasMips = new int[MIP_LEVELS][];
    private final IntOpenHashSet dirtyModels = new IntOpenHashSet();

    public NativeModelStorage() {
        for (int level = 0; level < MIP_LEVELS; level++) {
            this.atlasMips[level] = new int[(ATLAS_WIDTH >> level) * (ATLAS_HEIGHT >> level)];
        }
    }

    public void uploadModel(int modelId, long modelAddress, long textureAddress, int biomeIndex, long biomeAddress, int biomeCount) {
        if (modelId < 0 || modelId >= MAX_MODELS) {
            throw new IllegalStateException("Voxy native model storage exhausted at model " + modelId);
        }
        int base = modelId * MODEL_WORDS;
        for (int i = 0; i < MODEL_WORDS; i++) {
            this.modelData[base + i] = MemoryUtil.memGetInt(modelAddress + i * 4L);
        }
        if (biomeIndex != -1 && biomeAddress != 0L) {
            for (int i = 0; i < biomeCount; i++) {
                this.colourData[biomeIndex + i] = MemoryUtil.memGetInt(biomeAddress + i * 4L);
            }
        }
        final long[] mipOffsets = {0L, 6144L, 7680L, 8064L};
        for (int level = 0; level < 4; level++) {
            int tileWidth = TILE_WIDTH >> level;
            int tileHeight = TILE_HEIGHT >> level;
            int atlasWidth = ATLAS_WIDTH >> level;
            int tileX = (modelId % ATLAS_COLUMNS) * tileWidth;
            int tileY = (modelId / ATLAS_COLUMNS) * tileHeight;
            int[] atlas = this.atlasMips[level];
            for (int y = 0; y < tileHeight; y++) {
                long src = textureAddress + mipOffsets[level] + (long) y * tileWidth * 4L;
                int dst = (tileY + y) * atlasWidth + tileX;
                for (int x = 0; x < tileWidth; x++) {
                    atlas[dst + x] = MemoryUtil.memGetInt(src + x * 4L);
                }
            }
        }
        // Generate the 3x2 mip from the 6x4 source mip so the whole atlas has a complete 5-level chain.
        int srcWidth = TILE_WIDTH >> 3;
        int srcHeight = TILE_HEIGHT >> 3;
        int dstWidth = TILE_WIDTH >> 4;
        int dstHeight = TILE_HEIGHT >> 4;
        int srcStride = ATLAS_WIDTH >> 3;
        int dstStride = ATLAS_WIDTH >> 4;
        int srcX = (modelId % ATLAS_COLUMNS) * srcWidth;
        int srcY = (modelId / ATLAS_COLUMNS) * srcHeight;
        int dstX = (modelId % ATLAS_COLUMNS) * dstWidth;
        int dstY = (modelId / ATLAS_COLUMNS) * dstHeight;
        int[] srcAtlas = this.atlasMips[3];
        int[] dstAtlas = this.atlasMips[4];
        for (int y = 0; y < dstHeight; y++) {
            for (int x = 0; x < dstWidth; x++) {
                long r = 0, g = 0, b = 0, a = 0;
                for (int sy = 0; sy < 2; sy++) {
                    for (int sx = 0; sx < 2; sx++) {
                        int v = srcAtlas[(srcY + y * 2 + sy) * srcStride + srcX + x * 2 + sx];
                        r += v & 255; g += (v >> 8) & 255; b += (v >> 16) & 255; a += (v >>> 24) & 255;
                    }
                }
                dstAtlas[(dstY + y) * dstStride + dstX + x] = (int) (r / 4) | ((int) (g / 4) << 8) | ((int) (b / 4) << 16) | ((int) (a / 4) << 24);
            }
        }
        this.dirtyModels.add(modelId);
        this.dataVersion++;
    }

    public void uploadBiomeData(long colourAddress, int colourCount, long pairsAddress, int pairCount) {
        for (int i = 0; i < colourCount; i++) {
            this.colourData[i] = MemoryUtil.memGetInt(colourAddress + i * 4L);
        }
        for (int i = 0; i < pairCount; i++) {
            long pair = MemoryUtil.memGetLong(pairsAddress + i * 8L);
            int modelId = (int) pair;
            int biomeIndex = (int) (pair >>> 32);
            if (modelId >= 0 && modelId < MAX_MODELS) {
                this.modelData[modelId * MODEL_WORDS + 7] = biomeIndex;
            }
        }
        this.dataVersion++;
    }

    /** Monotonic version for model/colour GPU buffer invalidation. */
    public long getDataVersion() {
        return this.dataVersion;
    }

    public int[] getModelData() {
        return this.modelData;
    }

    public int[] getColourData() {
        return this.colourData;
    }

    public int[] getAtlas(int mipLevel) {
        return this.atlasMips[mipLevel];
    }

    public IntOpenHashSet getDirtyModels() {
        return this.dirtyModels;
    }
}
