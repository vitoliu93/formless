#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <mypaint-brush.h>
#include <mypaint-fixed-tiled-surface.h>

static int tiles_io(MyPaintSurface *surface, int w, int h, int clear, FILE *picture) {
    const int n = MYPAINT_TILE_SIZE;
    unsigned char *mask = clear ? NULL : calloc((size_t)w, h);
    if (!clear && !mask)
        return 1;
    MyPaintTiledSurface *tiles = (MyPaintTiledSurface *)surface;
    for (int y = 0; y < h; y += n) {
        for (int x = 0; x < w; x += n) {
            MyPaintTileRequest tile;
            mypaint_tile_request_init(&tile, 0, x / n, y / n, !clear);
            mypaint_tiled_surface_tile_request_start(tiles, &tile);
            if (clear)
                memset(tile.buffer, 0, n * n * 4 * sizeof(*tile.buffer));
            else
                for (int j = 0; j < n && j + y < h; j++) {
                    for (int i = 0; i < n && i + x < w; i++) {
                        int alpha = tile.buffer[4 * (j * n + i) + 3];
                        mask[(y + j) * w + x + i] = (alpha * 255 + 16384) / 32768;
                    }
                }
            mypaint_tiled_surface_tile_request_end(tiles, &tile);
        }
    }
    if (clear)
        return 0;
    int failed = fwrite(mask, w, h, picture) != (size_t)h;
    failed |= fflush(picture) != 0;
    free(mask);
    return failed;
}

int main(void) {
    int w, h, count;
    /* libmypaint prints warnings to stdout. Only the picture may go there. */
    FILE *picture = fdopen(dup(STDOUT_FILENO), "wb");
    if (!picture || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
        return 4;
    char preset[65536];
    if (!fgets(preset, sizeof preset, stdin) || scanf("%d%d", &w, &h) != 2 || w <= 0 ||
        h <= 0 || w > 8192 || h > 8192)
        return 1;
    MyPaintBrush *brush = mypaint_brush_new();
    mypaint_brush_from_defaults(brush);
    if (!mypaint_brush_from_string(brush, preset))
        return 2;
    mypaint_brush_set_base_value(brush, MYPAINT_BRUSH_SETTING_SLOW_TRACKING, 0);
    mypaint_brush_set_base_value(brush, MYPAINT_BRUSH_SETTING_SLOW_TRACKING_PER_DAB, 0);
    MyPaintSurface *surface =
        mypaint_fixed_tiled_surface_interface(mypaint_fixed_tiled_surface_new(w, h));
    tiles_io(surface, w, h, 1, NULL);
    while (scanf("%d", &count) == 1) {
        mypaint_brush_set_base_value(brush, MYPAINT_BRUSH_SETTING_DABS_PER_SECOND,
                                     count == 1 ? 100 : 0);
        mypaint_brush_reset(brush);
        mypaint_brush_new_stroke(brush);
        mypaint_surface_begin_atomic(surface);
        double previous = 0;
        for (int i = 0; i < count; i++) {
            float x, y, p;
            double t;
            if (scanf("%f%f%f%lf", &x, &y, &p, &t) != 4)
                return 3;
            if (!i)
                mypaint_brush_stroke_to(brush, surface, x, y, 0, 0, 0, 0.01);
            mypaint_brush_stroke_to(brush, surface, x, y, p, 0, 0,
                                    i ? t - previous : (count == 1 ? 0.05 : 0.001));
            previous = t;
        }
        MyPaintRectangle rect = {0};
        mypaint_surface_end_atomic(surface, &rect);
    }
    int result = tiles_io(surface, w, h, 0, picture);
    mypaint_surface_unref(surface);
    mypaint_brush_unref(brush);
    return result;
}
