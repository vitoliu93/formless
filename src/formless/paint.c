#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI_F 3.14159265358979323846f
#define BANDS 8

/*
 * Paint mixes by wavelength band. A linear RGB colour splits in one way only
 * into white, one of cyan, magenta and yellow, and two of red, green and blue.
 * Its reflectance is the same weighted sum of fixed smooth curves, so a grey
 * is flat. SENSE turns a reflectance back into linear RGB and gives each curve
 * its own colour again. The numbers were fitted so that yellow and blue mix to
 * green and red and blue to purple. tools/paint_fit.py makes them.
 */
/* Rows: red, green, blue, cyan, magenta, yellow. White is flat. */
static const float CURVE[6][BANDS] = {
    {0.01168054f, 0.30684253f, 0.00000085f, 0.04324710f, 0.45659024f, 0.57783007f, 0.72470362f, 0.99981218f},
    {0.00625620f, 0.09576285f, 0.43181820f, 0.80515637f, 0.63333994f, 0.22749707f, 0.05384676f, 0.20440741f},
    {0.94052315f, 0.89316918f, 0.61454658f, 0.12328978f, 0.00000010f, 0.22127428f, 0.01760198f, 0.03261156f},
    {0.96379773f, 0.83896894f, 0.98122129f, 0.90615574f, 0.68428613f, 0.42863329f, 0.08941347f, 0.15237962f},
    {0.99999940f, 0.89415767f, 0.54502117f, 0.17403196f, 0.42212328f, 0.78527107f, 0.86577656f, 0.84241572f},
    {0.00000003f, 0.09315129f, 0.64053456f, 0.72448553f, 0.93046191f, 0.99259114f, 0.99711414f, 0.81952803f},
};
static const float SENSE[3][BANDS] = {
    {0.05404750f, 0.04397915f, -0.30157669f, -0.20217377f, 0.15058945f, 0.45900704f, 0.49198505f, 0.30414584f},
    {-0.23865694f, -0.16045598f, 0.47845697f, 0.71806321f, 0.41635250f, -0.04841400f, -0.08779019f, -0.07755205f},
    {0.82509302f, 0.27250658f, -0.05760414f, -0.06531798f, 0.09446717f, 0.14082223f, 0.01819774f, -0.22816414f},
};
static const float STRENGTH[8] = {7.28299272f, 0.11633580f, 1.63624984f, 0.27740080f, 0.32202164f, 28.13986810f, 0.52156190f, 0.20021486f};
#define FLOOR 0.00113083f

/*
 * Each band is a mean of 1/R weighted by strength. Both fields add linearly, so
 * a mix or an average is a straight line.
 */
typedef struct {
    float v[BANDS]; /* strength / reflectance */
    float s;        /* strength */
} Latent;

static inline float srgb_to_lin(float s) {
    return s <= 0.04045f ? s / 12.92f : powf((s + 0.055f) / 1.055f, 2.4f);
}

static inline float lin_to_srgb(float l) {
    if (l <= 0.0f) return 0.0f;
    if (l >= 1.0f) return 1.0f;
    return l <= 0.0031308f ? 12.92f * l : 1.055f * powf(l, 1.0f / 2.4f) - 0.055f;
}

static Latent rgb_to_latent(float sr, float sg, float sb) {
    float lin[3] = {srgb_to_lin(sr), srgb_to_lin(sg), srgb_to_lin(sb)};
    float white = fminf(lin[0], fminf(lin[1], lin[2]));
    float top = fmaxf(lin[0], fmaxf(lin[1], lin[2]));
    int low = lin[0] == white ? 0 : lin[1] == white ? 1 : 2;
    int i = low == 0 ? 1 : 0, j = low == 2 ? 1 : 2;
    float secondary = fminf(lin[i], lin[j]) - white;
    float weight[6] = {0};
    weight[3 + low] = secondary;
    weight[i] = lin[i] - white - secondary;
    weight[j] = lin[j] - white - secondary;

    float strength = STRENGTH[0] * white + STRENGTH[7] * (1.0f - top);
    for (int c = 0; c < 6; c++) strength += STRENGTH[c + 1] * weight[c];

    Latent lat;
    lat.s = strength;
    for (int k = 0; k < BANDS; k++) {
        float refl = white;
        for (int c = 0; c < 6; c++) refl += weight[c] * CURVE[c][k];
        lat.v[k] = strength / (FLOOR + (1.0f - 2.0f * FLOOR) * refl);
    }
    return lat;
}

static inline Latent latent_lerp(Latent a, Latent b, float t) {
    Latent out;
    float u = 1.0f - t;
    for (int k = 0; k < BANDS; k++) out.v[k] = u * a.v[k] + t * b.v[k];
    out.s = u * a.s + t * b.s;
    return out;
}

/*
 * Put a share of top over under. Dry paint only covers: the reflectances add by
 * area, which is a straight blend in linear light. The wetter the brush, the
 * closer the result is to a pigment mix.
 */
static inline Latent latent_lay(Latent under, Latent top, float share, float wet) {
    if (share >= 1.0f) return top;
    Latent out = latent_lerp(under, top, share);
    if (wet >= 1.0f) return out;
    for (int k = 0; k < BANDS; k++) {
        float low = under.s / under.v[k];
        float flat = low + (top.s / top.v[k] - low) * share;
        float mixed = out.s / out.v[k];
        out.v[k] = out.s / (flat + (mixed - flat) * wet);
    }
    return out;
}

static inline void latent_to_u8(const Latent *lat, unsigned char out[3]) {
    float refl[BANDS];
    for (int k = 0; k < BANDS; k++) refl[k] = lat->s / lat->v[k];
    for (int i = 0; i < 3; i++) {
        float sum = 0.0f;
        for (int k = 0; k < BANDS; k++) sum += SENSE[i][k] * refl[k];
        float lin = (sum - FLOOR) / (1.0f - 2.0f * FLOOR);
        int v = (int)(lin_to_srgb(lin) * 255.0f + 0.5f);
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        out[i] = (unsigned char)v;
    }
}

static inline float hash2d(int x, int y, uint32_t seed) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (float)(h & 0xFFFFu) * (1.0f / 32767.5f) - 1.0f;
}

static inline float paper_grain(int x, int y, uint32_t seed) {
    int gx = x >> 2, gy = y >> 2;
    float fx = (float)(x & 3) * 0.25f;
    float fy = (float)(y & 3) * 0.25f;
    float a = hash2d(gx, gy, seed);
    float b = hash2d(gx + 1, gy, seed);
    float c = hash2d(gx, gy + 1, seed);
    float d = hash2d(gx + 1, gy + 1, seed);
    float coarse = (a + (b - a) * fx) * (1.0f - fy) + (c + (d - c) * fx) * fy;
    float fine = hash2d(x, y, seed ^ 0x9e3779b9u);
    return 0.65f * coarse + 0.35f * fine;
}

static int read_exact(void *buf, size_t size) {
    return fread(buf, 1, size, stdin) == size;
}

typedef struct {
    int w, h;
    uint32_t seed;
    Latent paper_lat;
    Latent *canvas;
    Latent *base_lat;
    float *paint_amt;
    float *base_amt;
    float *stroke_cov;
    uint32_t *stamp;
    uint8_t *touched;
} Surface;

static void sample_under(const Surface *surf, uint32_t stroke_id, float cx, float cy,
                         float radius, float *out_frac, Latent *out_lat) {
    int x0 = (int)floorf(cx - radius);
    int x1 = (int)ceilf(cx + radius);
    int y0 = (int)floorf(cy - radius);
    int y1 = (int)ceilf(cy + radius);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= surf->w) x1 = surf->w - 1;
    if (y1 >= surf->h) y1 = surf->h - 1;
    int stride = radius > 14.0f ? 2 : 1;
    float r2 = radius * radius;
    float sum_w = 0.0f;
    float sum_amt = 0.0f;
    Latent acc;
    memset(&acc, 0, sizeof(acc));

    for (int py = y0; py <= y1; py += stride) {
        float dy = (py + 0.5f) - cy;
        float dy2 = dy * dy;
        size_t row = (size_t)py * (size_t)surf->w;
        for (int px = x0; px <= x1; px += stride) {
            float dx = (px + 0.5f) - cx;
            float d2 = dx * dx + dy2;
            if (d2 >= r2) continue;
            float w = 1.0f - sqrtf(d2) / radius;
            sum_w += w;
            size_t idx = row + (size_t)px;
            if (!surf->touched[idx]) continue;
            float amt;
            const Latent *lat;
            if (surf->stamp[idx] == stroke_id) {
                amt = surf->base_amt[idx];
                lat = &surf->base_lat[idx];
            } else {
                amt = surf->paint_amt[idx];
                lat = &surf->canvas[idx];
            }
            if (amt <= 1e-5f) continue;
            float wa = w * amt;
            sum_amt += wa;
            for (int k = 0; k < BANDS; k++) acc.v[k] += wa * lat->v[k];
            acc.s += wa * lat->s;
        }
    }
    if (sum_w <= 1e-6f || sum_amt <= 1e-6f) {
        *out_frac = 0.0f;
        *out_lat = surf->paper_lat;
        return;
    }
    *out_frac = sum_amt / sum_w;
    float inv = 1.0f / sum_amt;
    for (int k = 0; k < BANDS; k++) out_lat->v[k] = acc.v[k] * inv;
    out_lat->s = acc.s * inv;
}

static void draw_dab(Surface *surf, uint32_t stroke_id, float cx, float cy, float base_r,
                     float press_op, float wet, float cover, float step_frac,
                     Latent ink_lat, Latent *bristle) {
    if (wet > 0.0f) {
        float p_under = 0.0f;
        Latent under_lat;
        float sample_r = fmaxf(1.5f, base_r * 0.85f);
        sample_under(surf, stroke_id, cx, cy, sample_r, &p_under, &under_lat);
        Latent target = p_under > 1e-5f
                            ? latent_lerp(ink_lat, under_lat, 0.36f * wet * p_under)
                            : ink_lat;
        float rate = p_under * 1.8f + (1.0f - p_under) * 0.24f;
        float eff_step = step_frac > 0.0f ? step_frac : (p_under > 1e-5f ? 0.5f : 0.0f);
        float blend = 1.0f - expf(-rate * eff_step);
        *bristle = latent_lerp(*bristle, target, blend);
    }

    float dab_r = base_r * (1.0f + 0.55f * wet);
    float core = 0.78f * (1.0f - wet);
    float inv_band = 1.0f / (1.0f - core);
    float grain_amp = 0.035f * (1.0f - 0.5f * wet);
    float max_cov = cover * press_op;
    if (max_cov <= 1e-5f) return;

    int x0 = (int)floorf(cx - dab_r - 1.0f);
    int x1 = (int)ceilf(cx + dab_r + 1.0f);
    int y0 = (int)floorf(cy - dab_r - 1.0f);
    int y1 = (int)ceilf(cy + dab_r + 1.0f);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= surf->w) x1 = surf->w - 1;
    if (y1 >= surf->h) y1 = surf->h - 1;

    float inv_r = 1.0f / dab_r;
    float bound_r2 = (dab_r * 1.05f) * (dab_r * 1.05f);

    for (int py = y0; py <= y1; py++) {
        float dy = (py + 0.5f) - cy;
        float dy2 = dy * dy;
        size_t row = (size_t)py * (size_t)surf->w;
        for (int px = x0; px <= x1; px++) {
            float dx = (px + 0.5f) - cx;
            float d2 = dx * dx + dy2;
            if (d2 >= bound_r2) continue;
            float rn = sqrtf(d2) * inv_r;
            float rn_eff = rn;
            if (rn > 0.4f) {
                float g = paper_grain(px, py, surf->seed);
                rn_eff += grain_amp * g * fminf(1.0f, (rn - 0.4f) * 3.0f);
            }
            if (rn_eff >= 1.0f) continue;

            float w_rad;
            if (rn_eff <= core) {
                w_rad = 1.0f;
            } else {
                float t = (rn_eff - core) * inv_band;
                w_rad = 0.5f * (1.0f + cosf(PI_F * t));
            }
            float target_cov = max_cov * w_rad;
            if (target_cov <= 1e-5f) continue;

            size_t idx = row + (size_t)px;
            if (surf->stamp[idx] != stroke_id) {
                surf->stamp[idx] = stroke_id;
                if (surf->touched[idx]) {
                    surf->base_lat[idx] = surf->canvas[idx];
                    surf->base_amt[idx] = surf->paint_amt[idx];
                } else {
                    surf->base_lat[idx] = surf->paper_lat;
                    surf->base_amt[idx] = 0.0f;
                    surf->touched[idx] = 1;
                }
                surf->stroke_cov[idx] = 0.0f;
            }
            if (target_cov > surf->stroke_cov[idx]) {
                surf->stroke_cov[idx] = target_cov;
                float b_amt = surf->base_amt[idx];
                float t_mix = target_cov * (1.0f - 0.24f * wet * b_amt);
                /* Bare paper is no paint. Coverage alone lays paint on it. */
                float share = t_mix / (t_mix + (1.0f - t_mix) * b_amt);
                surf->canvas[idx] =
                    latent_lay(surf->base_lat[idx], *bristle, share, wet);
                float new_amt = b_amt > target_cov ? b_amt : target_cov;
                surf->paint_amt[idx] = new_amt;
            }
        }
    }
}

int main(void) {
    int32_t w = 0, h = 0, n_coats = 0;
    uint32_t seed = 0;
    float paper_rgb[3] = {0};
    if (!read_exact(&w, sizeof(w)) || !read_exact(&h, sizeof(h)) ||
        !read_exact(&seed, sizeof(seed)) || !read_exact(paper_rgb, sizeof(paper_rgb)) ||
        !read_exact(&n_coats, sizeof(n_coats)))
        return 1;
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192 || n_coats < 0)
        return 1;

    size_t npix = (size_t)w * (size_t)h;
    Surface surf;
    surf.w = w;
    surf.h = h;
    surf.seed = seed;
    surf.paper_lat = rgb_to_latent(paper_rgb[0], paper_rgb[1], paper_rgb[2]);
    surf.canvas = malloc(npix * sizeof(Latent));
    surf.base_lat = malloc(npix * sizeof(Latent));
    surf.paint_amt = calloc(npix, sizeof(float));
    surf.base_amt = malloc(npix * sizeof(float));
    surf.stroke_cov = malloc(npix * sizeof(float));
    surf.stamp = calloc(npix, sizeof(uint32_t));
    surf.touched = calloc(npix, sizeof(uint8_t));
    if (!surf.canvas || !surf.base_lat || !surf.paint_amt || !surf.base_amt ||
        !surf.stroke_cov || !surf.stamp || !surf.touched)
        return 2;

    uint32_t stroke_id = 0;
    float *pts = NULL;
    size_t pts_cap = 0;

    for (int ci = 0; ci < n_coats; ci++) {
        float ink_rgb[3], diameter, wet, cover;
        int32_t n_strokes = 0;
        if (!read_exact(ink_rgb, sizeof(ink_rgb)) || !read_exact(&diameter, sizeof(diameter)) ||
            !read_exact(&wet, sizeof(wet)) || !read_exact(&cover, sizeof(cover)) ||
            !read_exact(&n_strokes, sizeof(n_strokes)))
            return 3;
        Latent ink_lat = rgb_to_latent(ink_rgb[0], ink_rgb[1], ink_rgb[2]);

        for (int si = 0; si < n_strokes; si++) {
            int32_t n_samples = 0;
            if (!read_exact(&n_samples, sizeof(n_samples)) || n_samples <= 0)
                return 4;
            size_t need = (size_t)n_samples * 4;
            if (need > pts_cap) {
                free(pts);
                pts_cap = need;
                pts = malloc(pts_cap * sizeof(float));
                if (!pts) return 2;
            }
            if (!read_exact(pts, need * sizeof(float)))
                return 4;
            if (cover <= 0.0f) continue;

            stroke_id++;
            Latent bristle = ink_lat;
            float smooth_speed = 0.0f;

            if (n_samples == 1) {
                float x = pts[0], y = pts[1], p = pts[2];
                if (p > 0.0f) {
                    float base_r = 0.5f * diameter * (0.28f + 0.72f * powf(p, 0.85f));
                    if (base_r < 0.35f) base_r = 0.35f;
                    float press_op = fminf(1.0f, powf(p / 0.65f, 0.75f));
                    draw_dab(&surf, stroke_id, x, y, base_r, press_op, wet, cover, 0.0f,
                             ink_lat, &bristle);
                }
                continue;
            }

            for (int seg = 0; seg < n_samples - 1; seg++) {
                float x0 = pts[seg * 4 + 0], y0 = pts[seg * 4 + 1];
                float p0 = pts[seg * 4 + 2], t0 = pts[seg * 4 + 3];
                float x1 = pts[(seg + 1) * 4 + 0], y1 = pts[(seg + 1) * 4 + 1];
                float p1 = pts[(seg + 1) * 4 + 2], t1 = pts[(seg + 1) * 4 + 3];
                float dx = x1 - x0, dy = y1 - y0;
                float seg_len = hypotf(dx, dy);
                float dt = fmaxf(t1 - t0, 1e-4f);
                float inst_speed = seg_len / dt;
                if (seg == 0)
                    smooth_speed = inst_speed;
                else
                    smooth_speed += (inst_speed - smooth_speed) * (1.0f - expf(-dt / 0.04f));

                float p_min = fminf(p0, p1);
                float r_ref = 0.5f * diameter * (0.28f + 0.72f * powf(fmaxf(p_min, 0.05f), 0.85f));
                float dab_step = fmaxf(0.75f, fminf(2.0f, 0.14f * r_ref));
                int steps = (int)ceilf(seg_len / dab_step);
                if (steps < 1) steps = 1;
                float step_len = seg_len / (float)steps;

                int k_start = (seg == 0) ? 0 : 1;
                for (int k = k_start; k <= steps; k++) {
                    float u = (float)k / (float)steps;
                    float x = x0 + dx * u;
                    float y = y0 + dy * u;
                    float p = p0 + (p1 - p0) * u;
                    if (p <= 0.0f) continue;

                    float speed_norm = smooth_speed / (smooth_speed + 600.0f);
                    float speed_width = 1.0f - 0.28f * speed_norm;
                    float base_r =
                        0.5f * diameter * (0.28f + 0.72f * powf(p, 0.85f)) * speed_width;
                    if (base_r < 0.35f) base_r = 0.35f;
                    float press_op = fminf(1.0f, powf(p / 0.65f, 0.75f));
                    float step_frac =
                        (seg == 0 && k == 0) ? 0.0f : (step_len / fmaxf(base_r, 1.0f));
                    draw_dab(&surf, stroke_id, x, y, base_r, press_op, wet, cover, step_frac,
                             ink_lat, &bristle);
                }
            }
        }
    }

    unsigned char paper_u8[3] = {
        (unsigned char)(paper_rgb[0] * 255.0f + 0.5f),
        (unsigned char)(paper_rgb[1] * 255.0f + 0.5f),
        (unsigned char)(paper_rgb[2] * 255.0f + 0.5f),
    };
    unsigned char *out = malloc(npix * 3);
    if (!out) return 2;
    for (size_t i = 0; i < npix; i++) {
        if (!surf.touched[i]) {
            out[i * 3 + 0] = paper_u8[0];
            out[i * 3 + 1] = paper_u8[1];
            out[i * 3 + 2] = paper_u8[2];
        } else {
            unsigned char ink[3];
            latent_to_u8(&surf.canvas[i], ink);
            float amt = fminf(1.0f, surf.paint_amt[i]);
            for (int c = 0; c < 3; c++)
                out[i * 3 + c] =
                    (unsigned char)(paper_u8[c] + (ink[c] - paper_u8[c]) * amt + 0.5f);
        }
    }
    int failed = fwrite(out, 3, npix, stdout) != npix;
    failed |= fflush(stdout) != 0;

    free(out);
    free(pts);
    free(surf.canvas);
    free(surf.base_lat);
    free(surf.paint_amt);
    free(surf.base_amt);
    free(surf.stroke_cov);
    free(surf.stamp);
    free(surf.touched);
    return failed ? 5 : 0;
}
