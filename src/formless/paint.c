#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BANDS 7
#define PIGS 5
#define PI_F 3.14159265358979323846f

typedef struct {
    float c[PIGS];
    float r[3];
} Latent;

static const float W_R[BANDS] = {0.00f, 0.00f, 0.00f, 0.02f, 0.24f, 0.42f, 0.32f};
static const float W_G[BANDS] = {0.00f, 0.00f, 0.16f, 0.56f, 0.26f, 0.02f, 0.00f};
static const float W_B[BANDS] = {0.30f, 0.58f, 0.12f, 0.00f, 0.00f, 0.00f, 0.00f};

static const float PIG_REFL[PIGS][BANDS] = {
    {0.96f, 0.98f, 0.22f, 0.11f, 0.004f, 0.003f, 0.015f},  /* blue */
    {0.004f, 0.004f, 0.24f, 0.92f, 0.96f, 0.94f, 0.90f},   /* yellow */
    {0.08f, 0.03f, 0.005f, 0.004f, 0.02f, 0.80f, 0.97f},   /* red */
    {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f},     /* white */
    {0.008f, 0.008f, 0.008f, 0.008f, 0.008f, 0.008f, 0.008f}, /* black */
};

static const float PIG_SCAT[PIGS] = {0.48f, 0.58f, 0.45f, 1.00f, 0.25f};

static float PIG_K[PIGS][BANDS];
static float PIG_S[PIGS][BANDS];

static void init_pigments(void) {
    for (int i = 0; i < PIGS; i++) {
        for (int k = 0; k < BANDS; k++) {
            float r = PIG_REFL[i][k];
            float s = PIG_SCAT[i] * (0.12f + 0.88f * r);
            float kk = s * (1.0f - r) * (1.0f - r) / (2.0f * r);
            PIG_S[i][k] = s;
            PIG_K[i][k] = kk;
        }
    }
}

static inline float srgb_to_lin(float s) {
    return s <= 0.04045f ? s / 12.92f : powf((s + 0.055f) / 1.055f, 2.4f);
}

static inline float lin_to_srgb(float l) {
    if (l <= 0.0f) return 0.0f;
    if (l >= 1.0f) return 1.0f;
    return l <= 0.0031308f ? 12.92f * l : 1.055f * powf(l, 1.0f / 2.4f) - 0.055f;
}

static inline void km_eval(const float c[PIGS], float out[3]) {
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int k = 0; k < BANDS; k++) {
        float K = c[0] * PIG_K[0][k] + c[1] * PIG_K[1][k] + c[2] * PIG_K[2][k] +
                  c[3] * PIG_K[3][k] + c[4] * PIG_K[4][k];
        float S = c[0] * PIG_S[0][k] + c[1] * PIG_S[1][k] + c[2] * PIG_S[2][k] +
                  c[3] * PIG_S[3][k] + c[4] * PIG_S[4][k];
        float x = K / (S > 1e-9f ? S : 1e-9f);
        float refl = 1.0f + x - sqrtf(x * x + 2.0f * x);
        r += W_R[k] * refl;
        g += W_G[k] * refl;
        b += W_B[k] * refl;
    }
    out[0] = r;
    out[1] = g;
    out[2] = b;
}

static void project_simplex(float v[PIGS]) {
    float u[PIGS];
    memcpy(u, v, sizeof(u));
    for (int i = 0; i < PIGS; i++) {
        for (int j = i + 1; j < PIGS; j++) {
            if (u[j] > u[i]) {
                float tmp = u[i];
                u[i] = u[j];
                u[j] = tmp;
            }
        }
    }
    float cssv = 0.0f;
    int rho = 0;
    for (int i = 0; i < PIGS; i++) {
        cssv += u[i];
        if (u[i] - (cssv - 1.0f) / (float)(i + 1) > 0.0f)
            rho = i;
    }
    float sum = 0.0f;
    for (int i = 0; i <= rho; i++) sum += u[i];
    float theta = (sum - 1.0f) / (float)(rho + 1);
    for (int i = 0; i < PIGS; i++) {
        float x = v[i] - theta;
        v[i] = x > 0.0f ? x : 0.0f;
    }
}

static Latent rgb_to_latent(float sr, float sg, float sb) {
    float target[3] = {srgb_to_lin(sr), srgb_to_lin(sg), srgb_to_lin(sb)};
    float w = fminf(sr, fminf(sg, sb));
    float m = fmaxf(sr, fmaxf(sg, sb));
    float k = 1.0f - m;
    float cr = sr - w, cg = sg - w, cb = sb - w;
    float y = fminf(cr, cg);
    float rem_r = cr - y, rem_g = cg - y;
    float c[PIGS] = {
        cb + 0.5f * rem_g + 0.01f,
        y + 0.5f * rem_g + 0.01f,
        rem_r + 0.01f,
        w + 0.01f,
        k + 0.01f,
    };
    float tot = c[0] + c[1] + c[2] + c[3] + c[4];
    for (int i = 0; i < PIGS; i++) c[i] /= tot;

    float tp[3] = {sqrtf(fmaxf(0.0f, target[0])), sqrtf(fmaxf(0.0f, target[1])),
                   sqrtf(fmaxf(0.0f, target[2]))};
    float lr = 0.6f;
    const float eps = 1e-4f;
    for (int step = 0; step < 60; step++) {
        float cur[3];
        km_eval(c, cur);
        float cp[3] = {sqrtf(fmaxf(1e-6f, cur[0])), sqrtf(fmaxf(1e-6f, cur[1])),
                       sqrtf(fmaxf(1e-6f, cur[2]))};
        float err[3] = {cp[0] - tp[0], cp[1] - tp[1], cp[2] - tp[2]};
        float c_new[PIGS];
        for (int j = 0; j < PIGS; j++) {
            float c2[PIGS];
            memcpy(c2, c, sizeof(c2));
            c2[j] += eps;
            float nxt[3];
            km_eval(c2, nxt);
            float g = 0.0f;
            for (int i = 0; i < 3; i++) {
                float np = sqrtf(fmaxf(1e-6f, nxt[i]));
                g += err[i] * (np - cp[i]) / eps;
            }
            c_new[j] = c[j] - lr * g;
            if (c_new[j] < 0.0f) c_new[j] = 0.0f;
        }
        project_simplex(c_new);
        memcpy(c, c_new, sizeof(c));
        lr *= 0.96f;
    }

    Latent lat;
    float base[3];
    km_eval(c, base);
    for (int i = 0; i < PIGS; i++) lat.c[i] = c[i];
    for (int i = 0; i < 3; i++) lat.r[i] = target[i] - base[i];
    return lat;
}

static inline Latent latent_lerp(Latent a, Latent b, float t) {
    Latent out;
    float s = 1.0f - t;
    for (int i = 0; i < PIGS; i++) out.c[i] = s * a.c[i] + t * b.c[i];
    for (int i = 0; i < 3; i++) out.r[i] = s * a.r[i] + t * b.r[i];
    return out;
}

static inline void latent_to_u8(const Latent *lat, unsigned char out[3]) {
    float base[3];
    km_eval(lat->c, base);
    for (int i = 0; i < 3; i++) {
        float s = lin_to_srgb(base[i] + lat->r[i]);
        int v = (int)(s * 255.0f + 0.5f);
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
            for (int i = 0; i < PIGS; i++) acc.c[i] += wa * lat->c[i];
            for (int i = 0; i < 3; i++) acc.r[i] += wa * lat->r[i];
        }
    }
    if (sum_w <= 1e-6f || sum_amt <= 1e-6f) {
        *out_frac = 0.0f;
        *out_lat = surf->paper_lat;
        return;
    }
    *out_frac = sum_amt / sum_w;
    float inv = 1.0f / sum_amt;
    for (int i = 0; i < PIGS; i++) out_lat->c[i] = acc.c[i] * inv;
    for (int i = 0; i < 3; i++) out_lat->r[i] = acc.r[i] * inv;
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
                surf->canvas[idx] = latent_lerp(surf->base_lat[idx], *bristle, t_mix);
                float new_amt = b_amt > target_cov ? b_amt : target_cov;
                surf->paint_amt[idx] = new_amt;
            }
        }
    }
}

int main(void) {
    init_pigments();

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
            latent_to_u8(&surf.canvas[i], &out[i * 3]);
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
