/*
 * EUROPA UNDER PRESSURE — Stage 3B Final Core (5 Exatons + Black Hole + Hawking) (ISO C11 + WASM SIMD128)
 * Pure DOD / Flat 2-Level SDF Brick Grid / Morton Z-Order / 512B Bitmask Flood-Fill
 * + Detaching 3D Icebergs from BFS Islands & Fracture Shard Burst Events
 * License: GPL v2
 */

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT
#endif

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#define GRID_DIM       16
#define GRID_TOTAL     4096
#define OCC_WORDS      64

#define BRICK_DIM      8
#define BRICK_UNIQUE   6
#define BRICK_VOL      512
#define MAX_BRICKS     2048

#define BRICK_EMPTY    0xFFFFu
#define BRICK_INTERIOR 0xFFFEu

#define WORLD_HALF     1.12f
#define WORLD_SPAN     2.24f
#define BRICK_WORLD    (WORLD_SPAN / (float)GRID_DIM)
#define VOXEL_WORLD    (BRICK_WORLD / (float)BRICK_UNIQUE)
#define SDF_BAND       0.24f
#define INV_SDF_BAND   (127.0f / SDF_BAND)

#define R_SURFACE      1.00f
#define R_OCEAN        0.935f
#define R_CORE         0.52f

#define MAX_CRATERS    32
#define VORONOI_SEEDS  24
#define MAX_ICEBERGS   256

_Alignas(16) static uint16_t g_brick_grid[GRID_TOTAL];
_Alignas(16) static int8_t   g_brick_pool[MAX_BRICKS * BRICK_VOL];
_Alignas(16) static uint64_t g_occ_mask[OCC_WORDS];
_Alignas(16) static uint16_t g_dirty_list[MAX_BRICKS];
_Alignas(16) static uint8_t  g_dirty_flags[MAX_BRICKS];

_Alignas(16) static float    g_craters[MAX_CRATERS * 4];
static uint32_t g_crater_count  = 0;
static uint32_t g_crater_cursor = 0;

/* Detached iceberg spawn queue for GPU: xyz = pos, w = radius */
_Alignas(16) static float    g_icebergs[MAX_ICEBERGS * 4];
static uint32_t g_iceberg_count    = 0;
static uint32_t g_iceberg_detached = 0;

/* Last fracture event for instant shard burst on GPU: xyz = hit, w = radius */
_Alignas(16) static float    g_last_burst[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
static uint32_t g_burst_seq = 0;
static uint32_t g_shatter_seq = 0;

static uint32_t g_brick_count      = 0;
static uint32_t g_active_bricks    = 0;
static uint32_t g_dirty_count      = 0;
static uint32_t g_island_count     = 1;
static uint32_t g_exposed_ocean    = 0;
static uint32_t g_rng_state        = 0xCAFEBABEu;
static uint32_t g_grid_dirty       = 1;

static double g_cam_pos[3]   = { 0.0, 0.35, 3.10 };
static double g_cam_yaw      = 0.0;
static double g_cam_pitch    = -0.11;
static float  g_cam_uniform[24];

static inline uint32_t part1by2(uint32_t n) {
    n &= 0x000003ffu;
    n = (n ^ (n << 16)) & 0xff0000ffu;
    n = (n ^ (n <<  8)) & 0x0300f00fu;
    n = (n ^ (n <<  4)) & 0x030c30c3u;
    n = (n ^ (n <<  2)) & 0x09249249u;
    return n;
}

static inline uint32_t morton3(uint32_t x, uint32_t y, uint32_t z) {
    return (part1by2(z) << 2) | (part1by2(y) << 1) | part1by2(x);
}

static inline uint32_t compact1by2(uint32_t n) {
    n &= 0x09249249u;
    n = (n ^ (n >>  2)) & 0x030c30c3u;
    n = (n ^ (n >>  4)) & 0x0300f00fu;
    n = (n ^ (n >>  8)) & 0xff0000ffu;
    n = (n ^ (n >> 16)) & 0x000003ffu;
    return n;
}

static inline uint32_t pcg_hash(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float rand_f32(void) {
    g_rng_state = pcg_hash(g_rng_state);
    return (float)(g_rng_state >> 8) * (1.0f / 16777216.0f);
}

static inline int8_t quantize_sdf(float d) {
    float scaled = d * INV_SDF_BAND;
    if (scaled >  127.0f) scaled =  127.0f;
    if (scaled < -127.0f) scaled = -127.0f;
    return (int8_t)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
}

static inline float dequantize_sdf(int8_t q) {
    return (float)q * (SDF_BAND / 127.0f);
}

static inline float gyroid(float x, float y, float z) {
    return sinf(x) * cosf(y) + sinf(y) * cosf(z) + sinf(z) * cosf(x);
}

static inline float planet_base_sdf(float x, float y, float z) {
    float r = sqrtf(x * x + y * y + z * z);
    float inv_r = (r > 1e-5f) ? (1.0f / r) : 1.0f;
    float nx = x * inv_r, ny = y * inv_r, nz = z * inv_r;
    float g1 = gyroid(nx * 5.2f, ny * 5.2f, nz * 5.2f);
    float g2 = gyroid(nx * 11.4f + g1 * 0.7f, ny * 11.4f - g1 * 0.5f, nz * 11.4f + g1 * 0.6f);
    float linea = 1.0f - fabsf(g1) * 0.65f;
    if (linea < 0.0f) linea = 0.0f;
    float disp = g1 * 0.014f + g2 * 0.005f - linea * linea * 0.012f;
    float d_outer = (r - R_SURFACE) - disp;
    float d_inner = (R_OCEAN - 0.008f + g1 * 0.006f) - r;
    return (d_outer > d_inner) ? d_outer : d_inner;
}

static inline void mark_dirty(uint16_t brick_id) {
    if (brick_id < MAX_BRICKS && !g_dirty_flags[brick_id]) {
        g_dirty_flags[brick_id] = 1;
        g_dirty_list[g_dirty_count++] = brick_id;
    }
}

static inline uint32_t count_inner_solid(const int8_t *brick) {
    uint32_t cnt = 0;
    for (int vz = 1; vz <= 6; ++vz) {
        for (int vy = 1; vy <= 6; ++vy) {
            uint32_t row = (uint32_t)((vz << 6) | (vy << 3));
            for (int vx = 1; vx <= 6; ++vx) {
                cnt += (uint32_t)(brick[row | (uint32_t)vx] < 0);
            }
        }
    }
    return cnt;
}

static inline uint32_t count_any_solid(const int8_t *brick) {
    uint32_t cnt = 0;
    for (int i = 0; i < BRICK_VOL; ++i) {
        cnt += (uint32_t)(brick[i] <= 2);
    }
    return cnt;
}

/*
 * 512-byte Bitmask Flood-Fill (BFS) + Automatic 3D Iceberg Detachment!
 * Any connected island smaller than the main planetary crust is detached
 * from g_brick_grid and pushed into g_icebergs for dynamic 3D shard simulation.
 */
static uint32_t run_bitmask_floodfill_and_detach(void) {
    _Alignas(16) uint64_t visited[OCC_WORDS];
    uint16_t queue[GRID_TOTAL];
    uint16_t comp_bricks[GRID_TOTAL];
    uint16_t comp_offsets[256];
    uint16_t comp_sizes[256];
    uint32_t comp_count = 0;
    uint32_t total_items = 0;

    memset(visited, 0, sizeof(visited));

    for (uint32_t w = 0; w < OCC_WORDS; ++w) {
        uint64_t rem = g_occ_mask[w] & ~visited[w];
        while (rem) {
            uint32_t bit = (uint32_t)__builtin_ctzll(rem);
            uint32_t start_m = (w << 6) | bit;
            visited[w] |= (1ULL << bit);

            uint32_t qh = 0, qt = 0;
            queue[qt++] = (uint16_t)start_m;

            uint32_t start_off = total_items;
            while (qh < qt) {
                uint32_t m = queue[qh++];
                if (total_items < GRID_TOTAL) {
                    comp_bricks[total_items++] = (uint16_t)m;
                }
                uint32_t x = compact1by2(m);
                uint32_t y = compact1by2(m >> 1);
                uint32_t z = compact1by2(m >> 2);

                static const int8_t dx[6] = { -1, 1,  0, 0,  0, 0 };
                static const int8_t dy[6] = {  0, 0, -1, 1,  0, 0 };
                static const int8_t dz[6] = {  0, 0,  0, 0, -1, 1 };

                for (int d = 0; d < 6; ++d) {
                    uint32_t nx = x + (uint32_t)(int32_t)dx[d];
                    uint32_t ny = y + (uint32_t)(int32_t)dy[d];
                    uint32_t nz = z + (uint32_t)(int32_t)dz[d];
                    if ((nx | ny | nz) & ~15u) continue;
                    uint32_t nm = morton3(nx, ny, nz);
                    uint32_t nw = nm >> 6;
                    uint64_t nb = 1ULL << (nm & 63u);
                    if ((g_occ_mask[nw] & nb) && !(visited[nw] & nb)) {
                        visited[nw] |= nb;
                        queue[qt++] = (uint16_t)nm;
                    }
                }
            }

            if (comp_count < 256) {
                comp_offsets[comp_count] = (uint16_t)start_off;
                comp_sizes[comp_count]   = (uint16_t)(total_items - start_off);
                comp_count++;
            }
            rem = g_occ_mask[w] & ~visited[w];
        }
    }

    if (comp_count <= 1) {
        return comp_count;
    }

    /* Identify largest connected component = main crust */
    uint32_t main_idx = 0;
    uint16_t max_sz = comp_sizes[0];
    for (uint32_t c = 1; c < comp_count; ++c) {
        if (comp_sizes[c] > max_sz) {
            max_sz = comp_sizes[c];
            main_idx = c;
        }
    }

    /* Detach all smaller floating islands into dynamic 3D icebergs */
    for (uint32_t c = 0; c < comp_count; ++c) {
        if (c == main_idx) continue;
        uint32_t off = comp_offsets[c];
        uint32_t sz  = comp_sizes[c];

        for (uint32_t i = 0; i < sz; ++i) {
            uint32_t m  = comp_bricks[off + i];
            uint16_t id = g_brick_grid[m];
            if (id < MAX_BRICKS) {
                uint32_t bx = compact1by2(m);
                uint32_t by = compact1by2(m >> 1);
                uint32_t bz = compact1by2(m >> 2);
                float cx = -WORLD_HALF + ((float)bx + 0.5f) * BRICK_WORLD;
                float cy = -WORLD_HALF + ((float)by + 0.5f) * BRICK_WORLD;
                float cz = -WORLD_HALF + ((float)bz + 0.5f) * BRICK_WORLD;

                const int8_t *src = &g_brick_pool[(uint32_t)id * BRICK_VOL];
                uint32_t solid = count_inner_solid(src);
                float berg_r = 0.022f + 0.026f * sqrtf((float)solid / 216.0f);

                if (g_iceberg_count < MAX_ICEBERGS) {
                    uint32_t idx = g_iceberg_count++;
                    g_icebergs[idx * 4 + 0] = cx;
                    g_icebergs[idx * 4 + 1] = cy;
                    g_icebergs[idx * 4 + 2] = cz;
                    g_icebergs[idx * 4 + 3] = berg_r;
                }
            }
            g_brick_grid[m] = BRICK_EMPTY;
            g_occ_mask[m >> 6] &= ~(1ULL << (m & 63u));
            if (g_active_bricks > 0) g_active_bricks--;
            g_grid_dirty = 1;
        }
        g_iceberg_detached++;
    }

    return comp_count;
}

EXPORT void europa_init(void) {
    g_brick_count      = 0;
    g_active_bricks    = 0;
    g_dirty_count      = 0;
    g_crater_count     = 0;
    g_crater_cursor    = 0;
    g_iceberg_count    = 0;
    g_iceberg_detached = 0;
    g_burst_seq        = 0;
    g_shatter_seq      = 0;
    g_exposed_ocean    = 0;
    g_rng_state        = 0xCAFEBABEu;
    g_grid_dirty       = 1;

    memset(g_occ_mask, 0, sizeof(g_occ_mask));
    memset(g_dirty_flags, 0, sizeof(g_dirty_flags));
    memset(g_craters, 0, sizeof(g_craters));
    memset(g_icebergs, 0, sizeof(g_icebergs));
    memset(g_last_burst, 0, sizeof(g_last_burst));

    for (uint32_t bz = 0; bz < GRID_DIM; ++bz) {
        for (uint32_t by = 0; by < GRID_DIM; ++by) {
            for (uint32_t bx = 0; bx < GRID_DIM; ++bx) {
                uint32_t m = morton3(bx, by, bz);

                float cx = -WORLD_HALF + ((float)bx + 0.5f) * BRICK_WORLD;
                float cy = -WORLD_HALF + ((float)by + 0.5f) * BRICK_WORLD;
                float cz = -WORLD_HALF + ((float)bz + 0.5f) * BRICK_WORLD;
                float r  = sqrtf(cx * cx + cy * cy + cz * cz);

                float margin = BRICK_WORLD * 0.95f + 0.04f;

                if (r - margin > R_SURFACE || r + margin < R_OCEAN - 0.02f) {
                    g_brick_grid[m] = BRICK_EMPTY;
                } else {
                    if (g_brick_count >= MAX_BRICKS) {
                        g_brick_grid[m] = BRICK_EMPTY;
                        continue;
                    }
                    uint16_t id = (uint16_t)(g_brick_count++);
                    int8_t *dst = &g_brick_pool[(uint32_t)id * BRICK_VOL];
                    float x0 = -WORLD_HALF + (float)bx * BRICK_WORLD;
                    float y0 = -WORLD_HALF + (float)by * BRICK_WORLD;
                    float z0 = -WORLD_HALF + (float)bz * BRICK_WORLD;

                    for (int vz = 0; vz < BRICK_DIM; ++vz) {
                        float pz = z0 + ((float)vz - 0.5f) * VOXEL_WORLD;
                        for (int vy = 0; vy < BRICK_DIM; ++vy) {
                            float py = y0 + ((float)vy - 0.5f) * VOXEL_WORLD;
                            for (int vx = 0; vx < BRICK_DIM; ++vx) {
                                float px = x0 + ((float)vx - 0.5f) * VOXEL_WORLD;
                                float d  = planet_base_sdf(px, py, pz);
                                dst[(vz << 6) | (vy << 3) | vx] = quantize_sdf(d);
                            }
                        }
                    }

                    uint32_t inner_solid = count_inner_solid(dst);
                    if (inner_solid > 0) {
                        g_brick_grid[m] = id;
                        g_occ_mask[m >> 6] |= (1ULL << (m & 63u));
                        g_active_bricks++;
                        mark_dirty(id);
                    } else {
                        g_brick_grid[m] = BRICK_EMPTY;
                        g_brick_count--;
                    }
                }
            }
        }
    }

    g_island_count = run_bitmask_floodfill_and_detach();
}

static void update_camera_uniforms(void) {
    double cy = cos(g_cam_yaw),   sy = sin(g_cam_yaw);
    double cp = cos(g_cam_pitch), sp = sin(g_cam_pitch);

    double fx =  sy * cp, fy = sp, fz = -cy * cp;
    double rx =  cy,      ry = 0.0, rz = sy;
    double ux =  ry * fz - rz * fy;
    double uy =  rz * fx - rx * fz;
    double uz =  rx * fy - ry * fx;

    float hi_x = (float)g_cam_pos[0], lo_x = (float)(g_cam_pos[0] - (double)hi_x);
    float hi_y = (float)g_cam_pos[1], lo_y = (float)(g_cam_pos[1] - (double)hi_y);
    float hi_z = (float)g_cam_pos[2], lo_z = (float)(g_cam_pos[2] - (double)hi_z);

    double r = sqrt(g_cam_pos[0]*g_cam_pos[0] + g_cam_pos[1]*g_cam_pos[1] + g_cam_pos[2]*g_cam_pos[2]);
    double alt = r - (double)R_SURFACE;
    if (alt < 0.0) alt = 0.0;

    g_cam_uniform[ 0] = hi_x; g_cam_uniform[ 1] = hi_y; g_cam_uniform[ 2] = hi_z; g_cam_uniform[ 3] = (float)alt;
    g_cam_uniform[ 4] = lo_x; g_cam_uniform[ 5] = lo_y; g_cam_uniform[ 6] = lo_z; g_cam_uniform[ 7] = (float)r;
    g_cam_uniform[ 8] = (float)fx; g_cam_uniform[ 9] = (float)fy; g_cam_uniform[10] = (float)fz; g_cam_uniform[11] = 0.0f;
    g_cam_uniform[12] = (float)rx; g_cam_uniform[13] = (float)ry; g_cam_uniform[14] = (float)rz; g_cam_uniform[15] = 0.0f;
    g_cam_uniform[16] = (float)ux; g_cam_uniform[17] = (float)uy; g_cam_uniform[18] = (float)uz; g_cam_uniform[19] = 0.0f;
    g_cam_uniform[20] = (float)g_crater_count;
    g_cam_uniform[21] = (float)g_island_count;
    g_cam_uniform[22] = (float)g_exposed_ocean;
    g_cam_uniform[23] = (float)g_active_bricks;
}

EXPORT void europa_set_preset(int preset) {
    if (preset == 1) {
        g_cam_pos[0] = 0.0; g_cam_pos[1] = 0.35; g_cam_pos[2] = 3.10;
        g_cam_yaw = 0.0; g_cam_pitch = -0.11;
    } else if (preset == 2) {
        g_cam_pos[0] = 0.0; g_cam_pos[1] = 0.12; g_cam_pos[2] = 1.28;
        g_cam_yaw = 0.0; g_cam_pitch = -0.14;
    } else if (preset == 3) {
        g_cam_pos[0] = 0.0; g_cam_pos[1] = 0.002; g_cam_pos[2] = 1.018;
        g_cam_yaw = 0.0; g_cam_pitch = -0.22;
    }
    update_camera_uniforms();
}

EXPORT void europa_camera_input(double dx_rot, double dy_rot, double move_fwd, double move_right, double move_up, double zoom_wheel) {
    g_cam_yaw   += dx_rot;
    g_cam_pitch += dy_rot;
    if (g_cam_pitch >  1.52) g_cam_pitch =  1.52;
    if (g_cam_pitch < -1.52) g_cam_pitch = -1.52;

    double cy = cos(g_cam_yaw),   sy = sin(g_cam_yaw);
    double cp = cos(g_cam_pitch), sp = sin(g_cam_pitch);

    double fx =  sy * cp, fy = sp, fz = -cy * cp;
    double rx =  cy,      ry = 0.0, rz = sy;
    double ux =  ry * fz - rz * fy;
    double uy =  rz * fx - rx * fz;
    double uz =  rx * fy - ry * fx;

    double r = sqrt(g_cam_pos[0]*g_cam_pos[0] + g_cam_pos[1]*g_cam_pos[1] + g_cam_pos[2]*g_cam_pos[2]);
    double alt = r - (double)R_SURFACE;
    if (alt < 1e-6) alt = 1e-6;
    double speed = (alt * 0.45 + 0.00001);

    g_cam_pos[0] += (fx * move_fwd + rx * move_right + ux * move_up) * speed;
    g_cam_pos[1] += (fy * move_fwd + ry * move_right + uy * move_up) * speed;
    g_cam_pos[2] += (fz * move_fwd + rz * move_right + uz * move_up) * speed;

    if (zoom_wheel != 0.0) {
        double scale = exp(-zoom_wheel * 0.25);
        double new_alt = alt * scale;
        if (new_alt < 0.0000064) new_alt = 0.0000064;
        if (new_alt > 6.4)       new_alt = 6.4;
        double target_r = (double)R_SURFACE + new_alt;
        double cur_r = sqrt(g_cam_pos[0]*g_cam_pos[0] + g_cam_pos[1]*g_cam_pos[1] + g_cam_pos[2]*g_cam_pos[2]);
        if (cur_r > 1e-9) {
            double k = target_r / cur_r;
            g_cam_pos[0] *= k;
            g_cam_pos[1] *= k;
            g_cam_pos[2] *= k;
        }
    }
    update_camera_uniforms();
}

static float sample_brick_sdf_cpu(float x, float y, float z) {
    float gx = (x + WORLD_HALF) * ((float)GRID_DIM / WORLD_SPAN);
    float gy = (y + WORLD_HALF) * ((float)GRID_DIM / WORLD_SPAN);
    float gz = (z + WORLD_HALF) * ((float)GRID_DIM / WORLD_SPAN);
    int bx = (int)floorf(gx), by = (int)floorf(gy), bz = (int)floorf(gz);
    if ((bx | by | bz) & ~15) return sqrtf(x*x + y*y + z*z) - R_SURFACE;
    uint16_t id = g_brick_grid[morton3((uint32_t)bx, (uint32_t)by, (uint32_t)bz)];
    if (id == BRICK_EMPTY)    return  0.035f;
    if (id == BRICK_INTERIOR) return -0.15f;

    int vx = (int)((gx - (float)bx) * (float)BRICK_UNIQUE + 1.0f);
    int vy = (int)((gy - (float)by) * (float)BRICK_UNIQUE + 1.0f);
    int vz = (int)((gz - (float)bz) * (float)BRICK_UNIQUE + 1.0f);
    if (vx < 0) vx = 0; else if (vx > 7) vx = 7;
    if (vy < 0) vy = 0; else if (vy > 7) vy = 7;
    if (vz < 0) vz = 0; else if (vz > 7) vz = 7;
    return dequantize_sdf(g_brick_pool[(uint32_t)id * BRICK_VOL + ((vz << 6) | (vy << 3) | vx)]);
}

EXPORT int europa_fracture_ray(float ndc_x, float ndc_y, float aspect, float radius) {
    update_camera_uniforms();

    float ro_x = g_cam_uniform[0] + g_cam_uniform[4];
    float ro_y = g_cam_uniform[1] + g_cam_uniform[5];
    float ro_z = g_cam_uniform[2] + g_cam_uniform[6];

    float fx = g_cam_uniform[ 8], fy = g_cam_uniform[ 9], fz = g_cam_uniform[10];
    float rx = g_cam_uniform[12], ry = g_cam_uniform[13], rz = g_cam_uniform[14];
    float ux = g_cam_uniform[16], uy = g_cam_uniform[17], uz = g_cam_uniform[18];

    const float tan_half_fov = 0.577350269f;
    float dx = fx + rx * (ndc_x * aspect * tan_half_fov) + ux * (ndc_y * tan_half_fov);
    float dy = fy + ry * (ndc_x * aspect * tan_half_fov) + uy * (ndc_y * tan_half_fov);
    float dz = fz + rz * (ndc_x * aspect * tan_half_fov) + uz * (ndc_y * tan_half_fov);
    float inv_len = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz);
    dx *= inv_len; dy *= inv_len; dz *= inv_len;

    float b = ro_x*dx + ro_y*dy + ro_z*dz;
    float c = (ro_x*ro_x + ro_y*ro_y + ro_z*ro_z) - (1.06f * 1.06f);
    float disc = b*b - c;
    if (disc < 0.0f) return 0;

    float t = -b - sqrtf(disc);
    if (t < 0.0f) t = 0.0f;
    float t_max = -b + sqrtf(disc);

    int hit = 0;
    float hx = 0.0f, hy = 0.0f, hz = 0.0f;
    for (int step = 0; step < 128 && t < t_max; ++step) {
        hx = ro_x + dx * t;
        hy = ro_y + dy * t;
        hz = ro_z + dz * t;
        float d = sample_brick_sdf_cpu(hx, hy, hz);
        if (d < 0.004f) {
            hit = 1;
            break;
        }
        t += (d > 0.006f) ? (d * 0.80f) : 0.006f;
    }
    if (!hit) return 0;

    if (radius < 0.06f) radius = 0.06f;
    if (radius > 0.34f) radius = 0.34f;

    uint32_t ci = g_crater_cursor % MAX_CRATERS;
    g_crater_cursor++;
    if (g_crater_count < MAX_CRATERS) g_crater_count++;
    g_craters[ci * 4 + 0] = hx;
    g_craters[ci * 4 + 1] = hy;
    g_craters[ci * 4 + 2] = hz;
    g_craters[ci * 4 + 3] = radius;

    g_last_burst[0] = hx;
    g_last_burst[1] = hy;
    g_last_burst[2] = hz;
    g_last_burst[3] = radius;
    g_burst_seq++;

    _Alignas(16) float sx[VORONOI_SEEDS];
    _Alignas(16) float sy[VORONOI_SEEDS];
    _Alignas(16) float sz[VORONOI_SEEDS];
    for (int i = 0; i < VORONOI_SEEDS; ++i) {
        float u = rand_f32() * 2.0f - 1.0f;
        float phi = rand_f32() * 6.2831853f;
        float s = sqrtf(1.0f - u * u);
        float rr = radius * (0.25f + 0.95f * rand_f32());
        sx[i] = hx + s * cosf(phi) * rr;
        sy[i] = hy + s * sinf(phi) * rr;
        sz[i] = hz + u * rr;
    }

    float pad = radius + VOXEL_WORLD * 3.0f;
    int bx0 = (int)floorf(((hx - pad) + WORLD_HALF) / BRICK_WORLD);
    int by0 = (int)floorf(((hy - pad) + WORLD_HALF) / BRICK_WORLD);
    int bz0 = (int)floorf(((hz - pad) + WORLD_HALF) / BRICK_WORLD);
    int bx1 = (int)floorf(((hx + pad) + WORLD_HALF) / BRICK_WORLD);
    int by1 = (int)floorf(((hy + pad) + WORLD_HALF) / BRICK_WORLD);
    int bz1 = (int)floorf(((hz + pad) + WORLD_HALF) / BRICK_WORLD);

    if (bx0 < 0)  bx0 = 0;
    if (by0 < 0)  by0 = 0;
    if (bz0 < 0)  bz0 = 0;
    if (bx1 > 15) bx1 = 15;
    if (by1 > 15) by1 = 15;
    if (bz1 > 15) bz1 = 15;

    float hlen = sqrtf(hx*hx + hy*hy + hz*hz);
    float inx = hx / (hlen > 1e-5f ? hlen : 1.0f);
    float iny = hy / (hlen > 1e-5f ? hlen : 1.0f);
    float inz = hz / (hlen > 1e-5f ? hlen : 1.0f);

    for (int bz = bz0; bz <= bz1; ++bz) {
        for (int by = by0; by <= by1; ++by) {
            for (int bx = bx0; bx <= bx1; ++bx) {
                uint32_t m = morton3((uint32_t)bx, (uint32_t)by, (uint32_t)bz);
                uint16_t id = g_brick_grid[m];
                if (id >= MAX_BRICKS) continue;

                int8_t *dst = &g_brick_pool[(uint32_t)id * BRICK_VOL];
                float x0 = -WORLD_HALF + (float)bx * BRICK_WORLD;
                float y0 = -WORLD_HALF + (float)by * BRICK_WORLD;
                float z0 = -WORLD_HALF + (float)bz * BRICK_WORLD;

                uint32_t modified = 0;

                for (int vz = 0; vz < BRICK_DIM; ++vz) {
                    float pz = z0 + ((float)vz - 0.5f) * VOXEL_WORLD;
                    for (int vy = 0; vy < BRICK_DIM; ++vy) {
                        float py = y0 + ((float)vy - 0.5f) * VOXEL_WORLD;
                        for (int vx = 0; vx < BRICK_DIM; ++vx) {
                            float px = x0 + ((float)vx - 0.5f) * VOXEL_WORLD;
                            uint32_t vidx = (uint32_t)((vz << 6) | (vy << 3) | vx);

                            float old_d = dequantize_sdf(dst[vidx]);

                            float wx = px + 0.022f * gyroid(px * 24.0f, py * 24.0f, pz * 24.0f);
                            float wy = py + 0.022f * gyroid(py * 24.0f + 1.7f, pz * 24.0f, px * 24.0f);
                            float wz = pz + 0.022f * gyroid(pz * 24.0f, px * 24.0f + 2.3f, py * 24.0f);

                            float d1 = 1e9f, d2 = 1e9f;
                            #ifdef __wasm_simd128__
                            v128_t vwx = wasm_f32x4_splat(wx);
                            v128_t vwy = wasm_f32x4_splat(wy);
                            v128_t vwz = wasm_f32x4_splat(wz);
                            v128_t vnx = wasm_f32x4_splat(inx);
                            v128_t vny = wasm_f32x4_splat(iny);
                            v128_t vnz = wasm_f32x4_splat(inz);
                            v128_t vaniso = wasm_f32x4_splat(0.55f);
                            for (int i = 0; i < VORONOI_SEEDS; i += 4) {
                                v128_t ddx = wasm_f32x4_sub(vwx, wasm_v128_load(&sx[i]));
                                v128_t ddy = wasm_f32x4_sub(vwy, wasm_v128_load(&sy[i]));
                                v128_t ddz = wasm_f32x4_sub(vwz, wasm_v128_load(&sz[i]));
                                v128_t rad = wasm_f32x4_add(wasm_f32x4_mul(ddx, vnx),
                                             wasm_f32x4_add(wasm_f32x4_mul(ddy, vny), wasm_f32x4_mul(ddz, vnz)));
                                v128_t dist2 = wasm_f32x4_add(wasm_f32x4_mul(ddx, ddx),
                                               wasm_f32x4_add(wasm_f32x4_mul(ddy, ddy), wasm_f32x4_mul(ddz, ddz)));
                                dist2 = wasm_f32x4_sub(dist2, wasm_f32x4_mul(vaniso, wasm_f32x4_mul(rad, rad)));
                                float lanes[4];
                                wasm_v128_store(lanes, dist2);
                                for (int k = 0; k < 4; ++k) {
                                    float v = lanes[k];
                                    if (v < d1) { d2 = d1; d1 = v; }
                                    else if (v < d2) { d2 = v; }
                                }
                            }
                            #else
                            for (int i = 0; i < VORONOI_SEEDS; ++i) {
                                float ddx = wx - sx[i], ddy = wy - sy[i], ddz = wz - sz[i];
                                float rad = ddx * inx + ddy * iny + ddz * inz;
                                float dist2 = ddx*ddx + ddy*ddy + ddz*ddz - 0.55f * rad * rad;
                                if (dist2 < d1) { d2 = d1; d1 = dist2; }
                                else if (dist2 < d2) { d2 = dist2; }
                            }
                            #endif

                            float cr_dx = wx - hx, cr_dy = wy - hy, cr_dz = wz - hz;
                            float cr_dist = sqrtf(cr_dx*cr_dx + cr_dy*cr_dy + cr_dz*cr_dz);
                            float vor_edge = sqrtf(d2 > 0.0f ? d2 : 0.0f) - sqrtf(d1 > 0.0f ? d1 : 0.0f);

                            float carve = (radius - cr_dist) - vor_edge * 0.45f;
                            float new_d = (old_d > carve) ? old_d : carve;

                            float r_here = sqrtf(px*px + py*py + pz*pz);
                            if (r_here <= R_OCEAN + 0.02f && new_d > 0.0f && old_d <= 0.0f) {
                                g_exposed_ocean++;
                            }

                            int8_t q = quantize_sdf(new_d);
                            modified |= (uint32_t)(q != dst[vidx]);
                            dst[vidx] = q;
                        }
                    }
                }

                if (modified) {
                    uint32_t any_solid = count_any_solid(dst);
                    if (any_solid == 0u) {
                        g_brick_grid[m] = BRICK_EMPTY;
                        g_occ_mask[m >> 6] &= ~(1ULL << (m & 63u));
                        if (g_active_bricks > 0) g_active_bricks--;
                        g_grid_dirty = 1;
                    } else {
                        mark_dirty(id);
                        g_occ_mask[m >> 6] |= (1ULL << (m & 63u));
                    }
                }
            }
        }
    }

    g_island_count = run_bitmask_floodfill_and_detach();
    update_camera_uniforms();
    return 1;
}


/*
 * "5 EXATONS" SHATTER MODE:
 * Shatters all remaining crust bricks into up to 256 massive tectonic plates
 * preserving previously carved craters as genuine empty voids in the debris shell!
 */
EXPORT void europa_trigger_shatter(void) {
    g_iceberg_count = 0;
    uint32_t alive_m[GRID_TOTAL];
    uint32_t alive_n = 0;

    for (uint32_t w = 0; w < OCC_WORDS; ++w) {
        uint64_t bits = g_occ_mask[w];
        while (bits) {
            uint32_t bit = (uint32_t)__builtin_ctzll(bits);
            uint32_t m = (w << 6) | bit;
            if (g_brick_grid[m] < MAX_BRICKS) {
                alive_m[alive_n++] = m;
            }
            bits &= bits - 1ULL;
        }
    }

    if (alive_n > 0) {
        uint32_t step = (alive_n + MAX_ICEBERGS - 1u) / MAX_ICEBERGS;
        if (step < 1u) step = 1u;
        for (uint32_t i = 0; i < alive_n && g_iceberg_count < MAX_ICEBERGS; i += step) {
            uint32_t m = alive_m[i];
            uint32_t bx = compact1by2(m);
            uint32_t by = compact1by2(m >> 1);
            uint32_t bz = compact1by2(m >> 2);
            float cx = -WORLD_HALF + ((float)bx + 0.5f) * BRICK_WORLD;
            float cy = -WORLD_HALF + ((float)by + 0.5f) * BRICK_WORLD;
            float cz = -WORLD_HALF + ((float)bz + 0.5f) * BRICK_WORLD;

            uint32_t idx = g_iceberg_count++;
            g_icebergs[idx * 4 + 0] = cx;
            g_icebergs[idx * 4 + 1] = cy;
            g_icebergs[idx * 4 + 2] = cz;
            g_icebergs[idx * 4 + 3] = 0.036f + 0.022f * rand_f32();
        }
        g_iceberg_detached += g_iceberg_count;
    }

    /* Clear all crust bricks so Europa explodes completely */
    for (uint32_t m = 0; m < GRID_TOTAL; ++m) {
        g_brick_grid[m] = BRICK_EMPTY;
    }
    memset(g_occ_mask, 0, sizeof(g_occ_mask));
    g_active_bricks = 0;
    g_island_count  = 0;
    g_grid_dirty    = 1;
    g_shatter_seq++;
    update_camera_uniforms();
}

EXPORT uint32_t  europa_get_shatter_seq(void)  { return g_shatter_seq; }

EXPORT uintptr_t europa_get_grid_ptr(void)     { return (uintptr_t)g_brick_grid; }
EXPORT uintptr_t europa_get_pool_ptr(void)     { return (uintptr_t)g_brick_pool; }
EXPORT uintptr_t europa_get_dirty_ptr(void)    { return (uintptr_t)g_dirty_list; }
EXPORT uintptr_t europa_get_cam_ptr(void)      { update_camera_uniforms(); return (uintptr_t)g_cam_uniform; }
EXPORT uintptr_t europa_get_craters_ptr(void)  { return (uintptr_t)g_craters; }
EXPORT uintptr_t europa_get_icebergs_ptr(void) { return (uintptr_t)g_icebergs; }
EXPORT uintptr_t europa_get_burst_ptr(void)    { return (uintptr_t)g_last_burst; }
EXPORT uint32_t  europa_get_brick_count(void)  { return g_active_bricks; }
EXPORT uint32_t  europa_get_dirty_count(void)  { return g_dirty_count; }
EXPORT uint32_t  europa_get_grid_dirty(void)   { uint32_t r = g_grid_dirty; g_grid_dirty = 0; return r; }
EXPORT uint32_t  europa_get_islands(void)      { return g_island_count; }
EXPORT uint32_t  europa_get_exposed(void)      { return g_exposed_ocean; }
EXPORT uint32_t  europa_get_iceberg_count(void){ return g_iceberg_count; }
EXPORT uint32_t  europa_get_iceberg_total(void){ return g_iceberg_detached; }
EXPORT uint32_t  europa_get_burst_seq(void)    { return g_burst_seq; }
EXPORT void      europa_clear_icebergs(void)   { g_iceberg_count = 0; }

EXPORT uint32_t  europa_has_simd128(void) {
#ifdef __wasm_simd128__
    return 1u;
#else
    return 0u;
#endif
}

EXPORT void europa_clear_dirty(void) {
    for (uint32_t i = 0; i < g_dirty_count; ++i) {
        g_dirty_flags[g_dirty_list[i]] = 0;
    }
    g_dirty_count = 0;
}
