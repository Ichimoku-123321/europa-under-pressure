# Europa Under Pressure

> Built duct-taped-on-a-knee style in a weekend sprint as a reply to [@notch's post](https://x.com/notch): *"Planet sized floods are left as an exercise for the reader."*
>
> Zero polygons. Zero triangles. Zero external engines. Just raw **ISO C11**, **WASM SIMD128**, **WebGPU (WGSL)**, and an unhealthy amount of bit-shifting — packed into a single self-contained `index.html` running at **60 FPS on a 2016 GTX 1060 3GB**.

---

## How the Engine Works

Instead of pushing triangle meshes to the GPU, the entire moon, its subsurface ocean, floating icebergs, magma core, and relativistic black hole are simulated and raymarched directly from packed memory.

### 1. Data-Oriented Voxel Bricks & Bitwise Magic (CPU / C11 + WASM SIMD128)
* **Sparse 64×64×64 Brick Grid (`8×8×8` voxels per brick):** Every brick packs 512 voxels into just **64 bytes** (`uint64_t[8]` — one 64-bit word per Z-slice, 1 bit per voxel).
* **Zero-Branch Bitwise Carving & Queries:** World coordinates map to brick/voxel indices purely via shifts and masks (`x >> 3`, `x & 7`, `1ULL << bit`). Occupancy checks, solid voxel counting, and surface normals rely on hardware bit intrinsics (`__builtin_ctzll`, `__builtin_popcountll`) instead of pointer chasing.
* **WASM SIMD128 Acceleration (`-msimd128`):** Brick clearing, SDF carving, and state updates process 128-bit lanes (`v128_t`) in parallel with zero runtime heap allocations (`ALLOW_MEMORY_GROWTH=0`, flat SoA/AoSoA arenas).
* **Bitmask Flood-Fill & Iceberg Detachment:** When you blast trenches or drain the crust, a fast bitwise flood-fill scans connected 64-bit brick masks, isolates the main planetary shell, and detaches severed continental islands into dynamic rigid-body icebergs (`g_icebergs`).

### 2. WebGPU Compute & Hybrid Raymarching (GPU / WGSL)
* **100,096 Shards + 98,000 Ocean Particles:** Each ice/magma shard lives in a compact **32-byte** aligned struct (`vec4<f32> pos_r`, `vec3<f32> vel`, `u32 flags`).
* **32³ Spatial Hash Grid (`i32` Atomics):** Three compute passes (`cs_shard_grid_clear` → `cs_shard_grid_splat` → `cs_shards`) resolve particle-mesh / boids neighbor forces, shockwaves, and cluster gravity in real time without CPU readbacks.
* **Analytical 8-Plane Polyhedron Raycasting:** Shards aren't billboard sprites or meshes — `fs_shard` intersects each shard as an 8-plane convex polyhedron analytically in the fragment shader and writes `frag_depth`, so flying debris cleanly occludes and intersects the raymarched voxel crust.
* **Planetary Shatter (`G` — 5 Exatons):** Fractures both the ice crust and the underlying silicate/magma core (`coreDestroyed`), flash-boiling the ocean and launching 45k ice shards + 20k molten core chunks into orbit.

### 3. Relativistic Black Hole ("Gargantua" Mode)
* **32-Step Schwarzschild Geodesic Raymarch:** Light rays bend around the event horizon through curved spacetime, warping the shattered planet, shards, and starfield behind it.
* **Accretion Disk & Relativistic Optics:** Features Keplerian orbital shear, **relativistic Doppler beaming** ($D^3$ — bright blueshifted approaching plasma vs. dim crimson receding flow), chromatic RGB photon-ring dispersion, gravitational redshift, and local time dilation ($\sqrt{1 - r_s/r}$) that physically slows nearby debris.
* **Hawking Evaporation Finale (`H`):** Cranks evaporation to $10^{44}\times$ until the singularity flashes out in a thermal burst.
* **Known Visual "Feature":** Yes, the black hole looks suspiciously like a cosmic asshole, and yes — I am way too lazy to fix it at this point. Enjoy the view.

---

## Controls

| Key / Input | Action |
| :--- | :--- |
| **LMB (Drag / Click)** | Carve crust & blast impact shard fans |
| **RMB (Drag)** | Orbit camera (scroll to zoom) |
| **`G`** | **Shatter Planet** (5 Exatons — crust + magma core destruction) |
| **`B`** | Spawn / toggle **Schwarzschild Black Hole** |
| **`H`** | Trigger **$10^{44}\times$ Hawking Evaporation** |
| **`X`** | Radial shockwave |
| **`C`** | Toggle cluster gravity |
| **`U`** | Toggle Cinema HUD |

---

## Build (Arch Linux + Emscripten)

Requires `emcc` (Emscripten SDK) and a WebGPU-capable browser (Chrome / Chromium with Vulkan or native WebGPU):

    chmod +x build.sh && ./build.sh
    python3 -m http.server 8080

Then open `http://localhost:8080/index.html`.

---

## Bug Reports, Complaints & Live Support

Found a glitch, a cursed voxel, or want to complain that your GPU fans took off into low Earth orbit?
Submit your complaints directly on my **[Twitch Channel (Live Dev & Complaints)](https://www.youtube.com/watch?v=dQw4w9WgXcQ)**.

---

## License

GPL v2
