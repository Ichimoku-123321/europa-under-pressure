#!/usr/bin/env bash
set -euo pipefail

emcc -std=c11 -O3 -msimd128 -flto -fno-exceptions \
  -s WASM=1 \
  -s SINGLE_FILE=1 \
  -s ALLOW_MEMORY_GROWTH=0 \
  -s INITIAL_MEMORY=33554432 \
  -s EXPORTED_FUNCTIONS='[
    "_europa_init",
    "_europa_set_preset",
    "_europa_camera_input",
    "_europa_fracture_ray",
    "_europa_trigger_shatter",
    "_europa_get_shatter_seq",
    "_europa_get_grid_ptr",
    "_europa_get_pool_ptr",
    "_europa_get_dirty_ptr",
    "_europa_get_cam_ptr",
    "_europa_get_craters_ptr",
    "_europa_get_icebergs_ptr",
    "_europa_get_burst_ptr",
    "_europa_get_brick_count",
    "_europa_get_dirty_count",
    "_europa_get_grid_dirty",
    "_europa_get_islands",
    "_europa_get_exposed",
    "_europa_get_iceberg_count",
    "_europa_get_iceberg_total",
    "_europa_get_burst_seq",
    "_europa_clear_icebergs",
    "_europa_has_simd128",
    "_europa_clear_dirty"
  ]' \
  -s EXPORTED_RUNTIME_METHODS='["HEAPU8"]' \
  --shell-file shell.html \
  europa_core.c \
  -o europa_final.html

chmod +x "$0"
echo "Готово! Собран ФИНАЛ (Этап 3B): $(pwd)/europa_final.html ($(du -h europa_final.html | cut -f1))"
