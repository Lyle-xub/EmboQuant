// Humming schedule selection for Thor. Columns are M, N, K, row tiles,
// N warps, K warps, use of a producer warp, and register N fragments.
// scripts/tune_humming.py can regenerate entries using one resident bank.
HUMMING_SCHEDULE(10, 1024, 2048, 1, 1, 8, false, 2)
HUMMING_SCHEDULE(10, 2048, 1024, 1, 1, 4, false, 2)
HUMMING_SCHEDULE(10, 8192, 1024, 1, 2, 2, false, 2)
HUMMING_SCHEDULE(16, 2304, 768, 1, 1, 2, false, 2)
HUMMING_SCHEDULE(32, 2304, 768, 2, 1, 2, false, 2)
HUMMING_SCHEDULE(32, 3072, 768, 2, 1, 2, false, 2)
HUMMING_SCHEDULE(40, 1536, 1536, 1, 1, 2, false, 2)
HUMMING_SCHEDULE(40, 6144, 1536, 1, 1, 2, false, 2)
