#pragma once
// VF_ROWS_LARGE=1: the kernels made for many rows also for 8 and fewer, so that a result does not depend on how many rows a step has.
// Every place that picks a kernel by the number of rows asks here: common.cuh (vf_bf16_linear), dense.cuh (vf_dense_decode_fits), the GDP pass, the expert step.
// VF_ONE_AS_FOUR=1: a product of 1 to 3 rows takes the kernel that 4 rows take. The kernels for 1, 2 to 4 and 5 to 8 rows give the same bits, but a wide matrix (12,288 columns, second product of
// the dense feed-forward) fits the decode kernel only up to 3 rows. With this no result depends on the number of rows up to 8.
#include <cstdlib>
inline int vf_rows_for_choice(int rows) {                                  // the number of rows by which a product chooses between the decode kernel and the others
  static const bool as_four = [] { const char* e = getenv("VF_ONE_AS_FOUR"); return e && *e && *e != '0'; }();
  return as_four && rows < 4 ? 4 : rows;
}
// The one rule for 1 to 8 rows: a product that does not fit the decode kernel's shared memory at once runs on it in groups of rows that do fit. Every width from 1 to 8 takes the decode kernel, so a
// conversation has the same bits alone, in a batch and in a pass with drafts. VF_ROW_GROUPS=0 turns it off, only to compare with engine-b46; VF_ONE_AS_FOUR acts only then.
inline bool vf_row_groups() {
  static const bool on = [] { const char* e = getenv("VF_ROW_GROUPS"); return !(e && *e == '0' && !e[1]); }();
  return on;
}
inline bool vf_rows_large() {
  static const bool on = [] { const char* e = getenv("VF_ROWS_LARGE"); return e && *e && *e != '0'; }();
  return on;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
