"""The configuration the statistics report assumes for each implementation and for CUB's radix sort.

These values are written by hand to match the kernels, not read from them. When you change a
kernel's launch or hash table parameters, ESC's sort width, Nacho's launch, the CCCL/CUB version
or the GPU architecture, update this file to match. bench.py copies it into each run's
metadata.json when the run starts, so a run's report describes the configuration it was measured
under.
"""

# Nacho's launch, (num_blocks, threads_per_block): bench.py passes it to the generated kernel.
NACHO_LAUNCH = (256, 256)

# Shared by the HASH-ESC and HASH-DENSE kernels: threads and rounds per block from HashTraversal
# (spmspv_lbs.cuh), capacity and flush limit (HASH_CAPACITY, HASH_LIMIT) from the hash table in
# spmspv_hash_table.cuh. ESC and DENSE use DirectTraversal, one contribution per thread; every
# hand-written kernel's partition uses PartitionAssignment, one column of x per thread.
_HASH_TABLE = {"threads_per_block": "256", "rounds_per_block": "4", "hash_capacity": "1024",
               "hash_flush_limit": "768"}

# Per implementation, its launch and algorithm parameters, as the report's Implementations table
# shows them.
IMPLEMENTATIONS = {
    "nacho": {"num_blocks": str(NACHO_LAUNCH[0]), "threads_per_block": str(NACHO_LAUNCH[1]),
              "radix_sort_end_bit": "32"},
    "cusparse": {"operation": "SpGEMM on x^T A^T", "algorithm": "CUSPARSE_SPGEMM_DEFAULT"},
    "esc": {"threads_per_block": "256", "contributions_per_thread": "1",
            "radix_sort_end_bit": "bit_width(m - 1)"},
    "esc_full_bits": {"threads_per_block": "256", "contributions_per_thread": "1",
                      "radix_sort_end_bit": "32"},
    "hash_esc_one_pass": {**_HASH_TABLE, "output_reservation": "global atomic counter",
                          "radix_sort_end_bit": "bit_width(m - 1)"},
    "hash_esc_two_pass": {**_HASH_TABLE, "output_reservation": "symbolic pass + per-block offsets",
                          "radix_sort_end_bit": "bit_width(m - 1)"},
    "hash_dense": {**_HASH_TABLE, "workspace": "m floats"},
    "dense": {"threads_per_block": "256", "contributions_per_thread": "1", "workspace": "m floats"},
}

# CUB's radix sort policy for the ESC and HASH-ESC sorts (int32 keys, float values, uint32
# offsets) with the CCCL the extension builds against (build-py/.../_deps/cccl-src) on compute
# capability 12.0 (RTX PRO 4500 Blackwell), as read from that CCCL source and confirmed with Nsight
# Systems (benchmark_results/spmspv/analysis/radix_bitwidth/). Figure 4's sorting-path tables
# use it.
RADIX_SORT_POLICY = {
    "cub_version": "300600",
    "cccl_version": "3006000",
    "ptx_compute_capability": "12.0",
    "key_value_offset_types": "int32, float, uint32",
    "single_block_threads": "256",
    "single_block_items_per_thread": "19",
    "single_block_max_items": "4864",
    "single_block_radix_bits": "6",
    "large_input_algorithm": "onesweep",
    "large_input_radix_bits": "8",
    "onesweep_tile_items": "8832",
    "dispatch": "num_items <= single_block_max_items: one thread block sorts every radix round in "
                "a single kernel; otherwise the large-input algorithm, one pass per "
                "large_input_radix_bits key bits",
}
