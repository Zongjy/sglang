# Speculative Decoding Paper Benchmarks & Plotting Suite

Organized by paper section / optimization module, sharing a unified SIGMOD
publication plotting style in `common/plot_style.py`.

## Directory Structure

```text
plot/
├── common/
│   └── plot_style.py          # Shared palette, hatches, rcParams, PDF/PNG saver
├── adaptive_pruning/          # §4 Adaptive Pruning (Two-Stage V2-Online Draft-Cut)
│   ├── mb1_draft_breakdown.py
│   ├── mb3_run_serial_ablation.sh
│   ├── mb4_online_search_overhead.py
│   ├── export_ablation_csv.py
│   ├── plot_mb1_breakdown.py
│   ├── plot_mb3_ablation.py
│   ├── plot_mb4_psd_and_overhead.py
│   └── README.md
└── fused_head/                # §5 System Opt: Single-Pass Fused Confidence-Extraction Head
    ├── bench_fused_head.py
    ├── plot_fused_head.py
    └── README.md
```

Each experiment folder stores generated CSVs under `<module>/data/` and figures
under `<module>/figures/` (both ignored by `.gitignore`). See each subfolder's
`README.md` for exact run and plot commands.
