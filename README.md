# pentad-analysis

Scripts for **pentad analysis** of Hi-C data: average compartment maps built from A/B compartment intervals, in cis, in trans and by genomic distance, plus compartment-strength quantification and plotting.

Each script takes a Hi-C `.cool` file and a compartment bedGraph (eigenvector, e.g. from `cooltools eigs-cis`). Compartments are split by sign (A > 0, B < 0), merged into intervals, and every interval-by-interval area of the Hi-C map is rescaled to a fixed square and median-averaged.

## Scripts

| Script | What it does | Output |
|---|---|---|
| `scripts/cis.py` | Cis average compartment: short-range A and B (same interval), long-range A and B, and A–B areas within each chromosome. | `<out_pref>.json` (type `cis`) |
| `scripts/distance.py` | Cis average compartment split by distance between intervals (A, B, A–B for each distance range). | `<out_pref>.json` (type `dist`) |
| `scripts/trans.py` | Trans average compartment between all chromosome pairs (A, B, A–B). | `<out_pref>.json` (type `trans`) |
| `scripts/cis_stregth_quantification.py` | Compartment strength per chromosome: mean signal of each cis area ÷ mean of the centre of the A–B area. | `<out_pref>.tsv` |
| `scripts/trans_stregth_quantification.py` | Compartment strength per chromosome pair (A and B ÷ A–B centre). | `<out_pref>.tsv` |
| `scripts/pentad_plot.py` | Plots a JSON from `cis.py`, `distance.py` or `trans.py`, or the ratio of two JSONs (`--compare`). | `<out_pref>.png` |
| `scripts/pentad_plot_edited.py` | Same as `pentad_plot.py`, but the trans plot only runs for JSONs of type `trans_nofilter`. | `<out_pref>.png` |

**Normalisation:** `distance.py`, `trans.py` and both strength scripts auto-detect whether the cooler is already normalised. If it has no balancing weights, values are used as they are. Otherwise, observed/expected (cis) or trans-expected division is applied. `cis.py` always applies observed/expected to unbalanced counts.

**Labels:** the plot scripts rename the second compartment from B to A′ (`Ap`) and A–B to A–A′ (`AAp`) in titles. Old and new JSON keys both work.

## Requirements

```bash
pip install numpy pandas cooler cooltools opencv-python matplotlib seaborn multiprocess
```

## Usage

The compartment file can be a 4-column bedGraph (`chrom start end PC1`), or a table with a header where you pick the column with `::`, e.g. `eigs.tsv::E1`.

```bash
# Cis pentad
python scripts/cis.py sample.cool eigs.bedgraph --out_pref sample_cis
python scripts/pentad_plot.py sample_cis.json --title "Sample cis" --out_pref sample_cis

# Cis pentad by distance (<10 Mb, 10-50 Mb, >50 Mb)
python scripts/distance.py sample.cool eigs.bedgraph --out_pref sample_dist --distances 10 50
python scripts/pentad_plot.py sample_dist.json --out_pref sample_dist

# Trans pentad
python scripts/trans.py sample.cool eigs.bedgraph --out_pref sample_trans
python scripts/pentad_plot.py sample_trans.json --out_pref sample_trans

# Compartment strength
python scripts/cis_stregth_quantification.py sample.cool eigs.bedgraph --out_pref sample_cis_strength
python scripts/trans_stregth_quantification.py sample.cool eigs.bedgraph --out_pref sample_trans_strength

# Compare two samples (ratio plot)
python scripts/pentad_plot.py WT_cis.json --compare KO_cis.json --vmin 0.8 --vmax 1.25 --out_pref WT_vs_KO_cis
```

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--rescale_size` | 33 | Size (bins) every area is rescaled to |
| `--min_dimension` | 3 | Minimum area size in bins |
| `--max_zeros` | 0.5 cis / 0.1 trans | Maximum fraction of zero pixels in an area |
| `--cutoff` | 0.75 | Maximum distance between cis intervals (fraction of chromosome) |
| `--distances` | required in `distance.py` | Distance boundaries in Mb, e.g. `10 50` |
| `--center_width` | 0.6 | Central fraction of the A–B area used as background (strength scripts) |
| `--excl_chrms` | `Y,M,MT` | Chromosomes to skip (with or without `chr`) |
| `--out_pref` | varies | Output file prefix |
| `--vmin` / `--vmax` / `--cmap` | 0.5 / 2 / coolwarm | Colour scale (plot scripts) |
| `--closed` | off | Drops the last (open-ended) distance range in `dist` plots |


.\upload.ps1 https://github.com/<your-username>/pentad-analysis.git "First upload"
```

Run the same command again whenever you change or add scripts.
