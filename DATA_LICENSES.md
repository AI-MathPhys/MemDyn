# Dataset Licenses, Sources & Attribution

Third-party data remain subject to the terms below. The repository includes results and replay inputs. Fetch the raw datasets from their upstream hosts with `--accept-licenses`. The downloader checks the files in the [SHA-256 manifest](experiments/dataset_sha256.json). For Msn2 it checks that the data directory contains files.

```bash
python -m experiments.fetch_data --list
python -m experiments.fetch_data --licenses
```

| Key | Domain | Source / Accession | Approx. Raw Size | Verified Upstream License / Terms | Primary Citation |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `beijing_aq` | Atmosphere | UCI ML Repository #501 (`doi:10.24432/C5RK5G`) | ~53 MB | **CC BY 4.0** | Chen (2017); Zhang et al., *Proc. R. Soc. A* (2017), `10.1098/rspa.2017.0457` |
| `metr_la` | Transportation | DCRNN (`liyaguang/DCRNN`) + HF `witgaw/METR-LA` (`10.57967/hf/6886`) | ~254 MB | **MIT** | Li et al., *ICLR* (2018) |
| `ieee39` | Power grids | Built-in Kron-reduced IEEE 39-bus simulator (`memdyn.powergrid`) | Built-in | **MIT** (derived from published branch parameters) | Athay et al., *IEEE Trans. PAS* (1979) |
| `financial_defi` | Finance | Binance Vision (`data.binance.vision`, 16 USDT pairs, May–Aug 2024) | ~32 MB | Public historical market data (Binance Vision terms; non-advisory) | Binance Vision (2024) |
| `reddit_temporal` | Social networks | Stanford SNAP `soc-redditHyperlinks-title.tsv` | ~353 MB | SNAP public academic dataset terms; paper **CC BY 4.0** | Kumar et al., *WWW* (2018), `10.1145/3178876.3186141` |
| `msn2` | Biology (Microscopy) | `zechnerlab/PromoterManifest` (7 promoters) | ~79 MB | **CC BY-NC-SA 3.0** (2013 data) / **CC BY 4.0** (2021 paper; no repo `LICENSE`) | Hansen & O'Shea, *Mol. Syst. Biol.* (2013), `10.1038/msb.2013.56`; Hansen & Zechner, *Mol. Syst. Biol.* (2021), `10.15252/msb.20209821` |
| `macrophage` | Biology (Signaling) | `signalingsystemslab/ResponseSpecificity` (477 GRS genes) | ~1.2 MB | **CC BY 4.0** (Sheu 2023) / **Elsevier OA User License v1.0** (`Cheng2017_induced.txt`; no redistribution, fetch upstream) | Cheng et al., *Cell Syst.* (2017), `10.1016/j.cels.2017.01.012`; Sheu et al., *Cell Syst.* (2023), `10.1016/j.cels.2022.12.012` |
| `nfkb` | Biology (Washout) | `biomystery/duration_decode_manuscript` (177 genes) | ~0.3 MB | **Elsevier OA User License v1.0** (no redistribution; fetch upstream) | Sen et al., *Cell Syst.* 10(2):169–182 (2020), `10.1016/j.cels.2019.12.004` |
| `hipsc_perturbseq` | Biology (Perturb-seq) | `masastat/RENGE` (`GSE213069`) + ChIP-Atlas 3.0 | ~58 MB | **MIT** (RENGE) / **CC BY 4.0** (paper & ChIP-Atlas) / Public GEO | Ishikawa et al., *Nat. Commun.* (2023), `10.1038/s41467-023-39651-7`; Zou et al., *NAR* (2024), `10.1093/nar/gkae358` |
| `emt_gse147405` | Biology (Perturb-seq) | NCBI GEO `GSE147405` + OmniPath CollecTRI | ~188 MB | **CC BY 4.0** (paper & CollecTRI) / Public GEO | Cook & Vanderhyden, *Nat. Commun.* (2020), `10.1038/s41467-020-16066-2`; Müller-Dott et al., *NAR* (2023), `10.1093/nar/gkad841` |
| `marson_cd4t` | Biology (Perturb-seq) | CZI AWS S3 (`GSE314342`) + OmniPath CollecTRI | ~16 GB | **CC BY-NC 4.0** (paper) / **CC BY 4.0** (CollecTRI) / Public GEO | Zhu, Dann, Pritchard, Marson et al., *Cell* (2026), `10.1016/j.cell.2026.08.002` |

## Companion Zenodo Multi-License Policy

In the companion Zenodo archive, original code and wheels are **MIT**-licensed, result archives and LaTeX tables are **CC BY 4.0**, and each redistributable processed dataset is packaged in its own ZIP archive carrying an explicit `LICENSE.txt`, `ATTRIBUTION.md`, and `MANIFEST.json`. Datasets covered by **Elsevier Open Access User License v1.0** (`macrophage` via Cheng 2017 and `nfkb` via Sen 2020) are intentionally excluded from redistribution and catalogued in `restricted_datasets_manifest.json` with pinned upstream URLs and SHA-256 digests so users can retrieve them directly from the original hosts via `experiments/fetch_data.py`.

## Ethics & Usage Notes

- **Biological datasets:** All human and mammalian cohorts are publicly available, de-identified published research archives used strictly for methodological evaluation without clinical diagnostic claims.
- **Financial market data:** Historical Binance spot bars are used exclusively to benchmark continuous-time volatility propagation and do not constitute investment or trading advice.
- **Social network data:** SNAP Reddit hyperlinks are aggregated strictly at the subreddit (community) level with zero user-level profiling.
