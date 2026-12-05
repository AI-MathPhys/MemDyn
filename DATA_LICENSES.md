# Dataset Licenses, Sources & Attribution

Raw third-party datasets are **not** bundled or redistributed inside this MIT-licensed repository. Every dataset used in the MemDyn paper is publicly available from its official upstream host and can be inspected, downloaded (with explicit `--accept-licenses`), and SHA-256 verified using:

```bash
python -m experiments.fetch_data --list
python -m experiments.fetch_data --licenses
```

| Key | Domain | Source / Accession | Approx. Size | Upstream License / Terms | Primary Citation |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `beijing_aq` | Atmosphere | UCI ML Repository #501 (`doi:10.24432/C5RK5G`) | ~53 MB | **CC BY 4.0** | Chen (2017); Zhang et al., *Proc. R. Soc. A* (2017) |
| `metr_la` | Transportation | DCRNN GitHub (`adj_mx.pkl`) + Hugging Face `witgaw/METR-LA` | ~254 MB | **MIT** (DCRNN graph) / Public benchmark parquet | Li et al., *ICLR* (2018) |
| `ieee39` | Power grids | Built-in Kron-reduced IEEE 39-bus simulator (`memdyn.powergrid`) | Built-in | **MIT** (derived from published branch parameters) | Athay et al., *IEEE Trans. PAS* (1979) |
| `financial_defi` | Finance | Binance Vision (`data.binance.vision`, 16 USDT pairs, May–Aug 2024) | ~32 MB | Public historical market data (Binance Vision terms; non-advisory) | Binance Vision (2024) |
| `reddit_temporal` | Social networks | Stanford SNAP `soc-redditHyperlinks-title.tsv` | ~353 MB | Public academic dataset (SNAP terms; community-level only) | Kumar et al., *WWW* (2018) |
| `msn2` | Biology (Microscopy) | Live-cell yeast Msn2 microscopy archive (7 promoters) | ~79 MB | Open scientific supplemental archive | Hansen & O'Shea, *Mol. Syst. Biol.* (2013); Hansen & Zechner, *Cell Syst.* (2021) |
| `macrophage` | Biology (Signaling) | Mouse macrophage 4-TF 14-stimulus RNA-seq (477 GRS genes) | ~1.2 MB | Open scientific supplemental archive | Cheng et al., *Cell Syst.* (2017); Sheu et al. (2023) |
| `nfkb` | Biology (Washout) | Mouse fibroblast NF-κB washout RNA-seq (177 genes) | ~0.3 MB | Open scientific supplemental archive | Sen et al., *Cell Reports* (2020) |
| `hipsc_perturbseq` | Biology (Perturb-seq) | GEO `GSE213069` (via RENGE) + ChIP-Atlas 3.0 | ~58 MB | **MIT** (RENGE) / **CC BY 4.0** (ChIP-Atlas) / Public GEO | Ishikawa et al., *Nat. Commun.* (2023); Zou et al., *NAR* (2024) |
| `emt_gse147405` | Biology (Perturb-seq) | NCBI GEO `GSE147405` + OmniPath CollecTRI | ~188 MB | Public GEO data / OmniPath CollecTRI annotations | Cook & Vanderhyden, *Nat. Commun.* (2020); Müller-Dott et al., *NAR* (2023) |
| `marson_cd4t` | Biology (Perturb-seq) | CZI AWS S3 (`GSE314342`) + OmniPath CollecTRI | ~16 GB | Public open-access research archive (`CC BY` / GEO) | Zhu, Dann, Pritchard, Marson et al., *Cell* (2026) |

## Ethics & Usage Notes

- **Biological datasets:** All human and mammalian cohorts are publicly available, de-identified published research archives used strictly for methodological evaluation without clinical diagnostic claims.
- **Financial market data:** Historical Binance spot bars are used exclusively to benchmark continuous-time volatility propagation and do not constitute investment or trading advice.
- **Social network data:** SNAP Reddit hyperlinks are aggregated strictly at the subreddit (community) level with zero user-level profiling.
