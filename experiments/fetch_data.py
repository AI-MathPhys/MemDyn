"""Checksum-verified, license-aware dataset downloader for MemDyn.

Raw third-party datasets are NOT bundled or redistributed in this MIT-licensed
repository; each remains governed by its upstream license (see ``DATA_LICENSES.md``).
Every downloadable file is fetched directly from its official upstream host with atomic
``.partial`` staging, retry backoff, and SHA-256 verification against the pinned digests
in ``results/*/design_lock.json``.

Examples
--------
List all 10 empirical datasets, sizes, and licenses::

    python -m experiments.fetch_data --list
    python -m experiments.fetch_data --licenses

Download selected datasets after reviewing upstream licenses::

    python -m experiments.fetch_data --dataset beijing_aq reddit_temporal --accept-licenses

Download all automatically fetchable cross-domain & small biological datasets::

    python -m experiments.fetch_data --all-auto --accept-licenses

Download the 16 GB primary human CD4+ T-cell CRISPRi Perturb-seq screen (GSE314342)::

    python -m experiments.fetch_data --dataset marson_cd4t --accept-licenses

Verify already-downloaded files against pinned SHA-256 checksums::

    python -m experiments.fetch_data --verify-only

Export ``MEMDYN_DATA_DIR`` pointing all ``experiments/`` scripts to the data folder::

    eval "$(python -m experiments.fetch_data --env)"
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "raw"
USER_AGENT = "memdyn-data-fetch/1.0 (+https://github.com/AI-MathPhys/MemDyn)"

BINANCE_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT",
    "LINKUSDT", "UNIUSDT", "AAVEUSDT", "DOTUSDT",
    "LTCUSDT", "BCHUSDT", "ATOMUSDT", "NEARUSDT",
)
BINANCE_MONTHS: tuple[str, ...] = ("2024-05", "2024-06", "2024-07", "2024-08")


@dataclass(frozen=True)
class DatasetSpec:
    """Authoritative metadata, licensing, and acquisition details for one dataset."""

    key: str
    domain: str
    title: str
    paper_usage: str
    source_host: str
    doi_or_url: str
    dataset_license: str
    permissive: bool
    approx_size: str
    default_auto: bool  # False for 16 GB GSE314342 so --all-auto stays fast (<1.2 GB)
    design_lock: str
    citation: str
    notes: str


DATASETS: dict[str, DatasetSpec] = {
    "beijing_aq": DatasetSpec(
        key="beijing_aq",
        domain="Atmosphere",
        title="UCI Beijing Multi-Site Air Quality (12 stations, 2013–2017)",
        paper_usage="Table 1, Fig. 2g, Fig. S3a, Fig. S6a — 420,768 station-h, 4-fold LOSO shift & 6-driver PO",
        source_host="UCI ML Repository",
        doi_or_url="https://doi.org/10.24432/C5RK5G",
        dataset_license="CC BY 4.0",
        permissive=True,
        approx_size="~53 MB (7.5 MB ZIP)",
        default_auto=True,
        design_lock="beijing_air_quality/design_lock.json",
        citation="Chen (2017) UCI PRSA Data (DOI 10.24432/C5RK5G); Zhang et al. (2017) Proc. R. Soc. A 473:20170457",
        notes="Extracts PRSA_Data_20130301-20170228/*.csv alongside beijing_aq.zip.",
    ),
    "metr_la": DatasetSpec(
        key="metr_la",
        domain="Transportation",
        title="METR-LA Highway Loop Detectors (207 sensors + directed road graph)",
        paper_usage="Table 1, Fig. 2d/g, Fig. S3b — 7.09M 5-min readings, autonomous 1-h rollout & road graph AP",
        source_host="GitHub (DCRNN) + Hugging Face Hub (witgaw/METR-LA)",
        doi_or_url="https://huggingface.co/datasets/witgaw/METR-LA",
        dataset_license="MIT (DCRNN adj_mx.pkl & witgaw/METR-LA parquet, DOI 10.57967/hf/6886)",
        permissive=True,
        approx_size="~254 MB",
        default_auto=True,
        design_lock="metr_la_traffic/design_lock.json",
        citation="Li et al. (2018) Diffusion Convolutional Recurrent Neural Network, ICLR 2018",
        notes="Fetches adj_mx.pkl from liyaguang/DCRNN and official train/val/test.parquet splits.",
    ),
    "financial_defi": DatasetSpec(
        key="financial_defi",
        domain="Finance",
        title="Binance Vision 16-Asset 5-Minute Spot Klines (May–Aug 2024)",
        paper_usage="Table 1, Fig. 2g, Fig. S6b — 566,784 5-min bars, Aug flash-crash & 14-altcoin PO",
        source_host="Binance Vision Public Data",
        doi_or_url="https://data.binance.vision/",
        dataset_license="Public historical market data (Binance Vision terms; research use, non-advisory)",
        permissive=False,
        approx_size="~32 MB (64 monthly ZIPs)",
        default_auto=True,
        design_lock="financial_contagion/design_lock.json",
        citation="Binance Vision Public Historical Market Data (https://data.binance.vision/, 2024)",
        notes="Downloads 16 USDT pairs x 4 months (2024-05..2024-08) into financial_defi/binance_5m/.",
    ),
    "reddit_temporal": DatasetSpec(
        key="reddit_temporal",
        domain="Social networks",
        title="SNAP Reddit Title Hyperlink Network (2014–2017)",
        paper_usage="Table 1, Table A12 — 571,927 directed links, strictly non-overlapping 24-day test windows",
        source_host="Stanford SNAP",
        doi_or_url="https://snap.stanford.edu/data/soc-RedditHyperlinks.html",
        dataset_license="Public academic dataset (SNAP terms; anonymized community-level hyperlinks)",
        permissive=False,
        approx_size="~353 MB",
        default_auto=True,
        design_lock="reddit_temporal/design_lock.json",
        citation="Kumar et al. (2018) Community Interaction and Conflict on the Web, WWW 2018",
        notes="Community-level aggregation only; no user-level profiling.",
    ),
    "msn2": DatasetSpec(
        key="msn2",
        domain="Biology (Microscopy)",
        title="Yeast Msn2 Live-Cell Single-Cell Promoter Microscopy (7 promoters)",
        paper_usage="Table 1, Fig. 2f/g, Fig. S5 — 16 single pulses -> 10 unseen pulse trains & chromatin washout",
        source_host="GitHub (via memdyn.datasets)",
        doi_or_url="https://doi.org/10.15252/msb.20209821",
        dataset_license="CC BY-NC-SA 3.0 (2013 data) / CC BY 4.0 (2021 paper; no repo LICENSE)",
        permissive=False,
        approx_size="~79 MB",
        default_auto=True,
        design_lock="msn2_joint_and_cross_readout/design_lock.json",
        citation="Hansen & O'Shea (2013) Mol. Syst. Biol. 9:704; Hansen & Zechner (2021) Mol. Syst. Biol. (DOI 10.15252/msb.20209821)",
        notes="Auto-fetched on demand by memdyn.datasets.",
    ),
    "macrophage": DatasetSpec(
        key="macrophage",
        domain="Biology (Signaling)",
        title="Mouse Macrophage 4-TF 14-Stimulus Time-Course RNA-seq (477 GRS genes)",
        paper_usage="Fig. S7a, Table A1 — causal TF AUROC & top-1 regulator attribution",
        source_host="GitHub (via memdyn.datasets)",
        doi_or_url="https://doi.org/10.1016/j.cels.2017.01.012",
        dataset_license="CC BY 4.0 (Sheu 2023) / Elsevier OA User License v1.0 (Cheng 2017; fetch upstream)",
        permissive=False,
        approx_size="~1.2 MB",
        default_auto=True,
        design_lock="macrophage_multitf/design_lock.json",
        citation="Cheng et al. (2017) Cell Syst. 4(3):330-343; Sheu et al. (2023) Cell Syst. (DOI 10.1016/j.cels.2022.12.012)",
        notes="Auto-fetched on demand by memdyn.datasets.",
    ),
    "nfkb": DatasetSpec(
        key="nfkb",
        domain="Biology (Washout)",
        title="Mouse Fibroblast NF-kB Washout RNA-seq (177 genes; IL1, LPS, TNF)",
        paper_usage="Table 4 / Appendix — MemDyn-Ortho unmeasured cofactor washout transfer",
        source_host="GitHub (via memdyn.datasets)",
        doi_or_url="https://doi.org/10.1016/j.cels.2019.12.004",
        dataset_license="Elsevier OA User License v1.0 (published supplemental repository; fetch upstream)",
        permissive=False,
        approx_size="~0.3 MB",
        default_auto=True,
        design_lock="nfkb_ortho/design_lock.json",
        citation="Sen et al. (2020) Cell Systems 10(2):169-182 (DOI 10.1016/j.cels.2019.12.004)",
        notes="Auto-fetched on demand by memdyn.datasets.",
    ),
    "hipsc_perturbseq": DatasetSpec(
        key="hipsc_perturbseq",
        domain="Biology (Perturb-seq)",
        title="Human iPSC Longitudinal CRISPR Perturb-seq (GSE213069) + ChIP-Atlas",
        paper_usage="Table 1, Fig. S4a, Table A15 — 14,945 cells, 23 TFs x 103 genes, Days 2–5",
        source_host="GitHub (RENGE) + ChIP-Atlas 3.0",
        doi_or_url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE213069",
        dataset_license="MIT (RENGE repo) / CC BY 4.0 (ChIP-Atlas) / Public GEO data",
        permissive=True,
        approx_size="~58 MB",
        default_auto=True,
        design_lock="hipsc_closed_loop/design_lock.json",
        citation="Ishikawa et al. (2023) Nat. Commun. (RENGE); Zou et al. (2024) NAR (ChIP-Atlas 3.0)",
        notes="Auto-fetched and cached by memdyn.datasets.fetch_and_prepare_hipsc_perturbseq().",
    ),
    "emt_gse147405": DatasetSpec(
        key="emt_gse147405",
        domain="Biology (Perturb-seq)",
        title="Human EMT Induction & Withdrawal Time-Course scRNA-seq (GSE147405) + CollecTRI",
        paper_usage="Table 1, Fig. S4c, Table A17 — 53,290 cells, 4 cell lines, 3 ligands",
        source_host="NCBI GEO FTP + OmniPath (CollecTRI)",
        doi_or_url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE147405",
        dataset_license="Public NCBI GEO data / GPL-3 / CC BY (OmniPath CollecTRI annotations)",
        permissive=True,
        approx_size="~188 MB",
        default_auto=True,
        design_lock="emt_withdrawal_forecast/design_lock.json",
        citation="Cook & Vanderhyden (2020) Nat. Commun. 11:2142; Müller-Dott et al. (2023) NAR",
        notes="Auto-fetched and cached by memdyn.datasets.fetch_and_prepare_emt_withdrawal().",
    ),
    "marson_cd4t": DatasetSpec(
        key="marson_cd4t",
        domain="Biology (Perturb-seq)",
        title="Primary Human CD4+ T-Cell Genome-Scale CRISPRi Perturb-seq (GSE314342) + CollecTRI",
        paper_usage="Table 1, Fig. 2e, Fig. S4b, Table A16 — 221,398 cells, S=128 TFs x 256 genes, 0/8/48 h",
        source_host="CZI AWS S3 (s3://genome-scale-tcell-perturb-seq) + OmniPath (CollecTRI)",
        doi_or_url="https://doi.org/10.1016/j.cell.2026.08.002",
        dataset_license="CC BY-NC 4.0 (paper) / CC BY 4.0 (CollecTRI) / Public GEO GSE314342",
        permissive=False,
        approx_size="~16 GB (GWCD4i.DE_stats.h5ad)",
        default_auto=False,
        design_lock="cd4t_closed_loop/design_lock.json",
        citation="Zhu, Dann, Pritchard, Marson et al. (2026) Cell 189(22):6988-7012.e17",
        notes="Large download (16 GB): pass `--dataset marson_cd4t --accept-licenses` explicitly.",
    ),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".partial")
    for attempt in range(1, retries + 1):
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
            tmp.replace(dest)
            print(f"  [ok]   {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            if tmp.exists():
                tmp.unlink()
            if attempt == retries:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            wait = 2.0**attempt
            print(f"  [retry {attempt}/{retries}] {dest.name}: {exc}; sleeping {wait:.0f}s")
            time.sleep(wait)


def _pinned_hashes(spec: DatasetSpec) -> dict[str, str]:
    lock_path = RESULTS_DIR / spec.design_lock
    if not lock_path.exists():
        return {}
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    raw = data.get("file_sha256", {})
    return {k: v for k, v in raw.items() if isinstance(v, str) and not k.endswith("_cache.npz")}


def _fetch_one(key: str, data_dir: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    sub = data_dir / key
    sub.mkdir(parents=True, exist_ok=True)
    print(f"\n==> Fetching [{key}] -> {sub}")

    if key == "beijing_aq":
        zp = sub / "beijing_aq.zip"
        _download_file(
            "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
            zp,
        )
        csv_dir = sub / "PRSA_Data_20130301-20170228"
        if not csv_dir.exists():
            with zipfile.ZipFile(zp) as outer:
                outer.extractall(sub)
            inner_zips = list(sub.glob("PRSA*.zip"))
            for iz in inner_zips:
                with zipfile.ZipFile(iz) as zf:
                    zf.extractall(sub)
    elif key == "metr_la":
        _download_file(
            "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/adj_mx.pkl",
            sub / "adj_mx.pkl",
        )
        for split in ("train.parquet", "val.parquet", "test.parquet"):
            _download_file(
                f"https://huggingface.co/datasets/witgaw/METR-LA/resolve/main/{split}",
                sub / split,
            )
    elif key == "financial_defi":
        bin_dir = sub / "binance_5m"
        bin_dir.mkdir(parents=True, exist_ok=True)
        for sym in BINANCE_SYMBOLS:
            for mo in BINANCE_MONTHS:
                fn = f"{sym}-5m-{mo}.zip"
                _download_file(
                    f"https://data.binance.vision/data/spot/monthly/klines/{sym}/5m/{fn}",
                    bin_dir / fn,
                )
    elif key == "reddit_temporal":
        _download_file(
            "https://snap.stanford.edu/data/soc-redditHyperlinks-title.tsv",
            sub / "soc-redditHyperlinks-title.tsv",
        )
    elif key == "hipsc_perturbseq":
        from memdyn.datasets import fetch_and_prepare_hipsc_perturbseq

        fetch_and_prepare_hipsc_perturbseq(sub)
    elif key == "emt_gse147405":
        from memdyn.datasets import fetch_and_prepare_emt_withdrawal

        fetch_and_prepare_emt_withdrawal(sub)
    elif key == "marson_cd4t":
        from memdyn.datasets import fetch_and_prepare_marson_cd4t_perturbseq

        fetch_and_prepare_marson_cd4t_perturbseq(sub, n_tfs=128, n_targets=128)
    elif key == "macrophage":
        from memdyn.datasets import fetch_and_prepare_macrophage_multitf

        fetch_and_prepare_macrophage_multitf(sub)
    elif key == "nfkb":
        from memdyn.datasets import fetch_and_prepare_nfkb_washout

        fetch_and_prepare_nfkb_washout(sub)
    elif key == "msn2":
        from memdyn.datasets import fetch_msn2_raw, load_archived_json

        rep_design = load_archived_json(RESULTS_DIR / "stage3", "msn2_repeated_pulses/design.json")
        fetch_msn2_raw(sub, include_repeated=True, repeated_schedules=rep_design["schedules"])
    else:
        raise KeyError(f"Unknown dataset key: {key}")


def _verify_one(key: str, data_dir: Path) -> tuple[int, int]:
    spec = DATASETS[key]
    pinned = _pinned_hashes(spec)
    sub = data_dir / key
    if not pinned:
        present = sub.exists() and any(sub.iterdir())
        print(f"  [{key:17s}] {'present' if present else 'missing'} (no top-level file_sha256 pins)")
        return (1 if present else 0, 1)
    ok = 0
    for fname, expected in pinned.items():
        candidates = [sub / fname, sub / "binance_5m" / fname]
        hit = next((c for c in candidates if c.exists()), None)
        if hit is None:
            print(f"  [MISS] {key}/{fname}")
            continue
        actual = _sha256(hit)
        if actual == expected:
            ok += 1
        else:
            print(f"  [FAIL] {key}/{fname}: expected {expected[:12]}..., got {actual[:12]}...")
    print(f"  [{key:17s}] {ok}/{len(pinned)} SHA-256 checksums verified")
    return ok, len(pinned)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.fetch_data",
        description="Checksum-verified, license-aware dataset downloader for MemDyn.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Root raw data directory.")
    parser.add_argument("--list", action="store_true", help="List all empirical datasets and sizes.")
    parser.add_argument("--licenses", action="store_true", help="Print upstream licenses and citations.")
    parser.add_argument("--dataset", nargs="+", choices=sorted(DATASETS), help="Datasets to download.")
    parser.add_argument(
        "--all-auto",
        action="store_true",
        help="Download all standard auto-fetchable datasets (~1.0 GB; excludes 16 GB marson_cd4t).",
    )
    parser.add_argument(
        "--only-permissive",
        action="store_true",
        help="Restrict --all-auto to permissively licensed datasets (CC BY / MIT / open GEO).",
    )
    parser.add_argument(
        "--accept-licenses",
        action="store_true",
        help="Confirm you have reviewed and accept the upstream terms listed in DATA_LICENSES.md.",
    )
    parser.add_argument("--verify-only", action="store_true", help="Verify SHA-256 checksums of local files.")
    parser.add_argument("--env", action="store_true", help="Print shell export for MEMDYN_DATA_DIR.")
    args = parser.parse_args(argv)

    if args.env:
        print(f'export MEMDYN_DATA_DIR="{args.data_dir.resolve()}"')
        return 0

    if args.list:
        print(f"{'KEY':18s} {'DOMAIN':22s} {'SIZE':26s} {'AUTO':5s} {'PERMISSIVE':10s}")
        print("-" * 86)
        for s in DATASETS.values():
            print(
                f"{s.key:18s} {s.domain:22s} {s.approx_size:26s} "
                f"{'yes' if s.default_auto else 'opt':5s} {'yes' if s.permissive else 'terms':10s}"
            )
        return 0

    if args.licenses:
        for s in DATASETS.values():
            print(f"[{s.key}] {s.title}")
            print(f"  Host     : {s.source_host} ({s.doi_or_url})")
            print(f"  License  : {s.dataset_license}")
            print(f"  Citation : {s.citation}")
            print(f"  Notes    : {s.notes}\n")
        return 0

    if args.verify_only:
        keys = args.dataset or list(DATASETS)
        tot_ok = tot_all = 0
        for k in keys:
            o, t = _verify_one(k, args.data_dir)
            tot_ok += o
            tot_all += t
        print(f"\nTotal verified: {tot_ok}/{tot_all}")
        return 0 if tot_ok == tot_all else 1

    selected: list[str] = []
    if args.all_auto:
        selected = [
            k
            for k, s in DATASETS.items()
            if s.default_auto and (not args.only_permissive or s.permissive)
        ]
    elif args.dataset:
        selected = list(args.dataset)
    else:
        parser.print_help()
        return 0

    if not args.accept_licenses:
        print(
            "Refusing to download third-party datasets without --accept-licenses.\n"
            "Run `python -m experiments.fetch_data --licenses` or inspect DATA_LICENSES.md first.",
            file=sys.stderr,
        )
        return 2

    for k in selected:
        _fetch_one(k, args.data_dir)
        _verify_one(k, args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
