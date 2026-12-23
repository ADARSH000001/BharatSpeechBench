# BharatSpeechBench

Benchmark Indian-language speech recognition (Hindi and Gujarati so far; Hinglish planned (no real clips yet)) under clean,
telephone-quality and noisy audio. Local models only: no API keys, no paid services.

**Status: Pilot (`60` FLEURS test clips) and `dev` decoding experiment (`20` clips) done with `whisper-small`; `test200` FLEURS test manifest (`400` clips: 200 `hi`, 200 `gu`) added; no published conclusions yet; Gujarati baseline unusable on dev (see `docs/decoding_experiment_dev.md`); Hinglish has no real clips yet.**

## Quick start
Requires Python `>= 3.10` and `ffmpeg` on `PATH`.
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts/check_setup.py
pytest -q
bsb --help
```
Add `".[whisper]"` for `faster-whisper` and `".[app]"` for Streamlit (or `pip install -e ".[dev,whisper,app]"` / `make install`). A `Dockerfile` is also included for `bsb` CLI runs.

## Manifests & audio setup
Audio is never committed (`data/downloads/`, `data/own_recordings/`, `data/conditions/`, and `data/noise/*.wav` are git-ignored). Tracked manifests in `data/manifests/`:
- `manifest.jsonl` — 6 FLEURS `test` clips (3 `hi`, 3 `gu`), smoke check
- `dev.jsonl` — 20 FLEURS `dev` clips (10 `hi`, 10 `gu`), decoding & normalisation tuning (pass `--split dev`)
- `pilot.jsonl` — 60 FLEURS `test` clips (30 `hi`, 30 `gu`), pilot runs
- `test200.jsonl` — 400 FLEURS `test` clips (200 `hi`, 200 `gu`), larger evaluation set
- `example.jsonl` — schema example (`source: "example"`, no audio)

Download FLEURS audio matching a manifest (see `data/README.md` for all fields and options):
```bash
python scripts/build_fleurs_manifest.py --lang hi gu --split test --n 3
# Or for dev / pilot / test200:
python scripts/build_fleurs_manifest.py --lang hi gu --split test --n 200 --manifest data/manifests/test200.jsonl
bsb check-manifest data/manifests/test200.jsonl --verify-audio
```

## Commands (`bsb`, also `bharatspeechbench`)
| Command | Purpose |
|---|---|
| `bsb hash FILE...` | SHA-256 of audio files, for the manifest |
| `bsb check-manifest FILE [--verify-audio]` | validate manifest, check `dev`/`test` speaker overlap, and verify audio checksums |
| `bsb env --seed 0 --manifest FILE` | environment record JSON stored with every run |
| `bsb simulate MANIFEST [--noise NOISE.wav]` | write `clean` / `phone` / `phone_noise_<N>` audio so you can listen to it (`--conditions`, `--split`) |
| `bsb run MANIFEST [--noise NOISE.wav]` | transcribe every clip × condition (`--split`, `--languages`, `--size`, `--device`, `--compute-type`, `--vad-filter`, `--chunk-length`, `--max-new-tokens`, `--initial-prompt`); raw output to `results/raw/<run_id>/` |
| `bsb report results/raw/<run_id> --manifest MANIFEST` | per-clip & summary Parquet to `results/processed/`, markdown report to `results/reports/` |

## Run a benchmark
```bash
bsb check-manifest data/manifests/manifest.jsonl --verify-audio

# Smoke test across all languages (a smoke run is not a result):
bsb run data/manifests/manifest.jsonl --conditions clean phone --limit-per-language 2 --run-id smoke-v1

# Inspect raw transcripts, quality flags, and substitution errors (read-only):
python scripts/show_transcripts.py results/raw/smoke-v1 --manifest data/manifests/manifest.jsonl
python scripts/error_audit.py results/raw/smoke-v1 --manifest data/manifests/manifest.jsonl

# Full benchmark run (with prepared noise in data/noise/) and report:
bsb run data/manifests/pilot.jsonl --noise data/noise/STRAFFIC.wav --run-id pilot-whisper-small-straffic-v1
bsb report results/raw/pilot-whisper-small-straffic-v1 --manifest data/manifests/pilot.jsonl
streamlit run app/Home.py
```
Re-run the same `--run-id` to resume an interrupted run. A run refuses to continue if the model, provider settings, conditions, split, languages, noise file, limit, or manifest changed. Note that a smoke run is not a result. Use `--device cpu` if the GPU fails to load (Windows needs CUDA 12 cuBLAS + cuDNN 9).

## Noise
Default conditions are `clean`, `phone`, `phone_noise_20`, `phone_noise_10`, and `phone_noise_5`.
Noisy conditions use 16 kHz mono clips prepared from the **DEMAND** corpus (Zenodo record `1227121`, CC BY-SA 3.0; environments `STRAFFIC`, `PCAFETER`, `DKITCHEN`).
Original archives live in `data/downloads/noise/` and prepared files in `data/noise/*.wav` (both git-ignored); only `data/noise/SOURCES.md` is tracked.
Use one noise file per run and include the noise type in `--run-id` (synthetic SNR mixing is not a real noisy recording):
```bash
python scripts/prepare_noise.py --src data/downloads/noise --out data/noise --env STRAFFIC --env PCAFETER --env DKITCHEN --seconds 120
bsb run data/manifests/pilot.jsonl --noise data/noise/STRAFFIC.wav --run-id pilot-whisper-small-straffic-v1
bsb report results/raw/pilot-whisper-small-straffic-v1 --manifest data/manifests/pilot.jsonl
```

## Metrics & documentation
- **Primary metrics**: corpus-level normalised WER/CER with 95% bootstrap CIs and paired vs-`clean` degradation tables.
- **Secondary diagnostics**: raw WER/CER, `wer_lenient` / `cer_lenient` (`hi`), `wer_folded` / `cer_folded` (`gu`), `script_match`, `number_acc` (digit sequences only), median RTF, sensitivity checks (`wer_median`, `wer_excl_flagged`), and quality flags (`early_stop`, `runaway`, `near_cap`, `low_coverage`).
- **Docs**:
  - `docs/methodology.md` — audio conditions, normalisation, decoding protocol, flags, reproducibility, licences
  - `docs/analysis_plan.md` — pre-registered evaluation rules and caveats
  - `docs/decoding_experiment_dev.md` — `dev`-split decoding and Gujarati initial-prompt experiments

## Data attribution
- **Google FLEURS** (`google/fleurs` on Hugging Face; Conneau et al., 2022): Hindi (`hi_in`) and Gujarati (`gu_in`), licensed under CC BY 4.0.
- **DEMAND** (Zenodo record `1227121`, CC BY-SA 3.0; environments `STRAFFIC`, `PCAFETER`, `DKITCHEN`): environmental noise corpus.

## Layout
```
app/                      Streamlit dashboard (read-only)
src/bharatspeechbench/
  providers/              one interface for every ASR model (faster-whisper written)
  audio/                  phone simulation, noise at fixed SNR, condition generator
  metrics/                normalisation, WER/CER, bootstrap interval, number accuracy
  benchmark/              manifest, runner, reporting
  utils/                  hashing, reproducibility
  cli.py
scripts/                  build_fleurs_manifest.py, prepare_noise.py, show_transcripts.py, error_audit.py, check_setup.py
data/                     manifests/ + noise/SOURCES.md + README.md (audio is git-ignored)
results/                  raw/ and processed/ (parquet) are git-ignored; non-smoke reports/ (markdown) are trackable
tests/  docs/             unit tests and methodology / analysis / dev experiment docs
```

## Next to build
1. Compare `whisper-medium` and `large-v3` on the `dev` set, then evaluate on `test200`.
2. Record ~30 consented Hinglish clips with digits.
3. Add an `IndicConformer` provider with the same interface and conditions.

## Limits
- Small test sets give wide confidence intervals (pilot runs are exploratory; see `docs/analysis_plan.md`).
- Phone simulation (`300-3400 Hz`, 8 kHz, G.711 mu-law) and fixed-SNR noise mixing are synthetic approximations, not real telephone or noisy recordings.
- Public test sets may overlap with model training data.

## Licence
MIT for the code (`LICENSE`). Datasets and models keep their own licences.
