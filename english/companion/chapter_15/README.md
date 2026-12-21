# Chapter 15 Companion Code & Lab L15 (T16 Ownership & Table 15-2 Pipeline Replay)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_15/lab_l15_colab.ipynb)

**Lab L15 / T16: *Owned-Buffer Lifetime, Bounded Timestamp Association, and System Resource Budgeting***

## 1. Purpose of `replay.py`

Chapter 15 (`replay.py`) runs entirely **offline**—there is no capture folder or device dataset for Chapter 15. It implements both the **T16 bounded timestamp-association and owned-buffer lifetime ledger** (Section 15.7, also re-exported by `companion/chapter_16/` and imported by `projects/project_systems.py`) and the **Table 15-2 60-frame discrete-event pipeline simulator** (Section 15.8).

It teaches four core Chapter 15 engineering invariants (Sections 15.1.3, 15.3–15.4, 15.7 & 15.8):

1. **Stride-Checked Single-Ownership Buffers (`Buffer`, Section 15.3 & 15.7):** Copy only bounds-checked `(width, height, row_stride, pixel_stride)` offsets into a contiguous `bytes` payload and enforce exactly-once release (`close_count == 1`), raising `ValueError` on `plane bounds`, `use after release`, or `double release`.
2. **Bounded Asynchronous Pairing & Deterministic Cleanup (`Ledger`, Section 15.4 & 15.7):** Match out-of-order `image()` and `result()` arrivals by timestamp inside FIFO stores bounded to `capacity = 2` unmatched items per store, expire orphans by simulated `ttl = 5`, deduplicate via a `128`-entry `finished` ring and `256`-entry `trace` ring, and close every owned `Buffer` inside `finally` across normal completion, processor exceptions, overflow drops, timeouts, and resets.
3. **Table 15-2 Discrete-Event Pipeline Replay (`simulate_pipeline`, `--pipeline`, Section 15.4 & 15.8):** Simulate `60` fixed-period frames at `30/60 fps` under ideal (`10000`) and finite (`4`) total in-flight capacities across `serial` (`45 ms` whole-frame CPU), `baseline` (`10/20/15 ms` independent `A/B/C`), `copy` (adds separate `10 ms` `COPY` stage between `A` and `B`), and `shared_cpu` (`A` and `C` share one CPU), with FIFO non-preemptive scheduling and completion-before-arrival tie-breaking using exact `Fraction` timestamps.
4. **Analytical Budget Checks (`compute_byte_ledger`, `--demos`, Worked Examples 15-4..15-11 & 15-13):** Verify `4000×3000` RAW12 vs. 16-bit container sizes, row-stride padding, 8-RAW + RGB peak live payload, `30 fps` single-copy traffic (`1.08 GB/s`), 3-stage `10/20/15 ms` pipeline throughput (`50 fps` ideal vs. `40 fps` shared CPU), and `4096×3072` RAW12 sizing (`18 MiB`).

## 2. File Map

| Path | Role |
| --- | --- |
| [`replay.py`](replay.py) | Core Chapter 15 module: `Buffer` (stride-checked byte plane with single-close guard), `Ledger` (bounded FIFO timestamp associator with TTL & reset), `experiment(output)` (8-buffer T16 replay writing `replay.json`), `simulate_pipeline` / `pipeline_experiment` / `compute_byte_ledger` (`--pipeline`, writing `pipeline_replay.json`), and `--demos` (WE 15-4..15-11/15-13 checks). |
| [`lab_l15_colab.ipynb`](lab_l15_colab.ipynb) | Step-by-step interactive Google Colab / Jupyter notebook running 100% offline through `Buffer` guards, the 8-buffer T16 replay, byte/bandwidth ledger, **Table 15-2** discrete-event simulation, stage-wait analysis, and Guiding Questions (`Q1`–`Q4`). |
| [`__init__.py`](__init__.py) | Package marker for `companion.chapter_15`. |

> **Scope note:** Chapter 15 has no committed device capture directory and no Google Drive archive. Default mode (`--output`) remains 100% backward-compatible and writes only `replay.json`; pass `--pipeline` to run the Table 15-2 60-frame discrete-event simulator and write `pipeline_replay.json`.

## 3. How to Run

Run all commands from the repository root (Python 3.9+, standard library only—no device or download required):

### Option 0 — One-Click Google Colab (Browser, Zero Local Setup)

Open [`lab_l15_colab.ipynb`](lab_l15_colab.ipynb) directly in Google Colab:

- https://colab.research.google.com/github/JeffRen1977/computational-photography-android/blob/main/english/companion/chapter_15/lab_l15_colab.ipynb

Click **Runtime → Run all** to execute Steps 0–5 completely offline (CPU-only, no capture archive or Drive download required).

### Option 1 — Local CLI Run

```bash
# 1. Run the scripted 8-buffer T16 ownership replay (writes replay.json)
PYTHONPATH=english python3 -m companion.chapter_15.replay --output /tmp/ch15-replay

# 2. Run T16 ownership replay + Table 15-2 60-frame pipeline simulator + WE demos
#    (writes replay.json and pipeline_replay.json)
PYTHONPATH=english python3 -m companion.chapter_15.replay --output /tmp/ch15-replay --pipeline --demos

# 3. Run only the Table 15-2 discrete-event pipeline summary (no files written)
PYTHONPATH=english python3 -m companion.chapter_15.replay --pipeline

# 4. Run only the extra contract and analytical budget demos (no files written)
PYTHONPATH=english python3 -m companion.chapter_15.replay --demos
```

## 4. Expected Results & What Each Output Teaches

### Scripted 8-Buffer Replay (`replay.json`)

| Field | Expected Value | What It Proves |
| --- | --- | --- |
| `close_counts` | `[1, 1, 1, 1, 1, 1, 1, 1]` | Every `Buffer` (`0..7`) is closed exactly once across every exit path. |
| `peak_pending_images` | `2` | Pending image store stays capped at `capacity = 2` (checked after `_bound()`). |
| Frame `0` | `processed`, `value: 6` | Normal image-then-result pairing; `3×2` plane (`row_stride=8`, `pixel_stride=2`) yields `6` bytes (offsets `0, 2, 4, 8, 10, 12`). |
| Frame `2` | `processing-error`, `RuntimeError` | Result-before-image pairing with a processor exception still closes `Buffer(2)` via `finally`. |
| Timestamps `1, 3` | `overflow-drop` | Four unmatched images (`1, 3, 4, 5`) arrive at `t = 2` (`< TTL 5`); `capacity = 2` evicts oldest (`1, 3`) and prevents unbounded growth. |
| Timestamps `4, 5` | `timeout` | Remaining orphans expire at `expire(8)` (`8 − 2 = 6 >= ttl 5`). |
| Frame `7` | `processed`, `value: 6` | Ledger recovers cleanly after overflow and TTL expiration. |
| Buffer `6` | `lifecycle-reset` | Unmatched `Buffer(6)` arriving at `t = 10` is released by `reset()`. |

### Table 15-2 Discrete-Event Pipeline Replay (`pipeline_replay.json`, `60` frames, `capacity = 4`)

| Input Rate | Topology | Completed | Dropped | Peak In-Flight | First (ms) | P90 (ms) | Rate (fps) | Key Stage Max Wait |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `30 fps` | `serial` (`45 ms`) | `47` | `13` | `4` | `45.0` | `176.67` | `22.22` | `ALL: 135.0 ms` |
| `30 fps` | `baseline` (`10/20/15`) | `60` | `0` | `2` | `45.0` | `45.00` | `30.00` | all `0.0 ms` |
| `30 fps` | `copy` (`+10 ms COPY`) | `60` | `0` | `2` | `55.0` | `55.00` | `30.00` | all `0.0 ms` |
| `30 fps` | `shared_cpu` (`A+C CPU`) | `60` | `0` | `2` | `45.0` | `58.33` | `29.82` | `A: 11.67, C: 1.67 ms` |
| `60 fps` | `serial` (`45 ms`) | `25` | `35` | `4` | `45.0` | `178.33` | `22.22` | `ALL: 135.0 ms` |
| `60 fps` | `baseline` (`10/20/15`) | `51` | `9` | `4` | `45.0` | `78.33` | `50.00` | `B: 33.33 ms` |
| `60 fps` | `copy` (`+10 ms COPY`) | `51` | `9` | `4` | `55.0` | `78.33` | `50.00` | `B: 23.33 ms` |
| `60 fps` | `shared_cpu` (`A+C CPU`) | `42` | `18` | `4` | `45.0` | `96.67` | `40.39` | `A/C: 30.0, B: 10.0 ms` |

Under ideal capacity (`10000`), zero frames drop, but queues grow unboundedly at `60 fps` (`baseline` peak `13`, P90 `221.67 ms`, `50.00 fps`; `copy` peak `13`, P90 `231.67 ms`, `50.00 fps`; `shared_cpu` peak `26`, P90 `541.67 ms`, `40.27 fps`; `serial` peak `39`, P90 `1546.67 ms`, `22.22 fps`).

### Optional `--demos` Verification

- **Demo A (Sec. 15.7 extra contracts):** `3×2` packed bytes equal `[0, 2, 4, 8, 10, 12]`; duplicate timestamp `42` triggers `duplicate-image-released` with `close_count == 1`; short `12`-byte buffer raises `ValueError("plane bounds")`; post-close read raises `ValueError("use after release")`; second close raises `ValueError("double release")`.
- **Demo B (WE 15-4/5/6/13):** `4000×3000` RAW12 `= 18,000,000 B` (`17.1661 MiB`), 16-bit `= 24,000,000 B`, `6144 B` stride overhead `= +432,000 B`, `8×RAW12 + RGB f32 = 288,000,000 B`, `4096×3072` RAW12 `= 18,874,368 B` (`18 MiB`).
- **Demo C (WE 15-7):** `1` copy of `18 MB` RAW12 at `30 fps` = `540 MB/s` read + `540 MB/s` write = **`1.08 GB/s`** effective payload traffic.
- **Demo D (WE 15-8/9/10/11):** Stages `10/20/15 ms` → serial `45 ms`, ideal `50 fps`, shared CPU (`10+15 = 25 ms`) → **`40 fps`**, `30/60 fps` arrival intervals `33.33 / 16.67 ms`.

## 5. Key Contract Checks & Pitfalls

1. **Simulated clocks are not device latency:** `ttl = 5` and `now` values in `replay.py` are unitless arrival-clock steps—never substitute them for hardware Camera2 timestamps or DRAM bandwidth measurements.
2. **TTL alone does not bound memory:** At `1 ms/image`, `ttl = 5` allows up to `5` unmatched frames before expiring; only `capacity = 2` enforces the hard ceiling.
3. **Do not conflate T16 per-store `capacity` with L15 total in-flight capacity:** `Ledger(capacity=2)` limits unmatched items *per store* (`images` or `results`), whereas Table 15-2's 4-frame limit counts all frames in the pipeline.
4. **Deduplication ring is finite (`128` entries):** On a real camera, pair timestamps with a session epoch/generation counter so stale callbacks cannot collide after wraparound or camera reopen.
