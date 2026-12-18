# Build and benchmark FSR4Mac

For the manager, see [game setup](PLAY.md). For a launcher, game
engine or IPA builder, see the [integration guide](INTEGRATION.md).

## Build from source

Follow the [manager build instructions](NATIVE_RUNTIME.md#manager-build)
for the Mac app or the [CrossOver source guide](../tools/crossover/INSTALL.md#install-from-source)
for a bottle. To build the standalone tools from a fresh checkout, install
Xcode and run these commands from the repository root.

```sh
xcodebuild -downloadComponent MetalToolchain
make -B
python3 tools/fsr412/import_model.py --dll /path/to/amdvkffx64.dll --with-shaders
```

The importer checks the Lite weights and shaders without executing the
Windows DLL. See the [Metal parity tests](FSR412_DLL_PARITY.md).

For the local M5 results and the checks against the previous shaders, see
[GPU time and output comparison](benchmarks/m5-pr-integration.md).

## Standalone benchmark

```sh
tools/bin/gen_testcase testcases/quality411 quality 1280 720 1920 1080 8
tools/bin/fsr4mac testcases/quality411 out/lite --fsr-version 4.1.2 --profile int8-lite
tools/bin/fsr4mac testcases/quality411 out/bench --fsr-version 4.1.2 --profile int8-lite --bench 10
```

The benchmark writes PNG previews, RGBA16F `.bin` files and `run.json`.

| Profile | Version | Notes |
| --- | --- | --- |
| `int8-lite` | 4.1.2 | Default |
| `int8-lite-lossy` | 4.1.2 | [Lite Lossy](FSR412_LOSSY.md) uses `make lite-lossy-weights` for full grid. `--reduced-grid` uses base weights. |
| `int8-lite-lossy-tiled` | 4.1.2 | Experimental, CLI-only |
| `lossy2` | 4.1.1 | [Full Lossy](FSR411_LOSSY2.md) uses `make lossy2-weights` for full grid. `--reduced-grid` uses base weights. |
| `exact-fast` / `exact` | 4.1.1 | `exact` is the bit-exact reference |

- Optional weights are fetched from pinned upstream releases into `build/`. GPL-trained data is not part of this MIT repository.
- `--temporal-quality 1` enables fine motion and persistent-change repairs for `lossy2`. Mode `2` adds fast Wave32 notes.

---

## Tests

```sh
make test                   # includes installer tests, requires NumPy
make test-fsr4-panel-ui     # native AppKit clicks/layout, needs a GUI session
make build-fsr411-tests
make test-fsr411-gpu
make test-fsr412-optimization
make test-fsr412-lossy      # normal/partial, native/scalar/SIMD, Metal 3/4
make test-fsr41x-rg-gpu     # reduced-grid MPP/SIMD/Scalar parity, skip, fallback, Metal 3/4
make test-fsr411-mpp-fast   # offline Metal compiler, M5 and forced fallback
make test-fsr411-mpp-runtime # on-device compiler used by the manager
make test-fsr-pre-m5        # forced SIMD and exact Winograd
```

See the [test environment and release checks](NATIVE_RUNTIME.md#release-checks).
Build the FSR4Mac manager and DMG with `make installer INSTALLER_VERSION=v5.0`.
For the [verified release package](NATIVE_RUNTIME.md#release-build), including
the iOS SDK, Mac ZIP, DMG, CrossOver ZIP and checksums, run
`GH_REPO=OWNER/REPO make release INSTALLER_VERSION=v5.0` from a clean, prepared checkout.

---

## Repository map

| Path | Contents |
| --- | --- |
| `src/common/` | Shared device, backend and input helpers |
| `src/live/` | Live-game hook layer and panel |
| `src/fsr41x/` | FSR 4.1.1 / 4.1.2 runtimes and Metal kernels ([runtime](../src/fsr41x/fsr411_runtime.h), [session](../src/fsr41x/fsr412_session.inc)) |
| `src/fsr402/` | Legacy FSR 4.0.2 runtime |
| `src/anr/` | Experimental ANR frame generation |
| `src/netal/` · `src/cli/` | Netal input layer · standalone CLI binaries |
| `hook/` | MetalFX interception ([fsr4_metalfx.m](../hook/fsr4_metalfx.m)) |
| `tools/` | Per-model importers and weight pipelines, CrossOver, manager, bench, diagnostics |
| `tests/` | Mirrors the `src/` split |
| `build/` · `dist/` | Generated: binaries, shader caches, weights · live hook, releases |

---

## Performance and model references

![FSR 4 and ANR optimization timeline on Apple M5](images/optimization-timeline.jpg)

The chart shows GPU time on a fanless M5. For individual measurements,
see the [benchmark method](../BENCHMARK.md) and [release history](../CHANGELOG.md).

| Performance | |
| --- | --- |
| Heat-aware 1080p/1440p model timings | [FSR_V3_BENCHMARKS.md](FSR_V3_BENCHMARKS.md) |
| M5 INT8 register chains | [FSR_M5_INT8_OPTIMIZATION.md](FSR_M5_INT8_OPTIMIZATION.md) |
| Pre-M5 SIMD and exact Winograd | [FSR_PRE_M5_OPTIMIZATION.md](FSR_PRE_M5_OPTIMIZATION.md) |
| Memory optimization and timing limits | [FSR411_MEMORY_OPTIMIZATION.md](FSR411_MEMORY_OPTIMIZATION.md) |
| Performance and validation | [FSR411_PERFORMANCE.md](FSR411_PERFORMANCE.md) |
| Benchmark method · GPU profiling | [BENCHMARK.md](../BENCHMARK.md) · [FSR411_PROFILING.md](FSR411_PROFILING.md) |

| Models and internals | |
| --- | --- |
| Lite image quality update | [FSR411_QUALITY_UPDATE.md](FSR411_QUALITY_UPDATE.md) |
| FSR 4.1.2 Lossy (formerly Lite 2) | [FSR411_LOSSY2.md](FSR411_LOSSY2.md) |
| Lite Lossy, tiled inference, temporal repairs | [FSR412_LOSSY.md](FSR412_LOSSY.md) |
| Experimental new-look | [FSR412_NEW_LOOK.md](FSR412_NEW_LOOK.md) |
| Original-shader oracle, geometry, POST CNB | [FSR412_UPSTREAM_ORACLE.md](FSR412_UPSTREAM_ORACLE.md) |
| ANR FG / MetalFX replacement | [ANR_RESEARCH.md](ANR_RESEARCH.md) |
| Input format · status and limits | [FSR411_INPUT_CONTRACT.md](FSR411_INPUT_CONTRACT.md) · [STATE.md](STATE.md) |
| Model sources | [third_party/fsr411/README.md](../third_party/fsr411/README.md) |
| Old FSR 4.0.2 model | [architecture](FSR402_ARCHITECTURE.md) · [guide](GUIDE_FSR402.md) |
