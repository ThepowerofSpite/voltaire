# Third-party inventory

The [AGPL-3.0-only grant](README.md#license-and-scope) covers original Voltaire
engine and standalone API work. The following upstream code keeps its own
license. Include the applicable notices when redistributing it, including
in binary builds.

| Material | Provenance and treatment |
| --- | --- |
| `third_party/lamq/tokenizer.py` | LookAtMyQuant [Mistral tokenizer](https://github.com/ShinMegamiBoson/lookatmyquant/blob/84b9ff3de988d744274f9bc5318c469c1c209e86/runtime_mlx/mistral5/tokenizer.py). The original [MIT notice](third_party/lamq/LICENSE) accompanies the file. |
| Qwen expert grids | Derived from llama.cpp `98c03e148c97f481373e906b16e7d29e02933613`. The files `grids.cuh`, `signed.cuh` and `halfgrid.cuh` retain the embedded notices and [ggml MIT license](models/qwen4/engine/LICENSE.ggml). |
| `models/muse/grid.cpp` | IQ3_S table from ggml. The same [ggml notice](models/qwen4/engine/LICENSE.ggml) applies. Muse links against ggml-base from [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098). Headers are pinned by content in `models/muse/ggml.sha256`. |
| `serve/fixtures/mistral` | Synthetic adapter cases and expected token IDs generated using mistral-common 1.13.1. The upstream library and vocabulary are external. |
| `models/mistral5/hot_wide256_cut40.json` | Numeric expert placement priorities for the 32GB quantization, split at layer 40. Review provenance of derived model data before release. |
| CUDA, cuBLAS, OpenSSL, OpenMP and Python packages | Installed separately under their own terms. The [linking permission](CUDA-EXCEPTION.md) covers only the specified NVIDIA components. Review [NVIDIA’s CUDA 12.8 terms](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html) before shipping binaries, including statically linked runtimes. |

The release includes the Qwen, Muse and Mistral tokenizer adapters and the
MIT-licensed LookAtMyQuant tokenizer implementation. Model files, tokenizer
vocabularies, the upstream Qwen encoding module, Muse's template, MTP assets,
steering vectors and vision weights are downloaded separately. [Installation instructions](README.md) identify the repositories and revisions. Verify hashes with [scripts/assets.py](scripts/assets.py). Only use model files you trust and have permission to use.
