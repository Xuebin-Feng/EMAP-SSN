# Third-Party Licenses

This project is distributed under the **Apache License, Version 2.0** (see
[LICENSE](LICENSE), and [NOTICE](NOTICE) for required attributions). This file
inventories third-party material that is either bundled in this repository or
required at runtime, together with the licenses that govern it. Each such
component remains under its own license.

Last reviewed: 2026-12-13

---

## 1. Bundled code and data (redistributed in this repository)

These upstream distribution files are shipped inside this repository. Their
license text is included alongside them, except for the UniProt data, whose
README links its license as CC BY 4.0 allows. Their copyright notices and
attributions must be preserved in any redistribution. Where noted, the project
prepends a short attribution banner, cuts a font down to the characters it
needs, or selects records from a database download; the underlying upstream
body is otherwise unchanged.

| Component | Version | License | Location | License text |
|---|---|---|---|---|
| [Mol*](https://github.com/molstar/molstar) | 5.13.1 | MIT; its bundle compiles in RxJS (Apache-2.0) and 77 MIT, ISC and 0BSD packages | `src/resources/esmfold/molstar.js`, `molstar.css`, `molstar-dark.css` | [`LICENSE.molstar`](src/resources/esmfold/LICENSE.molstar); bundled packages: [`NOTICES.molstar-bundle`](src/resources/esmfold/NOTICES.molstar-bundle) |
| [Tabulator](https://github.com/olifolkerd/tabulator) | 6.2.1 | MIT | `src/resources/meta/tabulator.min.js`, `tabulator.min.css` | [`LICENSE.tabulator`](src/resources/meta/LICENSE.tabulator) |
| [marked](https://github.com/markedjs/marked) | 18.0.9 | MIT | `src/resources/agent/marked.umd.js` | [`LICENSE.marked`](src/resources/agent/LICENSE.marked) |
| [KaTeX](https://github.com/KaTeX/KaTeX) | 0.16.8 | MIT; the fonts SIL OFL 1.1 (also MIT per the KaTeX repository) | `src/resources/katex.min.css`, `katex.min.js`, `katex-auto-render.min.js`, `fonts/KaTeX_*.woff2` | [`LICENSE.katex`](src/resources/LICENSE.katex); fonts: [`LICENSE.OFL`](src/resources/fonts/LICENSE.OFL) |
| [Noto fonts](https://github.com/notofonts/notofonts.github.io) | Monthly 2026.05.01; Google Fonts web builds | SIL OFL 1.1 | `src/resources/fonts/desktop/noto/NotoSans/` and `NotoSansMono/`, `src/resources/fonts/Noto*.woff2`, and `docs/fonts/Noto*.woff2` | [`src`](src/resources/fonts/LICENSE.Noto), [`docs`](docs/fonts/LICENSE.Noto) |
| [Noto Sans SC](https://github.com/google/fonts/tree/main/ofl/notosanssc) | 2.004-H2 (Google Fonts), cut down to GB2312 | SIL OFL 1.1 | `src/resources/fonts/desktop/noto/NotoSansSC/`, which the translated documentation pages in `src/resources/languages/zh_CN/docs/` load too (through `language.css`) | [`src`](src/resources/fonts/LICENSE.Noto) |
| [Lucide](https://github.com/lucide-icons/lucide) icons | lucide-static 1.47.0 | ISC (icons derived from Feather: MIT) | `src/resources/icons/lucide/*.svg` (66 icons), coloured copies in `src/resources/icons/qss/`, and icon markup inlined in `src/web_ui/*/*.html` and `docs/*.html` | [`LICENSE`](src/resources/icons/lucide/LICENSE) |
| [UniProtKB/Swiss-Prot](https://www.uniprot.org/) sequences | Release 2026_03, 952 entries of InterPro IPR001279 | CC BY 4.0 | `src/resources/benchmark/benchmark_sequences.fasta`, `injection_sequences.fasta` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); attribution in [`README.md`](src/resources/benchmark/README.md) |

- Mol*: Copyright (c) 2017 - now, Mol* contributors. Vendored 2026-07-15 from
  the official npm package `molstar@5.10.1` and replaced on 2026-10-21 by
  `molstar@5.13.1`, whose version is embedded in the JavaScript bundle. The
  5.13.1 tarball came from `registry.npmjs.org` and matched the registry's
  `dist.integrity`
  (`sha512-iExD98bJN2P4JK6+pVMwdJlPePldBH8oNT0pZhs8ucxOp086NU2b/gThKwYMC3SWkdmv++a1g4fGwKfu4Glx1w==`);
  the 5.10.1 bytes this project had vendored were the same files as that
  version's tarball. After removing only this project's three-line attribution
  banner, the three files are the package's, byte-for-byte:
  `molstar.js` SHA-256 `4fc6493c2471db8834dcc391151b344d7017e4eb8a4eb76c152be5f9dbd23874`;
  `molstar.css` SHA-256 `22fbf73b75c11ef57687d08437c95dbfe8430ea895264f6da2b9b01e28bacc49`;
  `molstar-dark.css` (the package's `build/viewer/theme/dark.css`, added
  2026-10-21 so the Fold View's Advanced view follows the page's dark theme)
  SHA-256 `5269a2ca53024decd4e6cfb51ec7c78e7f5eba2c887ae0d0041555219f22cc5b`.
  The package's `LICENSE` is the same MIT text in both versions.
  - Bundled packages: `molstar.js` compiles in 78 npm packages, which
    [`NOTICES.molstar-bundle`](src/resources/esmfold/NOTICES.molstar-bundle)
    lists with their versions and copyright lines, followed by the text of each
    licence. **RxJS** 7.8.2 is under the Apache License 2.0 (Copyright (c)
    2015-2018 Google, Inc., Netflix, Inc., Microsoft Corp. and contributors;
    RxJS ships no NOTICE file), and `molstar.js` carries no notice for it.
    React, react-dom and scheduler (Copyright (c) Facebook, Inc. and its
    affiliates) and immutable (Copyright (c) 2014-present, Lee Byron and other
    contributors) are MIT; theirs are the only notices in the bundle's closing
    "Bundled license information" comment. The other MIT packages are
    mutative, io-ts, fp-ts, extend, is-plain-obj, escape-string-regexp, and
    react-markdown with remark-gfm and the unified, remark, micromark, mdast,
    hast, unist and vfile packages they use; `@ungap/structured-clone` is ISC
    and tslib is 0BSD. The list comes from the source map published with the
    bundle (the same 78 packages as in 5.10.1). The versions are those of
    Mol* v5.10.1's `package-lock.json`, whose npm tarballs matched that
    lockfile's sha512, except six packages whose bundled files changed in
    5.13.1: for each, the version is the only published one whose tarball
    (checked against its `dist.integrity`) holds exactly the text the source
    map carries (`@ungap/structured-clone` 1.3.3, `decode-named-character-reference`
    1.3.0, `immutable` 5.1.9, `mdast-util-from-markdown` 2.0.3,
    `property-information` 7.2.0, `unist-util-visit` 5.1.0). Their licence files
    and copyright lines are unchanged.
- Tabulator: Copyright (c) 2015-2024 Oli Folkerd. Vendored 2026-07-04 and moved
  unchanged to `src/resources/meta/` on 2026-07-07.
- marked: Copyright (c) 2018+, MarkedJS; Copyright (c) 2011-2018, Christopher
  Jeffrey. Vendored 2026-08-06. **Version note:** the page previously loaded an
  unpinned `cdn.jsdelivr.net/npm/marked/marked.min.js`, which jsDelivr was
  silently resolving to 15.0.12 — `marked.min.js` no longer exists in 18.x, so
  the CDN fell back to the newest release still containing that filename. The
  bundled copy is now 18.0.9, which ships as `lib/marked.umd.js` (there is no
  minified UMD build; the file is already compact). The UMD build defines the
  same global `marked` object, and `setOptions()` / `parse()` are unchanged.
  Rendering was diffed between 15.0.12 and 18.0.9 across headings, GFM tables,
  fenced code, line breaks, nested lists, links with inline HTML, strikethrough
  and task lists using this project's options (`gfm: true, breaks: true`) —
  output was byte-identical in every case.
- KaTeX: Copyright (c) 2013-2020 Khan Academy and other contributors. Vendored
  2026-08-06. Only the `woff2` fonts are bundled; `katex.min.css` lists `woff2`
  first in every `@font-face`, so browsers never request the `woff`/`ttf`
  fallbacks. The fonts live in `src/resources/fonts/` because the CSS resolves
  them relative to its own location. The 20 font files are licensed under the
  SIL OFL 1.1: each one's name table reads "Copyright (c) 2009-2010, Design
  Science, Inc. … Copyright (c) 2014-2018 Khan Academy …, with Reserved Font
  Name" its family (`KaTeX_AMS`, `KaTeX_Main` and so on), and states the OFL.
  The KaTeX repository, fonts included, is also distributed under its MIT
  license. They are unmodified; the OFL text is in
  [`LICENSE.OFL`](src/resources/fonts/LICENSE.OFL) and the copyright lines in
  `src/resources/fonts/LICENSE.fonts`.
- Noto: vendored 2026-08-09 as a compact offline desktop core. The monthly
  release contributes the Regular, Medium, SemiBold, and Bold hinted static
  TTFs for Noto Sans and Noto Sans Mono. These eight runtime files total
  4,908,576 bytes and cover Latin, Greek, Cyrillic, IPA, combining marks, and
  common scientific punctuation. They live only under
  `src/resources/fonts/desktop/noto/`, are registered privately by Qt at
  startup, and are never installed into the operating system. Other scripts
  and emoji use fonts installed by the user in the operating system. VisPy
  registers the `NotoSans` and `NotoSansMono` regular/bold faces because its
  text visual accepts one face rather than Qt-style multi-family fallback.
  Exact filenames and SHA-256 hashes are recorded in
  `src/resources/fonts/desktop/SHA256SUMS`; release provenance and source hashes
  are recorded in `src/resources/fonts/LICENSE.fonts`.

  The embedded web surfaces use 15 variable `woff2` subsets for Noto Sans and
  Noto Sans Mono, acquired from Google Fonts CSS with all remote URLs rewritten
  to local paths in `fonts.css`. This compact 757,252-byte web set is duplicated
  under `src/resources/fonts/` and `docs/fonts/`: the local web server uses the
  first copy, while `docs/list_of_commands.html` and `docs/quickstart.html` use
  the second so standalone documentation remains self-contained. Each location includes the OFL text in
  `LICENSE.Noto`; the two `fonts.css` files are identical and must be regenerated
  together. The 4.68 MiB desktop core is not duplicated under `docs/`.

  The translated documentation pages (`src/resources/languages/zh_CN/docs/`) add
  no font file to `docs/fonts/`. They draw Chinese in the application's own Noto
  Sans SC files under `src/resources/fonts/desktop/noto/NotoSansSC/`, which the
  language's `language.json` names; the `language.css` beside the pages, made
  from it by `src/resources/languages/Docs_Translation.py`, declares them for the
  browser.

  The KaTeX fonts are **not** duplicated into `docs/`, because the
  documentation pages do not use KaTeX.
- Noto Sans SC: Copyright 2014-2021 Adobe, with Reserved Font Name 'Source'.
  Vendored 2026-10-08 from Google Fonts' variable `NotoSansSC[wght].ttf`
  (version 2.004-H2). Unlike the other bundled files, these are modified: the
  project keeps its Regular and Bold instances, cut down to the characters of
  GB2312 plus Latin and punctuation, which takes 17.8 MB to 4,583,760 bytes
  for both. Qt registers them only while the windows show Simplified Chinese.
  The recipe and source hashes are in `src/resources/fonts/desktop/README.md`
  and `src/resources/fonts/LICENSE.fonts`.
- Lucide: Copyright (c) 2026 Lucide Icons and Contributors (ISC); the icons
  derived from Feather are also Copyright (c) 2013-present Cole Bemis (MIT), as
  the bundled `LICENSE` states. Vendored 2026-10-10 from the npm package
  `lucide-static@1.47.0`, whose tarball matched the sha512 npm lists for that
  version. `src/resources/icons/Update_Icons.py` copies the listed icons
  unchanged and refuses any SVG holding more than plain shapes; the `qss/`
  copies have a theme colour written in place of `currentColor`, and the web
  pages and the documentation pages (`docs/*.html`) inline the same markup. See
  `src/resources/icons/README.md`.
- UniProtKB/Swiss-Prot: the benchmark's two sequence sets, made on 2026-10-09
  from UniProt release 2026_03 (released 2 September 2026) by the UniProt
  Consortium. The download held the 1,094 reviewed entries that InterPro entry
  IPR001279 (Metallo-beta-lactamase) matches. The project kept one entry per
  distinct sequence of at most 1,022 residues and split the 952 into a main set
  of 860 and an injection set of 92; no record was edited. UniProt licenses
  its data under CC BY 4.0, which requires attribution. The query, the recipe,
  the citation UniProt asks for and the files' SHA-256 are in
  `src/resources/benchmark/README.md`.

The bodies of Mol*, Tabulator, marked, and KaTeX are upstream distribution
artifacts. Mol* and Tabulator are not byte-for-byte unmodified because this
project prepends attribution banners so their notices travel with the files if
copied out. Only `fonts.css`, the two Noto Sans SC files, the coloured icon
copies in `src/resources/icons/qss/` and the two benchmark
sequence files are project-generated rather than upstream artifacts:
`fonts.css` rewrites remote font URLs to local paths, the Noto Sans SC files
are cut down from Google Fonts' variable font, the icon copies have a colour
written in, and the sequence files are
selected from a UniProt download.

### Derived code

Some of the project's own source is ported from third-party code. Such a port
is distributed under this project's Apache-2.0 license, and the original's
notice below applies to it as well.

- **pyamg** (MIT): `_standard_aggregation` in `src/utilities/Spectral_Start.py`
  is a Numba port of `standard_aggregation` from pyamg 5.3.0
  (`pyamg/amg_core/smoothed_aggregation.h`), which groups the nodes for the
  multigrid preconditioner of the layout's spectral start. It is restructured
  but gives identical aggregates; `tests/test_spectral_start.py` freezes its
  output on a graph that pyamg 5.3.0 was checked against when porting. pyamg is
  not a dependency. The algorithm is from P. Vaněk, J. Mandel and M. Brezina,
  "Algebraic multigrid by smoothed aggregation for second and fourth order
  elliptic problems", *Computing* 56 (1996) 179–196,
  [doi:10.1007/BF02238511](https://doi.org/10.1007/BF02238511). pyamg's
  license:

  ```text
  The MIT License (MIT)

  Copyright (c) 2008-2015 PyAMG Developers

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
  ```

- **PaCMAP** (Apache-2.0): `src/Layout_Engine_PaCMAP.py` is a Numba port of the
  optimizer of the `pacmap` package, version 0.9.1
  ([YingfanWang/PaCMAP](https://github.com/YingfanWang/PaCMAP), Copyright 2020
  Yingfan Wang, Haiyang Huang, Cynthia Rudin, Yaron Shaposhnik): the three-term
  loss, the three-phase weight schedule, Adam with its parameters, and the start
  scaled by 1e-4. The port runs them on pairs that `src/utilities/PaCMAP_Pairs.py`
  builds from a network's own scores (the package builds them from a feature
  matrix). The gradient is summed per node from
  incidence lists rather than written to shared memory, so a layout is the same on
  any number of threads and equal to the package's in distribution, not in value;
  `tests/test_layout_engine_pacmap.py` holds the metrics the package gave on the
  same pairs and start. `pacmap` is not a dependency, and neither is the Faiss
  library it requires. The method is from Y. Wang, H. Huang, C. Rudin and
  Y. Shaposhnik, "Understanding How Dimension Reduction Tools Work: An Empirical
  Approach to Deciphering t-SNE, UMAP, TriMap, and PaCMAP for Data Visualization",
  *Journal of Machine Learning Research* 22(201), 1-73 (2021),
  [jmlr.org/papers/v22/20-1061.html](https://jmlr.org/papers/v22/20-1061.html).
  The Apache License 2.0, under which the package is distributed, is the license
  of this project too ([LICENSE](LICENSE)); the package's copyright line is the
  notice that applies to the port.

## 2. Remotely loaded assets

**None.** As of 2026-08-06 the user interface fetches no third-party assets at
runtime. marked, KaTeX and the two font families were previously loaded from
`cdn.jsdelivr.net`, `fonts.googleapis.com` and `fonts.gstatic.com` on every
launch — QtWebEngine's default profile is off-the-record with a memory-only HTTP
cache, so nothing persisted between runs. All four are now vendored (section 1),
which makes the UI render identically offline and stops disclosing user IP
addresses to Google on every page open.

They, and the other vendored web assets, are served locally as follows:

| Asset | Served by |
|---|---|
| `marked.umd.js` | the agent plugin's static route `/agent_resource/` (`src/web_ui/agent/agent_backend.py`) |
| Tabulator (`tabulator.min.css`, `tabulator.min.js`) | the Meta Data plugin's static route `/meta_resource/` (`src/web_ui/meta/meta_backend.py`, used by `meta.html`) |
| Mol* (`molstar.js`, `molstar.css`, `molstar-dark.css`) | the Fold View plugin's static route `/esmfold/` (`src/web_ui/esmfold/esmfold_backend.py`) |
| `fonts.css`, `*.woff2` | `Web_Server.py` static route `/fonts/` |
| KaTeX CSS/JS | `EMAPSSN_Tools.py`, via a `file://` baseUrl on `setHtml()` |
| Fonts in `docs/list_of_commands.html` and `docs/quickstart.html` | relative path, pages are opened from disk |

The Fold View's Mol* viewer contacts public servers only when the user asks it
to download a structure, density map or saved state. Since 2026-10-11 it no
longer lists Mol*'s public remote states, which Mol* otherwise fetches from
`webchem.ncbr.muni.cz` every time it loads (`layoutShowRemoteState: false` in
`src/web_ui/esmfold/esmfold_shell.js`).

Remaining network use is by design rather than asset loading: model weights are
downloaded from Hugging Face on first use and cached, the ESM C 6B embedding and
ESMFold 2 structure backends call remote inference APIs, the optional **Fetch from DB**
metadata enrichment (`src/utilities/Database_Metadata_Client.py`) queries public
**UniProt** REST APIs (`rest.uniprot.org` — UniProtKB ID Mapping and UniParc MD5
checksum lookup, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
by the UniProt Consortium) and, when enabled, **NCBI E-utilities**
(`eutils.ncbi.nlm.nih.gov` — Protein, Taxonomy, and GenPept XML, U.S. Government
Public Domain) without transmitting raw amino acid sequences or calling KEGG/BRENDA
APIs directly, and the agent calls
whichever LLM endpoint is configured (the Ollama, LM Studio and llama.cpp
options are fully local). Setting up the environment also downloads software:
the launchers install `uv` from `astral.sh` when it is not already present, setup
prefers `uv`'s managed CPython 3.13 first (falling back to a suitable interpreter
already on the system if that fails), and the
installer fetches Python packages from PyPI and the selected PyTorch build from
`download.pytorch.org` or AMD's `stable.repo.amd.com` index.

## 3. Python dependencies

Installed at runtime via `pip`/`uv`; **none of these packages are redistributed
by this project.** Earlier releases bundled an ESM wheel and a forked
Transformers wheel; both are now installed from PyPI, so section 1 no longer
lists any redistributed Python distribution. As of the PySide6 and
graspologic-native migrations there are **no strong-copyleft dependencies
remaining**; what is left is weak/file-level copyleft, which imposes
obligations only on those packages' own files. This set is compatible with the
project's Apache-2.0 license.

PySide6 is used under its **LGPL-3.0** option and is installed separately; Qt is
not included in this source repository. A normal `pip install` keeps the Qt
libraries separate and replaceable. Any future executable or installer that
redistributes Qt binaries needs a separate LGPL compliance review.

### Direct dependencies

| Package | License |
|---|---|
| PySide6 (Essentials + Addons) | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only — used under **LGPL-3.0** |
| shiboken6 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only — used under **LGPL-3.0** |
| graspologic-native | MIT (Copyright (c) Microsoft Corporation) |
| biopython | Biopython License (BSD-style) |
| esm 3.4.1.post1 | MIT (Chan Zuckerberg Biohub) — installed from PyPI, not redistributed |
| transformers 5.17.0 | Apache-2.0 (Hugging Face, upstream) — installed from PyPI, not redistributed |
| huggingface-hub, tokenizers (installed with Transformers; imported directly) | Apache-2.0 |
| torch 2.14.0 | BSD-3-Clause — one build selected at installation: CPU, CUDA 12.6, CUDA 13.2, or Intel XPU from `download.pytorch.org`; ROCm 10.1 for Windows or Linux from AMD's whl-next index; or Apple MPS from PyPI |
| AMD ROCm 10.1 runtime wheels (`rocm`, `rocm-sdk-core`, and the per-GPU `rocm-sdk-device-*` and `amd-torch-device-*` packages) | AMD's packaging code is MIT: every source file of the `rocm` 10.1.0 meta-package carries `SPDX-License-Identifier: MIT` (Copyright Advanced Micro Devices, Inc.), although its package metadata declares no license. The runtime binaries in the other wheels remain under the terms AMD ships inside them and were not reviewed here. Downloaded dynamically from AMD's official index only when a supported AMD GPU is detected on Windows 11 25H2 build 26200 or newer, on Ubuntu 22.04, 24.04, 25.10, or 26.04 (or Ubuntu-derived distributions recognized via `ID_LIKE=ubuntu` and `UBUNTU_CODENAME`), or for Instinct `gfx942`/`gfx950` GPUs on RHEL 8.10, 9.4, 9.6, 9.8, 10.0, or 10.2, Oracle Linux 8 (`gfx942` only), 9, or 10, Rocky Linux 9 (`gfx942` only), Debian 12 or 13, or SLES 15.7 or 16.0 |
| mcp 2.2.0 (official Model Context Protocol Python SDK) | MIT |
| pydantic (installed with mcp; imported directly by the MCP server) | MIT |
| sentencepiece 0.2.2 | Apache-2.0 |
| protobuf 7.36.2 (required by Transformers to convert sentencepiece tokenizers) | BSD-3-Clause |
| numpy, scipy, pandas, scikit-learn, threadpoolctl | BSD-3-Clause |
| networkx, vispy, httpx, h5py, markdown, psutil | BSD-3-Clause |
| numba | BSD-2-Clause |
| umap-learn | BSD-3-Clause |
| matplotlib | Matplotlib License (PSF-based, BSD-compatible) |
| logomaker, markov-clustering, openpyxl, jsonschema | MIT |
| xlrd 2.0.2 | BSD-3-Clause for the main work (Stephen John Machin, Lingfo Pty Ltd); a BSD-4-Clause-style notice, with advertising and acknowledgment clauses, for earlier work by David Giffin |
| tqdm | MPL-2.0 AND MIT |

The numpy wheel declares `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` for
its bundled components. The numpy and scipy wheels also ship OpenBLAS with a
statically linked GCC runtime under `GPL-3.0-or-later WITH GCC-exception-3.1`;
the runtime library exception means that component imposes no copyleft
obligation.

### Accelerator runtime libraries

Accelerator builds of torch bring vendor runtime libraries that remain under their
vendors' terms. They are downloaded only for the backend selected at installation
and are not redistributed by this project.

- **CUDA 12.6 / 13.2:** NVIDIA CUDA and cuDNN libraries (cuBLAS, cuDNN, cuFFT,
  cuRAND, cuSOLVER, cuSPARSE, NVRTC, and others). On Windows they ship inside the
  torch wheel's `torch/lib`; on Linux they arrive as separate `nvidia-*` wheels.
  They are proprietary and governed by NVIDIA's license agreements for those
  components.
- **Intel XPU:** Intel oneAPI runtime wheels, for example the SYCL and compiler
  runtimes, oneMKL, and TBB, mostly under Intel's proprietary terms such as the
  Intel Simplified Software License and the Intel End User License Agreement for
  Developer Tools.
- **ROCm 10.1:** the AMD runtime wheel components listed in the table above.

### Notable transitive dependencies with copyleft terms

These impose obligations only on their own files, not on this project's code.
They are listed for completeness.

| Package | License | Pulled in by |
|---|---|---|
| certifi | MPL-2.0 | requests, httpx, httpcore, jedi |
| biotraj | LGPL-2.1-or-later | biotite (an ESM runtime dependency) |
| pywin32 (its `adodbapi` module; the package itself is PSF-licensed) | LGPL-2.1 | mcp, psutil (Windows only) |
| setuptools (its vendored `autocommand`; the package itself is MIT) | LGPL-3.0 | torch, ipython, pillow, psutil |
| botocore (its bundled CA root certificates; the package itself is Apache-2.0) | MPL-2.0 | boto3 (an ESM runtime dependency) |

All remaining transitive dependencies (safetensors, regex, filelock, sympy,
pillow, requests, joblib, pynndescent, fonttools, llvmlite, and
others) are under permissive licenses: MIT, MIT-0, MIT-CMU, BSD, ISC,
Apache-2.0 (including Apache-2.0 WITH LLVM-exception), or PSF/CNRI-Python.

`esm` is installed with `--no-deps`, so its runtime dependencies are the ones this
project declares in `src/esm_runtime_requirements.txt`, all permissive: biotite,
RDKit, ipython, and ipywidgets (BSD-3-Clause); msgpack-numpy and zstd (BSD);
boto3, pygtrie, tenacity, huggingface-hub, safetensors, and accelerate
(Apache-2.0); pydssp, py3dmol, dna-features-viewer, einops, cloudpathlib, brotli,
and attrs (MIT); plus biopython, scikit-learn, pandas, and httpx, listed above.
Every package named in `src/esm_runtime_requirements.txt` and
`src/requirements.txt` is pinned to an exact version, so these licenses hold for
the versions a release installs; their own dependencies are not locked.
The ESMFold2-only NVIDIA `cuequivariance` kernel packages that `esm` declares for
Linux x86_64 are deliberately not installed.

## 4. External programs invoked as subprocesses

These are **not** bundled or redistributed. They are located on the user's system
(NCBI BLAST+ can also be downloaded from NCBI when the user asks, as described
below) and executed as separate processes, exchanging data through files and
standard streams. They are independent works and do not form a combined work with
this program.

| Program | License | Used by |
|---|---|---|
| NCBI BLAST+ (`makeblastdb`, `blastp`) | Public domain (US Government work) | `src/tools/Align_Substitution_Matrix.py`, `src/utilities/Database_Metadata_Client.py` (opt-in local BLASTp rescue) |
| nghttp2 (`nghttp2.dll`, Windows only, from NCBI's BLAST+ archive) | MIT | installed beside `blastp.exe` with BLAST+, which imports it |
| uv (Astral) | MIT OR Apache-2.0 | the launchers and `src/Install_Dependencies.py`, which create the managed environment and install packages; the launchers install `uv` from `astral.sh` when it is missing |

Users may install BLAST+ themselves and set the BLASTP Directory to it, or leave the
BLASTP Directory blank to use one the program finds on the `PATH` or in a standard
install folder. This program downloads BLAST+ **only when the user clicks the Download
button** beside the BLASTP Directory in the Tools window, and then only BLAST+ 2.17.0,
from NCBI (`https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/2.17.0/`). It checks
the archive and each installed file against the SHA-256 checksums pinned in
`src/resources/blast/blast_pin.json`, and installs only `blastp` and `makeblastdb`
(and `nghttp2.dll` on Windows) into the folder the user chose. This project does not
host or redistribute BLAST+, and no run or tool downloads it on its own.

NCBI's PUBLIC DOMAIN NOTICE, in the `LICENSE` file of the BLAST+ archive, reads in
part: "This software/database is a "United States Government Work" under the terms of
the United States Copyright Act. […] The National Library of Medicine and the U.S.
Government have not placed any restriction on its use or reproduction." The notice
also disclaims any warranty and asks that the author be cited in any work or product
based on the material. Users remain bound by that notice.

`nghttp2.dll` is the nghttp2 HTTP/2 library, which NCBI ships in its Windows archive
and `blastp.exe` imports. nghttp2 is licensed under the MIT License
(<https://github.com/nghttp2/nghttp2/blob/master/COPYING>). The download installs the
file as NCBI built it and does not modify it.

BLAST+ reports usage statistics to NCBI unless told not to. Every BLAST+ process this
program starts, for a downloaded or an installed BLAST+, gets `BLAST_USAGE_REPORT=false`
in its environment to turn that reporting off; BLAST+'s own `DO_NOT_TRACK` and
`NCBI_USAGE_REPORT_ENABLED` settings, when a user has set them, take precedence.

DIAMOND (GPL-3.0) is likewise only an external program whose tabular output
`Parse_BLAST_Output.py` reads; this project does not run, bundle or link it.

Hardware detection in `src/Detect_GPU.py` also queries tools that are already
present on the user's system when available: `nvidia-smi`,
`rocm_agent_enumerator`/`rocminfo`, `lspci`, `system_profiler`, and PowerShell
CIM queries. They are neither bundled nor required.

MAFFT, MUSCLE, Clustal Omega, T-Coffee, and SSEARCH/FASTA36 are mentioned in the
documentation as optional external tools whose output a user may prepare
independently, or as points of comparison. This project does not invoke, bundle,
or depend on them, and `src/tools/Embedding_MSA.py` and
`src/tools/Embedding_SSEARCH.py` implement their own embedding-based algorithms.
No license obligation arises from these mentions.

## 5. Model weights and non-open components

Model weights are **not** redistributed by this project. They are downloaded at
runtime from Hugging Face or accessed through remote APIs and remain governed by
their publishers' terms. For models with explicit usage restrictions, the
application may require a local acknowledgement before accessing model files;
that acknowledgement is not a sublicense or a substitute for reading the terms.

| Model family | Source | License |
|---|---|---|
| ESM-2 (8M, 35M, 150M, 650M) | `facebook/esm2_t6_8M_UR50D`, `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D` | MIT |
| ESM C 300M | `biohub/ESMC-300M` | MIT (the card also lists `other`, linked to Biohub's `THIRD_PARTY_NOTICE.md`) |
| ESM C 600M | `biohub/ESMC-600M` | MIT (the card also lists `other`, linked to Biohub's `THIRD_PARTY_NOTICE.md`) |
| ESM3-open 1.4B | `biohub/esm3-sm-open-v1` | MIT |
| ESM C 6B (remote API; `esmc-6b-2024-12`) | `https://biohub.ai` | Governed by the API provider's terms of use |
| ESMFold 2 (remote API; currently `esmfold2-2026-05`) | `https://biohub.ai` | Governed by the API provider's terms of use |
| ProtBERT | [`Rostlab/prot_bert`](https://huggingface.co/Rostlab/prot_bert) | Academic Free License 3.0 (AFL-3.0). The Hugging Face repository has no license tag, but the official [`ProtTrans`](https://github.com/agemagician/ProtTrans#license) project explicitly states that its pretrained models are released under AFL-3.0. ProtTrans source code is separately MIT-licensed. |
| ProtT5-XL-U50 | [`Rostlab/prot_t5_xl_uniref50`](https://huggingface.co/Rostlab/prot_t5_xl_uniref50) | Academic Free License 3.0 (AFL-3.0), as for ProtBERT: the Hugging Face repository has no license tag, and the official [`ProtTrans`](https://github.com/agemagician/ProtTrans#license) project releases its pretrained models under AFL-3.0. |
| ProstT5 | [`Rostlab/ProstT5`](https://huggingface.co/Rostlab/ProstT5) | MIT (declared by the model repository) |
| Ankh Base, Ankh Large | [`ElnaggarLab/ankh-base`](https://huggingface.co/ElnaggarLab/ankh-base), [`ankh-large`](https://huggingface.co/ElnaggarLab/ankh-large) | CC-BY-NC-SA-4.0 — non-commercial, attribution, and ShareAlike terms; explicit application acknowledgement required before access |
| Ankh3 Large, Ankh3 XL (`[NLU]` / `[S2S]`) | [`ElnaggarLab/ankh3-large`](https://huggingface.co/ElnaggarLab/ankh3-large), [`ankh3-xl`](https://huggingface.co/ElnaggarLab/ankh3-xl) | CC-BY-NC-SA-4.0 — non-commercial, attribution, and ShareAlike terms; explicit application acknowledgement required before access |

> **Note on the `esm` package licensing history.** EvolutionaryScale's PyPI
> releases through 3.2.3 carry the bespoke Cambrian license. The upstream MIT
> relicense landed on 2026-05-27 at commit
> `c94ed8d763bbd7088b296949e5b401e8ea12073a`, after those releases. Releases
> through v0.2.0 therefore bundled an unmodified wheel built from that exact
> MIT-licensed commit rather than relabeling a Cambrian-licensed PyPI artifact.
> Since v0.3.0 the project installs the MIT-licensed PyPI release `esm`
> 3.4.1.post1 (Copyright 2026 Chan Zuckerberg Biohub, Inc.) with `--no-deps` and
> redistributes no `esm` code.
>
> Note that **model weights are acquired separately from Hugging Face** and are
> governed by the terms declared on their model cards at download time, which
> are currently MIT (see the table above). The non-commercial restriction that
> historically applied to ESM3-open and ESM C 600M attached to the *weights*,
> never to the code.
>
> Independently of licensing, `esm` is kept at arm's length architecturally:
> every `esm` import is lazy (inside a function or a `try`/`except`), the
> protein-language-model plugins are discovered by static AST parsing without
> importing model dependencies, and the `esmfold` structure-prediction path runs
> in a **separate process** (`src/resources/esmfold/esmfold_worker.py`). Model
> weights remain external and are never redistributed.

## 6. Artwork

The project author confirmed on 2026-08-09 that the logos and icons in
`src/bin/logos/` and screenshots in `docs/assets/` are original or otherwise
authorized.

## 7. Optional `opt_vr` submodule

`opt_vr` is a Git submodule that points at the separate
[EMAP-SSN-VR](https://github.com/Xuebin-Feng/EMAP-SSN-VR) repository, which
carries its own Apache-2.0 `LICENSE`. Its contents are not part of this
repository's source archives, and this inventory does not cover them. That
repository tracks no binaries. Its VR client, built with Godot Engine (MIT)
and licensed Apache-2.0, is a release asset that `install_vr.bat` or the VR
viewer downloads; each release carries the client's complete source. Its
`THIRD_PARTY_NOTICES.md`, which also ships inside every client release,
inventories Godot and the components compiled into it, all under permissive
licences apart from Mozilla's CA certificate bundle (MPL-2.0).

---

## Maintenance

Re-run this review whenever a dependency is added, a bundled asset is refreshed,
or a new model backend is introduced. When refreshing a bundled asset, copy the
upstream `LICENSE` file alongside it, record the version above, and re-apply the
attribution banner where the project uses one (Mol* and Tabulator). For Mol*,
re-verify the recorded SHA-256 values (the bundle and both style sheets) with
the banner removed, and remake
`NOTICES.molstar-bundle` from the new bundle's source map and Mol*'s
`package-lock.json` as its header describes. (The lock file is not in the npm
package. Without it, compare each bundled package's text in the new source map
with the old one's, and for a package whose text changed take the published
version whose tarball holds exactly the new text, as for 5.13.1.) The Fold View
page and its Mol* tests are part of the same refresh: `tests/molstar_api_probe.py`
with `tests/test_molstar_api_surface.py` (the surface the page uses),
`tests/test_esmfold_saved_sessions.py` (sessions saved by the earlier Mol*) and
the MolViewSpec property names of `tests/test_esmfold_layers.py`. When a ported function changes or
another is ported, update "Derived code". Regenerate both
`fonts.css` copies together. When `ESM_VERSION` changes, re-derive
`src/esm_runtime_requirements.txt` from the new release's metadata. Whenever a
pin in either requirements file moves, re-check that package's license here.
When a model mapping changes, re-check the license declared on
the new model card. When the benchmark's sequence sets are remade, follow the
recipe in `src/resources/benchmark/README.md`, and record the new UniProt
release there and above.
