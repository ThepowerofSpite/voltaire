# Verifying a Voltaire candidate

## Source and CPU checks

Build from the exact version being shipped. Keep a clean, independent Git
history for the distributable engine. A private development repository can
contain other branches, files and earlier commits outside this distribution.
Changing its visibility would expose more than the selected release.

The root `.gitattributes` is an explicit list of release paths. New files
default to exclusion. For each new source or build input needed by the
release, review the file, list it and its parent directories, then verify the
archive includes it. Check upstream rights for any new model data or fixtures.

```sh
git diff --check
git archive --format=tar.gz --prefix=voltaire/ -o ../voltaire-source.tar.gz HEAD
tar -tzf ../voltaire-source.tar.gz
sha256sum ../voltaire-source.tar.gz
```

Confirm that the archive contains `LICENSE`, `CUDA-EXCEPTION.md`,
`THIRD_PARTY.md`, the original ggml and LookAtMyQuant notices, the complete
engine sources, the inference API, tokenizer adapters and build scripts.
Check the extracted contents for local paths, credentials and unrelated
software. Review the derived priority tables and synthetic fixtures.
Keep downloaded assets, logs, private configuration and separate applications
out of the archive.

Run from the extracted directory with the Python environment described in the README.

- `bash scripts/test-cpu.sh --core` needs no model or tokenizer. It exercises both C++ allocators, Python admission and rollback, picture storage, fake engines, cancellation, HTTP streaming and comparison helpers. The Forgejo workflow runs this command on pull requests or manual dispatch.
- `bash scripts/test-cpu.sh` adds the four launcher configurations, real adapters with mock generation, synthetic vision and loopback benchmarks. Install all three asset sets first. A local `tokenizer.json` and checksum-matched `muse_template.jinja` can be passed together to `python scripts/assets.py muse --from-dir DIR` for a weight-free run.
- The tests include standalone processes with their own exit codes. Use the shell entry point to run them all. Fake engine rates test the client timing code only.

Build all four native targets. Check both startup failures and the actual `/health` response after model load. The Qwen capabilities line follows runtime construction. The Mistral binary needs its prepared VFT files and codebooks. Muse requires matching ggml headers and an audit with no hardware `.ZD` instructions. Check `ldd` for missing libraries on the destination machine.

## Offering source to users

Section 13 of the [GNU AGPL version 3](../LICENSE) applies when users interact
remotely with a modified version. Provide a prominent **Download source**
link for all such users, including API users. A practical approach is to put
the link beside the API endpoint in the user documentation and return it in
an HTTP `Link` response header at the gateway. Use a server that allows those
users to download the source at no charge.

The link should resolve to the exact deployed version, including local
modifications, build and installation scripts and any other required
Corresponding Source. If you added a required file, update the release
manifest before creating the archive. Verify the download as an ordinary
user. Do not expose a working directory or depend on access to a private
development repository.

The [additional permission](../CUDA-EXCEPTION.md) is limited to the named
NVIDIA components. A separate application can talk to the engine through
its HTTP interface. Copying engine code into another application or linking
them together warrants a separate review of the combined work.

## GPU acceptance

Use an idle, dedicated V100 pair. Record exact binaries and SHA-256 hashes, toolkit and driver, model digests, kernel settings, GPU clocks and topology, CPU threads and RAM limits. Log input length, output length, sampling settings, lane count, cache state, time to first token, per-lane and aggregate rates and peak memory.

1. Run a cold streaming chat and a warm repeat for each build. Compare generated token IDs and finish reasons against a trusted baseline.
2. Start the next prefill while another lane is decoding. Exercise simultaneous lanes, cancellation before and after admission, peak allocation, reclamation and the next short request. Repeat cold and warm. Check that the process ID is stable.
3. Run long prefills, retrieval probes at several depths and sustained decode before making any long-context performance claims. The 1,048,576-position test in `serve/deploy/check_vmm.py` reserves capacity and cancels after one token. It establishes no retrieval score.
4. Check pressure limits with Muse at 131072, 262144 and 1048576. At one remaining GPU block, a two-block turn should be rejected in the two smaller modes. In the largest mode one idle lane may spill to the host. Compare IDs before and after restoring the reservation.
5. Separate greedy from sampled comparisons. A previous sampled staggered run differed from its warm solo replay at seed 443. Repeat from matching cache states and record the first differing token. A cold-versus-warm difference alone cannot establish a build regression.

### Qwen and Mistral

Export a candidate configuration from the repository root. Reference and candidate profiles should select the same weights, adapter, draft and sampling settings. Use a known-good engine build to create the reference. The check reads the profile files by family and writes test artifacts in the working directory.

```sh
python voltaire.py qwen --weights "$Q" --export-profile profiles/candidate
python voltaire.py mistral --weights "$M" --export-profile profiles/candidate
python serve/deploy/check_vmm.py profiles/reference profiles/candidate qwen reference
python serve/deploy/check_vmm.py profiles/reference profiles/candidate qwen candidate
python serve/deploy/check_vmm.py profiles/reference profiles/candidate mistral reference
python serve/deploy/check_vmm.py profiles/reference profiles/candidate mistral candidate >mistral.log 2>&1
python models/mistral5/check_experts.py mistral.log
```

Manual switching is an optional local control in `serve/server.py`. It accepts only server-defined profiles. After a load failure it tries to restore the previous layout. If both workers fail, `/health` and chat return 503. Correct the files and retry the profile or restart the service. Keep configuration files operator-owned.

### Muse

Prepare a JSON array of four token ID arrays using the installed Muse adapter and synthetic prompts. Use more than 1,000 IDs each and at least 8,193 in the first prompt. Keep identical prompts and windows in both runs. Output files must be new. Avoid sensitive text because token IDs can reconstruct it.

```sh
python tools/muse_ab.py run build/muse "$U/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf" \
  "$U/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" prompts.json candidate.jsonl \
  --elastic --window 131072 --rounds 30
python tools/muse_ab.py compare baseline.jsonl candidate.jsonl
```

### Optional Qwen vision

The synthetic test exercises image reservation, cancellation, wraparound, private files and overlapping HTTP requests. Real vision needs a compatible Qwen vision bundle, a separate worker Python with a compatible PyTorch build, NumPy and Pillow, and LookAtMyQuant at the commit in [THIRD_PARTY.md](../THIRD_PARTY.md) under `vendor/lamq`. Real image accuracy and available VRAM still need to be checked on the target cards.

Export the Qwen profile, then add a top-level `vision` object containing `bundle`, `python`, `pictures`, `mode` and `slots`. Use absolute paths and a unique file inside a private directory. Each slot adds 2,048 rows and 16 MiB. Start with `python serve/server.py --profiles profiles/candidate/qwen.json --fit-answers` in a clean environment. Send only inline base64 image data. A second image request receives 429 while the first is outstanding. The embedding file can contain image data after shutdown. Store it in a private temporary directory and remove it when the engine and worker have stopped.
