"""Build the two WebAssembly modules of the online pages from their Rust sources and put them where the pages load them.

    python online/build_wasm.py            # build both, write the outputs
    python online/build_wasm.py --check    # build both and compare with what is in the repository (changes nothing)

  online/grt_calib_psi_wasm/  ->  the module is written INTO online/grt_calib/psi.js (the lines WASM_SHA256 and WASM_B64)
  online/sft_fit_wasm/        ->  online/sft_fit_wasm/sft_fit.wasm and sft_fit.wasm.sha256

Needs the Rust toolchain with two targets:  rustup target add wasm32-unknown-unknown wasm32-wasip1
The Psi module has no dependency beyond libm and is built for wasm32-unknown-unknown (it imports nothing). The fit
module is built for wasm32-wasip1: the sampler library (nuts-rs) uses a clock, which on wasm32-unknown-unknown would
pull in a JavaScript binding generator; as a WASI module it needs four small functions that sft_fit.js supplies.
The versions are pinned by the two Cargo.lock files. Whether another machine reproduces the same bytes depends on its
Rust version: --check tells.
"""
import base64
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PSI_JS = os.path.join(HERE, "grt_calib", "psi.js")
JOBS = [("grt_calib_psi_wasm", "wasm32-unknown-unknown", "grt_psi.wasm"), ("sft_fit_wasm", "wasm32-wasip1", "sft_fit.wasm")]


def build(crate, target, name):
    d = os.path.join(HERE, crate)
    subprocess.run(["cargo", "build", "--release", "--locked", "--target", target], cwd=d, check=True, capture_output=True)
    with open(os.path.join(d, "target", target, "release", name), "rb") as f:
        return f.read()


def psi_js_with(wasm):
    src = open(PSI_JS, encoding="utf-8").read()
    sha, b64 = hashlib.sha256(wasm).hexdigest(), base64.b64encode(wasm).decode()
    out, n1 = re.subn(r'const WASM_SHA256 = "[^"]*";', f'const WASM_SHA256 = "{sha}";', src)
    out, n2 = re.subn(r'const WASM_B64 = "[^"]*";', f'const WASM_B64 = "{b64}";', out)
    if (n1, n2) != (1, 1):
        raise SystemExit("online/grt_calib/psi.js: the lines WASM_SHA256 / WASM_B64 were not found exactly once")
    return out


if __name__ == "__main__":
    check, bad = "--check" in sys.argv, 0
    rustc = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()
    psi, fit = (build(*j) for j in JOBS)
    new_js = psi_js_with(psi)
    fit_path = os.path.join(HERE, "sft_fit_wasm", "sft_fit.wasm")
    fit_sha = hashlib.sha256(fit).hexdigest() + "  sft_fit.wasm\n"
    if check:
        same_js = new_js == open(PSI_JS, encoding="utf-8").read()
        same_fit = os.path.exists(fit_path) and open(fit_path, "rb").read() == fit
        print(f"{rustc}\npsi.js carries the module this source builds: {same_js}\nsft_fit.wasm is what this source builds: {same_fit}")
        bad = not (same_js and same_fit)
    else:
        with open(PSI_JS, "w", encoding="utf-8") as f:
            f.write(new_js)
        with open(fit_path, "wb") as f:
            f.write(fit)
        with open(fit_path + ".sha256", "w", encoding="utf-8") as f:
            f.write(fit_sha)
        print(f"{rustc}\ngrt_psi.wasm {len(psi)} bytes, sha256 {hashlib.sha256(psi).hexdigest()} -> online/grt_calib/psi.js"
              f"\nsft_fit.wasm {len(fit)} bytes, sha256 {fit_sha.split()[0]} -> online/sft_fit_wasm/sft_fit.wasm")
    sys.exit(1 if bad else 0)
