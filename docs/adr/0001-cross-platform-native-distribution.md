---
status: accepted
---

# Cross-Platform Native Distribution Matrix and Unsigned Release Policy

Forma publishes prebuilt native binaries via a single unified GitHub Releases workflow covering Linux `musl` (`x86_64`, `aarch64`), macOS Apple Silicon (`aarch64-apple-darwin` only), and Windows x64 (`x86_64-pc-windows-msvc` with static CRT `-C target-feature=+crt-static`), accompanied by `SHA256SUMS.txt` and no commercial code signing in this phase. Desktop releases bundle `forma` and `forma-mcp` together (`forma-macos-arm64.tar.gz`, `forma-windows-x86_64.zip`), Linux preserves existing `forma-linux-{arch}-musl.tar.gz` filenames and adds separate `forma-mcp-linux-{arch}-musl.tar.gz` archives, standalone binary `Optional Addons` (`forma-print`, `forma-server`, `forma-cfd`, `forma-fea`) ship as separate per-addon archives (while internal library crate `forma-cae` produces no standalone archive), and the Offline Sandbox Kit (`forma-sandbox-linux-*.zip`) remains Linux-only.

## Considered Options

- **Intel macOS (`x86_64-apple-darwin`)**: Rejected to avoid maintaining a second macOS native target and shrinking Intel runner support; Intel Mac users can use the `forma-3d` WASM distribution or build from source with Cargo.
- **Windows on ARM (`aarch64-pc-windows-msvc`)**: Deferred until there is concrete demand.
- **Commercial signing (Apple Developer ID notarization / Windows Authenticode)**: Deferred because no signing certificates are provisioned; macOS relies on the Apple linker's ad-hoc signature and Windows ships unsigned, mitigated by `SHA256SUMS.txt` and CLI download instructions (`curl` / `Invoke-WebRequest`) that avoid browser quarantine flags.
- **Third-party package managers (Homebrew, Winget, Scoop) and npm `optionalDependencies` native wrappers**: Deferred to keep release infrastructure self-contained in this repository first.
- **Hosted remote installer scripts (`install.sh` / `install.ps1`)**: Rejected for now to avoid maintaining and testing an extra cross-shell installer surface; docs instead provide transparent `curl`/`tar` and PowerShell `Invoke-WebRequest`/`Expand-Archive` commands plus `SHA256SUMS.txt` verification.
- **Source-only compilation for physics `Optional Addons` (`forma-cfd`, `forma-fea`)**: Rejected once both addons reached v1/v2 maturity because requiring a local Rust toolchain blocks zero-install AI agent hosts and diverges from the prebuilt distribution contract already established for `forma-print` and `forma-server`.
- **Dynamic MSVC CRT on Windows**: Rejected because requiring users to install the Visual C++ Redistributable conflicts with Forma's zero-dependency single-binary design.

## Consequences

- Downstream download commands and release automation rely on the chosen archive names (`forma-macos-arm64.tar.gz`, `forma-windows-x86_64.zip`, `forma-mcp-linux-{arch}-musl.tar.gz`, and per-addon archives for `forma-print`, `forma-server`, `forma-cfd`, and `forma-fea`) as a stable contract, all covered by `SHA256SUMS.txt`.
- Browser-downloaded macOS and Windows binaries may trigger Gatekeeper or SmartScreen prompts; installation docs must lead with CLI download commands and explain how to verify checksums and clear OS prompts.
- PR and `main` CI enforce `cargo test` (including `forma-cae`, `forma-cfd`, and `forma-fea`) and `npm test` across Linux, macOS Apple Silicon, and Windows x64, while `cargo clippy`, WASM rebuilds (`wasm-opt`), and local path checks run once on Linux.
