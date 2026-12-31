# AGENTS.md: github.com/bajor/unpolar-models-metrics

## Rex Linux offload (`ADR-0100`)

Scripts and benchmark analysis in this repository are Linux-testable. When
working from macOS (`floor-mac`), offload Python/Rust/Linux workloads to
`linux-opt-host` over Rex (`$UNPOLAR_LINUX_HOST`) via `tools/rex-offload` or
`make offload-cmd CMD="..."`, keeping `floor-mac` free for Apple-native builds
and physical Apple device measurements. Never install or run local Rust tools
on `floor-mac`; before local Mac runs, run `make mac-preflight`
(`tools/rex-offload --mac-preflight`) to enforce zero local Rust and auto-prune
`> 12h` stale artifacts/caches when free disk space is `< 15 GiB` (fail-closed
`< 5 GiB`).

<!-- entire-agent:begin -->
Read .entire/agent-guide.md for this repository's workflow, source inspection, and verification guidance.
@.entire/agent-guide.md
<!-- entire-agent:end -->
