# Third-Party Notices

BitLock (`Apache-2.0`) links only permissive open-source dependencies, pre-vendored offline in `engine/vendor/` (`engine/.cargo/config.toml`). Direct Rust crate dependencies resolved in `engine/Cargo.toml` / `engine/Cargo.lock`:

| Crate | Version | License |
| :--- | :--- | :--- |
| `bytemuck` | `1.25.2` | `Zlib OR Apache-2.0 OR MIT` |
| `libc` | `0.2.191` | `MIT OR Apache-2.0` |
| `libloading` | `0.8.9` | `ISC` |
| `minijinja` | `3.1.0` | `Apache-2.0` |
| `minijinja-contrib` | `3.1.0` | `Apache-2.0` |
| `rayon` | `1.12.0` | `MIT OR Apache-2.0` |
| `serde` | `1.0.229` | `MIT OR Apache-2.0` |
| `serde_json` | `1.0.154` | `MIT OR Apache-2.0` |
| `sha2` | `0.10.9` | `MIT OR Apache-2.0` |
| `tokenizers` | `1.0.0` | `Apache-2.0` |

Optional Python integrations and benchmark scripts interface with PyTorch (`BSD-3-Clause`), HuggingFace `transformers` (`Apache-2.0`), and `safetensors` (`Apache-2.0`).
