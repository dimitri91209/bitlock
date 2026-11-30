# Third-Party Notices

BitLock (`Apache-2.0`) links only permissive open-source dependencies. Direct Rust crate dependencies resolved in `engine/Cargo.toml` / `engine/Cargo.lock`:

| Crate | Version | License |
| :--- | :--- | :--- |
| `bytemuck` | `1.25.2` | `Zlib OR Apache-2.0 OR MIT` |
| `libc` | `0.2.191` | `MIT OR Apache-2.0` |
| `libloading` | `0.8.9` | `ISC` |
| `pollster` | `0.4.0` | `Apache-2.0/MIT` |
| `rayon` | `1.12.0` | `MIT OR Apache-2.0` |
| `serde` | `1.0.229` | `MIT OR Apache-2.0` |
| `serde_json` | `1.0.154` | `MIT OR Apache-2.0` |
| `sha2` | `0.10.9` | `MIT OR Apache-2.0` |
| `wgpu` | `24.0.5` | `MIT OR Apache-2.0` |

Python runtime integrations optionally interface with PyTorch (`BSD-3-Clause`), HuggingFace `transformers` (`Apache-2.0`), `safetensors` (`Apache-2.0`), and `vLLM` (`Apache-2.0`).
