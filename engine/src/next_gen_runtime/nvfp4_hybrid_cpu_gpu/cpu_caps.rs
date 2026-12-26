// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic runtime CPU Instruction-Set Architecture (ISA) capability detection and thread-count
//! resolution for the hybrid NVFP4 CPU+GPU runtime (`nvfp4_hybrid_cpu_gpu::cpu_caps`).
//!
//! Design goals (`Core Rules 2 & 4`):
//! - Uses Rust standard library `std::arch::is_x86_feature_detected!` on `x86_64` (which verifies
//!   `CPUID` + `OSXSAVE` + `XCR0` state saving internally) and `std::arch::is_aarch64_feature_detected!`
//!   on `aarch64` with a universal `Scalar` baseline so every OS and CPU architecture compiles and
//!   executes safely using `std` only.
//! - Resolves default worker parallelism portably via `std::thread::available_parallelism()` with
//!   zero Linux-only `/sys` reads or affinity syscalls.
//! - Honors `BITLOCK_FORCE_ISA` (`"scalar"`, `"avx2"`, `"neon"`), `STRATA_FORCE_AVX2` (non-zero masks
//!   `AVX-512`), and `STRATA_NVFP4_THREADS` (`>= 1` overrides default thread count).
//!
//! Used by: `nvfp4_cpu_kernels`, `cpu_thread_pool`, `hybrid_moe_scheduler`, and parity tests.
//! Calls: `std::arch::is_x86_feature_detected!`, `std::arch::is_aarch64_feature_detected!`,
//! `std::thread::available_parallelism`, `std::env::var`.

/// Runtime-selected CPU execution tier for pure-integer NVFP4 dot and tile kernels.
///
/// Used by: `Nvfp4CpuCaps`, `nvfp4_cpu_kernels`, and runtime diagnostic logs.
/// Calls: None.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Nvfp4CpuIsa {
    /// Portable pure-integer scalar baseline available on every CPU and OS.
    Scalar,
    /// `aarch64` `NEON` integer SIMD baseline (optionally paired with `dotprod`).
    Neon,
    /// `x86_64` 256-bit `AVX2` integer SIMD (`maddubs` + `madd` widening dot products).
    Avx2,
    /// `x86_64` 512-bit `AVX-512F/BW/VL/DQ + VNNI + VBMI` (`VPDPBUSD` unsigned-x-signed dots).
    Avx512Vnni,
}

impl Nvfp4CpuIsa {
    /// Stable human-readable label for diagnostics and test receipts.
    ///
    /// Used by: parity tests and runtime startup summaries.
    /// Calls: None.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::Avx2 => "avx2",
            Self::Avx512Vnni => "avx512_vnni",
        }
    }

    /// Return `true` when this tier dispatches SIMD instructions rather than the scalar loop.
    ///
    /// Used by: dispatch diagnostics and fallback tests.
    /// Calls: None.
    #[inline]
    pub const fn is_simd(self) -> bool {
        !matches!(self, Self::Scalar)
    }
}

/// Optional deterministic ISA downgrade parsed from `BITLOCK_FORCE_ISA` / `STRATA_FORCE_AVX2`.
///
/// Used by: `Nvfp4CpuCaps::detect` and pure unit tests via `Nvfp4CpuCaps::from_raw_flags`.
/// Calls: None.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsaOverride {
    /// No environment override; select the widest verified tier on the active CPU.
    None,
    /// Force the portable scalar baseline (`BITLOCK_FORCE_ISA=scalar`).
    ForceScalar,
    /// Disable `AVX-512` extensions while preserving `AVX2` (`BITLOCK_FORCE_ISA=avx2` or `STRATA_FORCE_AVX2=1`).
    ForceMaxAvx2,
    /// Force `aarch64` `NEON` (masking optional `dotprod` if desired or keeping `NEON` only).
    ForceNeon,
}

impl IsaOverride {
    /// Parse an explicit override string cleanly without mutating process environment state.
    ///
    /// Used by: `Nvfp4CpuCaps::detect` and unit tests.
    /// Calls: `str::trim`, `str::to_ascii_lowercase`.
    pub fn parse(force_isa: Option<&str>, force_avx2_flag: Option<&str>) -> Self {
        if let Some(raw) = force_isa {
            match raw.trim().to_ascii_lowercase().as_str() {
                "scalar" => return Self::ForceScalar,
                "avx2" => return Self::ForceMaxAvx2,
                "neon" => return Self::ForceNeon,
                _ => {}
            }
        }
        if let Some(raw) = force_avx2_flag {
            let trimmed = raw.trim();
            if let Ok(val) = trimmed.parse::<i32>() {
                if val != 0 {
                    return Self::ForceMaxAvx2;
                }
            }
        }
        Self::None
    }
}

/// OS-agnostic runtime CPU capability snapshot and default worker thread count for hybrid NVFP4.
///
/// Used by: `nvfp4_cpu_kernels`, `cpu_thread_pool`, and `hybrid_moe_scheduler`.
/// Calls: `std::arch::is_x86_feature_detected!`, `std::thread::available_parallelism`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4CpuCaps {
    /// Highest verified ISA tier permitted after applying any `IsaOverride`.
    pub selected_isa: Nvfp4CpuIsa,
    /// True when `x86_64` `AVX2` is available and OS `YMM` state saving is enabled.
    pub avx2: bool,
    /// True when `x86_64` `AVX-512` core + `VNNI` + `VBMI` are available and OS `ZMM` state saving is enabled.
    pub avx512_vnni: bool,
    /// True when `x86_64` `AVX-512` core + `BF16` extensions are available.
    pub avx512_bf16: bool,
    /// True when `aarch64` `NEON` (`ASIMD`) is available.
    pub neon: bool,
    /// True when `aarch64` `FEAT_DotProd` (`asimddp`) integer dot-product instructions are available.
    pub neon_dotprod: bool,
    /// Resolved default thread count (`>= 1`) for the hybrid CPU worker pool.
    pub default_threads: usize,
}

impl Nvfp4CpuCaps {
    /// Probe the active CPU/OS and apply `BITLOCK_FORCE_ISA`, `STRATA_FORCE_AVX2`, and
    /// `STRATA_NVFP4_THREADS` overrides.
    ///
    /// Used by: `Nvfp4CpuThreadPool::with_auto_threads`, `nvfp4_cpu_kernels`, and tests.
    /// Calls: `std::arch::is_x86_feature_detected!`, `Self::from_raw_flags`,
    /// `resolve_default_threads`.
    pub fn detect() -> Self {
        let force_isa = std::env::var("BITLOCK_FORCE_ISA").ok();
        let force_avx2 = std::env::var("STRATA_FORCE_AVX2").ok();
        let env_threads = std::env::var("STRATA_NVFP4_THREADS").ok();
        let isa_override = IsaOverride::parse(force_isa.as_deref(), force_avx2.as_deref());

        #[cfg(target_arch = "x86_64")]
        let (avx2, avx512_vnni, avx512_bf16) = {
            // `is_x86_feature_detected!` checks CPUID + OSXSAVE/XCR0 state saving internally.
            let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
            let has_avx512_core = std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512dq");
            let has_avx512_vnni = has_avx512_core
                && std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("avx512vbmi");
            let has_avx512_bf16 =
                has_avx512_core && std::arch::is_x86_feature_detected!("avx512bf16");
            (has_avx2, has_avx512_vnni, has_avx512_bf16)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (avx2, avx512_vnni, avx512_bf16) = (false, false, false);

        #[cfg(target_arch = "aarch64")]
        let (neon, neon_dotprod) = {
            let has_neon = std::arch::is_aarch64_feature_detected!("neon");
            (
                has_neon,
                has_neon && std::arch::is_aarch64_feature_detected!("dotprod"),
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (neon, neon_dotprod) = (false, false);

        let default_threads = resolve_default_threads(
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            env_threads.as_deref(),
        );

        Self::from_raw_flags(
            avx2,
            avx512_vnni,
            avx512_bf16,
            neon,
            neon_dotprod,
            default_threads,
            isa_override,
        )
    }

    /// Construct a validated capability snapshot from raw boolean feature flags and an override.
    ///
    /// Kept pure so unit tests can exhaustively verify fallback ordering across architectures
    /// without mutating process environment variables.
    ///
    /// Used by: `Self::detect` and unit tests.
    /// Calls: None.
    pub fn from_raw_flags(
        mut avx2: bool,
        mut avx512_vnni: bool,
        mut avx512_bf16: bool,
        mut neon: bool,
        mut neon_dotprod: bool,
        default_threads: usize,
        isa_override: IsaOverride,
    ) -> Self {
        match isa_override {
            IsaOverride::None => {}
            IsaOverride::ForceScalar => {
                avx2 = false;
                avx512_vnni = false;
                avx512_bf16 = false;
                neon = false;
                neon_dotprod = false;
            }
            IsaOverride::ForceMaxAvx2 => {
                avx512_vnni = false;
                avx512_bf16 = false;
            }
            IsaOverride::ForceNeon => {
                avx2 = false;
                avx512_vnni = false;
                avx512_bf16 = false;
            }
        }

        // Enforce strict implication hierarchy: dotprod requires neon, AVX-512 BF16/VNNI require AVX2.
        if !neon {
            neon_dotprod = false;
        }
        if !avx2 {
            avx512_vnni = false;
            avx512_bf16 = false;
        }

        let selected_isa = if avx512_vnni {
            Nvfp4CpuIsa::Avx512Vnni
        } else if avx2 {
            Nvfp4CpuIsa::Avx2
        } else if neon {
            Nvfp4CpuIsa::Neon
        } else {
            Nvfp4CpuIsa::Scalar
        };

        Self {
            selected_isa,
            avx2,
            avx512_vnni,
            avx512_bf16,
            neon,
            neon_dotprod,
            default_threads: default_threads.max(1),
        }
    }
}

/// Resolve the default hybrid CPU worker thread count using exact integer arithmetic (`>= 1`).
///
/// Mirrors the reference heuristic (`available_parallelism / 2` when SMT halves physical cores)
/// while honoring an explicit `STRATA_NVFP4_THREADS` override (`>= 1`).
///
/// Used by: `Nvfp4CpuCaps::detect` and unit tests.
/// Calls: None.
#[inline]
pub fn resolve_default_threads(logical_cpus: usize, env_override: Option<&str>) -> usize {
    if let Some(raw) = env_override {
        if let Ok(req) = raw.trim().parse::<usize>() {
            if req >= 1 {
                return req;
            }
        }
    }
    if logical_cpus <= 2 {
        logical_cpus.max(1)
    } else {
        (logical_cpus / 2).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_live_caps_detection_invariants() {
        let caps = Nvfp4CpuCaps::detect();
        assert!(caps.default_threads >= 1);
        if caps.selected_isa == Nvfp4CpuIsa::Avx512Vnni {
            assert!(caps.avx512_vnni && caps.avx2);
        }
        if caps.selected_isa == Nvfp4CpuIsa::Avx2 {
            assert!(caps.avx2 && !caps.avx512_vnni);
        }
        if caps.selected_isa == Nvfp4CpuIsa::Neon {
            assert!(caps.neon && !caps.avx2);
        }
        if caps.neon_dotprod {
            assert!(caps.neon);
        }
        if caps.avx512_bf16 {
            assert!(caps.avx2);
        }
    }

    #[test]
    fn test_isa_override_parsing_and_precedence() {
        assert_eq!(IsaOverride::parse(None, None), IsaOverride::None);
        assert_eq!(
            IsaOverride::parse(Some("scalar"), Some("1")),
            IsaOverride::ForceScalar
        );
        assert_eq!(
            IsaOverride::parse(Some(" AVX2 "), None),
            IsaOverride::ForceMaxAvx2
        );
        assert_eq!(
            IsaOverride::parse(None, Some("1")),
            IsaOverride::ForceMaxAvx2
        );
        assert_eq!(IsaOverride::parse(None, Some("0")), IsaOverride::None);
        assert_eq!(
            IsaOverride::parse(Some("neon"), None),
            IsaOverride::ForceNeon
        );
    }

    #[test]
    fn test_from_raw_flags_hierarchy_and_downgrades() {
        let full_x86 = Nvfp4CpuCaps::from_raw_flags(true, true, true, false, false, 16, IsaOverride::None);
        assert_eq!(full_x86.selected_isa, Nvfp4CpuIsa::Avx512Vnni);
        assert!(full_x86.selected_isa.is_simd());

        let capped_avx2 =
            Nvfp4CpuCaps::from_raw_flags(true, true, true, false, false, 16, IsaOverride::ForceMaxAvx2);
        assert_eq!(capped_avx2.selected_isa, Nvfp4CpuIsa::Avx2);
        assert!(!capped_avx2.avx512_vnni && !capped_avx2.avx512_bf16);

        let forced_scalar =
            Nvfp4CpuCaps::from_raw_flags(true, true, true, true, true, 0, IsaOverride::ForceScalar);
        assert_eq!(forced_scalar.selected_isa, Nvfp4CpuIsa::Scalar);
        assert!(!forced_scalar.selected_isa.is_simd());
        assert_eq!(forced_scalar.default_threads, 1);

        let broken_implies =
            Nvfp4CpuCaps::from_raw_flags(false, true, true, false, true, 4, IsaOverride::None);
        assert_eq!(broken_implies.selected_isa, Nvfp4CpuIsa::Scalar);
        assert!(!broken_implies.avx512_vnni && !broken_implies.avx512_bf16 && !broken_implies.neon_dotprod);

        let arm_neon =
            Nvfp4CpuCaps::from_raw_flags(false, false, false, true, true, 8, IsaOverride::None);
        assert_eq!(arm_neon.selected_isa, Nvfp4CpuIsa::Neon);
        assert!(arm_neon.neon_dotprod);

        let arm_unaffected_by_avx2_cap = Nvfp4CpuCaps::from_raw_flags(
            false,
            false,
            false,
            true,
            true,
            8,
            IsaOverride::ForceMaxAvx2,
        );
        assert_eq!(arm_unaffected_by_avx2_cap.selected_isa, Nvfp4CpuIsa::Neon);
        assert!(arm_unaffected_by_avx2_cap.neon && arm_unaffected_by_avx2_cap.neon_dotprod);
    }

    #[test]
    fn test_resolve_default_threads_portable() {
        assert_eq!(resolve_default_threads(0, None), 1);
        assert_eq!(resolve_default_threads(1, None), 1);
        assert_eq!(resolve_default_threads(2, None), 2);
        assert_eq!(resolve_default_threads(16, None), 8);
        assert_eq!(resolve_default_threads(32, None), 16);
        assert_eq!(resolve_default_threads(32, Some("6")), 6);
        assert_eq!(resolve_default_threads(32, Some("0")), 16);
        assert_eq!(resolve_default_threads(32, Some("bad")), 16);
    }
}
