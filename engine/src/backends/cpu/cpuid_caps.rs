// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Runtime CPU Instruction-Set Architecture capability detection and environment override controls.
//!
//! Queries hardware CPU Identification (`CPUID`) leaves `0`, `1`, `7.0`, and `7.1` alongside the
//! Operating System Extended Control Register `0` (`XCR0` via `_xgetbv(0)`) so 256-bit and 512-bit
//! vector instructions execute strictly when both silicon feature bits and operating-system
//! context-save state (`YMM` bits `1..=2` and `Opmask`/`ZMM` bits `5..=7`, mask `0xE6`) are enabled.
//! Also honors the `BITLOCK_FORCE_ISA` environment variable (`"scalar"` or `"avx2"`) for deterministic
//! fallback parity verification on 512-bit-capable hosts.
//!
//! Used by: `crate::backends::cpu::avx512_kernels`, `crate::runtime`, and CPU instruction-set parity
//! tests in `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
//! Calls: `std::arch::x86_64::{__cpuid_count, _xgetbv}`, `std::is_x86_feature_detected!`, and `std::env::var`.

/// Runtime-verified x86-64 vector instruction-set capabilities and operating-system register-save flags.
///
/// Mathematical and architectural exactness: Executing 512-bit Advanced Vector Extensions (`AVX-512`)
/// instructions when the hardware `CPUID` bit is set but the operating system has not enabled `ZMM` and
/// `k0..k7` opmask context saving in Extended Control Register `0` (`(XCR0 & 0xE6) == 0xE6`) raises an
/// invalid-opcode fault (`#UD`). Combining explicit `CPUID` leaf inspection, `_xgetbv(0)` bitmask
/// verification, and Rust's `is_x86_feature_detected!` runtime cache guarantees fault-free dispatch.
///
/// Used by: `cpu_any_float_gemm_f32`, `cpu_any_int_fp4_gemm_f32`, `cpu_vnni_i8_i4_e2m1_gemm_f32`,
/// `cpu_any_dual_int4_gemm_f32`, `crate::runtime`, and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `CpuCaps::detect`, `CpuCaps::has_avx512_core`, `CpuCaps::has_avx512_vnni`, `CpuCaps::has_avx512_bf16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuCaps {
    /// True when Operating System Extended Control Register `0` preserves 128-bit `XMM` and 256-bit `YMM` state (`(XCR0 & 0x06) == 0x06`).
    pub xcr0_avx_ok: bool,
    /// True when Operating System Extended Control Register `0` preserves `XMM`, `YMM`, `k0..k7` opmasks, `ZMM_Hi256`, and `Hi16_ZMM` (`(XCR0 & 0xE6) == 0xE6`).
    pub xcr0_avx512_ok: bool,
    /// True when 256-bit Advanced Vector Extensions 2 (`AVX2`) integer vector operations are available and enabled.
    pub avx2: bool,
    /// True when 3-operand IEEE-754 Fused Multiply-Add (`FMA`) instructions are available and enabled.
    pub fma: bool,
    /// True when 512-bit Advanced Vector Extensions Foundation (`AVX-512F`) is available and enabled.
    pub avx512f: bool,
    /// True when 512-bit Byte and Word instructions (`AVX-512BW`) are available and enabled.
    pub avx512bw: bool,
    /// True when 128-bit and 256-bit Vector Length extensions (`AVX-512VL`) are available and enabled.
    pub avx512vl: bool,
    /// True when 512-bit Doubleword and Quadword instructions (`AVX-512DQ`) are available and enabled.
    pub avx512dq: bool,
    /// True when 512-bit Vector Neural Network Instructions (`AVX-512 VNNI`, including `VPDPBUSD`) are available and enabled.
    pub avx512vnni: bool,
    /// True when 512-bit Vector Byte Manipulation Instructions (`AVX-512 VBMI`, including `VPMULTISHIFTQB` and `VPERMT2B`) are available and enabled.
    pub avx512vbmi: bool,
    /// True when 512-bit 16-bit Brain Floating-Point dot-product instructions (`AVX-512 BF16`) are available and enabled.
    pub avx512bf16: bool,
}

impl CpuCaps {
    /// Probe the active processor and operating system for vector instruction-set support, then apply
    /// any explicit `BITLOCK_FORCE_ISA` downgrade (`"scalar"` or `"avx2"`).
    ///
    /// Mathematical and architectural exactness:
    /// 1. Reads `CPUID.(EAX=1, ECX=0):ECX.OSXSAVE[bit 27]` before invoking `_xgetbv(0)`, preventing
    ///    privileged/illegal instruction faults on virtualized environments without `XSAVE`.
    /// 2. Requires `(XCR0 & 0x06) == 0x06` (`XMM` bit 1 + `YMM` bit 2) before enabling `FMA` or `AVX2`,
    ///    and `(XCR0 & 0xE6) == 0xE6` (adding opmask bit 5, upper-256 `ZMM0..15` bit 6, and `ZMM16..31`
    ///    bit 7) before enabling any `AVX-512` sub-feature.
    /// 3. Masks capability booleans cleanly when `BITLOCK_FORCE_ISA=scalar` or `BITLOCK_FORCE_ISA=avx2` is set
    ///    so reference scalar and 256-bit code paths can be audited on the same host machine.
    ///
    /// Used by: `cpu_any_float_gemm_f32`, `cpu_any_int_fp4_gemm_f32`, `cpu_vnni_i8_i4_e2m1_gemm_f32`,
    /// `cpu_any_dual_int4_gemm_f32`, `crate::runtime`, and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
    /// Calls: `std::arch::x86_64::{__cpuid_count, _xgetbv}`, `std::is_x86_feature_detected!`, `std::env::var`.
    pub fn detect() -> Self {
        let mut caps = Self {
            xcr0_avx_ok: false,
            xcr0_avx512_ok: false,
            avx2: false,
            fma: false,
            avx512f: false,
            avx512bw: false,
            avx512vl: false,
            avx512dq: false,
            avx512vnni: false,
            avx512vbmi: false,
            avx512bf16: false,
        };

        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{__cpuid_count, _xgetbv};
            let max_leaf = __cpuid_count(0, 0).eax;
            let leaf1 = __cpuid_count(1, 0);
            let has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
            if has_osxsave {
                let xcr0 = _xgetbv(0);
                caps.xcr0_avx_ok = (xcr0 & 0x06) == 0x06;
                caps.xcr0_avx512_ok = (xcr0 & 0xE6) == 0xE6;
            }
            if caps.xcr0_avx_ok {
                caps.fma = (leaf1.ecx & (1 << 12)) != 0 && std::is_x86_feature_detected!("fma");
            }
            if max_leaf >= 7 {
                let leaf7_0 = __cpuid_count(7, 0);
                let leaf7_1 = __cpuid_count(7, 1);
                if caps.xcr0_avx_ok {
                    caps.avx2 =
                        (leaf7_0.ebx & (1 << 5)) != 0 && std::is_x86_feature_detected!("avx2");
                }
                if caps.xcr0_avx512_ok {
                    caps.avx512f = (leaf7_0.ebx & (1 << 16)) != 0
                        && std::is_x86_feature_detected!("avx512f");
                    caps.avx512dq = (leaf7_0.ebx & (1 << 17)) != 0
                        && std::is_x86_feature_detected!("avx512dq");
                    caps.avx512bw = (leaf7_0.ebx & (1 << 30)) != 0
                        && std::is_x86_feature_detected!("avx512bw");
                    caps.avx512vl = (leaf7_0.ebx & (1 << 31)) != 0
                        && std::is_x86_feature_detected!("avx512vl");
                    caps.avx512vbmi = (leaf7_0.ecx & (1 << 1)) != 0
                        && std::is_x86_feature_detected!("avx512vbmi");
                    caps.avx512vnni = (leaf7_0.ecx & (1 << 11)) != 0
                        && std::is_x86_feature_detected!("avx512vnni");
                    caps.avx512bf16 = (leaf7_1.eax & (1 << 5)) != 0
                        && std::is_x86_feature_detected!("avx512bf16");
                }
            }
        }

        if let Ok(mode) = std::env::var("BITLOCK_FORCE_ISA") {
            let m = mode.trim().to_ascii_lowercase();
            if m == "scalar" {
                caps.avx2 = false;
                caps.fma = false;
                caps.avx512f = false;
                caps.avx512bw = false;
                caps.avx512vl = false;
                caps.avx512dq = false;
                caps.avx512vnni = false;
                caps.avx512vbmi = false;
                caps.avx512bf16 = false;
            } else if m == "avx2" {
                caps.avx512f = false;
                caps.avx512bw = false;
                caps.avx512vl = false;
                caps.avx512dq = false;
                caps.avx512vnni = false;
                caps.avx512vbmi = false;
                caps.avx512bf16 = false;
            }
        }
        caps
    }

    /// Return `true` iff `XCR0` `ZMM` context saving and the four baseline `AVX-512` extensions
    /// (`AVX-512F`, `AVX-512BW`, `AVX-512VL`, and `AVX-512DQ`) are all active.
    ///
    /// Used by: `CpuCaps::has_avx512_vnni`, `CpuCaps::has_avx512_bf16`, `cpu_any_float_gemm_f32`,
    /// `cpu_any_int_fp4_gemm_f32`, and `cpu_any_dual_int4_gemm_f32`.
    /// Calls: None (pure boolean conjunction).
    #[inline]
    pub fn has_avx512_core(&self) -> bool {
        self.xcr0_avx512_ok && self.avx512f && self.avx512bw && self.avx512vl && self.avx512dq
    }

    /// Return `true` iff `has_avx512_core()` holds along with `AVX-512 VNNI` (`VPDPBUSD`) and
    /// `AVX-512 VBMI` (`VPMULTISHIFTQB` / `VPERMT2B`) byte/nibble instructions.
    ///
    /// Used by: `cpu_any_int_fp4_gemm_f32`, `cpu_vnni_i8_i4_e2m1_gemm_f32`, `crate::runtime`, and tests.
    /// Calls: `CpuCaps::has_avx512_core`.
    #[inline]
    pub fn has_avx512_vnni(&self) -> bool {
        self.has_avx512_core() && self.avx512vnni && self.avx512vbmi
    }

    /// Return `true` iff `has_avx512_core()` holds along with `AVX-512 BF16` brain-float instructions.
    ///
    /// Used by: `cpu_any_float_gemm_f32`.
    /// Calls: `CpuCaps::has_avx512_core`.
    #[inline]
    pub fn has_avx512_bf16(&self) -> bool {
        self.has_avx512_core() && self.avx512bf16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpuid_caps_implication_hierarchy() {
        let caps = CpuCaps::detect();
        if caps.has_avx512_vnni() {
            assert!(caps.has_avx512_core());
            assert!(caps.avx512vnni && caps.avx512vbmi);
        }
        if caps.has_avx512_bf16() {
            assert!(caps.has_avx512_core());
            assert!(caps.avx512bf16);
        }
        if caps.has_avx512_core() {
            assert!(caps.xcr0_avx512_ok);
        }
    }
}
