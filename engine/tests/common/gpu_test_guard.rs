// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Process-wide GPU test serialization mutex and Linux DRM sysfs idle-utilization probe.
//!
//! Ensures multi-threaded Cargo test invocations never overlap HIP and Vulkan GPU kernel dispatches
//! inside the same test binary and checks `/sys/class/drm/*/device/gpu_busy_percent` before timing-sensitive checks.
//!
//! Used by: `runtime_parity/*` and GPU-enabled integration tests.
//! Calls: `std::sync::Mutex`, `std::fs::read_dir`, and `std::thread::sleep`.

use std::fs;
use std::sync::Mutex;
use std::time::Duration;

/// Process-wide mutual-exclusion lock serializing GPU test blocks within an integration-test binary.
///
/// Used by: `runtime_parity/*` HIP and Vulkan tests.
/// Calls: `Mutex::lock`.
pub static GPU_TEST_MUTEX: Mutex<()> = Mutex::new(());

/// Poll `/sys/class/drm/*/device/gpu_busy_percent` up to 20 times (`100 ms` interval) to confirm GPU idle state.
///
/// Used by: `runtime_parity/*` GPU tests prior to launching live device dispatches.
/// Calls: `fs::read_dir`, `fs::read_to_string`, `std::thread::sleep`.
pub fn gpu_is_idle() -> bool {
    for attempt in 0..20 {
        let mut all_ok = true;
        let mut any_over_20 = false;
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            for ent in entries.flatten() {
                let busy = ent.path().join("device/gpu_busy_percent");
                if let Ok(txt) = fs::read_to_string(&busy) {
                    if let Ok(pct) = txt.trim().parse::<u32>() {
                        if pct > 20 {
                            any_over_20 = true;
                        }
                        if pct > 10 {
                            all_ok = false;
                        }
                    }
                }
            }
        }
        if all_ok {
            return true;
        }
        if attempt == 19 {
            return !any_over_20;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    true
}
