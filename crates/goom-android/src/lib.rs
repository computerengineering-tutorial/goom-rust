//! Android FFI and JNI bindings for `goom-core`.
//!
//! Exposes both a C ABI ([`c_api`]) for native Android NDK / C++ callers and
//! JNI entry points ([`jni_api`]) for Kotlin/Java `org.goom.GoomEngine` classes.

#![allow(clippy::missing_safety_doc)]

/// C-compatible ABI for native Android NDK callers.
pub mod c_api;
/// JNI entry points for JVM/Android `org.goom.GoomEngine`.
pub mod jni_api;

pub use c_api::*;
pub use jni_api::*;
