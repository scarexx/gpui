#![doc = include_str!("../README.md")]

mod color_bitmap;
mod cosmic_text_system;
mod hinted_outlines;
mod hinted_sizes;
mod paint_graph;
#[cfg(test)]
mod surface_size_tests;
mod svg_glyph;
mod wgpu_atlas;
#[cfg(all(test, target_os = "linux"))]
mod wgpu_atlas_memory_tests;
#[cfg(all(test, target_os = "linux"))]
mod wgpu_backend_env_tests;
mod wgpu_context;
mod wgpu_renderer;

pub use cosmic_text_system::*;
pub use wgpu;
pub use wgpu_atlas::*;
pub use wgpu_context::*;
#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
pub use wgpu_renderer::WgpuHeadlessRenderer;
pub use wgpu_renderer::{GpuContext, WgpuRenderer, WgpuSurfaceConfig};
