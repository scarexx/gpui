use crate::{CompositorGpuHint, DeviceErrorState, WgpuAtlas, WgpuContext};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use gpui::{
    AtlasTextureId, Bounds, DamageRect, DevicePixels, FrameDamage, GpuSpecs,
    INITIAL_INSTANCE_BUFFER_SIZE, InstanceBufferRetention, InstanceScratch, InstanceSlices,
    MAX_DAMAGE_REGIONS, MAX_INSTANCE_BUFFER_SIZE, PaintedFrame, PartialQuads, PathScratch,
    PrimitiveBatch, ScaledPixels, Scene, Size, can_use_depth16, clamp_scissor_bounds,
    damage_intersects_clipped, for_each_visible_path_tile_run, for_each_visible_run,
    get_gamma_correction_ratios, quad_depth, quad_depth_scale,
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use log::warn;
use parking_lot::Mutex;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use smallvec::{SmallVec, smallvec};
use std::cell::{LazyCell, RefCell};
use std::num::NonZeroU64;
use std::ops::{Deref, Range};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;

mod window_surface;
use window_surface::WindowSurface;

/// Shader variant for backends with storage buffer support.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for adapters without storage buffers (WebGL2 and some OpenGL ES drivers).
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

/// Subpixel text rendering requires dual-source blending, so it gets its own variants.
const SUBPIXEL_STORAGE_BUFFER_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

const SUBPIXEL_WEBGL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalParams {
    viewport_size: [f32; 2],
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    quad_base: u32,
}

const DEPTH32_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const DEPTH16_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;

fn scene_depth_format(scene: &Scene, depth_scale: f32) -> wgpu::TextureFormat {
    // Custom passes are compiled before their scene is complete and use depth32;
    // backdrop effects run outside the main depth pass and do not need depth32.
    if scene.customs.iter().all(|custom| custom.effect().is_some()) && can_use_depth16(depth_scale)
    {
        DEPTH16_FORMAT
    } else {
        DEPTH32_FORMAT
    }
}

struct DepthTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GammaParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: u32,
}

pub(crate) fn positive_surface_dim(dim: i32) -> u32 {
    u32::try_from(dim).unwrap_or(0)
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PipelineMask(u16);

impl PipelineMask {
    const EMPTY: Self = Self(0);
    const QUADS: Self = Self(1 << 0);
    const OPAQUE_QUADS: Self = Self(1 << 1);
    const CLEAR_OPAQUE: Self = Self(1 << 2);
    const CLEAR_TRANSPARENT: Self = Self(1 << 3);
    const SHADOWS: Self = Self(1 << 4);
    const PATH_TILES: Self = Self(1 << 5);
    const UNDERLINES: Self = Self(1 << 6);
    const MONO_SPRITES: Self = Self(1 << 7);
    const SUBPIXEL_SPRITES: Self = Self(1 << 8);
    const POLY_SPRITES: Self = Self(1 << 9);
    const OPAQUE_GRADIENTS: Self = Self(1 << 10);

    const MAIN_SHADERS: Self = Self(
        Self::QUADS.0
            | Self::OPAQUE_QUADS.0
            | Self::OPAQUE_GRADIENTS.0
            | Self::SHADOWS.0
            | Self::PATH_TILES.0
            | Self::UNDERLINES.0
            | Self::MONO_SPRITES.0
            | Self::POLY_SPRITES.0,
    );
    const CLEAR_SHADERS: Self = Self(Self::CLEAR_OPAQUE.0 | Self::CLEAR_TRANSPARENT.0);
    #[cfg(not(target_family = "wasm"))]
    const ALL: Self = Self(Self::MAIN_SHADERS.0 | Self::CLEAR_SHADERS.0 | Self::SUBPIXEL_SPRITES.0);

    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[cfg(test)]
    const fn count(self) -> u32 {
        self.0.count_ones()
    }
}

/// The render pipelines compiled on one device, for all renderers that use it.
///
/// Every window has its own renderer. Without this, each of them would parse and compile the
/// same shaders again when it opens and when its surface or depth format changes.
#[derive(Clone, Default)]
pub(crate) struct SharedPipelines {
    scene: Arc<Mutex<FxHashMap<PipelineKey, Arc<OnceLock<wgpu::RenderPipeline>>>>>,
    effects: Arc<Mutex<effect::EffectPipelines>>,
    #[cfg(not(target_family = "wasm"))]
    ahead: Arc<CompileAhead>,
}

/// The one thread of a device that compiles pipelines before a frame needs them.
///
/// Dropping the last renderer or context of the device stops the thread and waits for it, so that
/// it can't release the GPU after the connection to the display is closed.
#[cfg(not(target_family = "wasm"))]
#[derive(Default)]
struct CompileAhead {
    thread: OnceLock<Option<std::thread::JoinHandle<()>>>,
    stop: Arc<AtomicBool>,
}

#[cfg(not(target_family = "wasm"))]
impl Drop for CompileAhead {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(Some(thread)) = self.thread.take()
            && thread.join().is_err()
        {
            log::warn!("Compiling pipelines ahead panicked");
        }
    }
}

impl SharedPipelines {
    fn get_or_create(
        &self,
        key: PipelineKey,
        create: impl FnOnce() -> wgpu::RenderPipeline,
    ) -> wgpu::RenderPipeline {
        // Compile outside the lock, so that a frame waits only for a pipeline it draws with.
        let pipeline = Arc::clone(self.scene.lock().entry(key).or_default());
        pipeline.get_or_init(create).clone()
    }
}

/// Everything that differs between two pipelines of one device.
#[derive(Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    name: &'static str,
    color_target: wgpu::ColorTargetState,
    depth_format: wgpu::TextureFormat,
    uses_texture_instance_data: bool,
}

struct WgpuPipelines {
    shared: SharedPipelines,
    quads: Option<wgpu::RenderPipeline>,
    opaque_quads: Option<wgpu::RenderPipeline>,
    opaque_gradients: Option<wgpu::RenderPipeline>,
    clear_opaque: Option<wgpu::RenderPipeline>,
    clear_transparent: Option<wgpu::RenderPipeline>,
    shadows: Option<wgpu::RenderPipeline>,
    path_tiles: Option<wgpu::RenderPipeline>,
    underlines: Option<wgpu::RenderPipeline>,
    mono_sprites: Option<wgpu::RenderPipeline>,
    subpixel_sprites: Option<wgpu::RenderPipeline>,
    poly_sprites: Option<wgpu::RenderPipeline>,
    compiled: PipelineMask,
    /// Set to skip the pipelines that are left to compile.
    stop: Arc<AtomicBool>,
    surface_format: wgpu::TextureFormat,
    premultiplied_alpha: bool,
    alpha_mode: wgpu::CompositeAlphaMode,
    depth_format: wgpu::TextureFormat,
    dual_source_blending: bool,
    uses_texture_instance_data: bool,
}

/// One frame allocation of instance data, ready to bind.
#[derive(Default)]
struct InstanceBinding {
    bind_group: Option<wgpu::BindGroup>,
    /// Index of the allocation's first instance within the bound data. Always
    /// zero on the storage-buffer path, where the binding offset already
    /// positions the array; on the texture path the shader indexes the
    /// shared instance texture absolutely, so draws must offset their
    /// instance (or vertex) ranges by this value.
    first_instance: u32,
}

#[derive(Default)]
struct PathTileBinding {
    tiles: InstanceBinding,
    paint_base: u32,
    curve_base: u32,
}

/// Where one array of instance data was written this frame.
struct InstanceAllocation {
    offset: u64,
    size: u64,
    first_instance: u32,
}

struct InstanceUpload<'a> {
    offset: &'a mut u64,
    frame_bytes: Option<u64>,
    staging: Option<wgpu::QueueWriteBufferView>,
}

impl InstanceUpload<'_> {
    fn staging_size(
        offset: u64,
        first: u64,
        frame: Option<u64>,
        capacity: u64,
    ) -> Option<NonZeroU64> {
        let bytes = frame?;
        if offset == 0 && bytes > first && bytes <= capacity {
            NonZeroU64::new(bytes)
        } else {
            None
        }
    }
}

struct InstanceBindings {
    quads: InstanceBinding,
    quad_range: Range<usize>,
    shadows: InstanceBinding,
    path_tiles: PathTileBinding,
    // При нескольких областях геометрия загружается один раз для всех проходов.
    shared_paths: Option<Vec<bool>>,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    subpixel_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    single_scissor: bool,
}

impl InstanceBindings {
    fn quad_instance_range(&self, range: Range<usize>) -> Range<usize> {
        let local = |index: usize| {
            index.clamp(self.quad_range.start, self.quad_range.end) - self.quad_range.start
        };
        local(range.start)..local(range.end)
    }
}

#[derive(Clone)]
struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    path_tiles: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage(wgpu::Buffer),
    // Used when storage buffers are unavailable. A uint texture keeps the records available to
    // both shader stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    },
}

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: WgpuPipelines,
    bind_group_layouts: WgpuBindGroupLayouts,
    atlas_sampler: wgpu::Sampler,
    atlas_texture_bind_groups: FxHashMap<AtlasTextureId, CachedTextureBindGroup>,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    instance_data: InstanceData,
    // Keep only the last binding for each of the six non-path instance arrays.
    instance_bind_groups: FxHashMap<&'static str, (u64, u64, wgpu::BindGroup)>,
    path_tiles_bind_group: Option<([(u64, u64); 3], wgpu::BindGroup)>,
}

struct CachedTextureBindGroup {
    texture_generation: u64,
    bind_group: wgpu::BindGroup,
    // Cleared when we retire unused bindings at the end of each frame.
    used: bool,
}

mod custom;
mod effect;
mod group_targets;
mod kept_frame;
use group_targets::GroupTargetPool;
use kept_frame::{KeptFrame, uncovered};
struct WgpuRendererCore {
    custom: custom::Cache,
    effects: effect::Effects,
    resources: WgpuResources,
    atlas: Rc<WgpuAtlas>,
    gamma_offset: u64,
    instance_data_capacity: u64,
    instance_data_alignment: u64,
    instance_retention: InstanceBufferRetention,
    #[cfg(test)]
    instance_data_reallocations: u64,
    #[cfg(test)]
    pipeline_compilations: u64,
    uses_texture_instance_data: bool,
    rendering_params: RenderingParameters,
    /// Whether the target is a window that nothing behind it shows through.
    is_opaque: bool,
    is_bgr: bool,
    gamma_dirty: bool,
    dual_source_blending: bool,
    transient_attachments: bool,
    adapter_info: wgpu::AdapterInfo,
    depth_texture: Option<DepthTexture>,
    kept_frame: Option<KeptFrame>,
    damage: FrameDamage,
    /// Whether the last frame changed most of the window.
    mostly_changed: bool,
    /// The format the pipelines draw into.
    target_format: wgpu::TextureFormat,
    max_texture_size: u32,
    group_targets: GroupTargetPool,
    path_scratch: PathScratch,
    instance_scratch: InstanceScratch,
}

/// GPU resources of a windowed renderer. A surface is only ever configured against the
/// device that owns `core`, so it cannot outlive it: there is no surface-only state.
enum RendererState {
    /// Frames can be drawn.
    Ready {
        surface: WindowSurface,
        core: WgpuRendererCore,
    },
    /// The native surface is gone (Android `TerminateWindow`, browser context loss) but
    /// the device, pipelines, and atlas remain so `replace_surface` can resume without
    /// re-uploading cached textures.
    Unconfigured { core: WgpuRendererCore },
    /// Released by `destroy`, or dropped for a device recovery that has not succeeded yet.
    Released,
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
mod window;
#[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
pub use SurfaceRenderer as WgpuRenderer;
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
pub use window::WindowRenderer as WgpuRenderer;

#[cfg_attr(
    any(target_os = "linux", target_os = "freebsd"),
    expect(unreachable_pub, reason = "`WindowRenderer` wraps it")
)]
pub struct SurfaceRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    state: RendererState,
    /// The surface's textures can be larger than `drawn_size` while the window is being resized.
    surface_config: wgpu::SurfaceConfiguration,
    drawn_size: Size<DevicePixels>,
    is_resizing: bool,
    atlas: Rc<WgpuAtlas>,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    /// What the window asked for, because a surface can have one alpha mode for both.
    transparent: bool,
    max_texture_size: u32,
    is_bgr: bool,
    failed_frame_count: u32,
    device_errors: Arc<DeviceErrorState>,
    observed_error_generation: u64,
    last_surface_error: Option<String>,
    /// Only another surface can show the next frame, not another configuration of this one.
    surface_lost: bool,
    needs_redraw: bool,
    /// What the surface shows, unless it has to be drawn again.
    shown: Option<PaintedFrame>,
}

/// The format of a surface's textures, and the format GPUI draws into them with.
///
/// The shaders write sRGB-encoded colors, so they draw through a non-sRGB view, which stores
/// them unchanged. An sRGB view would encode them a second time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SurfaceFormats {
    texture: wgpu::TextureFormat,
    view: wgpu::TextureFormat,
}

impl SurfaceFormats {
    /// Picks the formats for a surface that supports `available` texture formats, preferring
    /// 8-bit non-sRGB formats. When the surface supports only sRGB formats, the view is their
    /// non-sRGB counterpart, if `view_formats_supported`.
    fn choose(available: &[wgpu::TextureFormat], view_formats_supported: bool) -> Option<Self> {
        let preferred = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let non_srgb = preferred
            .into_iter()
            .find(|format| available.contains(format))
            .or_else(|| {
                available
                    .iter()
                    .copied()
                    .find(|format| !format.has_srgb_suffix())
            });
        if let Some(format) = non_srgb {
            return Some(Self {
                texture: format,
                view: format,
            });
        }
        let texture = *available.first()?;
        let view = if view_formats_supported {
            texture.remove_srgb_suffix()
        } else {
            texture
        };
        Some(Self { texture, view })
    }

    fn of(config: &wgpu::SurfaceConfiguration) -> Self {
        Self {
            texture: config.format,
            view: config
                .view_formats
                .first()
                .copied()
                .unwrap_or(config.format),
        }
    }

    fn view_formats(self) -> Vec<wgpu::TextureFormat> {
        if self.view == self.texture {
            Vec::new()
        } else {
            vec![self.view]
        }
    }
}

#[cfg_attr(
    any(target_os = "linux", target_os = "freebsd"),
    expect(unreachable_pub, reason = "`WindowRenderer` wraps it")
)]
impl SurfaceRenderer {
    fn core(&self) -> Option<&WgpuRendererCore> {
        match &self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    fn core_mut(&mut self) -> Option<&mut WgpuRendererCore> {
        match &mut self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        Self::new_with_options(gpu_context, window, config, compositor_gpu, false)
    }

    /// Like [`new`](Self::new), but fails if this window creates the shared context and no GPU
    /// can draw it.
    #[cfg(not(target_family = "wasm"))]
    pub fn new_rejecting_software<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        Self::new_with_options(gpu_context, window, config, compositor_gpu, true)
    }

    #[cfg(not(target_family = "wasm"))]
    fn new_with_options<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
        reject_software: bool,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let raw_window_handle = window_handle.as_raw();

        // An existing context's instance must create the surface, since the surface has to come
        // from the instance that selects the adapter, or wgpu panics. Without a context, the
        // first window's surface and the context come out of one call: which instance they
        // come from is decided there.
        let existing_instance = gpu_context
            .borrow()
            .as_ref()
            .map(|ctx| ctx.instance.clone());
        let (surface, new_context) = match existing_instance {
            Some(instance) => (create_surface(&instance, raw_window_handle)?, None),
            None => {
                // Loading a driver takes memory even if its adapter is rejected afterwards.
                anyhow::ensure!(
                    !(reject_software && WgpuContext::has_only_software()),
                    "This machine has no GPU"
                );
                let (surface, context) = WgpuContext::new_with_surface(
                    window,
                    |instance| create_surface(instance, raw_window_handle),
                    &config,
                    compositor_gpu,
                    reject_software,
                )?;
                (surface, Some(context))
            }
        };

        let mut ctx_ref = gpu_context.borrow_mut();
        // Adapter selection configures the surface with this same configuration when it creates
        // the context. The first frame does so for a window that appears with it.
        let configure_surface =
            new_context.is_none() && !window_surface::appears_with_first_frame(raw_window_handle);
        let context = match new_context {
            Some(new_context) => ctx_ref.insert(new_context),
            None => {
                let context = ctx_ref.as_mut().expect("the context existed above");
                context.check_compatible_with_surface(&surface)?;
                context
            }
        };

        let atlas = Rc::new(WgpuAtlas::from_context(context));

        Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            surface,
            config,
            configure_surface,
            compositor_gpu,
            atlas,
        )
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Rc::new(WgpuAtlas::from_context(context));
        Self::new_internal(None, context, surface, config, true, None, atlas)
    }

    /// Returns the desired swapchain latency for `device_type`.
    ///
    /// On a CPU software adapter the processor finishes each frame before
    /// presenting, so a third swapchain image only adds memory without hiding
    /// GPU work.
    fn desired_maximum_frame_latency(device_type: wgpu::DeviceType) -> u32 {
        if device_type == wgpu::DeviceType::Cpu {
            1
        } else {
            2
        }
    }

    /// Returns the surface configuration for `config`, along with the transparent and
    /// opaque alpha modes that the surface supports.
    pub(crate) fn surface_configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(
        wgpu::SurfaceConfiguration,
        wgpu::CompositeAlphaMode,
        wgpu::CompositeAlphaMode,
    )> {
        let surface_caps = surface.get_capabilities(adapter);
        let view_formats_supported = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::SURFACE_VIEW_FORMATS);
        let formats = SurfaceFormats::choose(&surface_caps.formats, view_formats_supported)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    adapter.get_info().name
                )
            })?;
        if formats.view.has_srgb_suffix() {
            warn!(
                "Surface only supports sRGB formats and can't be drawn through a non-sRGB view; \
                 colors will be too light"
            );
        }

        let (transparent_alpha_mode, opaque_alpha_mode) =
            select_surface_alpha_modes(&surface_caps.alpha_modes).map_err(|_| {
                anyhow::anyhow!(
                    "Surface reports no supported alpha modes for adapter {:?}",
                    adapter.get_info().name
                )
            })?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = positive_surface_dim(config.size.width.0);
        let requested_height = positive_surface_dim(config.size.height.0);
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        let surface_config = wgpu::SurfaceConfiguration {
            usage: surface_usage(&surface_caps, adapter.get_info().device_type),
            format: formats.texture,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: config
                .preferred_present_mode
                .filter(|mode| surface_caps.present_modes.contains(mode))
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: Self::desired_maximum_frame_latency(
                adapter.get_info().device_type,
            ),
            alpha_mode,
            view_formats: formats.view_formats(),
        };

        Ok((surface_config, transparent_alpha_mode, opaque_alpha_mode))
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
        configure_surface: bool,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Rc<WgpuAtlas>,
    ) -> anyhow::Result<Self> {
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;
        if configure_surface {
            surface.configure(&context.device, &surface_config);
        }

        let surface_format = SurfaceFormats::of(&surface_config).view;
        let alpha_mode = surface_config.alpha_mode;
        let max_texture_size = context.device.limits().max_texture_dimension_2d;
        let core = WgpuRendererCore::new(context, atlas.clone(), surface_format, alpha_mode);

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            state: RendererState::Ready {
                surface: surface.into(),
                core,
            },
            drawn_size: config_size(&surface_config),
            surface_config,
            is_resizing: false,
            atlas,
            transparent_alpha_mode,
            opaque_alpha_mode,
            transparent: config.transparent,
            max_texture_size,
            is_bgr: false,
            failed_frame_count: 0,
            device_errors: Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            surface_lost: false,
            needs_redraw: false,
            shown: None,
        })
    }
}

impl WgpuRendererCore {
    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_texture_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_texture_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        // Path tiles read their curves and paints too. The texture transport
        // reads all three from the one instance texture.
        let path_tiles = if uses_texture_instance_data {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[instance_data_entry],
            })
        } else {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[
                    instance_data_entry,
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        ..instance_data_entry
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        ..instance_data_entry
                    },
                ],
            })
        };

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        WgpuBindGroupLayouts {
            globals,
            instances,
            path_tiles,
            texture,
        }
    }

    fn instance_texture_dimensions(
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (u32, u32, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (width, height, capacity)
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let (width, height, capacity) =
            Self::instance_texture_dimensions(requested_capacity, max_texture_dimension);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (
            InstanceData::Texture {
                texture,
                view,
                width,
                height,
            },
            capacity,
        )
    }
}

impl WgpuPipelines {
    fn new(
        device: &wgpu::Device,
        shared: &SharedPipelines,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        depth_format: wgpu::TextureFormat,
        dual_source_blending: bool,
        uses_texture_instance_data: bool,
    ) -> Self {
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/gpui/issues",
                device.features(),
            );
        }

        Self {
            shared: shared.clone(),
            quads: None,
            opaque_quads: None,
            opaque_gradients: None,
            clear_opaque: None,
            clear_transparent: None,
            shadows: None,
            path_tiles: None,
            underlines: None,
            mono_sprites: None,
            subpixel_sprites: None,
            poly_sprites: None,
            compiled: PipelineMask::EMPTY,
            stop: Arc::default(),
            surface_format,
            premultiplied_alpha: alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied,
            alpha_mode,
            depth_format,
            dual_source_blending: dual_source_blending && device_has_feature,
            uses_texture_instance_data,
        }
    }

    /// Compiles the pipelines that no frame has needed yet on another thread, so that the first
    /// frame with a shadow, a path or an image doesn't wait for the shader compiler.
    ///
    /// Only the first call for a device does so, and only for the formats of these pipelines.
    #[cfg(not(target_family = "wasm"))]
    fn compile_rest(
        &self,
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        adapter: &wgpu::AdapterInfo,
    ) {
        // wgpu holds the lock of a GL context while it compiles, and submitting and presenting
        // a frame take it too. A software adapter compiles to machine code, which costs it more
        // memory than it saves time.
        if adapter.backend == wgpu::Backend::Gl || adapter.device_type == wgpu::DeviceType::Cpu {
            return;
        }
        let ahead = &self.shared.ahead;
        ahead.thread.get_or_init(|| {
            // The thread must not own what waits for it.
            let shared = SharedPipelines {
                scene: Arc::clone(&self.shared.scene),
                effects: Arc::clone(&self.shared.effects),
                ahead: Arc::default(),
            };
            let mut pipelines = Self::new(
                device,
                &shared,
                self.surface_format,
                self.alpha_mode,
                self.depth_format,
                self.dual_source_blending,
                self.uses_texture_instance_data,
            );
            pipelines.stop = Arc::clone(&ahead.stop);
            let rest = PipelineMask::ALL.without(self.compiled);
            let device = device.clone();
            let layouts = layouts.clone();
            std::thread::Builder::new()
                .name("gpui pipelines".to_owned())
                .spawn(move || {
                    pipelines.ensure(&device, &layouts, rest);
                })
                .inspect_err(|error| log::warn!("Failed to compile pipelines ahead: {error}"))
                .ok()
        });
    }

    fn needed_for_frame(
        &self,
        scene: &Scene,
        has_path_tiles: bool,
        has_scissor: bool,
        clear_color: wgpu::Color,
    ) -> PipelineMask {
        let mut needed = PipelineMask::EMPTY;
        if has_scissor {
            needed = needed.union(if clear_color.a >= 1.0 {
                PipelineMask::CLEAR_OPAQUE
            } else {
                PipelineMask::CLEAR_TRANSPARENT
            });
        }
        if !scene.quads.is_empty() {
            needed = needed.union(PipelineMask::QUADS);
            if !self.compiled.contains(PipelineMask::OPAQUE_QUADS)
                && scene.quads.iter().any(is_opaque_solid_quad)
            {
                needed = needed.union(PipelineMask::OPAQUE_QUADS);
            }
            if !self.compiled.contains(PipelineMask::OPAQUE_GRADIENTS)
                && scene.quads.iter().any(is_non_solid_quad)
            {
                needed = needed.union(PipelineMask::OPAQUE_GRADIENTS);
            }
        }
        if !scene.shadows.is_empty() {
            needed = needed.union(PipelineMask::SHADOWS);
        }
        if has_path_tiles {
            needed = needed.union(PipelineMask::PATH_TILES);
        }
        if !scene.underlines.is_empty() {
            needed = needed.union(PipelineMask::UNDERLINES);
        }
        if !scene.monochrome_sprites.is_empty() {
            needed = needed.union(PipelineMask::MONO_SPRITES);
        }
        if !scene.subpixel_sprites.is_empty() {
            needed = needed.union(if self.dual_source_blending {
                PipelineMask::SUBPIXEL_SPRITES
            } else {
                PipelineMask::MONO_SPRITES
            });
        }
        if !scene.polychrome_sprites.is_empty() {
            needed = needed.union(PipelineMask::POLY_SPRITES);
        }
        needed
    }

    fn ensure(
        &mut self,
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        needed: PipelineMask,
    ) -> u64 {
        let missing = needed.without(self.compiled);
        if missing.is_empty() {
            return 0;
        }

        // Looked at before each pipeline, so that whoever waits for a thread waits for one.
        let wanted = |pipeline| missing.contains(pipeline) && !self.stop.load(Ordering::Relaxed);
        let blend_mode = if self.premultiplied_alpha {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState::ALPHA_BLENDING
        };
        let color_target = wgpu::ColorTargetState {
            format: self.surface_format,
            blend: Some(blend_mode),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let depth_format = self.depth_format;

        let shared = self.shared.clone();
        let pipeline_key = |name, target: &wgpu::ColorTargetState| PipelineKey {
            name,
            color_target: target.clone(),
            depth_format,
            uses_texture_instance_data: self.uses_texture_instance_data,
        };

        let create_pipeline =
            |name: &'static str,
             vs_entry: &str,
             fs_entry: &str,
             globals_layout: &wgpu::BindGroupLayout,
             data_layout: &wgpu::BindGroupLayout,
             texture_layout: Option<&wgpu::BindGroupLayout>,
             topology: wgpu::PrimitiveTopology,
             target: wgpu::ColorTargetState,
             depth_write_enabled: bool,
             module: &dyn Deref<Target = wgpu::ShaderModule>| {
                shared.get_or_create(pipeline_key(name, &target), || {
                    let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
                    bind_group_layouts.extend(texture_layout.map(Some));
                    let pipeline_layout =
                        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some(&format!("{name}_layout")),
                            bind_group_layouts: &bind_group_layouts,
                            immediate_size: 0,
                        });

                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some(name),
                        layout: Some(&pipeline_layout),
                        vertex: wgpu::VertexState {
                            module,
                            entry_point: Some(vs_entry),
                            buffers: &[],
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                        },
                        fragment: Some(wgpu::FragmentState {
                            module,
                            entry_point: Some(fs_entry),
                            targets: &[Some(target)],
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                        }),
                        primitive: wgpu::PrimitiveState {
                            topology,
                            strip_index_format: None,
                            front_face: wgpu::FrontFace::Ccw,
                            cull_mode: None,
                            polygon_mode: wgpu::PolygonMode::Fill,
                            unclipped_depth: false,
                            conservative: false,
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: depth_format,
                            depth_write_enabled: Some(depth_write_enabled),
                            depth_compare: Some(wgpu::CompareFunction::Greater),
                            stencil: wgpu::StencilState::default(),
                            bias: wgpu::DepthBiasState::default(),
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    })
                })
            };

        let mut compiled_count = 0u64;

        if missing.intersects(PipelineMask::MAIN_SHADERS) {
            let shader_source = if self.uses_texture_instance_data {
                WEBGL_SHADERS
            } else {
                STORAGE_BUFFER_SHADERS
            };
            let shader_module = LazyCell::new(|| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gpui_shaders"),
                    source: wgpu::ShaderSource::Wgsl(shader_source.into()),
                })
            });
            let opaque_target = wgpu::ColorTargetState {
                format: self.surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            };

            if wanted(PipelineMask::QUADS) {
                self.quads = Some(create_pipeline(
                    "quads",
                    "vs_quad",
                    "fs_quad",
                    &layouts.globals,
                    &layouts.instances,
                    None,
                    wgpu::PrimitiveTopology::TriangleStrip,
                    color_target.clone(),
                    false,
                    &shader_module,
                ));
                self.compiled = self.compiled.union(PipelineMask::QUADS);
                compiled_count += 1;
            }
            if wanted(PipelineMask::OPAQUE_QUADS) {
                self.opaque_quads = Some(create_pipeline(
                    "opaque_quads",
                    "vs_opaque_quad",
                    "fs_opaque_quad",
                    &layouts.globals,
                    &layouts.instances,
                    None,
                    wgpu::PrimitiveTopology::TriangleStrip,
                    opaque_target.clone(),
                    true,
                    &shader_module,
                ));
                self.compiled = self.compiled.union(PipelineMask::OPAQUE_QUADS);
                compiled_count += 1;
            }
            if wanted(PipelineMask::OPAQUE_GRADIENTS) {
                self.opaque_gradients = Some(create_pipeline(
                    "opaque_gradients",
                    "vs_opaque_gradient",
                    "fs_opaque_gradient",
                    &layouts.globals,
                    &layouts.instances,
                    None,
                    wgpu::PrimitiveTopology::TriangleStrip,
                    opaque_target,
                    true,
                    &shader_module,
                ));
                self.compiled = self.compiled.union(PipelineMask::OPAQUE_GRADIENTS);
                compiled_count += 1;
            }
            if wanted(PipelineMask::SHADOWS) {
                self.shadows = Some(create_pipeline(
                    "shadows",
                    "vs_shadow",
                    "fs_shadow",
                    &layouts.globals,
                    &layouts.instances,
                    None,
                    wgpu::PrimitiveTopology::TriangleStrip,
                    color_target.clone(),
                    false,
                    &shader_module,
                ));
                self.compiled = self.compiled.union(PipelineMask::SHADOWS);
                compiled_count += 1;
            }
            if wanted(PipelineMask::PATH_TILES) {
                self.path_tiles = Some(create_pipeline(
                    "path_tiles",
                    "vs_path_tile",
                    "fs_path_tile",
                    &layouts.globals,
                    &layouts.path_tiles,
                    None,
                    wgpu::PrimitiveTopology::TriangleStrip,
                    color_target.clone(),
                    false,
                    &shader_module,
                ));
                self.compiled = self.compiled.union(PipelineMask::PATH_TILES);
                compiled_count += 1;
            }
            if wanted(PipelineMask::UNDERLINES) {
                self.underlines = Some(create_pipeline(
                    "underlines",
                    "vs_underline",
                    "fs_underline",
                    &layouts.globals,
                    &layouts.instances,
                    None,
                    wgpu::PrimitiveTopology::TriangleStrip,
                    color_target.clone(),
                    false,
                    &shader_module,
                ));
                self.compiled = self.compiled.union(PipelineMask::UNDERLINES);
                compiled_count += 1;
            }
            if wanted(PipelineMask::MONO_SPRITES) {
                self.mono_sprites = Some(create_pipeline(
                    "mono_sprites",
                    "vs_mono_sprite",
                    "fs_mono_sprite",
                    &layouts.globals,
                    &layouts.instances,
                    Some(&layouts.texture),
                    wgpu::PrimitiveTopology::TriangleStrip,
                    color_target.clone(),
                    false,
                    &shader_module,
                ));
                self.compiled = self.compiled.union(PipelineMask::MONO_SPRITES);
                compiled_count += 1;
            }
            if wanted(PipelineMask::POLY_SPRITES) {
                self.poly_sprites = Some(create_pipeline(
                    "poly_sprites",
                    "vs_poly_sprite",
                    "fs_poly_sprite",
                    &layouts.globals,
                    &layouts.instances,
                    Some(&layouts.texture),
                    wgpu::PrimitiveTopology::TriangleStrip,
                    wgpu::ColorTargetState {
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        ..color_target
                    },
                    false,
                    &shader_module,
                ));
                self.compiled = self.compiled.union(PipelineMask::POLY_SPRITES);
                compiled_count += 1;
            }
        }

        if wanted(PipelineMask::SUBPIXEL_SPRITES) && self.dual_source_blending {
            let subpixel_shader_source = if self.uses_texture_instance_data {
                SUBPIXEL_WEBGL_SHADERS
            } else {
                SUBPIXEL_STORAGE_BUFFER_SHADERS
            };
            let subpixel_module = LazyCell::new(|| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gpui_subpixel_shaders"),
                    source: wgpu::ShaderSource::Wgsl(subpixel_shader_source.into()),
                })
            });
            let subpixel_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                // Opaque pixels stay opaque, and an effect that cleared the frame can place the text.
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1Alpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1Alpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };
            self.subpixel_sprites = Some(create_pipeline(
                "subpixel_sprites",
                "vs_mono_sprite",
                "fs_subpixel_sprite",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                wgpu::ColorTargetState {
                    format: self.surface_format,
                    blend: Some(subpixel_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                },
                false,
                &subpixel_module,
            ));
            self.compiled = self.compiled.union(PipelineMask::SUBPIXEL_SPRITES);
            compiled_count += 1;
        }

        if missing.intersects(PipelineMask::CLEAR_SHADERS) {
            let clear_shader = LazyCell::new(|| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gpui_clear_rect_shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        "
                        @vertex
                        fn vs_clear(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
                            let x = select(-1.0, 1.0, (vertex_index & 1u) != 0u);
                            let y = select(-1.0, 1.0, (vertex_index & 2u) != 0u);
                            return vec4<f32>(x, y, 0.0, 1.0);
                        }

                        @fragment
                        fn fs_clear_opaque() -> @location(0) vec4<f32> {
                            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
                        }

                        @fragment
                        fn fs_clear_transparent() -> @location(0) vec4<f32> {
                            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
                        }
                        "
                        .into(),
                    ),
                })
            });
            let clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("clear_rect_layout"),
                bind_group_layouts: &[],
                immediate_size: 0,
            });
            let clear_target = wgpu::ColorTargetState {
                format: self.surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            };
            let make_clear = |label: &'static str, entry_point: &str| {
                shared.get_or_create(pipeline_key(label, &clear_target), || {
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some(label),
                        layout: Some(&clear_layout),
                        vertex: wgpu::VertexState {
                            module: &clear_shader,
                            entry_point: Some("vs_clear"),
                            buffers: &[],
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &clear_shader,
                            entry_point: Some(entry_point),
                            targets: &[Some(clear_target.clone())],
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                        }),
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleStrip,
                            ..Default::default()
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: depth_format,
                            depth_write_enabled: Some(false),
                            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                            stencil: wgpu::StencilState::default(),
                            bias: wgpu::DepthBiasState::default(),
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    })
                })
            };
            if wanted(PipelineMask::CLEAR_OPAQUE) {
                self.clear_opaque = Some(make_clear("clear_rect_opaque", "fs_clear_opaque"));
                self.compiled = self.compiled.union(PipelineMask::CLEAR_OPAQUE);
                compiled_count += 1;
            }
            if wanted(PipelineMask::CLEAR_TRANSPARENT) {
                self.clear_transparent =
                    Some(make_clear("clear_rect_transparent", "fs_clear_transparent"));
                self.compiled = self.compiled.union(PipelineMask::CLEAR_TRANSPARENT);
                compiled_count += 1;
            }
        }

        compiled_count
    }
}

#[cfg_attr(
    any(target_os = "linux", target_os = "freebsd"),
    expect(unreachable_pub, reason = "`WindowRenderer` wraps it")
)]
impl SurfaceRenderer {
    /// Records the new drawable size and reconfigures the surface when one is present.
    /// The size is kept even without GPU resources so that recovery restores it.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = positive_surface_dim(size.width.0);
        let height = positive_surface_dim(size.height.0);

        if (width, height)
            == (
                self.drawn_size.width.0 as u32,
                self.drawn_size.height.0 as u32,
            )
        {
            return;
        }

        let clamped_width = width.min(self.max_texture_size);
        let clamped_height = height.min(self.max_texture_size);
        if clamped_width != width || clamped_height != height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                width, height, self.max_texture_size, clamped_width, clamped_height
            );
        }
        let new_width = clamped_width.max(1);
        let new_height = clamped_height.max(1);
        self.shown = None;
        self.drawn_size = Size {
            width: DevicePixels(new_width as i32),
            height: DevicePixels(new_height as i32),
        };
        // A kept frame is copied to the whole surface.
        let keeps_frames = self
            .surface_config
            .usage
            .contains(wgpu::TextureUsages::COPY_DST);
        if self.is_resizing && !keeps_frames {
            let max = self.max_texture_size;
            let config = &self.surface_config;
            let width = window_surface::side_while_resizing(new_width, config.width, max);
            let height = window_surface::side_while_resizing(new_height, config.height, max);
            if (width, height) != (config.width, config.height) {
                self.configure_surface_size(width, height);
            }
        } else {
            self.configure_surface_size(new_width, new_height);
        }
    }

    fn configure_surface_size(&mut self, width: u32, height: u32) {
        let size_changed =
            (width, height) != (self.surface_config.width, self.surface_config.height);
        self.surface_config.width = width;
        self.surface_config.height = height;
        if let RendererState::Ready { surface, core } = &mut self.state {
            if size_changed {
                core.depth_texture = None;
            }
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    /// Says whether the user is dragging an edge of the window.
    ///
    /// Until that ends, the surface keeps its textures while the window fits into them, because
    /// new ones for each size take longer than drawing the frame. Only call this for a window
    /// that can show the part that [`frame_crop`](Self::frame_crop) returns.
    pub fn set_resizing(&mut self, is_resizing: bool) {
        self.is_resizing = is_resizing;
        if self.frame_crop().is_none() && self.has_spare_texture_space() {
            self.shown = None;
        }
    }

    /// The part of the surface's textures that the next frame covers, from their top left
    /// corner, unless it covers all of them.
    pub fn frame_crop(&self) -> Option<Size<DevicePixels>> {
        (self.is_resizing && self.has_spare_texture_space()).then_some(self.drawn_size)
    }

    fn has_spare_texture_space(&self) -> bool {
        self.drawn_size != config_size(&self.surface_config)
    }

    /// Makes textures of the exact size once the resize that left them larger has ended.
    fn drop_spare_texture_space(&mut self) {
        if !self.is_resizing && self.has_spare_texture_space() {
            let Size { width, height } = self.drawn_size;
            self.configure_surface_size(width.0 as u32, height.0 as u32);
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.shown = None;
        self.is_bgr = is_bgr;
        if let Some(core) = self.core_mut() {
            core.set_subpixel_layout(is_bgr);
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        if new_alpha_mode == self.surface_config.alpha_mode && transparent == self.transparent {
            return;
        }
        self.shown = None;
        self.surface_config.alpha_mode = new_alpha_mode;
        self.transparent = transparent;
        let format = SurfaceFormats::of(&self.surface_config).view;

        let Some(core) = self.core_mut() else {
            return;
        };
        core.rebuild_pipelines(format, new_alpha_mode);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        self.drawn_size
    }

    pub fn sprite_atlas(&self) -> &Rc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.core().is_some_and(|core| core.dual_source_blending)
    }

    /// Whether backdrop effects are drawn. They need compute shaders and a surface that can be
    /// copied from. False once GPU resources have been released.
    pub fn supports_backdrop_effects(&self) -> bool {
        self.core()
            .is_some_and(|core| core.effects.supports(self.surface_config.usage))
    }

    /// Whether `effect` can be drawn without building anything, and what has to run on another thread for that.
    #[cfg(not(target_family = "wasm"))]
    pub fn prepare_backdrop_effect(
        &self,
        effect: &gpui::BackdropEffect,
    ) -> (gpui::EffectState, Option<gpui::EffectBuild>) {
        match self.core() {
            Some(core) => core.prepare_effect(effect, self.surface_config.usage),
            None => (gpui::EffectState::Building, None),
        }
    }

    /// Returns `None` once GPU resources have been released by `destroy` or a pending
    /// device recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        let adapter_info = &self.core()?.adapter_info;
        Some(GpuSpecs {
            is_software_emulated: adapter_info.device_type == wgpu::DeviceType::Cpu,
            device_name: adapter_info.name.clone(),
            driver_name: adapter_info.driver.clone(),
            driver_info: adapter_info.driver_info.clone(),
        })
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    /// Whether the surface already shows `scene`, so that drawing it would change nothing.
    pub fn shows(&self, scene: &Scene) -> bool {
        matches!(self.state, RendererState::Ready { .. })
            && !self.needs_redraw
            && self.last_surface_error.is_none()
            && self.device_errors.current_generation() == self.observed_error_generation
            && !self.device_lost()
            && !self.atlas.changed_since_frame()
            && self
                .shown
                .as_ref()
                .is_some_and(|shown| shown.matches(scene))
    }

    /// Renders `scene` at the window's drawable size into an offscreen texture and reads it
    /// back, without presenting anything.
    #[cfg(all(not(target_family = "wasm"), any(test, feature = "test-support")))]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        background: gpui::WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        anyhow::ensure!(
            !self.device_lost(),
            "render_to_image unavailable while recovering from a lost device"
        );
        let opaque = background == gpui::WindowBackgroundAppearance::Opaque;
        let clear_color = if opaque {
            wgpu::Color::BLACK
        } else {
            wgpu::Color::TRANSPARENT
        };
        let size = self.viewport_size();
        let core = self
            .core_mut()
            .context("render_to_image unavailable without GPU resources")?;
        core.is_opaque = opaque;
        let target = core.create_render_target(size);
        let pixels = core
            .render_frame(
                scene,
                &target.texture,
                &target.view,
                size,
                clear_color,
                None,
            )
            .and_then(|()| core.read_render_target(&target));
        // A GPU error explains a failed readback, so report it first.
        if let Some(error) = self
            .device_errors
            .observe_error(&mut self.observed_error_generation)
        {
            anyhow::bail!("GPU error while rendering to an image: {error}");
        }
        let pixels = pixels?;
        gpui::bgra_image_from_readback(pixels.width, pixels.height, pixels.bytes, opaque)
    }

    pub fn draw(&mut self, scene: &Scene) -> bool {
        let crop = self.frame_crop();
        let mut shown = self.shown.take().unwrap_or_default();
        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if matches!(self.state, RendererState::Ready { .. }) {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.unconfigure_surface();
            }
            return false;
        }

        self.drop_spare_texture_space();

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        let RendererState::Ready { surface, core } = &mut self.state else {
            return false;
        };
        surface.prepare_frame(&core.resources.device, &self.surface_config);

        if let Some(error) = self.last_surface_error.take().or_else(|| {
            self.device_errors
                .observe_error(&mut self.observed_error_generation)
        }) {
            self.failed_frame_count += 1;
            // The frame that failed may be missing from it.
            core.kept_frame = None;
            log::error!(
                "GPU error during frame (failure {} of 10): {error}",
                self.failed_frame_count
            );

            core.discard_allocations();

            // TBD. Does retrying more actually help?
            if self.failed_frame_count > 10 {
                panic!("Too many consecutive GPU errors. Last error: {error}");
            } else if self.failed_frame_count > 5 {
                self.atlas.clear();
                self.needs_redraw = true;
                self.failed_frame_count = 0;
                return false;
            }
        } else {
            self.failed_frame_count = 0;
        }
        let acquiring = gpui::enter_frame_stage(gpui::FrameStage::Acquire);

        let mut texture = surface.get_current_texture();
        if matches!(
            texture,
            wgpu::CurrentSurfaceTexture::Suboptimal(_) | wgpu::CurrentSurfaceTexture::Outdated
        ) {
            // Textures must be destroyed before the surface can be reconfigured.
            drop(texture);
            surface.configure(&core.resources.device, &self.surface_config);
            // This one is suboptimal too if the window is larger than a texture can be.
            texture = surface.get_current_texture();
        }
        // Vulkan can't restore a lost surface, so `recover` has to make another one.
        #[cfg(not(target_family = "wasm"))]
        if matches!(texture, wgpu::CurrentSurfaceTexture::Lost) {
            log::warn!("The surface of the window was lost");
            self.surface_lost = true;
            return false;
        }
        let frame = match texture {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.last_surface_error = Some("Surface texture validation error".to_string());
                return false;
            }
        };
        drop(acquiring);

        core.is_opaque = !self.transparent;
        // The acquired texture is the authority on frame dimensions; the surface
        // configuration is only a request.
        let texture_size = Size {
            width: DevicePixels(frame.texture.width() as i32),
            height: DevicePixels(frame.texture.height() as i32),
        };
        let size = crop.map_or(texture_size, |crop| crop.min(&texture_size));
        let frame_view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(SurfaceFormats::of(&self.surface_config).view),
            ..Default::default()
        });
        let clear_color = wgpu::Color::TRANSPARENT;
        let keeps_frames = self
            .surface_config
            .usage
            .contains(wgpu::TextureUsages::COPY_DST);
        let rendered = if keeps_frames {
            core.render_changes(scene, &frame.texture, &frame_view, clear_color)
        } else {
            core.render_frame(scene, &frame.texture, &frame_view, size, clear_color, None)
        };
        if let Err(error) = rendered {
            log::error!("{error:#}");
            return false;
        }

        gpui::note_frame_presented(
            core.adapter_info.backend.to_str(),
            &self.surface_config.present_mode,
        );
        let presenting = gpui::enter_frame_stage(gpui::FrameStage::Present);
        core.resources.queue.present(frame);
        drop(presenting);
        #[cfg(not(target_family = "wasm"))]
        core.resources.pipelines.compile_rest(
            &core.resources.device,
            &core.resources.bind_group_layouts,
            &core.adapter_info,
        );
        #[cfg(not(target_family = "wasm"))]
        if core.atlas.take_dropped_textures() {
            core.atlas.schedule_reclaim_poll();
        }
        if shown.record(scene) {
            self.shown = Some(shown);
        }
        true
    }
}

impl WgpuRendererCore {
    fn new(
        context: &WgpuContext,
        atlas: Rc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        Self::new_with_transport(
            context,
            atlas,
            target_format,
            alpha_mode,
            context.uses_texture_instance_data(),
        )
    }

    fn new_with_transport(
        context: &WgpuContext,
        atlas: Rc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        uses_texture_instance_data: bool,
    ) -> Self {
        let device = Arc::clone(&context.device);
        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new();
        let dual_source_blending = context.supports_dual_source_blending();
        let bind_group_layouts =
            Self::create_bind_group_layouts(&device, uses_texture_instance_data);
        let pipelines = WgpuPipelines::new(
            &device,
            context.pipelines(),
            target_format,
            alpha_mode,
            DEPTH16_FORMAT,
            dual_source_blending,
            uses_texture_instance_data,
        );
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let globals_size = std::mem::size_of::<GlobalParams>() as u64;
        let gamma_size = std::mem::size_of::<GammaParams>() as u64;
        let gamma_offset = globals_size.next_multiple_of(uniform_alignment);
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: gamma_offset + gamma_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (
            instance_data,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
        ) = if uses_texture_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE as u64);
            let initial_capacity =
                (INITIAL_INSTANCE_BUFFER_SIZE as u64).min(max_instance_data_size);
            let (instance_data, capacity) =
                Self::create_instance_texture(&device, initial_capacity, max_texture_dimension);
            (
                instance_data,
                capacity,
                max_instance_data_size,
                INSTANCE_TEXTURE_TEXEL_SIZE,
            )
        } else {
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE as u64);
            let initial_capacity = (INITIAL_INSTANCE_BUFFER_SIZE as u64).min(max_buffer_size);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance_buffer"),
                size: initial_capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (
                InstanceData::Storage(buffer),
                initial_capacity,
                max_buffer_size,
                device.limits().min_storage_buffer_offset_alignment as u64,
            )
        };
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: 0,
                        size: NonZeroU64::new(globals_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: NonZeroU64::new(gamma_size),
                    }),
                },
            ],
        });
        let max_texture_size = device.limits().max_texture_dimension_2d;

        Self {
            custom: Default::default(),
            effects: effect::Effects::new(
                &context.adapter,
                &device,
                Arc::clone(&context.pipelines().effects),
            ),
            resources: WgpuResources {
                device,
                queue,
                pipelines,
                bind_group_layouts,
                atlas_sampler,
                atlas_texture_bind_groups: FxHashMap::default(),
                globals_buffer,
                globals_bind_group,
                instance_data,
                path_tiles_bind_group: None,
                instance_bind_groups: FxHashMap::default(),
            },
            atlas,
            gamma_offset,
            instance_data_capacity,
            instance_data_alignment,
            instance_retention: InstanceBufferRetention::new(
                instance_data_capacity,
                max_instance_data_size,
            ),
            #[cfg(test)]
            instance_data_reallocations: 0,
            #[cfg(test)]
            pipeline_compilations: 0,
            uses_texture_instance_data,
            rendering_params,
            is_opaque: false,
            is_bgr: false,
            gamma_dirty: true,
            dual_source_blending,
            transient_attachments: context.supports_transient_attachments(),
            adapter_info: context.adapter.get_info(),
            depth_texture: None,
            kept_frame: None,
            damage: FrameDamage::default(),
            mostly_changed: false,
            target_format,
            max_texture_size,
            group_targets: GroupTargetPool::default(),
            path_scratch: PathScratch::default(),
            instance_scratch: InstanceScratch::default(),
        }
    }

    fn resources(&self) -> &WgpuResources {
        &self.resources
    }

    fn rebuild_pipelines(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) {
        self.kept_frame = None;
        self.rebuild_pipelines_with_depth(
            surface_format,
            alpha_mode,
            self.resources.pipelines.depth_format,
        );
    }

    fn rebuild_pipelines_with_depth(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        depth_format: wgpu::TextureFormat,
    ) {
        self.target_format = surface_format;
        self.resources.pipelines = WgpuPipelines::new(
            &self.resources.device,
            &self.resources.pipelines.shared,
            surface_format,
            alpha_mode,
            depth_format,
            self.dual_source_blending,
            self.uses_texture_instance_data,
        );
    }

    fn use_depth_format(&mut self, depth_format: wgpu::TextureFormat) {
        if self.resources.pipelines.depth_format == depth_format {
            return;
        }
        let surface_format = self.target_format;
        let alpha_mode = self.resources.pipelines.alpha_mode;
        self.rebuild_pipelines_with_depth(surface_format, alpha_mode, depth_format);
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        &mut self.resources
    }

    /// Whether `effect` can be drawn over a frame with `usage` as it is, and how to build what it lacks.
    #[cfg(not(target_family = "wasm"))]
    fn prepare_effect(
        &self,
        effect: &gpui::BackdropEffect,
        usage: wgpu::TextureUsages,
    ) -> (gpui::EffectState, Option<gpui::EffectBuild>) {
        if !self.effects.supports(usage) {
            return (gpui::EffectState::unsupported(), None);
        }
        self.effects
            .state(&self.resources.device, self.target_format, effect)
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        target: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        self.render_frame_damaged(
            scene,
            target,
            target_view,
            size,
            clear_color,
            None,
            None,
            queries,
        )
    }

    fn set_subpixel_layout(&mut self, is_bgr: bool) {
        if self.is_bgr != is_bgr {
            self.is_bgr = is_bgr;
            self.gamma_dirty = true;
        }
        self.damage.reset();
    }

    /// Draws the parts of `scene` in `damage`, or all of it, and then copies `target` to
    /// `copy_to`.
    fn render_frame_damaged(
        &mut self,
        scene: &Scene,
        target: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        damage: Option<&[Bounds<DevicePixels>]>,
        copy_to: Option<&wgpu::Texture>,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.max_texture_size
                && size.height.0 as u32 <= self.max_texture_size,
            "render target size {size:?} exceeds maximum texture dimension {}",
            self.max_texture_size
        );

        // X11 compositors blend windows that have an alpha channel, whatever the alpha mode is.
        let clear_color = if self.is_opaque {
            wgpu::Color::BLACK
        } else {
            clear_color
        };

        self.atlas.before_frame();

        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };
        if self.gamma_dirty {
            self.resources.queue.write_buffer(
                &self.resources.globals_buffer,
                self.gamma_offset,
                bytemuck::bytes_of(&gamma_params),
            );
            self.gamma_dirty = false;
        }

        self.record_frame_damaged(
            scene,
            target,
            target_view,
            size,
            clear_color,
            damage,
            copy_to,
            queries,
        )
        .inspect_err(|_| {
            // Queue writes are staged before encoding; flush them even if the frame fails.
            self.resources.queue.submit(std::iter::empty());
            self.effects.discard_images();
        })
    }

    fn record_frame_damaged(
        &mut self,
        scene: &Scene,
        frame_texture: &wgpu::Texture,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        damage: Option<&[Bounds<DevicePixels>]>,
        copy_to: Option<&wgpu::Texture>,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        self.group_targets.prepare(
            &self.resources.device,
            self.target_format,
            self.max_texture_size,
            scene.composite_groups(),
        )?;
        let recorded = self.record_prepared_frame_damaged(
            scene,
            frame_texture,
            frame_view,
            size,
            clear_color,
            damage,
            copy_to,
            queries,
        );
        let partial = self.instance_scratch.active;
        self.resources
            .atlas_texture_bind_groups
            .retain(|id, group| {
                std::mem::take(&mut group.used)
                    || (partial
                        && self.atlas.texture_generation(*id) == Some(group.texture_generation))
            });
        match recorded {
            Ok(submission) => {
                self.group_targets
                    .retire_submitted(&self.resources.queue, submission);
                Ok(())
            }
            Err(error) => {
                self.group_targets.pool.release_unsubmitted();
                Err(error)
            }
        }
    }

    fn record_prepared_frame_damaged(
        &mut self,
        scene: &Scene,
        frame_texture: &wgpu::Texture,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        damage: Option<&[Bounds<DevicePixels>]>,
        copy_to: Option<&wgpu::Texture>,
        mut queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<Option<wgpu::SubmissionIndex>> {
        let depth_scale = quad_depth_scale(scene.quads.len());
        let depth_format = scene_depth_format(scene, depth_scale);
        self.use_depth_format(depth_format);
        // Эффект может читать пиксели вне изменённой области. Сначала расширяем
        // области отрисовки, затем по ним же отбираем загружаемые пути.
        let mut effects = scene
            .customs
            .iter()
            .filter_map(gpui::PaintCustom::effect)
            .peekable();
        let effects_on = effects.peek().is_some() && self.effects.usable(frame_texture);
        let covered = damage
            .filter(|_| effects_on)
            .map(|regions| effect::cover_reads(scene, regions, size));
        let scissors = redraw_scissors(covered.as_deref().or(damage), size);
        let mut instance_offset = 0;
        let instance_bindings = self
            .write_instances_for_scissors(scene, &mut instance_offset, &scissors)
            .with_context(|| format!("scene too large: {}", scene.summary()))?;
        let globals = GlobalParams {
            viewport_size: [size.width.0 as f32, size.height.0 as f32],
            path_paint_base: instance_bindings.path_tiles.paint_base,
            path_curve_base: instance_bindings.path_tiles.curve_base,
            depth_scale,
            quad_count: instance_bindings.quad_range.len() as u32,
            premultiplied_alpha: self.resources().pipelines.premultiplied_alpha as u32,
            quad_base: instance_bindings.quad_range.start as u32,
        };
        self.resources().queue.write_buffer(
            &self.resources().globals_buffer,
            0,
            bytemuck::bytes_of(&globals),
        );
        self.ensure_depth_texture(frame_texture.size(), depth_format);
        let depth_view = self
            .depth_texture
            .as_ref()
            .context("depth texture missing")?
            .view
            .clone();
        debug_assert_eq!(instance_bindings.quads.first_instance, 0);

        let mut encoder =
            self.resources()
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("main_encoder"),
                });

        let can_sample = effect::can_sample(frame_texture, self.target_format, size);
        let needs_snapshot =
            effects_on && effects.any(|placed| effect::reads_copy(&placed.effect, can_sample));
        self.effects.begin_frame(
            &self.resources.device,
            effects_on,
            needs_snapshot.then_some((frame_texture, size)),
        );
        for scissor in scissors {
            self.encode_scene(
                &mut encoder,
                scene,
                &instance_bindings,
                frame_texture,
                frame_view,
                &depth_view,
                size,
                depth_scale,
                clear_color,
                effects_on,
                scissor,
                &mut queries,
            )?;
        }
        if damage.is_none() {
            self.effects.release_unused();
        }
        if let Some(target) = copy_to {
            encoder.copy_texture_to_texture(
                frame_texture.as_image_copy(),
                target.as_image_copy(),
                frame_texture.size(),
            );
        }
        let _stage = gpui::enter_frame_stage(gpui::FrameStage::Submit);

        Ok(self
            .resources()
            .queue
            .submit(std::iter::once(encoder.finish())))
    }

    /// Draws the part of `scene` in `scissor`, or all of it.
    fn encode_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        frame_texture: &wgpu::Texture,
        frame_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        depth_scale: f32,
        clear_color: wgpu::Color,
        effects_on: bool,
        scissor: Option<Scissor>,
        queries: &mut Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        // A pass draws only its own opaque quads ahead of the rest, so that no effect sees a quad that belongs
        // above it. These are the ends of those ranges, one for each effect.
        let runs_effect = |custom: &gpui::PaintCustom| {
            effects_on
                && custom.effect().is_some_and(|placed| {
                    effect::effect_scissor_in(placed, size, scissor).is_some()
                })
        };
        let mut effect_quads = scene
            .customs
            .iter()
            .filter(|custom| runs_effect(custom))
            .map(|custom| {
                scene
                    .quads
                    .partition_point(|quad| quad.order <= custom.order)
            });
        let mut painted = effect_quads.next().unwrap_or(scene.quads.len());

        let damage_rect = scissor.map(DamageRect::from_scissor);
        let compacted = self.instance_scratch.active;
        let instance_damage = if instance_bindings.single_scissor {
            None
        } else {
            damage_rect
        };

        let needed_pipelines = self.resources.pipelines.needed_for_frame(
            scene,
            instance_bindings.path_tiles.tiles.bind_group.is_some(),
            scissor.is_some(),
            clear_color,
        );
        let compiled_pipelines = self.resources.pipelines.ensure(
            &self.resources.device,
            &self.resources.bind_group_layouts,
            needed_pipelines,
        );
        #[cfg(test)]
        {
            self.pipeline_compilations = self
                .pipeline_compilations
                .saturating_add(compiled_pipelines);
        }
        #[cfg(not(test))]
        let _ = compiled_pipelines;

        {
            let color_load = if scissor.is_some() {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(clear_color)
            };
            let mut pass =
                begin_scene_pass(encoder, frame_view, depth_view, size, color_load, queries);
            if let Some((x, y, w, h)) = scissor {
                pass.set_scissor_rect(x, y, w, h);
            }
            pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
            self.draw_opaque_quads(
                &scene.quads,
                0..painted,
                damage_rect,
                instance_bindings,
                &mut pass,
            );
            if let Some((x, y, w, h)) = scissor {
                // The quads above an effect aren't drawn yet, and it would read what they will hide.
                for (x, y, w, h) in uncovered(&scene.quads[..painted], (x, y, w, h)) {
                    let pipeline = if clear_color.a >= 1.0 {
                        self.resources()
                            .pipelines
                            .clear_opaque
                            .as_ref()
                            .expect("clear_opaque pipeline compiled")
                    } else {
                        self.resources()
                            .pipelines
                            .clear_transparent
                            .as_ref()
                            .expect("clear_transparent pipeline compiled")
                    };
                    // The depth test skips the pixels that opaque quads already drew.
                    pass.set_pipeline(pipeline);
                    pass.set_scissor_rect(x, y, w, h);
                    pass.draw(0..4, 0..1);
                }
                pass.set_scissor_rect(x, y, w, h);
                pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
            }

            let viewport_width = size.width.0 as f32;
            let viewport_height = size.height.0 as f32;
            let mut quad_cursor: u32 = 0;
            let mut path_tile_cursor = 0;
            let mut last_depth: Option<(f32, f32)> = None;
            for batch in scene.batches() {
                // Quad shaders assign each quad its own depth.
                // In every other batch type, the depth is fixed to the position of the quad cursor.
                let (minimum_depth, maximum_depth) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                    (0.0, 1.0)
                } else {
                    let depth = quad_depth(quad_cursor, depth_scale);
                    (depth, depth)
                };
                if last_depth != Some((minimum_depth, maximum_depth)) {
                    pass.set_viewport(
                        0.0,
                        0.0,
                        viewport_width,
                        viewport_height,
                        minimum_depth,
                        maximum_depth,
                    );
                    last_depth = Some((minimum_depth, maximum_depth));
                }

                match batch {
                    PrimitiveBatch::Quads(range) => {
                        quad_cursor += range.len() as u32;
                        let range = instance_bindings.quad_instance_range(range);
                        Self::draw_instances_visible(
                            &mut self.resources,
                            None,
                            &instance_bindings.quads,
                            |p| p.quads.as_ref().expect("quads pipeline compiled"),
                            &scene.quads[instance_bindings.quad_range.clone()],
                            range,
                            damage_rect,
                            |q| (q.bounds, &q.content_mask),
                            &mut pass,
                        );
                    }
                    PrimitiveBatch::Shadows(range) => {
                        let (items, range) = self.instance_scratch.shadows.slice_and_range(
                            compacted,
                            &scene.shadows,
                            range,
                        );
                        Self::draw_instances_visible(
                            &mut self.resources,
                            None,
                            &instance_bindings.shadows,
                            |p| p.shadows.as_ref().expect("shadows pipeline compiled"),
                            items,
                            range,
                            instance_damage,
                            |s| (s.bounds, &s.content_mask),
                            &mut pass,
                        );
                    }
                    PrimitiveBatch::Paths(range) => {
                        let shared = instance_bindings
                            .shared_paths
                            .as_ref()
                            .map(|paths| &paths[range.clone()]);
                        let mut bound = false;
                        path_tile_cursor = for_each_visible_path_tile_run(
                            &scene.paths[range],
                            path_tile_cursor,
                            damage_rect,
                            shared,
                            |run| {
                                if !bound {
                                    pass.set_pipeline(
                                        self.resources()
                                            .pipelines
                                            .path_tiles
                                            .as_ref()
                                            .expect("path_tiles pipeline compiled"),
                                    );
                                    pass.set_bind_group(
                                        1,
                                        instance_bindings.path_tiles.tiles.bind_group.as_ref(),
                                        &[],
                                    );
                                    bound = true;
                                }
                                let range = instance_range(run);
                                pass.draw(
                                    0..4,
                                    instance_bindings.path_tiles.tiles.first_instance + range.start
                                        ..instance_bindings.path_tiles.tiles.first_instance
                                            + range.end,
                                );
                            },
                        );
                    }
                    PrimitiveBatch::Underlines(range) => {
                        let (items, range) = self.instance_scratch.underlines.slice_and_range(
                            compacted,
                            &scene.underlines,
                            range,
                        );
                        Self::draw_instances_visible(
                            &mut self.resources,
                            None,
                            &instance_bindings.underlines,
                            |p| p.underlines.as_ref().expect("underlines pipeline compiled"),
                            items,
                            range,
                            instance_damage,
                            |u| (u.bounds, &u.content_mask),
                            &mut pass,
                        );
                    }
                    PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                        let (items, range) = self
                            .instance_scratch
                            .monochrome_sprites
                            .slice_and_range(compacted, &scene.monochrome_sprites, range);
                        Self::draw_instances_visible(
                            &mut self.resources,
                            Some((&self.atlas, texture_id)),
                            &instance_bindings.monochrome_sprites,
                            |p| {
                                p.mono_sprites
                                    .as_ref()
                                    .expect("mono_sprites pipeline compiled")
                            },
                            items,
                            range,
                            instance_damage,
                            |s| (s.transformation.transform_bounds(s.bounds), &s.content_mask),
                            &mut pass,
                        );
                    }
                    PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                        let (items, range) = self
                            .instance_scratch
                            .subpixel_sprites
                            .slice_and_range(compacted, &scene.subpixel_sprites, range);
                        Self::draw_instances_visible(
                            &mut self.resources,
                            Some((&self.atlas, texture_id)),
                            &instance_bindings.subpixel_sprites,
                            |p| {
                                p.subpixel_sprites
                                    .as_ref()
                                    .or(p.mono_sprites.as_ref())
                                    .expect("subpixel or monochrome sprite pipeline compiled")
                            },
                            items,
                            range,
                            instance_damage,
                            |s| (s.transformation.transform_bounds(s.bounds), &s.content_mask),
                            &mut pass,
                        );
                    }
                    PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                        let (items, range) = self
                            .instance_scratch
                            .polychrome_sprites
                            .slice_and_range(compacted, &scene.polychrome_sprites, range);
                        Self::draw_instances_visible(
                            &mut self.resources,
                            Some((&self.atlas, texture_id)),
                            &instance_bindings.polychrome_sprites,
                            |p| {
                                p.poly_sprites
                                    .as_ref()
                                    .expect("poly_sprites pipeline compiled")
                            },
                            items,
                            range,
                            instance_damage,
                            |s| (s.bounds, &s.content_mask),
                            &mut pass,
                        );
                    }
                    PrimitiveBatch::Customs(range) => {
                        for run in scene.customs[range]
                            .chunk_by(|a, b| a.order == b.order && runs_effect(a) == runs_effect(b))
                        {
                            if !run.first().is_some_and(runs_effect) {
                                custom::draw(
                                    run,
                                    &mut pass,
                                    size,
                                    self.target_format,
                                    self.max_texture_size,
                                    minimum_depth,
                                    scissor,
                                );
                                continue;
                            }
                            end_scene_pass(pass, queries);
                            let start = painted;
                            let mut effects = Vec::with_capacity(run.len());
                            for custom in run {
                                effects.extend(custom.effect());
                                painted = effect_quads.next().unwrap_or(scene.quads.len());
                            }
                            let frame = effect::Frame {
                                texture: frame_texture,
                                view: frame_view,
                                view_format: self.target_format,
                                size,
                                scissor,
                            };
                            for group in effect::groups(&effects) {
                                self.effects.run(
                                    &self.resources.device,
                                    &self.resources.queue,
                                    encoder,
                                    &frame,
                                    group,
                                )?;
                            }
                            pass = begin_scene_pass(
                                encoder,
                                frame_view,
                                depth_view,
                                size,
                                wgpu::LoadOp::Load,
                                queries,
                            );
                            if let Some((x, y, w, h)) = scissor {
                                pass.set_scissor_rect(x, y, w, h);
                            }
                            pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
                            self.draw_opaque_quads(
                                &scene.quads,
                                start..painted,
                                damage_rect,
                                instance_bindings,
                                &mut pass,
                            );
                        }
                        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
                        if let Some((x, y, w, h)) = scissor {
                            pass.set_scissor_rect(x, y, w, h);
                        }
                        last_depth = None;
                    }
                    // Surfaces are macOS-only for video playback and are not
                    // implemented by the WGPU renderer.
                    PrimitiveBatch::Surfaces(_surfaces) => {}
                    // Native views are only composited by the Metal renderer.
                    PrimitiveBatch::NativeViews(_) => {}
                }
            }
            end_scene_pass(pass, queries);
        }
        Ok(())
    }

    /// Draws the opaque ones of `quads[range]`, front to back.
    fn draw_opaque_quads(
        &self,
        quads: &[gpui::Quad],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let quads = &quads[instance_bindings.quad_range.clone()];
        let range = instance_bindings.quad_instance_range(range);
        self.draw_opaque_quad_pipeline(
            quads,
            range.clone(),
            damage,
            instance_bindings,
            self.resources().pipelines.opaque_quads.as_ref(),
            is_opaque_solid_quad,
            pass,
        );
        self.draw_opaque_quad_pipeline(
            quads,
            range,
            damage,
            instance_bindings,
            self.resources().pipelines.opaque_gradients.as_ref(),
            is_non_solid_quad,
            pass,
        );
    }

    fn draw_opaque_quad_pipeline(
        &self,
        quads: &[gpui::Quad],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        pipeline: Option<&wgpu::RenderPipeline>,
        predicate: fn(&gpui::Quad) -> bool,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        let slice = &quads[range.clone()];
        let Some(first_rel) = slice.iter().position(predicate) else {
            return;
        };
        let last_rel = slice
            .iter()
            .rposition(predicate)
            .expect("slice contains at least one matching quad");
        let trimmed = (range.start + first_rel)..(range.start + last_rel + 1);

        let quad_count = quads.len();
        // `vs_opaque_quad` and `vs_opaque_gradient` index quads in reverse order for front-to-back early-Z.
        let instances = quad_count - trimmed.end..quad_count - trimmed.start;
        let mut bound = false;
        let mut emit_run = |run: Range<usize>| {
            if !bound {
                pass.set_pipeline(pipeline.expect("opaque quad pipeline compiled"));
                pass.set_bind_group(1, instance_bindings.quads.bind_group.as_ref(), &[]);
                bound = true;
            }
            let range = instance_range(run);
            pass.draw(
                0..4,
                instance_bindings.quads.first_instance + range.start
                    ..instance_bindings.quads.first_instance + range.end,
            );
        };
        let Some(rect) = damage else {
            emit_run(instances);
            return;
        };
        let mut run: Option<Range<usize>> = None;
        for instance_id in instances {
            let quad = &quads[quad_count - 1 - instance_id];
            if rect.intersects_clipped(quad.bounds, &quad.content_mask) {
                if predicate(quad) {
                    match &mut run {
                        Some(active) => active.end = instance_id + 1,
                        None => run = Some(instance_id..instance_id + 1),
                    }
                }
            } else if let Some(active) = run.take() {
                emit_run(active);
            }
        }
        if let Some(active) = run {
            emit_run(active);
        }
    }

    fn ensure_depth_texture(&mut self, size: wgpu::Extent3d, format: wgpu::TextureFormat) {
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.texture.size() == size
            && depth_texture.texture.format() == format
        {
            return;
        }
        self.depth_texture = None;
        let usage = if self.transient_attachments {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let texture = self
            .resources()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth_texture"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_texture = Some(DepthTexture { texture, view });
    }

    #[cfg(all(test, not(target_family = "wasm")))]
    fn write_instances(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        self.write_instances_for_scissors(scene, instance_offset, &[None])
    }

    fn write_instances_for_scissors(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
        scissors: &[Option<Scissor>],
    ) -> Result<InstanceBindings> {
        let mut path_scratch = std::mem::take(&mut self.path_scratch);
        let shared_paths = path_scratch.prepare_scissors(&scene.paths, scissors);
        let partial = scissors.iter().all(Option::is_some);
        let mut scratch = std::mem::take(&mut self.instance_scratch);
        if partial {
            let regions = scissors
                .iter()
                .flatten()
                .copied()
                .map(DamageRect::from_scissor)
                .collect::<SmallVec<[DamageRect; MAX_DAMAGE_REGIONS]>>();
            scratch.prepare(scene, &regions, PartialQuads::Span);
        } else {
            scratch.deactivate();
        }
        let result = self.write_instances_with_paths(
            &path_scratch,
            shared_paths,
            instance_offset,
            scratch.slices(scene),
            partial && scissors.len() == 1,
        );
        scratch.finish_frame();
        self.instance_scratch = scratch;
        path_scratch.finish_frame();
        self.path_scratch = path_scratch;
        result
    }

    fn write_instances_with_paths(
        &mut self,
        path_scratch: &PathScratch,
        shared_paths: Option<Vec<bool>>,
        instance_offset: &mut u64,
        slices: InstanceSlices<'_>,
        single_scissor: bool,
    ) -> Result<InstanceBindings> {
        let frame_bytes = self.frame_instance_data_bytes_for_slices(path_scratch, &slices);
        self.prepare_instance_data_for_frame(frame_bytes)?;
        let mut upload = InstanceUpload {
            offset: instance_offset,
            frame_bytes,
            staging: None,
        };
        let bindings = InstanceBindings {
            quads: self.write_instance_binding("quads_bind_group", &mut upload, slices.quads)?,
            quad_range: slices.quad_base..slices.quad_base + slices.quads.len(),
            shadows: self.write_instance_binding(
                "shadows_bind_group",
                &mut upload,
                slices.shadows,
            )?,
            path_tiles: self.write_path_tiles(path_scratch, &mut upload)?,
            shared_paths,
            underlines: self.write_instance_binding(
                "underlines_bind_group",
                &mut upload,
                slices.underlines,
            )?,
            monochrome_sprites: self.write_instance_binding(
                "monochrome_sprites_bind_group",
                &mut upload,
                slices.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_instance_binding(
                "subpixel_sprites_bind_group",
                &mut upload,
                slices.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_instance_binding(
                "polychrome_sprites_bind_group",
                &mut upload,
                slices.polychrome_sprites,
            )?,
            single_scissor,
        };
        if let Some(staging) = &upload.staging {
            debug_assert_eq!(*upload.offset, staging.len() as u64);
        }
        Ok(bindings)
    }

    fn create_texture_bind_group(
        resources: &WgpuResources,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    fn prepare_sprite_texture(
        resources: &mut WgpuResources,
        atlas: &WgpuAtlas,
        texture_id: AtlasTextureId,
    ) {
        let cached = resources.atlas_texture_bind_groups.get_mut(&texture_id);
        if let Some(cached) = cached
            && (cached.used
                || atlas.texture_generation(texture_id) == Some(cached.texture_generation))
        {
            cached.used = true;
            return;
        }

        let Some(texture_info) = atlas.get_texture_info(texture_id) else {
            resources.atlas_texture_bind_groups.remove(&texture_id);
            return;
        };
        let bind_group = Self::create_texture_bind_group(
            resources,
            "atlas_texture_bind_group",
            &texture_info.view,
        );
        resources.atlas_texture_bind_groups.insert(
            texture_id,
            CachedTextureBindGroup {
                texture_generation: texture_info.generation,
                bind_group,
                used: true,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_instances_visible<T>(
        resources: &mut WgpuResources,
        atlas: Option<(&WgpuAtlas, AtlasTextureId)>,
        instances: &InstanceBinding,
        pipeline: fn(&WgpuPipelines) -> &wgpu::RenderPipeline,
        items: &[T],
        range: Range<usize>,
        damage: Option<DamageRect>,
        mut bounds: impl FnMut(&T) -> (Bounds<ScaledPixels>, &gpui::ContentMask<ScaledPixels>),
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        let texture = match atlas {
            Some((atlas, id)) => {
                Self::prepare_sprite_texture(resources, atlas, id);
                match resources.atlas_texture_bind_groups.get(&id) {
                    Some(texture) => Some(texture),
                    // The atlas has released this texture; the batch belongs to a stale
                    // paint that will be replaced once its view re-renders.
                    None => return,
                }
            }
            None => None,
        };
        let pipeline = pipeline(&resources.pipelines);
        let mut bound = false;
        for_each_visible_run(
            items,
            range,
            damage,
            |item| {
                let (rect, mask) = bounds(item);
                damage_intersects_clipped(damage, rect, mask)
            },
            |run| {
                if !bound {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(1, instances.bind_group.as_ref(), &[]);
                    if let Some(texture) = texture {
                        pass.set_bind_group(2, &texture.bind_group, &[]);
                    }
                    bound = true;
                }
                let range = instance_range(run);
                pass.draw(
                    0..4,
                    instances.first_instance + range.start..instances.first_instance + range.end,
                );
            },
        );
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    /// The alignment of an allocation of `byte_len` bytes of `stride`-sized
    /// records, and the bytes it takes up from that aligned offset.
    fn instance_allocation_layout(&self, stride: u64, byte_len: u64) -> (u64, u64) {
        // wgpu rejects bindings too small for one record, including empty arrays in a bound
        // path group.
        let size = byte_len.max(stride);
        if self.uses_texture_instance_data {
            // The texture transport has no binding offset: the shader indexes
            // the instance texture absolutely, so each allocation must start on
            // a whole instance (a stride multiple) and a whole texel, and must
            // end on a texel boundary so the zero padding of its final partial
            // texel cannot overlap the next allocation.
            (
                least_common_multiple(self.instance_data_alignment, stride),
                size.next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE),
            )
        } else {
            (self.instance_data_alignment.max(1), size)
        }
    }

    fn advance_instance_offset<T>(&self, offset: u64, instances: &[T]) -> Option<u64> {
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let byte_len = std::mem::size_of_val(instances) as u64;
        let (alignment, allocation_size) = self.instance_allocation_layout(stride, byte_len);
        offset
            .checked_next_multiple_of(alignment)?
            .checked_add(allocation_size)
    }

    fn advance_primitive_offset<T>(&self, offset: u64, instances: &[T]) -> Option<u64> {
        if instances.is_empty() {
            return Some(offset);
        }
        self.advance_instance_offset(offset, instances)
    }

    fn advance_path_offset(&self, offset: u64, paths: &PathScratch) -> Option<u64> {
        if paths.tiles.is_empty() {
            return Some(offset);
        }
        let offset = self.advance_instance_offset(offset, &paths.paints)?;
        let offset = self.advance_instance_offset(offset, &paths.curves)?;
        self.advance_instance_offset(offset, &paths.tiles)
    }

    #[cfg(test)]
    fn frame_instance_data_bytes(&self, scene: &Scene, path_scratch: &PathScratch) -> Option<u64> {
        self.frame_instance_data_bytes_for_slices(path_scratch, &InstanceSlices::from_scene(scene))
    }

    fn frame_instance_data_bytes_for_slices(
        &self,
        path_scratch: &PathScratch,
        slices: &InstanceSlices<'_>,
    ) -> Option<u64> {
        let offset = self.advance_primitive_offset(0, slices.quads)?;
        let offset = self.advance_primitive_offset(offset, slices.shadows)?;
        let offset = self.advance_path_offset(offset, path_scratch)?;
        let offset = self.advance_primitive_offset(offset, slices.underlines)?;
        let offset = self.advance_primitive_offset(offset, slices.monochrome_sprites)?;
        let offset = self.advance_primitive_offset(offset, slices.subpixel_sprites)?;
        self.advance_primitive_offset(offset, slices.polychrome_sprites)
    }

    fn prepare_instance_data_for_frame(&mut self, frame_bytes: Option<u64>) -> Result<()> {
        let Some(required_bytes) = frame_bytes else {
            self.instance_retention.reset();
            return Ok(());
        };

        if required_bytes > self.instance_data_capacity {
            self.instance_retention.reset();
            let max_size = self.instance_retention.max_capacity;
            if self.instance_data_capacity < max_size {
                self.grow_instance_data(required_bytes.min(max_size))?;
            }
            return Ok(());
        }

        if let Some(target) = self
            .instance_retention
            .shrink_power_of_two(required_bytes, self.instance_data_capacity)
        {
            let resulting_capacity = if self.uses_texture_instance_data {
                let max_dim = self.resources.device.limits().max_texture_dimension_2d;
                Self::instance_texture_dimensions(target, max_dim).2
            } else {
                target
            };
            if resulting_capacity < self.instance_data_capacity {
                log::debug!(
                    "instance data shrunk from {} to {resulting_capacity}",
                    self.instance_data_capacity
                );
                self.reallocate_instance_data(target);
            }
        }
        Ok(())
    }

    fn write_instance_data<T>(
        &mut self,
        upload: &mut InstanceUpload<'_>,
        instances: &[T],
    ) -> Result<InstanceAllocation> {
        let data = unsafe { Self::instance_bytes(instances) };
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, data.len() as u64);
        let previous = *upload.offset;
        let mut offset = previous.next_multiple_of(alignment);
        if offset + allocation_size > self.instance_data_capacity {
            self.grow_instance_data(allocation_size)?;
            offset = 0;
        }
        *upload.offset = offset + allocation_size;

        let first_instance = if self.uses_texture_instance_data {
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?
        } else {
            0
        };

        let resources = self.resources();
        if !data.is_empty() {
            match &resources.instance_data {
                InstanceData::Storage(buffer) => {
                    if let Some(size) = InstanceUpload::staging_size(
                        previous,
                        allocation_size,
                        upload.frame_bytes.take(),
                        self.instance_data_capacity,
                    ) {
                        upload.staging = resources.queue.write_buffer_with(buffer, 0, size);
                    }
                    if let Some(staging) = &mut upload.staging {
                        let start = offset as usize;
                        staging
                            .slice(start..start + data.len())
                            .copy_from_slice(data);
                    } else {
                        resources.queue.write_buffer(buffer, offset, data);
                    }
                }
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(resources, offset, data)
                }
            }
        }
        Ok(InstanceAllocation {
            offset,
            size: (data.len() as u64).max(stride),
            first_instance,
        })
    }

    fn instance_binding_resource(
        &self,
        allocation: &InstanceAllocation,
    ) -> wgpu::BindingResource<'_> {
        match &self.resources().instance_data {
            InstanceData::Storage(buffer) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: allocation.offset,
                size: NonZeroU64::new(allocation.size),
            }),
            InstanceData::Texture { view, .. } => wgpu::BindingResource::TextureView(view),
        }
    }

    fn write_instance_binding<T>(
        &mut self,
        label: &'static str,
        upload: &mut InstanceUpload<'_>,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        if instances.is_empty() {
            return Ok(InstanceBinding::default());
        }
        let allocation = self.write_instance_data(upload, instances)?;
        let resources = self.resources();
        // Draw ranges limit the shader's reads. A shorter array at the same offset
        // still fits the bound range. Texture bindings always cover the whole view.
        if let Some((offset, size, group)) = resources.instance_bind_groups.get(label)
            && (self.uses_texture_instance_data
                || (*offset == allocation.offset && *size >= allocation.size))
        {
            return Ok(InstanceBinding {
                bind_group: Some(group.clone()),
                first_instance: allocation.first_instance,
            });
        }
        let bind_group = resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.instances,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.instance_binding_resource(&allocation),
                }],
            });
        self.resources_mut().instance_bind_groups.insert(
            label,
            (allocation.offset, allocation.size, bind_group.clone()),
        );
        Ok(InstanceBinding {
            bind_group: Some(bind_group),
            first_instance: allocation.first_instance,
        })
    }

    fn write_path_tiles(
        &mut self,
        path_scratch: &PathScratch,
        upload: &mut InstanceUpload<'_>,
    ) -> Result<PathTileBinding> {
        if path_scratch.tiles.is_empty() {
            return Ok(PathTileBinding::default());
        }
        // All three arrays are bound together, so they must not be split by a
        // grow partway through.
        let end_offset = self
            .advance_path_offset(*upload.offset, path_scratch)
            .context("path tile instance data size overflowed")?;
        if end_offset > self.instance_data_capacity {
            let from_zero = self
                .advance_path_offset(0, path_scratch)
                .context("path tile instance data size overflowed")?;
            self.grow_instance_data(from_zero)?;
            *upload.offset = 0;
        }

        let paints = self.write_instance_data(upload, &path_scratch.paints)?;
        let curves = self.write_instance_data(upload, &path_scratch.curves)?;
        let tiles = self.write_instance_data(upload, &path_scratch.tiles)?;

        let resources = self.resources();
        let binding = |bind_group| PathTileBinding {
            tiles: InstanceBinding {
                bind_group: Some(bind_group),
                first_instance: tiles.first_instance,
            },
            paint_base: paints.first_instance,
            curve_base: curves.first_instance,
        };
        let ranges = [&tiles, &curves, &paints].map(|a| (a.offset, a.size));
        if let Some((cached, group)) = &resources.path_tiles_bind_group
            && (self.uses_texture_instance_data
                || cached
                    .iter()
                    .zip(ranges)
                    .all(|(&(offset, size), (start, len))| offset == start && size >= len))
        {
            return Ok(binding(group.clone()));
        }
        let bind_group = if self.uses_texture_instance_data {
            resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("path_tiles_bind_group"),
                    layout: &resources.bind_group_layouts.path_tiles,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.instance_binding_resource(&tiles),
                    }],
                })
        } else {
            resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("path_tiles_bind_group"),
                    layout: &resources.bind_group_layouts.path_tiles,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.instance_binding_resource(&tiles),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.instance_binding_resource(&curves),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.instance_binding_resource(&paints),
                        },
                    ],
                })
        };
        self.resources_mut().path_tiles_bind_group = Some((ranges, bind_group.clone()));
        Ok(binding(bind_group))
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        while byte_offset < data.len() {
            let remaining_bytes = data.len() - byte_offset;
            let texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE
                + byte_offset as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let (origin, extent, byte_count) = match Self::instance_texture_write(
                *width,
                *height,
                texel_offset,
                remaining_bytes,
            ) {
                Ok(write) => write,
                Err(y) => {
                    // При тихом усечении оставшиеся экземпляры прочитали бы старые данные.
                    debug_assert!(
                        false,
                        "instance texture write out of bounds: row {y} >= height {}",
                        *height
                    );
                    log::error!(
                        "instance texture write out of bounds; dropping {remaining_bytes} bytes of instance data"
                    );
                    return;
                }
            };

            let mut final_texel;
            let mut bytes = &data[byte_offset..byte_offset + byte_count];
            if byte_count < INSTANCE_TEXTURE_TEXEL_SIZE as usize {
                final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
                final_texel[..byte_count].copy_from_slice(bytes);
                bytes = &final_texel;
            }
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(extent.width * INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: (extent.height > 1).then_some(extent.height),
                },
                extent,
            );
            byte_offset += byte_count;
        }
    }

    fn instance_texture_write(
        width: u32,
        height: u32,
        texel_offset: u64,
        remaining_bytes: usize,
    ) -> Result<(wgpu::Origin3d, wgpu::Extent3d, usize), u64> {
        let x = (texel_offset % u64::from(width)) as u32;
        let y = texel_offset / u64::from(width);
        if y >= u64::from(height) {
            return Err(y);
        }

        let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
        let copy_width = complete_texels.min(u64::from(width - x)).max(1);
        let copy_height = if x == 0 {
            (complete_texels / u64::from(width))
                .min(u64::from(height) - y)
                .max(1)
        } else {
            1
        };
        let byte_count = (copy_width * copy_height * INSTANCE_TEXTURE_TEXEL_SIZE)
            .min(remaining_bytes as u64) as usize;
        Ok((
            wgpu::Origin3d {
                x,
                y: y as u32,
                z: 0,
            },
            wgpu::Extent3d {
                width: copy_width as u32,
                height: copy_height as u32,
                depth_or_array_layers: 1,
            },
            byte_count,
        ))
    }

    fn reallocate_instance_data(&mut self, capacity: u64) {
        #[cfg(test)]
        {
            self.instance_data_reallocations = self.instance_data_reallocations.saturating_add(1);
        }
        let uses_texture_instance_data = self.uses_texture_instance_data;
        let resources = self.resources_mut();
        resources.instance_bind_groups.clear();
        resources.path_tiles_bind_group = None;
        if uses_texture_instance_data {
            let max_texture_dimension = resources.device.limits().max_texture_dimension_2d;
            let (instance_data, actual_capacity) =
                Self::create_instance_texture(&resources.device, capacity, max_texture_dimension);
            resources.instance_data = instance_data;
            self.instance_data_capacity = actual_capacity;
        } else {
            resources.instance_data =
                InstanceData::Storage(resources.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instance_buffer"),
                    size: capacity,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.instance_data_capacity = capacity;
        }
    }

    fn grow_instance_data(&mut self, required: u64) -> Result<()> {
        let capacity = self.instance_retention.grow_power_of_two(
            self.instance_data_capacity,
            self.instance_data_capacity,
            required,
        )?;
        log::debug!(
            "instance data grown from {} to {capacity}",
            self.instance_data_capacity
        );
        // Bind groups created earlier in the frame keep the previous buffer or
        // texture alive, so allocations written before the grow remain valid;
        // only subsequent writes land in the new allocation.
        self.reallocate_instance_data(capacity);
        Ok(())
    }

    fn release_surface_attachments(&mut self) {
        self.depth_texture = None;
        self.kept_frame = None;
        self.group_targets.release_unused(&self.resources.device);
        self.path_scratch.release();
        self.instance_scratch.release();
        self.effects.release_temporaries();
    }

    /// Drops the textures and buffers that frames share, after a GPU error. When one can't be
    /// allocated, wgpu still returns an object of the requested size, and every frame that uses
    /// it fails.
    fn discard_allocations(&mut self) {
        self.release_surface_attachments();
        self.effects.discard_images();
        self.reallocate_instance_data(self.instance_retention.min_capacity);
    }

    /// Drops the images and buffers that frames reuse, so that the next one uploads them again.
    fn forget_uploads(&mut self) {
        self.atlas.clear();
        self.discard_allocations();
        self.gamma_dirty = true;
    }
}

#[cfg_attr(
    any(target_os = "linux", target_os = "freebsd"),
    expect(unreachable_pub, reason = "`WindowRenderer` wraps it")
)]
impl SurfaceRenderer {
    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        self.shown = None;
        self.state = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready { mut core, surface } => {
                drop(surface);
                core.release_surface_attachments();
                RendererState::Unconfigured { core }
            }
            state @ (RendererState::Unconfigured { .. } | RendererState::Released) => state,
        };
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window).  Keeps the device, queue, atlas, and
    /// all pipelines intact so cached `AtlasTextureId`s remain valid.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            !matches!(self.state, RendererState::Released),
            "Cannot replace the surface: GPU resources have been released"
        );
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;
        self.replace_surface_raw(window_handle.as_raw(), config, instance)
    }

    #[cfg(not(target_family = "wasm"))]
    fn replace_surface_raw(
        &mut self,
        window_handle: raw_window_handle::RawWindowHandle,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            !matches!(self.state, RendererState::Released),
            "Cannot replace the surface: GPU resources have been released"
        );

        let surface = create_surface(instance, window_handle)?;

        let width = positive_surface_dim(config.size.width.0)
            .min(self.max_texture_size)
            .max(1);
        let height = positive_surface_dim(config.size.height.0)
            .min(self.max_texture_size)
            .max(1);

        let mut next_config = self.surface_config.clone();
        let mut next_transparent_alpha = self.transparent_alpha_mode;
        let mut next_opaque_alpha = self.opaque_alpha_mode;
        next_config.width = width;
        next_config.height = height;
        next_config.alpha_mode = if config.transparent {
            next_transparent_alpha
        } else {
            next_opaque_alpha
        };
        if let Some(mode) = config.preferred_present_mode {
            next_config.present_mode = mode;
        }
        if let Some(shared) = &self.context
            && let Some(context) = shared.borrow().as_ref()
        {
            let capabilities = surface.get_capabilities(&context.adapter);
            let view_formats_supported = context
                .adapter
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::SURFACE_VIEW_FORMATS);
            let device_type = context.adapter.get_info().device_type;
            fit_surface_config(
                &mut next_config,
                &mut next_transparent_alpha,
                &mut next_opaque_alpha,
                config.transparent,
                &capabilities,
                view_formats_supported,
                device_type,
            )?;
        }

        self.install_replaced_surface(
            surface,
            next_config,
            next_transparent_alpha,
            next_opaque_alpha,
            config.transparent,
        );
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn install_replaced_surface(
        &mut self,
        surface: wgpu::Surface<'static>,
        next_config: wgpu::SurfaceConfiguration,
        next_transparent_alpha: wgpu::CompositeAlphaMode,
        next_opaque_alpha: wgpu::CompositeAlphaMode,
        transparent: bool,
    ) {
        let mut core = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready {
                mut core,
                surface: old_surface,
            } => {
                drop(old_surface);
                core.release_surface_attachments();
                core
            }
            RendererState::Unconfigured { core } => core,
            RendererState::Released => unreachable!("checked before replacing surface"),
        };
        core.damage.reset();
        let next_view_format = SurfaceFormats::of(&next_config).view;
        if next_view_format != core.target_format
            || next_config.alpha_mode != core.resources.pipelines.alpha_mode
        {
            core.rebuild_pipelines(next_view_format, next_config.alpha_mode);
        }
        surface.configure(&core.resources.device, &next_config);
        self.shown = None;
        self.surface_config = next_config;
        self.drawn_size = config_size(&self.surface_config);
        self.transparent_alpha_mode = next_transparent_alpha;
        self.opaque_alpha_mode = next_opaque_alpha;
        self.transparent = transparent;
        self.state = RendererState::Ready {
            surface: surface.into(),
            core,
        };
        self.surface_lost = false;
    }

    pub fn destroy(&mut self) {
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.state = RendererState::Released;
    }

    /// Returns true if the GPU device or the window's surface was lost and recovery is needed.
    pub fn device_lost(&self) -> bool {
        self.surface_lost || self.device_errors.device_lost()
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Makes the next frame upload everything that it draws with.
    ///
    /// Call this after the computer slept. NVIDIA's driver for Linux can lose what textures and
    /// buffers hold in this time, and it doesn't report a lost device.
    #[doc(hidden)]
    pub fn forget_uploads(&mut self) {
        self.shown = None;
        if let Some(core) = self.core_mut() {
            core.forget_uploads();
        }
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context, or from a
    /// lost surface by recreating the renderer with a new surface.
    ///
    /// Call this after detecting `device_lost()` returns true.
    ///
    /// This method coordinates recovery across multiple windows:
    /// - The first window to call this will recreate the shared context
    /// - Subsequent windows will adopt the already-recovered context
    #[cfg(not(any(target_family = "wasm", target_os = "linux", target_os = "freebsd")))]
    pub fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let gpu_context = self.context.as_ref().expect("recover requires gpu_context");

        // Check if another window already recovered the context
        let needs_new_context = gpu_context
            .borrow()
            .as_ref()
            .is_none_or(|ctx| ctx.device_lost());

        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let config = WgpuSurfaceConfig {
            size: self.drawn_size,
            // Not every surface has an `Opaque` mode for opaque windows.
            transparent: self.surface_config.alpha_mode != self.opaque_alpha_mode,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };

        let surface = if needs_new_context {
            log::warn!("GPU device lost, recreating context...");

            // Drop old resources to release Arc<Device>/Arc<Queue> and GPU resources
            self.state = RendererState::Released;
            *gpu_context.borrow_mut() = None;

            // Wait briefly for the GPU driver to stabilize, then try to
            // recreate the context without software renderers. If this fails
            // the caller should request another frame and retry — the real GPU
            // may need more time to come back (e.g. after suspend/resume).
            std::thread::sleep(std::time::Duration::from_millis(350));

            let (surface, new_context) = WgpuContext::new_with_surface(
                window,
                |instance| create_surface(instance, window_handle.as_raw()),
                &config,
                self.compositor_gpu,
                true,
            )?;
            *gpu_context.borrow_mut() = Some(new_context);
            surface
        } else {
            let ctx_ref = gpu_context.borrow();
            let instance = &ctx_ref.as_ref().unwrap().instance;
            create_surface(instance, window_handle.as_raw())?
        };

        let gpu_context = Rc::clone(gpu_context);
        let ctx_ref = gpu_context.borrow();
        let context = ctx_ref.as_ref().expect("context should exist");

        self.state = RendererState::Released;
        self.atlas.handle_device_lost(context);

        let is_bgr = self.is_bgr;
        let transparent = self.transparent;
        *self = Self::new_internal(
            Some(gpu_context.clone()),
            context,
            surface,
            config,
            !needs_new_context,
            self.compositor_gpu,
            self.atlas.clone(),
        )?;
        self.set_subpixel_layout(is_bgr);
        self.update_transparency(transparent);

        log::info!("GPU recovery complete");
        Ok(())
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
struct OffscreenRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl OffscreenRenderTarget {
    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.texture.width() as i32),
            height: DevicePixels(self.texture.height() as i32),
        }
    }
}

/// Pixels copied out of an [`OffscreenRenderTarget`], in BGRA order without row padding.
#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
struct BgraPixels {
    width: u32,
    height: u32,
    bytes: Vec<u8>,
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl WgpuRendererCore {
    /// Creates a texture that this renderer's pipelines can draw into and
    /// [`Self::read_render_target_with_limit`] can read.
    fn create_render_target(&self, size: Size<DevicePixels>) -> OffscreenRenderTarget {
        let texture = self
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen_render_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        OffscreenRenderTarget { texture, view }
    }

    /// Copies `target` back to the CPU, blocking until the GPU has drawn it. Dimensions come
    /// from the texture itself, so the copy can never disagree with what was rendered.
    #[cfg(any(test, feature = "test-support"))]
    fn read_render_target(&self, target: &OffscreenRenderTarget) -> anyhow::Result<BgraPixels> {
        self.read_render_target_with_limit(target, self.resources.device.limits().max_buffer_size)
    }

    /// Copies `target` back to the CPU in one or more balanced strips whose staging buffer stays
    /// within `limit` bytes.
    fn read_render_target_with_limit(
        &self,
        target: &OffscreenRenderTarget,
        limit: u64,
    ) -> anyhow::Result<BgraPixels> {
        let swap_red_and_blue = match target.texture.format() {
            wgpu::TextureFormat::Bgra8Unorm => false,
            wgpu::TextureFormat::Rgba8Unorm => true,
            format => anyhow::bail!("reading back {format:?} render targets is not supported"),
        };
        let device = &self.resources.device;
        let layout = gpui::ReadbackLayout::new(
            target.texture.width(),
            target.texture.height(),
            wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
        )?;
        let rows_per_copy = layout.rows_per_copy(limit)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(layout.tight_byte_len()?)?;
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buffer"),
            size: layout.strip_byte_len(rows_per_copy)?,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let timeout = std::time::Duration::from_secs(30);
        for y in (0..layout.height).step_by(rows_per_copy as usize) {
            let count = rows_per_copy.min(layout.height - y);
            let strip_bytes = layout.strip_byte_len(count)?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_encoder"),
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    origin: wgpu::Origin3d { x: 0, y, z: 0 },
                    ..target.texture.as_image_copy()
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback_buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(layout.padded_row_bytes),
                        rows_per_image: Some(count),
                    },
                },
                wgpu::Extent3d {
                    width: layout.width,
                    height: count,
                    depth_or_array_layers: 1,
                },
            );
            let (sender, receiver) = std::sync::mpsc::channel();
            encoder.map_buffer_on_submit(
                &readback_buffer,
                wgpu::MapMode::Read,
                ..strip_bytes,
                move |result| {
                    if sender.send(result).is_err() {
                        log::error!("Readback receiver was dropped before mapping completed");
                    }
                },
            );
            let submission = self
                .resources
                .queue
                .submit([encoder.finish()])
                .context("readback submission did not start")?;
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(timeout),
                })
                .context("waiting for offscreen rendering")?;
            receiver
                .recv_timeout(timeout)
                .context("receiving the readback mapping result")?
                .context("mapping the readback buffer")?;
            {
                let mapped_data = readback_buffer.slice(..strip_bytes).get_mapped_range()?;
                layout.append_rows(&mapped_data, count, &mut bytes)?;
            }
            readback_buffer.unmap();
        }
        if swap_red_and_blue {
            gpui::ReadbackLayout::swap_red_and_blue(&mut bytes);
        }
        Ok(BgraPixels {
            width: layout.width,
            height: layout.height,
            bytes,
        })
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
pub struct WgpuHeadlessRenderer {
    context: WgpuContext,
    core: WgpuRendererCore,
    render_target: Option<OffscreenRenderTarget>,
    observed_error_generation: u64,
    /// `None` when the device supports neither timestamp nor pipeline statistics queries.
    #[cfg(feature = "bench-support")]
    gpu_frame_profiler: Option<GpuFrameProfiler>,
}

/// Measures frames submitted by `render_scene` with GPU queries: a start and end
/// timestamp and the vertex and fragment shader invocations of each render pass,
/// summed per frame.
///
/// Query sets are added as frames are submitted, so rendering never waits on the
/// GPU; all pending queries are resolved and read back when stats are taken.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct GpuFrameProfiler {
    device: wgpu::Device,
    nanoseconds_per_tick: f64,
    /// `None` when the device doesn't support timestamp queries.
    timestamps: Option<QueryPool>,
    /// `None` when the device doesn't support pipeline statistics queries.
    pass_statistics: Option<QueryPool>,
    /// How many render passes each pending frame recorded.
    passes_per_frame: Vec<u32>,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl GpuFrameProfiler {
    /// Results are written in flag declaration order: vertex, then fragment.
    const PASS_STATISTICS: wgpu::PipelineStatisticsTypes =
        wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
            .union(wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS);

    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let features = device.features();
        let nanoseconds_per_tick = f64::from(queue.get_timestamp_period());
        let timestamps = (features.contains(wgpu::Features::TIMESTAMP_QUERY)
            && nanoseconds_per_tick > 0.0
            && nanoseconds_per_tick.is_finite())
        .then(|| QueryPool::new(wgpu::QueryType::Timestamp));
        let pass_statistics = features
            .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
            .then(|| QueryPool::new(wgpu::QueryType::PipelineStatistics(Self::PASS_STATISTICS)));
        if timestamps.is_none() && pass_statistics.is_none() {
            return None;
        }
        Some(Self {
            device: device.clone(),
            nanoseconds_per_tick,
            timestamps,
            pass_statistics,
            passes_per_frame: Vec::new(),
        })
    }

    fn take_stats(&mut self, queue: &wgpu::Queue) -> anyhow::Result<gpui::GpuStats> {
        let mut stats = gpui::GpuStats::default();
        let passes_per_frame = std::mem::take(&mut self.passes_per_frame);
        if let Some(timestamps) = &mut self.timestamps {
            let values = timestamps.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let ticks: u64 = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .map(|pass| pass[1].saturating_sub(pass[0]))
                    .sum();
                stats.frame_times.push(std::time::Duration::from_nanos(
                    (ticks as f64 * self.nanoseconds_per_tick) as u64,
                ));
            }
        }
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let values = pass_statistics.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let (vertex, fragment) = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .fold((0, 0), |(vertex, fragment), pass| {
                        (vertex + pass[0], fragment + pass[1])
                    });
                stats.vertex_shader_invocations.push(vertex);
                stats.fragment_shader_invocations.push(fragment);
            }
        }
        Ok(stats)
    }
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl FrameQueries for GpuFrameProfiler {
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if let Some(passes) = self.passes_per_frame.last_mut() {
            *passes += 1;
        }
        let timestamps = self.timestamps.as_mut()?;
        let (query_set, start_index) = timestamps.reserve(&self.device, 2);
        Some(wgpu::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(start_index),
            end_of_pass_write_index: Some(start_index + 1),
        })
    }

    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let (query_set, query_index) = pass_statistics.reserve(&self.device, 1);
            pass.begin_pipeline_statistics_query(query_set, query_index);
        }
    }

    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if self.pass_statistics.is_some() {
            pass.end_pipeline_statistics_query();
        }
    }
}

/// Query sets of one type, filled in order and read back all at once.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct QueryPool {
    ty: wgpu::QueryType,
    sets: Vec<wgpu::QuerySet>,
    reserved: u32,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl QueryPool {
    const QUERIES_PER_SET: u32 = wgpu::QUERY_SET_MAX_QUERIES;

    fn new(ty: wgpu::QueryType) -> Self {
        Self {
            ty,
            sets: Vec::new(),
            reserved: 0,
        }
    }

    /// Reserves `count` consecutive queries in one query set, returning the set and
    /// the first query's index. `count` must divide `QUERIES_PER_SET`.
    fn reserve(&mut self, device: &wgpu::Device, count: u32) -> (&wgpu::QuerySet, u32) {
        debug_assert_eq!(Self::QUERIES_PER_SET % count, 0);
        let set_index = (self.reserved / Self::QUERIES_PER_SET) as usize;
        if set_index == self.sets.len() {
            self.sets
                .push(device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("gpu_frame_profiler_queries"),
                    ty: self.ty,
                    count: Self::QUERIES_PER_SET,
                }));
        }
        let query_index = self.reserved % Self::QUERIES_PER_SET;
        self.reserved += count;
        (&self.sets[set_index], query_index)
    }

    /// Waits for every query reserved since the last call and returns their
    /// values in reservation order.
    fn read(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> anyhow::Result<Vec<u64>> {
        let reserved = std::mem::take(&mut self.reserved);
        if reserved == 0 {
            return Ok(Vec::new());
        }
        let values_per_query = match self.ty {
            wgpu::QueryType::PipelineStatistics(types) => types.bits().count_ones(),
            _ => 1,
        };
        let bytes_per_query = u64::from(values_per_query) * std::mem::size_of::<u64>() as u64;
        let size = u64::from(reserved) * bytes_per_query;
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_frame_profiler_encoder"),
        });
        let mut remaining = reserved;
        for (index, query_set) in self.sets.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let queries = remaining.min(Self::QUERIES_PER_SET);
            let offset = index as u64 * u64::from(Self::QUERIES_PER_SET) * bytes_per_query;
            encoder.resolve_query_set(query_set, 0..queries, &resolve_buffer, offset);
            remaining -= queries;
        }
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, size);
        let submission = queue
            .submit(std::iter::once(encoder.finish()))
            .context("GPU frame query submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .context("waiting for GPU frame queries")?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .context("receiving GPU frame queries")?
            .context("mapping GPU frame queries")?;
        let mapped = readback_buffer.slice(..).get_mapped_range()?;
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl WgpuHeadlessRenderer {
    /// Name of the adapter used to render the comparison frames.
    pub fn adapter_name(&self) -> String {
        self.context.adapter.get_info().name
    }

    pub fn new() -> anyhow::Result<Self> {
        let (context, target_format) = WgpuContext::new_headless()?;
        Ok(Self::with_context(context, target_format))
    }

    fn with_context(context: WgpuContext, target_format: wgpu::TextureFormat) -> Self {
        // The device may be shared with earlier renderers; observe only errors raised from
        // here on, including any while this renderer builds its pipelines.
        let observed_error_generation = context.errors().current_generation();
        #[cfg(feature = "bench-support")]
        let gpu_frame_profiler = GpuFrameProfiler::new(&context.device, &context.queue);
        let atlas = Rc::new(WgpuAtlas::from_context(&context));
        let core = WgpuRendererCore::new(
            &context,
            atlas,
            target_format,
            wgpu::CompositeAlphaMode::Opaque,
        );

        Self {
            context,
            core,
            render_target: None,
            observed_error_generation,
            #[cfg(feature = "bench-support")]
            gpu_frame_profiler,
        }
    }

    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> anyhow::Result<()> {
        let max_dimension = DevicePixels(self.core.max_texture_size.min(i32::MAX as u32) as i32);
        gpui::validate_render_target_size(size, max_dimension)?;
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }
        self.render_target = None;

        self.render_target = Some(self.core.create_render_target(size));
        Ok(())
    }

    fn check_gpu_errors(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "GPU device was lost during headless rendering"
        );
        if let Some(error) = self
            .context
            .errors()
            .observe_error(&mut self.observed_error_generation)
        {
            self.core.discard_allocations();
            self.render_target = None;
            anyhow::bail!("GPU error during headless rendering: {error}");
        }
        Ok(())
    }

    fn render(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        time_on_gpu: bool,
    ) -> anyhow::Result<()> {
        self.render_damaged(scene, size, None, time_on_gpu)
    }

    pub fn render_scene_damaged(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        damage: Option<gpui::Bounds<DevicePixels>>,
    ) -> anyhow::Result<()> {
        self.render_damaged(scene, size, damage, false)
    }

    fn render_damaged(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        damage: Option<gpui::Bounds<DevicePixels>>,
        time_on_gpu: bool,
    ) -> anyhow::Result<()> {
        self.check_gpu_errors()?;
        let had_target = self.render_target.as_ref().is_some_and(|target| {
            target.texture.width() == size.width.0 as u32
                && target.texture.height() == size.height.0 as u32
        });
        if had_target && damage.is_some_and(|rect| clamp_wgpu_scissor(rect, size).is_none()) {
            return Ok(());
        }
        self.ensure_render_target(size)?;
        let effective_damage = if had_target { damage } else { None };
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let (texture, view) = (target.texture.clone(), target.view.clone());
        #[cfg(feature = "bench-support")]
        let recorded_frame = self.gpu_frame_profiler.is_some() && time_on_gpu;
        #[cfg(feature = "bench-support")]
        let queries = self
            .gpu_frame_profiler
            .as_mut()
            .filter(|_| time_on_gpu)
            .map(|profiler| {
                profiler.passes_per_frame.push(0);
                profiler as &mut (dyn FrameQueries + 'static)
            });
        #[cfg(not(feature = "bench-support"))]
        let queries = {
            _ = time_on_gpu;
            None
        };
        let result = self.core.render_frame_damaged(
            scene,
            &texture,
            &view,
            size,
            wgpu::Color::BLACK,
            effective_damage.as_ref().map(std::slice::from_ref),
            None,
            queries,
        );
        #[cfg(feature = "bench-support")]
        if result.is_err() && recorded_frame {
            if let Some(profiler) = &mut self.gpu_frame_profiler {
                profiler.passes_per_frame.pop();
            }
        }
        if result.is_err() && !had_target {
            self.render_target = None;
        }
        result
    }

    fn read_image(&mut self) -> anyhow::Result<gpui::BgraImage> {
        self.read_image_with_limit(self.core.resources.device.limits().max_buffer_size)
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
mod headless_readback;

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl gpui::PlatformHeadlessRenderer for WgpuHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<gpui::BgraImage> {
        self.render(scene, size, false)?;
        self.read_image()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.render(scene, size, true)
    }

    fn supports_backdrop_effects(&self) -> bool {
        // The render target is created with the usage to copy from it.
        self.core.effects.supports(wgpu::TextureUsages::COPY_SRC)
    }

    fn prepare_backdrop_effect(
        &self,
        effect: &gpui::BackdropEffect,
    ) -> (gpui::EffectState, Option<gpui::EffectBuild>) {
        self.core
            .prepare_effect(effect, wgpu::TextureUsages::COPY_SRC)
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.core.atlas.clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> anyhow::Result<gpui::GpuStats> {
        let Some(profiler) = &mut self.gpu_frame_profiler else {
            return Err(gpui::GpuStatsUnsupported.into());
        };
        let stats = profiler.take_stats(&self.context.queue)?;
        self.check_gpu_errors()?;
        Ok(stats)
    }
}

/// Starts a render pass of the scene, with a cleared depth buffer.
fn begin_scene_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    frame_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    size: Size<DevicePixels>,
    load: wgpu::LoadOp<wgpu::Color>,
    queries: &mut Option<&mut (dyn FrameQueries + 'static)>,
) -> wgpu::RenderPass<'a> {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("main_pass"),
        timestamp_writes: queries
            .as_deref_mut()
            .and_then(|queries| queries.timestamp_writes()),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: frame_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    if let Some(queries) = queries.as_deref_mut() {
        queries.pass_began(&mut pass);
    }
    let Size { width, height } = size.map(|side| side.0 as f32);
    pass.set_viewport(0.0, 0.0, width, height, 0.0, 1.0);
    pass
}

fn end_scene_pass(
    mut pass: wgpu::RenderPass<'_>,
    queries: &mut Option<&mut (dyn FrameQueries + 'static)>,
) {
    if let Some(queries) = queries.as_deref_mut() {
        queries.pass_ending(&mut pass);
    }
}

/// GPU queries a benchmark records around each render pass of a frame.
trait FrameQueries {
    /// Called before each render pass begins, for the pass's timestamp writes.
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>>;

    /// Called right after each of the frame's render passes begins.
    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>);

    /// Called right before each of the frame's render passes ends.
    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>);
}

/// Backdrop effects copy the frame, which not every surface allows. Without a GPU, a kept
/// frame is updated and then copied to the surface. With one, finding the changes takes more
/// processor time than it saves.
fn surface_usage(
    capabilities: &wgpu::SurfaceCapabilities,
    device_type: wgpu::DeviceType,
) -> wgpu::TextureUsages {
    let mut requested = wgpu::TextureUsages::COPY_SRC;
    if capabilities.usages.contains(wgpu::TextureUsages::COPY_SRC) {
        requested |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    if device_type == wgpu::DeviceType::Cpu {
        requested |= wgpu::TextureUsages::COPY_DST;
    }
    wgpu::TextureUsages::RENDER_ATTACHMENT | (capabilities.usages & requested)
}

fn config_size(config: &wgpu::SurfaceConfiguration) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(config.width as i32),
        height: DevicePixels(config.height as i32),
    }
}

fn select_surface_alpha_modes(
    alpha_modes: &[wgpu::CompositeAlphaMode],
) -> anyhow::Result<(wgpu::CompositeAlphaMode, wgpu::CompositeAlphaMode)> {
    let pick = |preferences: &[wgpu::CompositeAlphaMode]| {
        preferences
            .iter()
            .find(|mode| alpha_modes.contains(mode))
            .copied()
            .or_else(|| alpha_modes.first().copied())
            .ok_or_else(|| anyhow::anyhow!("Surface reports no supported alpha modes"))
    };
    let transparent = pick(&[
        wgpu::CompositeAlphaMode::PreMultiplied,
        wgpu::CompositeAlphaMode::Inherit,
    ])?;
    let opaque = pick(&[
        wgpu::CompositeAlphaMode::Opaque,
        wgpu::CompositeAlphaMode::Inherit,
    ])?;
    Ok((transparent, opaque))
}

/// Adapts the configuration of a replaced surface to the `capabilities` of the new one.
#[cfg(not(target_family = "wasm"))]
fn fit_surface_config(
    config: &mut wgpu::SurfaceConfiguration,
    transparent_alpha_mode: &mut wgpu::CompositeAlphaMode,
    opaque_alpha_mode: &mut wgpu::CompositeAlphaMode,
    transparent: bool,
    capabilities: &wgpu::SurfaceCapabilities,
    view_formats_supported: bool,
    device_type: wgpu::DeviceType,
) -> anyhow::Result<()> {
    let formats = SurfaceFormats::choose(&capabilities.formats, view_formats_supported)
        .ok_or_else(|| {
            anyhow::anyhow!("Replacement surface reports no supported texture formats")
        })?;
    let (next_transparent, next_opaque) = select_surface_alpha_modes(&capabilities.alpha_modes)?;
    config.format = formats.texture;
    config.view_formats = formats.view_formats();
    *transparent_alpha_mode = next_transparent;
    *opaque_alpha_mode = next_opaque;
    config.alpha_mode = if transparent {
        next_transparent
    } else {
        next_opaque
    };
    config.usage = surface_usage(capabilities, device_type);
    if !capabilities.present_modes.contains(&config.present_mode) {
        // Every surface supports this mode.
        config.present_mode = wgpu::PresentMode::Fifo;
    }
    Ok(())
}

#[inline]
fn is_opaque_solid_quad(quad: &gpui::Quad) -> bool {
    quad.background
        .as_solid()
        .is_some_and(|solid| solid.a >= 1.0)
}

#[inline]
fn is_non_solid_quad(quad: &gpui::Quad) -> bool {
    quad.background.as_solid().is_none()
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

#[cfg(not(target_family = "wasm"))]
fn create_surface(
    instance: &wgpu::Instance,
    raw_window_handle: raw_window_handle::RawWindowHandle,
) -> anyhow::Result<wgpu::Surface<'static>> {
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle already provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle,
            })
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))
    }
}

struct RenderingParameters {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new() -> Self {
        use std::env;

        let gamma = env::var("GPUI_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("GPUI_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("GPUI_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, ColorSpace, CompactedInstances, ContentMask, Corners, CustomPass, Edges, Hsla,
        MAX_IDLE_SCRATCH_BYTES, MonochromeSprite, PaintedPath, PathCurve, PathPaint, PathTile,
        Point, PolychromeSprite, Quad, SHRINK_FRAMES, Shadow, Size, SubpixelSprite, Underline,
        linear_color_stop, linear_gradient,
    };
    #[cfg(not(target_family = "wasm"))]
    use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene};

    /// The window doesn't exist, so a driver that gets it fails with another error.
    #[cfg(target_os = "linux")]
    #[test]
    fn no_driver_sees_the_window_if_only_software_can_draw_it() {
        use raw_window_handle::{
            DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
            XcbDisplayHandle, XcbWindowHandle,
        };

        #[derive(Clone, Debug)]
        struct NoWindow;
        impl HasWindowHandle for NoWindow {
            fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
                let handle = XcbWindowHandle::new(std::num::NonZeroU32::MIN);
                Ok(unsafe { WindowHandle::borrow_raw(handle.into()) })
            }
        }
        impl HasDisplayHandle for NoWindow {
            fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
                Ok(unsafe { DisplayHandle::borrow_raw(XcbDisplayHandle::new(None, 0).into()) })
            }
        }

        let chosen = std::env::var_os("GPUI_DEVICE_ID").is_some();
        if chosen || crate::vulkan_driver_filter().is_none() {
            return;
        }
        let config = WgpuSurfaceConfig {
            size: Size {
                width: DevicePixels(1),
                height: DevicePixels(1),
            },
            transparent: false,
            preferred_present_mode: None,
        };
        let created =
            WgpuRenderer::new_rejecting_software(GpuContext::default(), &NoWindow, config, None);
        let error = created.err().expect("there is no GPU").to_string();
        assert_eq!(error, "This machine has no GPU");
    }

    #[test]
    fn compacted_batches_preserve_order_across_visibility_blocks() {
        let source: Vec<_> = (0..259).collect();
        let left = DamageRect::from_scissor((0, 0, 8, 8));
        let right = DamageRect::from_scissor((20, 0, 8, 8));
        let mut compacted = CompactedInstances::default();
        for regions in [&[left, right][..], &[right], &[left], &[], &[left, right]] {
            let visible = |index: &usize, region: DamageRect| {
                if region == left {
                    matches!(*index, 0 | 63 | 64 | 65 | 255)
                } else {
                    matches!(*index, 64 | 254 | 255 | 256 | 258)
                }
            };
            compacted.prepare(&source, regions, visible);
            let expected: Vec<_> = source
                .iter()
                .copied()
                .filter(|item| regions.iter().any(|region| visible(item, *region)))
                .collect();
            assert_eq!(compacted.items_or(&source), expected);
            for end in 0..=source.len() {
                let start = end.saturating_sub(65);
                let before = |bound| expected.partition_point(|index| *index < bound);
                assert_eq!(
                    compacted.compact_range(start..end),
                    before(start)..before(end)
                );
            }
        }
        compacted.prepare(&source, &[left], |_, _| true);
        assert_eq!(compacted.compact_range(0..256), 0..256);
        assert_eq!(compacted.compact_range(63..259), 63..259);
        compacted.prepare(&source, &[left], |&index, _| (64..192).contains(&index));
        for index in 0..source.len() {
            let start = index.saturating_sub(64).min(128);
            let len = usize::from((64..192).contains(&index));
            assert_eq!(
                compacted.compact_range(index..index + 1),
                start..start + len
            );
        }
        compacted.prepare(&source, &[left], |_, _| false);
        assert_eq!(compacted.compact_range(63..259), 0..0);
    }

    #[test]
    fn stage_only_multi_array_writes_that_fit_in_the_current_buffer() {
        let size = |offset, first, frame| {
            InstanceUpload::staging_size(offset, first, frame, 65536).map(NonZeroU64::get)
        };
        assert_eq!(size(0, 160, Some(160)), None);
        assert_eq!(size(0, 160, Some(320)), Some(320));
        assert_eq!(size(0, 160, Some(65536)), Some(65536));
        assert_eq!(size(0, 160, Some(65540)), None);
        assert_eq!(size(256, 160, Some(320)), None);
        assert_eq!(size(0, 160, None), None);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_writes_separate_arrays_at_their_aligned_offsets() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(24, 8);
        let mut quads = Scene::default();
        quads.insert_primitive(composite_quad(0., 0., 8., 8.));
        quads.finish();
        let mut lines = Scene::default();
        let bounds = composite_quad(12., 1., 10., 4.).bounds;
        lines.insert_primitive(gpui::Underline {
            order: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            color: gpui::hsla(0.35, 1., 0.5, 1.),
            thickness: gpui::ScaledPixels(4.),
            wave_thickness: gpui::ScaledPixels(4.),
            wavy: Default::default(),
        });
        lines.finish();
        let core = &mut renderer.core;
        let first = core.advance_instance_offset(0, &quads.quads).unwrap();
        let total = core
            .advance_instance_offset(first, &lines.underlines)
            .unwrap();
        let mut offset = 0;
        {
            let mut upload = InstanceUpload {
                offset: &mut offset,
                frame_bytes: Some(total),
                staging: None,
            };
            core.write_instance_data(&mut upload, &quads.quads)?;
            assert_eq!(upload.staging.is_some(), !core.uses_texture_instance_data);
            core.write_instance_data(&mut upload, &lines.underlines)?;
            if let Some(view) = &upload.staging {
                assert_eq!(view.len() as u64, total);
            }
        }
        assert_eq!(offset, total);

        let left = renderer.render_scene_to_image(&quads, size)?;
        let right = renderer.render_scene_to_image(&lines, size)?;
        assert!(right.pixels().iter().any(|pixel| pixel[1] > 200));
        for count in [1, 3, 511, 1] {
            let mut mixed = Scene::default();
            for _ in 0..count {
                mixed.insert_primitive(composite_quad(0., 0., 8., 8.));
            }
            mixed.insert_primitive(lines.underlines[0]);
            mixed.finish();
            let image = renderer.render_scene_to_image(&mixed, size)?;
            for (ix, pixel) in image.pixels().iter().enumerate() {
                let reference = if ix % 24 < 12 { &left } else { &right };
                assert_eq!(*pixel, reference.pixels()[ix]);
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn idle_instance_scratch_survives_short_gaps_and_releases_after_full_redraws()
    -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(256, 256);
        let mut text = Scene::default();
        for row in 0..64 {
            for column in 0..64 {
                let bounds = scaled_bounds((column * 4 + 1) as f32, (row * 4 + 1) as f32, 2., 2.);
                text.underlines.push(gpui::Underline {
                    order: row,
                    bounds,
                    content_mask: ContentMask { bounds },
                    color: gpui::green(),
                    thickness: ScaledPixels(2.),
                    wave_thickness: ScaledPixels(2.),
                    wavy: Default::default(),
                });
            }
        }
        assert_eq!(text.underlines.len(), 4096);
        let empty = Scene::default();
        let column = Some(gpui::Bounds::new(
            gpui::point(DevicePixels(0), DevicePixels(0)),
            device_size(128, 256),
        ));
        let row = Some(gpui::Bounds::new(
            gpui::point(DevicePixels(0), DevicePixels(0)),
            device_size(256, 4),
        ));
        let capacity = |renderer: &WgpuHeadlessRenderer| {
            renderer.core.instance_scratch.underlines.capacities()
        };
        renderer.render_scene_damaged(&text, viewport, None)?;
        let reference = renderer.read_image()?;
        assert!(reference.pixels().iter().any(|pixel| pixel[1] > 0));
        renderer.render_scene_damaged(&text, viewport, column)?;
        let peak = capacity(&renderer);
        assert!(peak.0 >= 2048 && peak.1 > 0);
        for _ in 1..SHRINK_FRAMES {
            renderer.render_scene_damaged(&text, viewport, row)?;
        }
        assert_eq!(capacity(&renderer), peak);
        renderer.render_scene_damaged(&text, viewport, column)?;
        assert!(renderer.read_image()? == reference);
        for _ in 1..SHRINK_FRAMES {
            renderer.render_scene_damaged(&empty, viewport, None)?;
        }
        assert_eq!(capacity(&renderer), peak);
        renderer.render_scene_damaged(&empty, viewport, None)?;
        assert_eq!(capacity(&renderer), (0, 0));
        renderer.render_scene_damaged(&text, viewport, None)?;
        renderer.render_scene_damaged(&text, viewport, column)?;
        assert!(renderer.read_image()? == reference);
        let patch = Some(gpui::Bounds::new(
            gpui::point(DevicePixels(0), DevicePixels(0)),
            device_size(16, 16),
        ));
        for _ in 0..SHRINK_FRAMES {
            renderer.render_scene_damaged(&text, viewport, patch)?;
        }
        assert!(renderer.read_image()? == reference);
        let reduced = capacity(&renderer);
        assert!(reduced.0 >= 16 && reduced.0 < peak.0);
        assert!(reduced.1 > 0 && reduced.1 < peak.1);
        renderer.render_scene_damaged(&text, viewport, column)?;
        assert!(renderer.read_image()? == reference);
        Ok(())
    }

    #[test]
    fn contiguous_instances_borrow_the_visible_slice_without_scratch() {
        let source = [0, 1, 2, 3, 4, 5];
        let mut scratch = CompactedInstances::default();
        let region = DamageRect::from_scissor((0, 0, 10, 10));
        scratch.prepare(&source, &[region], |&i, _| (2..5).contains(&i));
        assert_eq!(scratch.items_or(&source), &source[2..5]);
        assert_eq!(scratch.capacities(), (0, 0));
        assert!(std::ptr::eq(scratch.items_or(&source), &source[2..5]));
    }

    #[test]
    fn compacted_batches_match_filtering_their_source_range() {
        let mut scratch = CompactedInstances::default();
        let region = DamageRect::from_scissor((0, 0, 10, 10));
        let source = [0, 1, 2, 3, 4, 5, 6, 7];
        for len in 0..=source.len() {
            let source = &source[..len];
            for mask in 0..(1_u32 << len) {
                let visible = |&i: &u32| mask & (1_u32 << i) != 0;
                scratch.prepare(source, &[region], |item, _| visible(item));
                let items = scratch.items_or(source);
                for start in 0..=len {
                    for end in start..=len {
                        let batch = start..end;
                        let expected: Vec<_> = source[batch.clone()]
                            .iter()
                            .copied()
                            .filter(visible)
                            .collect();
                        assert_eq!(&items[scratch.compact_range(batch)], expected);
                    }
                }
            }
        }
        scratch.prepare(&source, &[], |_, _| unreachable!());
        assert!(scratch.items_or(&source).is_empty());
        assert_eq!(scratch.compact_range(2..7), 0..0);
    }

    #[test]
    fn instance_texture_write_groups_complete_rows() {
        let start_texel = 6;
        let data_len = 263;
        let mut byte_offset = 0;
        for (x, y, width, height, byte_count) in [
            (2, 1, 2, 1, 32),
            (0, 2, 4, 3, 192),
            (0, 5, 2, 1, 32),
            (2, 5, 1, 1, 7),
        ] {
            let texel_offset = start_texel + byte_offset as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let (origin, extent, written_bytes) = WgpuRendererCore::instance_texture_write(
                4,
                8,
                texel_offset,
                data_len - byte_offset,
            )
            .expect("запись в пределах текстуры");
            assert_eq!(origin, wgpu::Origin3d { x, y, z: 0 });
            assert_eq!(
                extent,
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                }
            );
            assert_eq!(written_bytes, byte_count);
            byte_offset += written_bytes;
        }
        assert_eq!(byte_offset, data_len);
    }

    #[test]
    fn instance_texture_write_clamps_rows_to_texture_height() {
        let start_texel = 12;
        let data_len = 199;
        let (origin, extent, written_bytes) =
            WgpuRendererCore::instance_texture_write(4, 5, start_texel, data_len)
                .expect("запись в пределах текстуры");
        assert_eq!(origin, wgpu::Origin3d { x: 0, y: 3, z: 0 });
        assert_eq!(
            extent,
            wgpu::Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            }
        );
        assert_eq!(written_bytes, 128);
        let texel_offset = start_texel + written_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
        assert_eq!(
            WgpuRendererCore::instance_texture_write(4, 5, texel_offset, data_len - written_bytes),
            Err(5)
        );
    }

    #[cfg(not(target_family = "wasm"))]
    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[cfg(all(target_os = "linux", feature = "bench-support"))]
    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            corner_curve: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    #[cfg(all(target_os = "linux", feature = "bench-support"))]
    #[test]
    fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let Some(profiler) = &renderer.gpu_frame_profiler else {
            assert!(renderer.take_gpu_stats().is_err());
            return Ok(());
        };
        let has_timestamps = profiler.timestamps.is_some();
        let has_pass_statistics = profiler.pass_statistics.is_some();

        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        quad_scene.finish();

        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(0.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(16.)));
        builder.close();
        let path = builder.build()?;
        let content_mask = ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                size: gpui::size(gpui::px(32.), gpui::px(32.)),
            },
        };
        let mut path_scene = Scene::default();
        path_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        path_scene.insert_primitive(PaintedPath::new(
            path,
            1.,
            content_mask,
            gpui::blue().into(),
        ));
        path_scene.finish();

        // More frames than one query set holds, to cover adding query sets.
        let frame_count = QueryPool::QUERIES_PER_SET as usize + 3;
        for frame in 0..frame_count {
            let scene = if frame % 2 == 0 {
                &quad_scene
            } else {
                &path_scene
            };
            renderer.render_scene(scene, device_size(32, 32))?;
        }
        renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

        let stats = renderer.take_gpu_stats()?;
        let expected_frames = |supported: bool| if supported { frame_count } else { 0 };
        assert_eq!(stats.frame_times.len(), expected_frames(has_timestamps));
        assert_eq!(
            stats.fragment_shader_invocations.len(),
            expected_frames(has_pass_statistics)
        );
        // Invocations are deterministic, and adding a path draws more fragments.
        for (frame, invocations) in stats.fragment_shader_invocations.iter().enumerate() {
            assert_eq!(invocations, &stats.fragment_shader_invocations[frame % 2]);
        }
        if let [quad_frame, path_frame, ..] = stats.fragment_shader_invocations.as_slice() {
            assert!(path_frame > quad_frame && *quad_frame > 0);
        }

        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_premultiplied_sprite_adds_the_light_above_its_alpha() -> anyhow::Result<()> {
        use gpui::{AtlasKey, ImageId, PlatformAtlas as _, RenderImageParams};

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let key = |image| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image),
                frame_index: 0,
            })
        };
        let light = renderer
            .core
            .atlas
            .get_or_insert_with(key(1), &mut || {
                Ok(Some((device_size(1, 1), vec![51, 102, 153, 51].into())))
            })?
            .context("missing tile")?;
        let plain = renderer
            .core
            .atlas
            .get_or_insert_with(key(2), &mut || {
                Ok(Some((device_size(1, 1), vec![10, 20, 30, 100].into())))
            })?
            .context("missing tile")?;
        let mut scene = Scene::default();
        for (x, tile, opacity) in [(0., light, 1.), (4., light, 0.5), (8., plain, 1.)] {
            let bounds = scaled_bounds(x, 0., 4., 4.);
            scene.insert_primitive(
                PolychromeSprite {
                    order: 0,
                    corner_curve: Default::default(),
                    pad: 0,
                    tile,
                    grayscale: false.into(),
                    opacity,
                    bounds,
                    content_mask: ContentMask { bounds },
                    corner_radii: Corners::default(),
                }
                .with_premultiplied_alpha(),
            );
        }
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(12, 4))?;
        let pixel = |x: usize| image.pixels()[2 * 12 + x];
        let near = |actual: [u8; 4], expected: [u8; 4]| {
            actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 1)
        };
        assert!(near(pixel(1), [51, 102, 153, 255]), "{:?}", pixel(1));
        assert!(near(pixel(5), [26, 51, 77, 255]), "{:?}", pixel(5));
        assert!(near(pixel(9), [10, 20, 30, 255]), "{:?}", pixel(9));
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn texture_bind_groups_follow_live_atlas_generations() -> anyhow::Result<()> {
        use gpui::{AtlasKey, ImageId, PlatformAtlas as _, RenderImageParams};

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let atlas = renderer.core.atlas.clone();
        let key = |image| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image),
                frame_index: 0,
            })
        };
        let insert = |image| {
            atlas
                .get_or_insert_with(key(image), &mut || {
                    Ok(Some((device_size(513, 1), vec![255; 513 * 4].into())))
                })?
                .context("missing dedicated texture")
        };
        let sprite = |tile| PolychromeSprite {
            order: 0,
            corner_curve: Default::default(),
            pad: 0,
            tile,
            grayscale: false.into(),
            opacity: 1.0,
            bounds: Default::default(),
            content_mask: Default::default(),
            corner_radii: Default::default(),
        };
        let first = insert(1)?;
        let second = insert(2)?;
        let mut scene = Scene::default();
        let mut left = sprite(first);
        left.bounds = scaled_bounds(0., 0., 8., 8.);
        left.content_mask.bounds = left.bounds;
        let mut right = sprite(second);
        right.bounds = scaled_bounds(20., 0., 8., 8.);
        right.content_mask.bounds = right.bounds;
        scene.polychrome_sprites.extend([left, right, left]);
        scene.finish();
        let viewport = device_size(32, 8);
        let full = renderer.render_scene_to_image(&scene, viewport)?;
        let groups = &mut renderer.core.resources.atlas_texture_bind_groups;
        assert_eq!(groups.len(), 2);
        groups.clear();

        let damage = |x| {
            Bounds::new(
                Point::new(DevicePixels(x), DevicePixels(0)),
                device_size(8, 8),
            )
        };
        renderer.render_scene_damaged(&scene, viewport, Some(damage(0)))?;
        assert_eq!(renderer.read_image()?.pixels(), full.pixels());
        let groups = &renderer.core.resources().atlas_texture_bind_groups;
        assert_eq!(groups.len(), 1);
        assert!(groups.contains_key(&first.texture_id));

        renderer.render_scene_damaged(&scene, viewport, Some(damage(20)))?;
        assert_eq!(renderer.read_image()?.pixels(), full.pixels());
        let groups = &renderer.core.resources().atlas_texture_bind_groups;
        assert_eq!(groups.len(), 2);
        let generation = groups[&first.texture_id].texture_generation;

        atlas.remove(&key(1));
        let replacement = insert(3)?;
        assert_eq!(replacement.texture_id, first.texture_id);
        renderer.render_scene_damaged(&scene, viewport, Some(damage(20)))?;
        let groups = &renderer.core.resources().atlas_texture_bind_groups;
        assert_eq!(groups.len(), 1);
        assert!(groups.contains_key(&second.texture_id));

        scene.polychrome_sprites.clear();
        scene.polychrome_sprites.push(sprite(replacement));
        renderer.render_scene(&scene, viewport)?;
        let groups = &renderer.core.resources().atlas_texture_bind_groups;
        assert_eq!(groups.len(), 1);
        assert_ne!(
            groups[&replacement.texture_id].texture_generation,
            generation
        );

        atlas.remove(&key(3));
        renderer.render_scene(&scene, viewport)?;
        assert!(
            renderer
                .core
                .resources()
                .atlas_texture_bind_groups
                .is_empty()
        );
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn atlas_tiles_render_unchanged_through_eviction_and_reset() -> anyhow::Result<()> {
        use gpui::{AtlasKey, AtlasTile, ImageId, PlatformAtlas as _, RenderImageParams};

        fn key(image: usize) -> AtlasKey {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image),
                frame_index: 0,
            })
        }

        // Every pixel depends on the image and its position, and edges are not flat.
        fn pixels(image: usize, size: Size<DevicePixels>) -> Vec<u8> {
            if size == device_size(1, 1) {
                return vec![255, 255, 255, image as u8];
            }
            let mut bytes = Vec::new();
            for y in 0..size.height.0 as usize {
                for x in 0..size.width.0 as usize {
                    let value = (image * 73 + y * 31 + x * 17) as u8;
                    bytes.extend([value, value.wrapping_add(53), image as u8, 255]);
                }
            }
            bytes
        }

        fn insert(
            renderer: &WgpuHeadlessRenderer,
            image: usize,
            size: Size<DevicePixels>,
        ) -> anyhow::Result<AtlasTile> {
            renderer
                .core
                .atlas
                .get_or_insert_with(key(image), &mut || {
                    Ok(Some((size, pixels(image, size).into())))
                })?
                .ok_or_else(|| anyhow::anyhow!("no tile"))
        }

        fn check(
            renderer: &mut WgpuHeadlessRenderer,
            tiles: &[(usize, AtlasTile)],
        ) -> anyhow::Result<()> {
            for &(image, tile) in tiles {
                let (size, expected) = if tile.bounds.size == device_size(1, 1) {
                    let alpha = image as u8;
                    (
                        device_size(32, 32),
                        [alpha, alpha, alpha, 255].repeat(32 * 32),
                    )
                } else {
                    (tile.bounds.size, pixels(image, tile.bounds.size))
                };
                let bounds = Bounds {
                    origin: Point::default(),
                    size: Size {
                        width: (size.width.0 as f32).into(),
                        height: (size.height.0 as f32).into(),
                    },
                };
                let mut scene = Scene::default();
                scene.insert_primitive(PolychromeSprite {
                    order: 0,
                    corner_curve: Default::default(),
                    pad: 0,
                    tile,
                    grayscale: false.into(),
                    opacity: 1.0,
                    bounds,
                    content_mask: ContentMask { bounds },
                    corner_radii: Corners::default(),
                });
                scene.finish();
                let rendered = renderer.render_scene_to_image(&scene, size)?;
                anyhow::ensure!(
                    rendered.as_bytes() == expected,
                    "image {image} rendered different pixels"
                );
            }
            Ok(())
        }

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let large = device_size(64, 64);
        let sizes = [large, device_size(48, 32), device_size(17, 5)];

        let mut tiles = Vec::new();
        for image in 0..40 {
            let size = if image == 1 {
                device_size(513, 7)
            } else {
                large
            };
            tiles.push((image, insert(&renderer, image, size)?));
        }
        assert_ne!(tiles[0].1.texture_id, tiles[1].1.texture_id);
        assert_eq!(tiles[0].1.texture_id, tiles[2].1.texture_id);
        check(&mut renderer, &tiles)?;

        // Evict every third tile, then upload mixed sizes into the holes while their
        // neighbours stay resident.
        for &(image, _) in tiles.iter().step_by(3) {
            renderer.core.atlas.remove(&key(image));
        }
        tiles.retain(|(image, _)| image % 3 != 0);
        for image in 40..100 {
            tiles.push((image, insert(&renderer, image, sizes[image % sizes.len()])?));
        }
        for image in [128, 224] {
            tiles.push((image, insert(&renderer, image, device_size(1, 1))?));
        }
        check(&mut renderer, &tiles)?;

        // Reuse a region before the first upload to it was ever submitted.
        insert(&renderer, 100, large)?;
        renderer.core.atlas.remove(&key(100));
        tiles.push((101, insert(&renderer, 101, large)?));
        check(&mut renderer, &tiles)?;

        // A device reset drops every page; the same keys are uploaded again.
        renderer.core.atlas.handle_device_lost(&renderer.context);
        for (image, tile) in &mut tiles {
            *tile = insert(&renderer, *image, tile.bounds.size)?;
        }
        check(&mut renderer, &tiles)
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn forgotten_uploads_are_uploaded_again() -> anyhow::Result<()> {
        use gpui::{AtlasKey, AtlasTile, GlyphId, ImageId, PlatformAtlas as _};

        let size = device_size(16, 16);
        let glyph = AtlasKey::Glyph(gpui::RenderGlyphParams {
            font_id: gpui::FontId(0),
            glyph_id: GlyphId(1),
            font_size: gpui::px(16.),
            subpixel_variant: Point::default(),
            scale_factor: 1.,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        });
        let image = AtlasKey::Image(gpui::RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        // A window that paints takes the tiles from the atlas again.
        let paint = |renderer: &mut WgpuHeadlessRenderer| -> anyhow::Result<_> {
            let mut scene = Scene::default();
            let mut tiles: Vec<AtlasTile> = Vec::new();
            for (key, texel) in [(&glyph, &[128][..]), (&image, &[200, 100, 50, 255])] {
                let tile = renderer
                    .core
                    .atlas
                    .get_or_insert_with(key.clone(), &mut || {
                        Ok(Some((size, texel.repeat(16 * 16).into())))
                    })?;
                tiles.push(tile.context("no tile")?);
            }
            let bounds = scaled_bounds(0., 0., 16., 16.);
            let content_mask = ContentMask { bounds };
            scene.insert_primitive(MonochromeSprite {
                order: 0,
                animation: Default::default(),
                tile: tiles[0],
                bounds,
                content_mask,
                color: gpui::white(),
                transformation: gpui::TransformationMatrix::unit(),
            });
            let bounds = scaled_bounds(16., 0., 16., 16.);
            scene.insert_primitive(PolychromeSprite {
                order: 1,
                corner_curve: Default::default(),
                pad: 0,
                tile: tiles[1],
                grayscale: false.into(),
                opacity: 1.0,
                bounds,
                content_mask: ContentMask { bounds },
                corner_radii: Corners::default(),
            });
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(32, 16))?;
            Ok((image, tiles))
        };

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let (before, tiles) = paint(&mut renderer)?;
        let queue = renderer.context.queue.clone();
        for tile in tiles {
            let info = renderer.core.atlas.get_texture_info(tile.texture_id);
            let texture = info.context("no texture")?.view.texture().clone();
            let row = texture.width() * texture.format().block_copy_size(None).unwrap_or(4);
            queue.write_texture(
                texture.as_image_copy(),
                &vec![0; (row * texture.height()) as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
                texture.size(),
            );
        }
        let gamma = &renderer.core.resources.globals_buffer;
        let lost = vec![0; size_of::<GammaParams>()];
        queue.write_buffer(gamma, renderer.core.gamma_offset, &lost);
        let (lost, _) = paint(&mut renderer)?;
        assert_ne!(lost.pixels(), before.pixels());

        renderer.core.forget_uploads();
        let (after, _) = paint(&mut renderer)?;
        assert_eq!(after.pixels(), before.pixels());
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let target_texture = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .render_target
                .as_ref()
                .map(|target| target.texture.clone())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_texture(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_texture(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_texture(&renderer), first);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn composite_quad(x: f32, y: f32, width: f32, height: f32) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            corner_curve: Default::default(),
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            border_color: gpui::red(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn translucent_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let mut quad = composite_quad(x, y, width, height);
        quad.background = color.into();
        quad.border_color = color;
        quad
    }

    #[cfg(not(target_family = "wasm"))]
    fn overlapping_group_scene(recording: bool) -> Scene {
        let mut scene = Scene::default();
        scene.set_composite_recording(recording);
        scene.set_composite_path(gpui::CompositePath::Optimized);
        scene.set_viewport(Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 64.0.into(),
                height: 48.0.into(),
            },
        });
        scene.push_layer();
        let clip = ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: 8.0.into(),
                    y: 8.0.into(),
                },
                size: Size {
                    width: 40.0.into(),
                    height: 32.0.into(),
                },
            },
        };
        scene.set_open_layer_clip(clip);
        scene.set_open_layer_opacity(0.8);
        let mut first = translucent_quad(
            8.0,
            8.0,
            28.0,
            20.0,
            Hsla {
                h: 0.0,
                s: 1.0,
                l: 0.5,
                a: 0.5,
            },
        );
        first.content_mask = clip;
        let mut second = translucent_quad(
            20.0,
            14.0,
            28.0,
            20.0,
            Hsla {
                h: 0.6,
                s: 1.0,
                l: 0.5,
                a: 0.5,
            },
        );
        second.content_mask = clip;
        scene.insert_primitive(first);
        scene.insert_primitive(second);
        scene.pop_layer();
        scene.finish();
        scene
    }

    #[cfg(not(target_family = "wasm"))]
    fn recorded_group_scene(clip_x: f32, clip_y: f32, clip_w: f32, clip_h: f32) -> Scene {
        let mut scene = Scene::default();
        scene.set_composite_recording(true);
        scene.set_composite_path(gpui::CompositePath::Optimized);
        scene.set_viewport(Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 64.0.into(),
                height: 48.0.into(),
            },
        });
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: clip_x.into(),
                    y: clip_y.into(),
                },
                size: Size {
                    width: clip_w.into(),
                    height: clip_h.into(),
                },
            },
        });
        scene.insert_primitive(composite_quad(
            clip_x,
            clip_y,
            clip_w.max(1.0),
            clip_h.max(1.0),
        ));
        scene.pop_layer();
        scene.finish();
        scene
    }

    #[cfg(not(target_family = "wasm"))]
    fn nested_recorded_group_scene() -> Scene {
        let mut scene = Scene::default();
        scene.set_composite_recording(true);
        scene.set_composite_path(gpui::CompositePath::Optimized);
        scene.set_viewport(Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 64.0.into(),
                height: 48.0.into(),
            },
        });
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: 4.0.into(),
                    y: 4.0.into(),
                },
                size: Size {
                    width: 40.0.into(),
                    height: 30.0.into(),
                },
            },
        });
        scene.insert_primitive(composite_quad(4.0, 4.0, 40.0, 30.0));
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: 10.0.into(),
                    y: 8.0.into(),
                },
                size: Size {
                    width: 20.2.into(),
                    height: 10.1.into(),
                },
            },
        });
        scene.insert_primitive(composite_quad(10.0, 8.0, 20.2, 10.1));
        scene.pop_layer();
        scene.pop_layer();
        scene.finish();
        scene
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_targets_stay_unused_when_recording_is_off() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0.0, 0.0, 32.0, 24.0));
        scene.finish();
        renderer.render_scene(&scene, device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_targets_follow_visible_bounds() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = recorded_group_scene(8.0, 8.0, 20.2, 10.1);
        renderer.render_scene(&scene, device_size(64, 48))?;
        let groups = scene.composite_groups();
        assert_eq!(groups.len(), 1);
        assert!(!groups[0].hidden);
        let frame = renderer.group_target_frame();
        assert_eq!(frame.len(), 1);
        assert_eq!(
            frame[0].1,
            groups[0].visible_bounds.size.width.0.ceil() as u32
        );
        assert_eq!(
            frame[0].2,
            groups[0].visible_bounds.size.height.0.ceil() as u32
        );
        assert!(frame[0].1 < 64);
        assert!(frame[0].2 < 48);
        assert_eq!(
            renderer.group_target_scratch_bytes(),
            u64::from(frame[0].1) * u64::from(frame[0].2) * 4
        );
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_targets_reuse_only_after_retirement() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = recorded_group_scene(0.0, 0.0, 32.0, 24.0);
        renderer.render_scene(&scene, device_size(64, 48))?;
        let first = renderer.group_target_frame();
        assert_eq!(first.len(), 1);

        renderer.hold_group_target_retirement();
        renderer.render_scene(&scene, device_size(64, 48))?;
        let held = renderer.group_target_frame();
        assert_eq!(held.len(), 1);
        assert_ne!(held[0].0, first[0].0);

        renderer.retire_group_targets()?;
        renderer.render_scene(&scene, device_size(64, 48))?;
        let reused = renderer.group_target_frame();
        assert_eq!(reused.len(), 1);
        assert!(reused[0].0 == first[0].0 || reused[0].0 == held[0].0);
        assert_eq!((reused[0].1, reused[0].2), (first[0].1, first[0].2));
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn hidden_or_smaller_group_drops_the_full_size_target() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let large = recorded_group_scene(0.0, 0.0, 48.0, 32.0);
        renderer.render_scene(&large, device_size(64, 48))?;
        let large_frame = renderer.group_target_frame();
        assert_eq!(large_frame.len(), 1);
        let large_bytes = renderer.group_target_scratch_bytes();
        renderer.retire_group_targets()?;

        let hidden = recorded_group_scene(80.0, 80.0, 8.0, 8.0);
        assert!(hidden.composite_groups()[0].hidden);
        renderer.render_scene(&hidden, device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        assert_eq!(renderer.group_target_scratch_bytes(), 0);
        renderer.retire_group_targets()?;

        let smaller = recorded_group_scene(0.0, 0.0, 12.0, 8.0);
        renderer.render_scene(&smaller, device_size(64, 48))?;
        let small_frame = renderer.group_target_frame();
        assert_eq!(small_frame.len(), 1);
        assert!(small_frame[0].1 < large_frame[0].1);
        assert!(small_frame[0].2 < large_frame[0].2);
        assert!(renderer.group_target_scratch_bytes() < large_bytes);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_nested_group_targets_follow_visible_bounds() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = nested_recorded_group_scene();
        renderer.render_scene(&scene, device_size(64, 48))?;
        let groups = scene.composite_groups();
        assert_eq!(groups.len(), 2);
        let frame = renderer.group_target_frame();
        assert_eq!(frame.len(), 2);
        for (group, target) in groups.iter().zip(frame.iter()) {
            assert!(!group.hidden);
            assert_eq!(target.1, group.visible_bounds.size.width.0.ceil() as u32);
            assert_eq!(target.2, group.visible_bounds.size.height.0.ceil() as u32);
            assert!(target.1 < 64);
            assert!(target.2 < 48);
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_targets_reuse_after_the_previous_frame_retires() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = recorded_group_scene(0.0, 0.0, 32.0, 24.0);
        renderer.render_scene(&scene, device_size(64, 48))?;
        let first = renderer.group_target_frame();
        assert_eq!(first.len(), 1);
        renderer.retire_group_targets()?;
        renderer.render_scene(&scene, device_size(64, 48))?;
        let reused = renderer.group_target_frame();
        assert_eq!(reused.len(), 1);
        assert_eq!(reused[0].0, first[0].0);
        assert_eq!((reused[0].1, reused[0].2), (first[0].1, first[0].2));
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_recording_keeps_overlapping_premultiplied_pixels() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let plain = overlapping_group_scene(false);
        let recorded = overlapping_group_scene(true);
        assert!(plain.composite_groups().is_empty());
        assert_eq!(plain.quads.len(), recorded.quads.len());
        let plain_image = renderer.render_scene_to_image(&plain, device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        let recorded_image = renderer.render_scene_to_image(&recorded, device_size(64, 48))?;
        assert_eq!(plain_image.as_bytes(), recorded_image.as_bytes());
        assert_eq!(renderer.group_target_frame().len(), 1);
        Ok(())
    }

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn subpixel_storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(
            SUBPIXEL_STORAGE_BUFFER_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn subpixel_webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!SUBPIXEL_WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(
            SUBPIXEL_WEBGL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 40 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PathTile>(), 14 * 4);
        assert_eq!(std::mem::size_of::<PathCurve>(), 10 * 4);
        assert_eq!(std::mem::size_of::<PathPaint>(), 28 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
    }

    #[test]
    fn webgl_quad_layout_matches_fixed_decoder() {
        let quad = Quad {
            order: 41,
            border_style: BorderStyle::Dashed,
            corner_curve: gpui::CornerCurve::Continuous,
            bounds: Bounds {
                origin: Point {
                    x: 1.0.into(),
                    y: 2.0.into(),
                },
                size: Size {
                    width: 3.0.into(),
                    height: 4.0.into(),
                },
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point {
                        x: 5.0.into(),
                        y: 6.0.into(),
                    },
                    size: Size {
                        width: 7.0.into(),
                        height: 8.0.into(),
                    },
                },
            },
            background: linear_gradient(
                11.0,
                linear_color_stop(
                    Hsla {
                        h: 12.0,
                        s: 13.0,
                        l: 14.0,
                        a: 15.0,
                    },
                    16.0,
                ),
                linear_color_stop(
                    Hsla {
                        h: 17.0,
                        s: 18.0,
                        l: 19.0,
                        a: 20.0,
                    },
                    21.0,
                ),
            )
            .color_space(ColorSpace::Oklab),
            border_color: Hsla {
                h: 22.0,
                s: 23.0,
                l: 24.0,
                a: 25.0,
            },
            corner_radii: Corners {
                top_left: 26.0.into(),
                top_right: 27.0.into(),
                bottom_right: 28.0.into(),
                bottom_left: 29.0.into(),
            },
            border_widths: Edges {
                top: 30.0.into(),
                right: 31.0.into(),
                bottom: 32.0.into(),
                left: 33.0.into(),
            },
        };

        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        assert_eq!(
            words,
            &[
                41,
                BorderStyle::Dashed as u32 | (gpui::CornerCurve::Continuous as u32) << 16,
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                7.0_f32.to_bits(),
                8.0_f32.to_bits(),
                1,
                1,
                0,
                0,
                0,
                0,
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                14.0_f32.to_bits(),
                15.0_f32.to_bits(),
                16.0_f32.to_bits(),
                17.0_f32.to_bits(),
                18.0_f32.to_bits(),
                19.0_f32.to_bits(),
                20.0_f32.to_bits(),
                21.0_f32.to_bits(),
                0,
                22.0_f32.to_bits(),
                23.0_f32.to_bits(),
                24.0_f32.to_bits(),
                25.0_f32.to_bits(),
                26.0_f32.to_bits(),
                27.0_f32.to_bits(),
                28.0_f32.to_bits(),
                29.0_f32.to_bits(),
                30.0_f32.to_bits(),
                31.0_f32.to_bits(),
                32.0_f32.to_bits(),
                33.0_f32.to_bits(),
            ]
        );
    }

    #[test]
    fn surface_formats_prefer_8_bit_non_srgb_formats() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm};

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm], true);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Rgba8Unorm,
                view: Rgba8Unorm,
            })
        );
        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm], true);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Rgb10a2Unorm,
                view: Rgb10a2Unorm,
            })
        );
        let chosen = SurfaceFormats::choose(&[Bgra8Unorm], false);
        assert_eq!(chosen.map(SurfaceFormats::view_formats), Some(Vec::new()));
        assert_eq!(SurfaceFormats::choose(&[], true), None);
    }

    #[test]
    fn surface_formats_draw_to_srgb_only_surfaces_through_a_non_srgb_view() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba8UnormSrgb};

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgba8UnormSrgb], true);
        let expected = SurfaceFormats {
            texture: Bgra8UnormSrgb,
            view: Bgra8Unorm,
        };
        assert_eq!(chosen, Some(expected));

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: expected.texture,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 1,
            height: 1,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: expected.view_formats(),
        };
        assert_eq!(SurfaceFormats::of(&config), expected);

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb], false);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Bgra8UnormSrgb,
                view: Bgra8UnormSrgb,
            })
        );
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn surface_sampling_requires_both_sampling_and_the_copy_fallback() {
        use wgpu::TextureUsages as Usage;
        for (offered, expected) in [
            (Usage::TEXTURE_BINDING, Usage::empty()),
            (Usage::COPY_SRC, Usage::COPY_SRC),
            (
                Usage::COPY_SRC | Usage::TEXTURE_BINDING,
                Usage::COPY_SRC | Usage::TEXTURE_BINDING,
            ),
        ] {
            let capabilities = wgpu::SurfaceCapabilities {
                usages: Usage::RENDER_ATTACHMENT | offered,
                ..Default::default()
            };
            assert_eq!(
                super::surface_usage(&capabilities, wgpu::DeviceType::DiscreteGpu),
                Usage::RENDER_ATTACHMENT | expected
            );
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_replaced_surface_is_configured_with_a_present_mode_it_supports() {
        use wgpu::PresentMode::{Fifo, Mailbox};

        for (supported, expected) in [(vec![Fifo], Fifo), (vec![Fifo, Mailbox], Mailbox)] {
            let mut config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: wgpu::TextureFormat::Bgra8Unorm,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width: 1,
                height: 1,
                present_mode: Mailbox,
                desired_maximum_frame_latency: 2,
                alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                view_formats: Vec::new(),
            };
            let mut transparent_alpha = wgpu::CompositeAlphaMode::PreMultiplied;
            let mut opaque_alpha = wgpu::CompositeAlphaMode::Opaque;
            let capabilities = wgpu::SurfaceCapabilities {
                formats: vec![wgpu::TextureFormat::Bgra8Unorm],
                present_modes: supported,
                alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
                ..Default::default()
            };
            super::fit_surface_config(
                &mut config,
                &mut transparent_alpha,
                &mut opaque_alpha,
                false,
                &capabilities,
                true,
                wgpu::DeviceType::DiscreteGpu,
            )
            .unwrap();
            assert_eq!(
                config.present_mode, expected,
                "with {:?}",
                capabilities.present_modes
            );
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn fit_surface_config_renegotiates_format_view_formats_and_alpha_modes() {
        use wgpu::CompositeAlphaMode::{Inherit, Opaque, PostMultiplied, PreMultiplied};
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba8Unorm};

        let mut config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: Bgra8Unorm,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 1,
            height: 1,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: PreMultiplied,
            view_formats: Vec::new(),
        };
        let mut transparent_alpha = PreMultiplied;
        let mut opaque_alpha = Opaque;

        // Switching to a surface with only Rgba8Unorm and PostMultiplied/Inherit renegotiates both.
        let capabilities = wgpu::SurfaceCapabilities {
            formats: vec![Rgba8Unorm],
            present_modes: vec![wgpu::PresentMode::Fifo],
            alpha_modes: vec![PostMultiplied, Inherit],
            usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
            ..Default::default()
        };
        super::fit_surface_config(
            &mut config,
            &mut transparent_alpha,
            &mut opaque_alpha,
            true,
            &capabilities,
            true,
            wgpu::DeviceType::DiscreteGpu,
        )
        .unwrap();
        assert_eq!(config.format, Rgba8Unorm);
        assert!(config.view_formats.is_empty());
        assert_eq!(transparent_alpha, Inherit);
        assert_eq!(opaque_alpha, Inherit);
        assert_eq!(config.alpha_mode, Inherit);

        // Switching to an sRGB-only surface populates non-sRGB view_formats when supported.
        let srgb_caps = wgpu::SurfaceCapabilities {
            formats: vec![Bgra8UnormSrgb],
            present_modes: vec![wgpu::PresentMode::Fifo],
            alpha_modes: vec![PostMultiplied],
            usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
            ..Default::default()
        };
        super::fit_surface_config(
            &mut config,
            &mut transparent_alpha,
            &mut opaque_alpha,
            false,
            &srgb_caps,
            true,
            wgpu::DeviceType::DiscreteGpu,
        )
        .unwrap();
        assert_eq!(config.format, Bgra8UnormSrgb);
        assert_eq!(config.view_formats, vec![Bgra8Unorm]);
        assert_eq!(config.alpha_mode, PostMultiplied);

        // Empty formats or empty alpha modes fail cleanly instead of configuring invalid values.
        let empty_formats = wgpu::SurfaceCapabilities {
            formats: Vec::new(),
            alpha_modes: vec![Opaque],
            ..Default::default()
        };
        assert!(
            super::fit_surface_config(
                &mut config,
                &mut transparent_alpha,
                &mut opaque_alpha,
                false,
                &empty_formats,
                true,
                wgpu::DeviceType::DiscreteGpu,
            )
            .is_err()
        );
        let empty_alphas = wgpu::SurfaceCapabilities {
            formats: vec![Bgra8Unorm],
            alpha_modes: Vec::new(),
            ..Default::default()
        };
        assert!(
            super::fit_surface_config(
                &mut config,
                &mut transparent_alpha,
                &mut opaque_alpha,
                false,
                &empty_alphas,
                true,
                wgpu::DeviceType::DiscreteGpu,
            )
            .is_err()
        );
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_offscreen_damage_preserves_the_previous_frame() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(8, 8);
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();
        let original = renderer.render_scene_to_image(&scene, viewport)?;
        for damage in [
            Bounds::new(gpui::point(DevicePixels(8), DevicePixels(0)), viewport),
            Bounds::new(Point::default(), device_size(0, 8)),
        ] {
            renderer.render_scene_damaged(&Scene::default(), viewport, Some(damage))?;
            assert_eq!(renderer.read_image()?, original);
        }
        Ok(())
    }

    #[test]
    fn clamp_wgpu_scissor_handles_edges_and_empty() {
        let viewport = gpui::size(DevicePixels(100), DevicePixels(80));
        let off = gpui::Bounds {
            origin: gpui::point(DevicePixels(120), DevicePixels(90)),
            size: gpui::size(DevicePixels(10), DevicePixels(10)),
        };
        assert_eq!(clamp_wgpu_scissor(off, viewport), None);
        let partial = gpui::Bounds {
            origin: gpui::point(DevicePixels(-5), DevicePixels(70)),
            size: gpui::size(DevicePixels(20), DevicePixels(30)),
        };
        assert_eq!(clamp_wgpu_scissor(partial, viewport), Some((0, 70, 15, 10)));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_after_failed_first_frame() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(8, 8);
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();

        let capacity = renderer.core.instance_data_capacity;
        let limit = renderer.core.instance_retention.max_capacity;
        renderer.core.instance_data_capacity = 16;
        renderer.core.instance_retention.max_capacity = 16;
        assert!(renderer.render_scene(&scene, viewport).is_err());
        renderer.core.instance_data_capacity = capacity;
        renderer.core.instance_retention.max_capacity = limit;

        let damage = Bounds::new(Point::default(), device_size(1, 1));
        renderer.render_scene_damaged(&scene, viewport, Some(damage))?;
        assert_eq!(renderer.read_image()?.pixels()[63], [0, 0, 255, 255]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn drawing_resumes_after_a_failed_depth_texture_allocation() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::with_own_device()?;
        let viewport = device_size(8, 8);
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();

        // Like a texture that ran out of memory, this one is invalid but reports the size
        // that was asked for.
        let texture = renderer
            .context
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 8,
                    height: 8,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH16_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        assert!(renderer.check_gpu_errors().is_err());
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.core.depth_texture = Some(DepthTexture { texture, view });

        assert!(renderer.render_scene_to_image(&scene, viewport).is_err());
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(image.pixels()[0], [0, 0, 255, 255]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn drawing_resumes_after_a_failed_instance_data_allocation() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::with_own_device()?;
        let viewport = device_size(8, 8);
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();

        // More than the device allows, so the allocation fails like one without enough memory.
        let too_much = renderer.context.device.limits().max_buffer_size + 4;
        renderer.core.reallocate_instance_data(too_much);

        assert!(renderer.render_scene_to_image(&scene, viewport).is_err());
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(image.pixels()[0], [0, 0, 255, 255]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_matches_full_redraw_for_moving_quad() {
        use gpui::PlatformHeadlessRenderer as _;

        let viewport = gpui::size(DevicePixels(128), DevicePixels(128));
        let mut renderer = WgpuHeadlessRenderer::new().unwrap();
        let make = |x: f32, y: f32| {
            let mut scene = Scene::default();
            for (qx, qy, qw, qh, color) in [
                (0., 0., 128., 128., gpui::rgb(0x203040).into()),
                (x, y, 22., 22., gpui::rgb(0xff4080).into()),
            ] {
                scene.insert_primitive(gpui::Quad {
                    bounds: gpui::Bounds {
                        origin: gpui::point(gpui::ScaledPixels(qx), gpui::ScaledPixels(qy)),
                        size: gpui::size(gpui::ScaledPixels(qw), gpui::ScaledPixels(qh)),
                    },
                    content_mask: gpui::ContentMask {
                        bounds: gpui::Bounds {
                            origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                            size: gpui::size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
                        },
                    },
                    background: color,
                    ..Default::default()
                });
            }
            scene.finish();
            scene
        };
        let scene_a = make(10., 10.);
        let scene_b = make(20., 14.);

        renderer.render_scene(&scene_a, viewport).unwrap();
        let damage = gpui::Bounds {
            origin: gpui::point(DevicePixels(8), DevicePixels(8)),
            size: gpui::size(DevicePixels(36), DevicePixels(30)),
        };
        renderer
            .render_scene_damaged(&scene_b, viewport, Some(damage))
            .unwrap();
        let partial = renderer.read_image().unwrap();
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_custom_pass_larger_than_the_viewport_limit_is_an_error() -> anyhow::Result<()> {
        const SHADER: &str = "
            @group(0) @binding(0) var<uniform> color: vec4<f32>;

            @vertex
            fn vertex() -> @builtin(position) vec4<f32> {
                return vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }

            @fragment
            fn fragment() -> @location(0) vec4<f32> {
                return color;
            }
        ";

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let bounds = gpui::Bounds {
            origin: Default::default(),
            size: gpui::size(gpui::ScaledPixels(8.), gpui::ScaledPixels(100_000.)),
        };
        let mut scene = Scene::default();
        let result = renderer.paint_custom(
            &mut scene,
            gpui::CustomPass {
                bounds,
                content_mask: gpui::ContentMask { bounds },
                source: SHADER,
                vertex: "vertex",
                fragment: "fragment",
                uniforms: &[0.; 4],
                vertices: &[],
                vertex_count: 3,
            },
            None,
        );
        assert!(result.is_err());
        scene.finish();
        renderer.render_scene_to_image(&scene, device_size(8, 8))?;
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_clips_custom_passes_to_the_damage() -> anyhow::Result<()> {
        // One triangle that covers the whole viewport.
        const SHADER: &str = "
            @group(0) @binding(0) var<uniform> color: vec4<f32>;

            @vertex
            fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
                let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
                return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
            }

            @fragment
            fn fragment() -> @location(0) vec4<f32> {
                return color;
            }
        ";

        let viewport = device_size(64, 64);
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let bounds = gpui::Bounds {
            origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
            size: gpui::size(gpui::ScaledPixels(64.), gpui::ScaledPixels(64.)),
        };
        let content_mask = gpui::ContentMask { bounds };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask,
            background: gpui::white().into(),
            ..Default::default()
        });
        // Half transparent black darkens a pixel again each time it is blended over it.
        renderer.paint_custom(
            &mut scene,
            gpui::CustomPass {
                bounds,
                content_mask,
                source: SHADER,
                vertex: "vertex",
                fragment: "fragment",
                uniforms: &[0., 0., 0., 0.5],
                vertices: &[],
                vertex_count: 3,
            },
            None,
        )?;
        scene.finish();

        let full = renderer.render_scene_to_image(&scene, viewport)?;
        let damage = gpui::Bounds {
            origin: gpui::point(DevicePixels(8), DevicePixels(8)),
            size: gpui::size(DevicePixels(16), DevicePixels(16)),
        };
        renderer.render_scene_damaged(&scene, viewport, Some(damage))?;
        assert_eq!(renderer.read_image()?, full);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_custom_pass_with_a_bad_shader_is_an_error() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        let result = renderer.paint_custom(
            &mut scene,
            gpui::CustomPass {
                bounds: Default::default(),
                content_mask: Default::default(),
                source: "not a shader",
                vertex: "vertex",
                fragment: "fragment",
                uniforms: &[0.],
                vertices: &[],
                vertex_count: 3,
            },
            None,
        );
        assert!(result.is_err());
        scene.finish();
        renderer.render_scene_to_image(&scene, device_size(8, 8))?;
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn continuous_corners_match_core_animation() {
        use gpui::PlatformHeadlessRenderer as _;

        // The top row of a white box of 120 by 120 pixels whose corners have a radius of 20, as
        // Core Animation draws it.
        const TOP_ROW: [u8; 30] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17, 62, 96, 127, 153, 172, 189, 201, 212,
            219, 226, 231, 237, 242, 247, 251,
        ];
        let bounds = gpui::Bounds {
            origin: Default::default(),
            size: gpui::size(gpui::ScaledPixels(120.), gpui::ScaledPixels(120.)),
        };
        let content_mask = gpui::ContentMask { bounds };
        let quad = gpui::Quad {
            bounds,
            content_mask,
            corner_radii: gpui::Corners::all(gpui::ScaledPixels(20.)),
            corner_curve: gpui::CornerCurve::Continuous,
            ..Default::default()
        };
        let fill = gpui::Quad {
            background: gpui::white().into(),
            ..quad
        };
        let border = gpui::Quad {
            border_color: gpui::white(),
            border_widths: gpui::Edges::all(gpui::ScaledPixels(2.)),
            ..quad
        };
        let shadow = gpui::Shadow {
            order: 0,
            blur_radius: Default::default(),
            bounds,
            corner_radii: Default::default(),
            content_mask,
            color: gpui::white(),
            shape_bounds: bounds,
            shape_corner_radii: quad.corner_radii,
            inset: Default::default(),
            corner_curve: quad.corner_curve,
            pad: 0,
        };

        let viewport = gpui::size(DevicePixels(120), DevicePixels(120));
        let mut renderer = WgpuHeadlessRenderer::new().unwrap();
        for primitive in [
            gpui::Primitive::from(fill),
            gpui::Primitive::from(border),
            gpui::Primitive::from(shadow),
        ] {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask,
                background: gpui::black().into(),
                ..Default::default()
            });
            scene.insert_primitive(primitive);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, viewport).unwrap();
            for (column, &expected) in TOP_ROW.iter().enumerate() {
                let [actual, ..] = image.pixels()[column];
                assert!(
                    actual.abs_diff(expected) <= 8,
                    "column {column} was {actual}, expected {expected}"
                );
            }
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_matches_full_redraw_with_culled_paths() -> anyhow::Result<()> {
        let viewport = device_size(128, 64);
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let path = |x: f32, width: f32, mask, color| -> anyhow::Result<PaintedPath> {
            let mut builder = gpui::PathBuilder::fill();
            builder.move_to(gpui::point(gpui::px(x), gpui::px(12.)));
            builder.line_to(gpui::point(gpui::px(x + width), gpui::px(12.)));
            builder.line_to(gpui::point(gpui::px(x + width), gpui::px(32.)));
            builder.line_to(gpui::point(gpui::px(x), gpui::px(28.)));
            builder.close();
            Ok(PaintedPath::new(
                builder.build()?,
                1.0,
                ContentMask { bounds: mask },
                gpui::rgb(color).into(),
            ))
        };
        let full_mask = Bounds::new(Point::default(), gpui::size(gpui::px(128.), gpui::px(64.)));
        let middle_mask = Bounds::new(
            gpui::point(gpui::px(64.), gpui::px(8.)),
            gpui::size(gpui::px(16.), gpui::px(32.)),
        );
        let make_scene = |left, right, quad| -> anyhow::Result<Scene> {
            let mut scene = Scene::default();
            scene.insert_primitive(test_quad(0., 0., 128., 64., gpui::rgb(0x293548).into()));
            scene.insert_primitive(path(44., 16., full_mask, 0x3f7850)?);
            // Один путь пересекает обе области. У следующего видимая часть между ними.
            scene.insert_primitive(path(16., 96., full_mask, 0x488bca)?);
            scene.insert_primitive(path(8., 112., middle_mask, 0xe7bd62)?);
            // Перекрытие с путями по обе стороны от quad разделяет их на два батча.
            scene.insert_primitive(test_quad(8., 16., 112., 8., gpui::hsla(0.8, 0.6, 0.5, 0.5)));
            scene.insert_primitive(path(12., 22., full_mask, left)?);
            scene.insert_primitive(path(48., 24., full_mask, 0xa53b54)?);
            scene.insert_primitive(path(94., 22., full_mask, right)?);
            scene.insert_primitive(test_quad(12., 48., 22., 8., gpui::rgb(quad).into()));
            scene.finish();
            let path_batches: Vec<_> = scene
                .batches()
                .filter_map(|batch| match batch {
                    PrimitiveBatch::Paths(range) => Some(range),
                    _ => None,
                })
                .collect();
            assert_eq!(path_batches, [0..3, 3..6]);
            Ok(scene)
        };
        let damage = |x, y, width, height| {
            Bounds::new(
                gpui::point(DevicePixels(x), DevicePixels(y)),
                device_size(width, height),
            )
        };
        let path_damage = [damage(8, 8, 32, 28), damage(88, 8, 32, 28)];
        let quad_damage = [damage(8, 44, 32, 16)];
        let initial = make_scene(0x9e487d, 0x72a224, 0x2488a7)?;
        let mut scratch = PathScratch::default();
        for (regions, expected) in [
            (path_damage.as_slice(), 3),
            (&path_damage[..1], 2),
            (quad_damage.as_slice(), 0),
        ] {
            let scissors = redraw_scissors(Some(regions), viewport);
            scratch.prepare_scissors(&initial.paths, &scissors);
            assert_eq!(scratch.paints.len(), expected);
        }
        let mut previous = renderer.render_scene_to_image(&initial, viewport)?;
        for (scene, rectangles, probes, case) in [
            (
                make_scene(0x8ac232, 0xd78148, 0x2488a7)?,
                path_damage.as_slice(),
                &[24 * 128 + 20, 24 * 128 + 104][..],
                "частичное обновление путей в двух областях",
            ),
            (
                make_scene(0x9e487d, 0xd78148, 0x2488a7)?,
                &path_damage[..1],
                &[24 * 128 + 20][..],
                "обновление пути только в левой области",
            ),
            (
                make_scene(0x9e487d, 0xd78148, 0xea6666)?,
                quad_damage.as_slice(),
                &[52 * 128 + 20][..],
                "обновление quad вне всех путей",
            ),
        ] {
            let target = renderer
                .render_target
                .as_ref()
                .context("нет целевой текстуры для отрисовки")?;
            renderer.core.render_frame_damaged(
                &scene,
                &target.texture,
                &target.view,
                viewport,
                wgpu::Color::BLACK,
                Some(rectangles),
                None,
                None,
            )?;
            let partial = renderer.read_image()?;
            let full = renderer.render_scene_to_image(&scene, viewport)?;
            for &index in probes {
                assert_ne!(previous.pixels()[index], full.pixels()[index], "{case}");
            }
            assert_images_within(&partial, &full, 0, case);
            previous = full;
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_trims_quads_without_changing_depth() -> anyhow::Result<()> {
        let viewport = device_size(96, 24);
        let damage = Bounds::new(
            Point::new(DevicePixels(36), DevicePixels(2)),
            device_size(24, 20),
        );
        let make_scene = |color| {
            let mut scene = Scene::default();
            for x in [0., 8., 16., 24.] {
                scene.insert_primitive(test_quad(x, 4., 6., 16., gpui::green()));
            }
            let bounds = scaled_bounds(36., 10., 24., 3.);
            scene.insert_primitive(Underline {
                order: 0,
                wave_thickness: 3.0.into(),
                bounds,
                content_mask: ContentMask { bounds },
                color: gpui::white(),
                thickness: 3.0.into(),
                wavy: Default::default(),
            });
            scene.insert_primitive(test_quad(40., 4., 16., 16., color));
            scene.insert_primitive(test_quad(48., 5., 8., 14., gpui::green().opacity(0.5)));
            scene.finish();
            assert_eq!(scene.quads.len(), 6);
            scene
        };
        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;
            let before = renderer.render_scene_to_image(&make_scene(gpui::red()), viewport)?;
            let quad_binding = renderer.core.resources().instance_bind_groups["quads_bind_group"]
                .2
                .clone();
            let scene = make_scene(gpui::blue());
            assert!(scene.quads[3].order <= scene.underlines[0].order);
            assert!(scene.underlines[0].order < scene.quads[4].order);
            renderer.render_scene_damaged(&scene, viewport, Some(damage))?;
            assert_eq!(
                renderer.core.resources().instance_bind_groups["quads_bind_group"].2,
                quad_binding
            );
            let partial = renderer.read_image()?;
            let full = renderer.render_scene_to_image(&scene, viewport)?;
            for x in [42, 52] {
                assert_ne!(before.pixels()[11 * 96 + x], full.pixels()[11 * 96 + x]);
            }
            assert_images_within(&partial, &full, 0, "частичная отрисовка прямоугольников");

            let mut grid = Scene::default();
            for (x, y) in [(0., 4.), (24., 4.), (48., 12.), (72., 4.), (88., 4.)] {
                grid.insert_primitive(test_quad(x, y, 8., 8., gpui::red()));
            }
            grid.finish();
            for (scissors, expected_range) in [
                ([None].as_slice(), 0..5),
                (&[Some((72, 4, 8, 8))], 3..4),
                (&[Some((36, 4, 4, 8))], 0..0),
                (&[Some((24, 4, 56, 8))], 1..4),
                (&[Some((0, 4, 8, 8)), Some((72, 4, 8, 8))], 0..5),
            ] {
                let mut offset = 0;
                let bindings =
                    renderer
                        .core
                        .write_instances_for_scissors(&grid, &mut offset, scissors)?;
                let expected = renderer
                    .core
                    .advance_primitive_offset(0, &grid.quads[expected_range.clone()]);
                assert_eq!(Some(offset), expected);
                assert_eq!(bindings.quad_range, expected_range);
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_uploads_only_the_needed_sprite_range() -> anyhow::Result<()> {
        use gpui::{AtlasKey, PlatformAtlas as _, RenderSvgParams, TransformationMatrix};

        let viewport = device_size(96, 24);
        let damage = Bounds::new(
            Point::new(DevicePixels(20), DevicePixels(4)),
            device_size(32, 16),
        );
        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;
            let tile = renderer
                .core
                .atlas
                .get_or_insert_with(
                    AtlasKey::Svg(RenderSvgParams {
                        path: "sprite-mask".into(),
                        size: device_size(2, 2),
                    }),
                    &mut || Ok(Some((device_size(2, 2), vec![255u8; 4].into()))),
                )?
                .context("атлас не вернул тайл глифа")?;
            let make_scene = |color| {
                // Видны спрайты с индексами 1 и 3. Последний попадает в область только после сдвига.
                let sprites = [
                    (4., 0., gpui::white()),
                    (24., 0., color),
                    (56., 0., gpui::white()),
                    (72., -32., gpui::white()),
                    (88., 0., gpui::white()),
                ];
                let mut scene = Scene::default();
                // Текстурный транспорт адресует спрайты после данных фона.
                scene.insert_primitive(test_quad(0., 0., 96., 24., gpui::black()));
                for (x, dx, color) in sprites {
                    scene.insert_primitive(MonochromeSprite {
                        order: 0,
                        animation: Default::default(),
                        tile,
                        bounds: scaled_bounds(x, 8., 8., 8.),
                        content_mask: ContentMask {
                            bounds: scaled_bounds(0., 0., 96., 24.),
                        },
                        color,
                        transformation: TransformationMatrix::unit()
                            .translate(Point::new(ScaledPixels(dx), ScaledPixels(0.))),
                    });
                }
                scene.finish();
                assert!(
                    scene
                        .monochrome_sprites
                        .iter()
                        .map(|sprite| sprite.bounds.origin.x.0)
                        .eq(sprites.map(|(x, _, _)| x))
                );
                scene
            };

            let before = renderer.render_scene_to_image(&make_scene(gpui::red()), viewport)?;
            let scene = make_scene(gpui::blue());
            renderer.render_scene_damaged(&scene, viewport, Some(damage))?;
            let partial = renderer.read_image()?;
            let full = renderer.render_scene_to_image(&scene, viewport)?;
            let changed = 12 * 96 + 28;
            let translated = 12 * 96 + 44;
            assert_ne!(before.pixels()[changed], before.pixels()[0]);
            assert_ne!(before.pixels()[translated], before.pixels()[0]);
            assert_ne!(before.pixels()[changed], full.pixels()[changed]);
            assert_images_within(
                &partial,
                &full,
                0,
                &format!("частичная отрисовка спрайтов, текстура={uses_texture}"),
            );

            let mut full_offset = 0;
            renderer.core.write_instances(&scene, &mut full_offset)?;
            let mut partial_offset = 0;
            renderer.core.write_instances_for_scissors(
                &scene,
                &mut partial_offset,
                &[Some((20, 4, 32, 16))],
            )?;
            let stride = std::mem::size_of::<MonochromeSprite>() as u64;
            assert_eq!(partial_offset + 3 * stride, full_offset);
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_matches_full_redraw_with_mixed_culled_batches() {
        use gpui::PlatformHeadlessRenderer as _;

        let viewport = gpui::size(DevicePixels(256), DevicePixels(256));
        let mut renderer = WgpuHeadlessRenderer::new().unwrap();
        let full_mask = gpui::ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                size: gpui::size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
            },
        };
        let make = |spinner_x: f32, spinner_y: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds: gpui::Bounds {
                    origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                    size: gpui::size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x18222c).into(),
                ..Default::default()
            });
            for i in 0..80 {
                let x = ((i * 29) % 210) as f32;
                let y = ((i * 37) % 210) as f32;
                scene.insert_primitive(gpui::Quad {
                    bounds: gpui::Bounds {
                        origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                        size: gpui::size(gpui::ScaledPixels(24.), gpui::ScaledPixels(16.)),
                    },
                    content_mask: full_mask,
                    background: gpui::hsla(0.55, 0.4, 0.4, if i % 2 == 0 { 1.0 } else { 0.5 })
                        .into(),
                    ..Default::default()
                });
                if i % 4 == 0 {
                    scene.insert_primitive(gpui::Shadow {
                        blur_radius: gpui::ScaledPixels(6.),
                        bounds: gpui::Bounds {
                            origin: gpui::point(
                                gpui::ScaledPixels(x - 6.),
                                gpui::ScaledPixels(y - 6.),
                            ),
                            size: gpui::size(gpui::ScaledPixels(36.), gpui::ScaledPixels(28.)),
                        },
                        shape_bounds: gpui::Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                            size: gpui::size(gpui::ScaledPixels(24.), gpui::ScaledPixels(16.)),
                        },
                        content_mask: full_mask,
                        color: gpui::hsla(0.0, 0.0, 0.0, 0.35),
                        corner_radii: Default::default(),
                        shape_corner_radii: Default::default(),
                        inset: Default::default(),
                        order: Default::default(),
                        corner_curve: Default::default(),
                        pad: 0,
                    });
                }
                if i % 3 == 0 {
                    scene.insert_primitive(gpui::Underline {
                        order: Default::default(),
                        wave_thickness: gpui::ScaledPixels(2.),
                        bounds: gpui::Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y + 12.)),
                            size: gpui::size(gpui::ScaledPixels(20.), gpui::ScaledPixels(2.)),
                        },
                        content_mask: full_mask,
                        color: gpui::hsla(0.1, 0.8, 0.6, 0.9),
                        thickness: gpui::ScaledPixels(2.),
                        wavy: Default::default(),
                    });
                }
            }
            scene.insert_primitive(gpui::Quad {
                bounds: gpui::Bounds {
                    origin: gpui::point(
                        gpui::ScaledPixels(spinner_x),
                        gpui::ScaledPixels(spinner_y),
                    ),
                    size: gpui::size(gpui::ScaledPixels(22.), gpui::ScaledPixels(22.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x568fd6).into(),
                ..Default::default()
            });
            scene.finish();
            scene
        };
        let scene_a = make(110., 110.);
        let scene_b = make(114., 112.);
        renderer.render_scene(&scene_a, viewport).unwrap();
        let damage = gpui::Bounds {
            origin: gpui::point(DevicePixels(108), DevicePixels(108)),
            size: gpui::size(DevicePixels(30), DevicePixels(28)),
        };
        renderer
            .render_scene_damaged(&scene_b, viewport, Some(damage))
            .unwrap();
        let partial = renderer.read_image().unwrap();
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn instance_bindings_follow_the_buffer_and_range() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();
        let first = renderer.core.write_instances(&scene, &mut 0)?.quads;
        let again = renderer.core.write_instances(&scene, &mut 0)?.quads;
        assert!(first.bind_group.is_some());
        assert!(first.bind_group == again.bind_group);

        let mut offset = renderer.core.instance_data_alignment;
        let moved = renderer.core.write_instances(&scene, &mut offset)?.quads;
        let mut offset = renderer.core.instance_data_alignment;
        scene.quads.push(composite_quad(8., 0., 8., 8.));
        let larger = renderer.core.write_instances(&scene, &mut offset)?.quads;
        if !renderer.core.uses_texture_instance_data {
            assert!(first.bind_group != moved.bind_group);
            assert!(moved.bind_group != larger.bind_group);
        }
        scene.quads.truncate(1);
        let mut offset = renderer.core.instance_data_alignment;
        let smaller = renderer.core.write_instances(&scene, &mut offset)?.quads;
        assert!(larger.bind_group == smaller.bind_group);

        let capacity = renderer.instance_data_capacity();
        renderer.core.reallocate_instance_data(capacity);
        let mut offset = renderer.core.instance_data_alignment;
        let replaced = renderer.core.write_instances(&scene, &mut offset)?.quads;
        assert!(smaller.bind_group != replaced.bind_group);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn path_tile_bindings_follow_the_buffer_and_ranges() -> anyhow::Result<()> {
        let mut builder = gpui::PathBuilder::fill();
        builder.add_polygon(
            &[
                Point::default(),
                gpui::point(gpui::px(8.), gpui::px(0.)),
                gpui::point(gpui::px(0.), gpui::px(8.)),
            ],
            true,
        );
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), gpui::size(gpui::px(8.), gpui::px(8.))),
        };
        let path = PaintedPath::new(builder.build()?, 1., mask, gpui::blue().into());
        let mut paths = PathScratch::default();
        paths.prepare_scissors(&[path], &[None]);
        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;
            let shift = renderer.core.instance_data_alignment;
            let write = |core: &mut WgpuRendererCore, paths: &PathScratch, mut offset| {
                let mut upload = InstanceUpload {
                    offset: &mut offset,
                    frame_bytes: None,
                    staging: None,
                };
                core.write_path_tiles(paths, &mut upload)
                    .map(|binding| binding.tiles.bind_group)
            };
            let first = write(&mut renderer.core, &paths, 0)?;
            assert!(first.is_some());
            assert!(first == write(&mut renderer.core, &paths, 0)?);
            let moved = write(&mut renderer.core, &paths, shift)?;
            paths.tiles.push(paths.tiles[0]);
            let larger = write(&mut renderer.core, &paths, shift)?;
            if !renderer.core.uses_texture_instance_data {
                assert!(first != moved);
                assert!(moved != larger);
            }
            paths.tiles.pop();
            let smaller = write(&mut renderer.core, &paths, shift)?;
            assert!(larger == smaller);
            let capacity = renderer.instance_data_capacity();
            renderer.core.reallocate_instance_data(capacity);
            assert!(smaller != write(&mut renderer.core, &paths, shift)?);
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_empty_batches_leave_no_gaps_in_instance_data() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        let mut offset = 0;
        let bindings = renderer.core.write_instances(&scene, &mut offset)?;
        assert_eq!(offset, 0);
        assert!(bindings.quads.bind_group.is_none());
        assert!(bindings.path_tiles.tiles.bind_group.is_none());
        assert!(bindings.polychrome_sprites.bind_group.is_none());
        let scratch = PathScratch::default();
        assert_eq!(
            renderer.core.frame_instance_data_bytes(&scene, &scratch),
            Some(0)
        );

        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();
        let expected = renderer.core.advance_instance_offset(0, &scene.quads);
        renderer.core.write_instances(&scene, &mut offset)?;
        assert_eq!(Some(offset), expected);
        assert_eq!(
            renderer.core.frame_instance_data_bytes(&scene, &scratch),
            expected
        );

        let viewport = device_size(16, 8);
        let red = renderer.render_scene_to_image(&scene, viewport)?;
        let empty = renderer.render_scene_to_image(&Scene::default(), viewport)?;
        let restored = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(red.pixels()[0], [0, 0, 255, 255]);
        assert_eq!(empty.pixels()[0], [0, 0, 0, 255]);
        assert_eq!(red, restored);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_compacts_non_quad_instances_and_matches_full_redraw()
    -> anyhow::Result<()> {
        use gpui::{
            AtlasKey, FontId, GlyphId, ImageId, Pixels, PlatformAtlas as _, RenderGlyphParams,
            RenderImageParams, TransformationMatrix, test_effects,
        };

        let viewport = device_size(160, 96);
        let full_mask = ContentMask {
            bounds: scaled_bounds(0., 0., 160., 96.),
        };
        let middle_mask = ContentMask {
            bounds: scaled_bounds(60., 0., 36., 96.),
        };
        let damage = |x, y, width, height| {
            Bounds::new(
                gpui::point(DevicePixels(x), DevicePixels(y)),
                device_size(width, height),
            )
        };
        let left_damage = damage(8, 6, 38, 84);
        let right_damage = damage(116, 6, 38, 84);
        let offscreen_damage = damage(200, 0, 16, 16);

        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;
            let mono_tile = renderer
                .core
                .atlas
                .get_or_insert_with(
                    AtlasKey::Glyph(RenderGlyphParams {
                        font_id: FontId(0),
                        glyph_id: GlyphId(11),
                        font_size: Pixels::from(14.0),
                        subpixel_variant: Point::default(),
                        scale_factor: 1.0,
                        is_emoji: false,
                        subpixel_rendering: false,
                        dilation: 0,
                    }),
                    &mut || {
                        Ok(Some((
                            device_size(4, 4),
                            vec![
                                64, 192, 255, 128, 255, 96, 160, 224, 128, 255, 64, 192, 224, 160,
                                96, 255,
                            ]
                            .into(),
                        )))
                    },
                )?
                .context("missing monochrome glyph tile")?;
            let subpixel_tile = renderer
                .core
                .atlas
                .get_or_insert_with(
                    AtlasKey::Glyph(RenderGlyphParams {
                        font_id: FontId(0),
                        glyph_id: GlyphId(12),
                        font_size: Pixels::from(14.0),
                        subpixel_variant: Point::default(),
                        scale_factor: 1.0,
                        is_emoji: false,
                        subpixel_rendering: true,
                        dilation: 0,
                    }),
                    &mut || {
                        let mut bytes = Vec::with_capacity(4 * 4 * 4);
                        for i in 0..16u8 {
                            bytes.extend([
                                64 + i.wrapping_mul(11),
                                96 + i.wrapping_mul(7),
                                128 + i.wrapping_mul(5),
                                255,
                            ]);
                        }
                        Ok(Some((device_size(4, 4), bytes.into())))
                    },
                )?
                .context("missing subpixel glyph tile")?;
            let insert_poly = |id: usize, seed: u8| -> anyhow::Result<gpui::AtlasTile> {
                renderer
                    .core
                    .atlas
                    .get_or_insert_with(
                        AtlasKey::Image(RenderImageParams {
                            image_id: ImageId(id),
                            frame_index: 0,
                        }),
                        &mut || {
                            let mut bytes = Vec::with_capacity(513 * 4 * 4);
                            for y in 0..4u8 {
                                for x in 0..513usize {
                                    bytes.extend([
                                        seed.wrapping_add((x as u8).wrapping_mul(3)),
                                        seed.wrapping_add(y.wrapping_mul(41)),
                                        255u8.wrapping_sub(seed),
                                        255,
                                    ]);
                                }
                            }
                            Ok(Some((device_size(513, 4), bytes.into())))
                        },
                    )?
                    .context("missing polychrome image tile")
            };
            let poly_tile_a = insert_poly(201, 40)?;
            let poly_tile_b = insert_poly(202, 175)?;
            assert_ne!(poly_tile_a.texture_id, poly_tile_b.texture_id);

            let make_scene = |left_color: u32, right_color: u32, with_backdrop: bool| {
                let mut scene = Scene::default();
                scene.insert_primitive(test_quad(0., 0., 160., 96., gpui::rgb(0x18222c).into()));

                let shadow = |x, width, mask, color| Shadow {
                    order: 0,
                    blur_radius: ScaledPixels(4.),
                    bounds: scaled_bounds(x, 10., width, 16.),
                    shape_bounds: scaled_bounds(x + 2., 12., width - 4., 12.),
                    content_mask: mask,
                    color,
                    corner_radii: Corners::default(),
                    shape_corner_radii: Corners::default(),
                    inset: Default::default(),
                    corner_curve: Default::default(),
                    pad: 0,
                };
                scene.insert_primitive(shadow(12., 24., full_mask, gpui::rgb(left_color).into()));
                scene.insert_primitive(shadow(68., 24., full_mask, gpui::rgb(0x556677).into()));
                scene.insert_primitive(shadow(122., 24., full_mask, gpui::rgb(right_color).into()));
                // Bounds overlap left_damage, but content_mask clips it into the middle region.
                scene.insert_primitive(shadow(28., 60., middle_mask, gpui::rgb(0x993355).into()));

                let underline = |x, wavy: bool, color| Underline {
                    order: 0,
                    wave_thickness: ScaledPixels(2.),
                    bounds: scaled_bounds(x, 32., 24., 3.),
                    content_mask: full_mask,
                    color,
                    thickness: ScaledPixels(2.),
                    wavy: wavy.into(),
                };
                scene.insert_primitive(underline(12., false, gpui::rgb(left_color).into()));
                scene.insert_primitive(underline(68., false, gpui::rgb(0x44aa88).into()));
                scene.insert_primitive(underline(122., true, gpui::rgb(right_color).into()));

                let mono = |x, y, transformation, color| MonochromeSprite {
                    order: 0,
                    animation: Default::default(),
                    bounds: scaled_bounds(x, y, 12., 12.),
                    content_mask: full_mask,
                    color,
                    tile: mono_tile,
                    transformation,
                };
                scene.insert_primitive(mono(
                    12.,
                    40.,
                    TransformationMatrix::unit(),
                    gpui::rgb(left_color).into(),
                ));
                scene.insert_primitive(mono(
                    70.,
                    40.,
                    TransformationMatrix::unit(),
                    gpui::rgb(0xd8b45c).into(),
                ));
                // Untransformed bounds lie in the middle, transformed into left_damage.
                scene.insert_primitive(mono(
                    72.,
                    56.,
                    TransformationMatrix::unit()
                        .translate(gpui::point(ScaledPixels(-58.), ScaledPixels(0.))),
                    gpui::rgb(left_color).into(),
                ));
                // Untransformed bounds lie in left_damage, transformed into right_damage.
                scene.insert_primitive(mono(
                    14.,
                    56.,
                    TransformationMatrix::unit()
                        .translate(gpui::point(ScaledPixels(110.), ScaledPixels(0.))),
                    gpui::rgb(right_color).into(),
                ));

                let subpixel = |x, transformation, color| SubpixelSprite {
                    order: 0,
                    pad: 0,
                    bounds: scaled_bounds(x, 72., 12., 12.),
                    content_mask: full_mask,
                    color,
                    tile: subpixel_tile,
                    transformation,
                };
                scene.insert_primitive(subpixel(
                    72.,
                    TransformationMatrix::unit()
                        .translate(gpui::point(ScaledPixels(-58.), ScaledPixels(0.))),
                    gpui::rgb(left_color).into(),
                ));
                scene.insert_primitive(subpixel(
                    70.,
                    TransformationMatrix::unit(),
                    gpui::rgb(0x70c080).into(),
                ));
                scene.insert_primitive(subpixel(
                    124.,
                    TransformationMatrix::unit(),
                    gpui::rgb(right_color).into(),
                ));

                let poly = |x, y, tile, opacity| PolychromeSprite {
                    order: 0,
                    corner_curve: Default::default(),
                    pad: 0,
                    bounds: scaled_bounds(x, y, 12., 12.),
                    content_mask: full_mask,
                    tile,
                    grayscale: false.into(),
                    opacity,
                    corner_radii: Corners::default(),
                };
                let left_opacity = if left_color == 0xe05a47 { 1.0 } else { 0.65 };
                let right_opacity = if right_color == 0x4698e0 { 1.0 } else { 0.7 };
                scene.insert_primitive(poly(28., 40., poly_tile_a, left_opacity));
                scene.insert_primitive(poly(84., 40., poly_tile_b, 1.0));
                scene.insert_primitive(test_quad(
                    26.,
                    38.,
                    16.,
                    48.,
                    gpui::hsla(0.2, 0.4, 0.5, 0.2),
                ));
                scene.insert_primitive(test_quad(
                    82.,
                    38.,
                    16.,
                    32.,
                    gpui::hsla(0.6, 0.3, 0.4, 0.25),
                ));
                scene.insert_primitive(poly(84., 56., poly_tile_a, 1.0));
                scene.insert_primitive(poly(138., 40., poly_tile_b, right_opacity));
                scene.insert_primitive(poly(28., 72., poly_tile_b, left_opacity));

                if with_backdrop {
                    scene.insert_primitive(gpui::PaintCustom::backdrop_effect(
                        Rc::new(test_effects::inversion([8., 8., 144., 80.], [160, 96])),
                        full_mask,
                    ));
                }
                scene.finish();
                scene
            };

            let scene_a = make_scene(0xe05a47, 0x4698e0, false);
            let poly_batches = scene_a
                .batches()
                .filter(|batch| matches!(batch, PrimitiveBatch::PolychromeSprites { .. }))
                .count();
            assert!(poly_batches >= 3, "expected interleaved polychrome batches");

            let left_scissors = redraw_scissors(Some(&[left_damage]), viewport);
            let multi_scissors = redraw_scissors(Some(&[left_damage, right_damage]), viewport);

            let mut full_offset = 0;
            let full_bindings =
                renderer
                    .core
                    .write_instances_for_scissors(&scene_a, &mut full_offset, &[None])?;
            assert!(!renderer.core.instance_scratch.active);
            assert!(!full_bindings.single_scissor);

            let mut left_offset = 0;
            let left_bindings = renderer.core.write_instances_for_scissors(
                &scene_a,
                &mut left_offset,
                &left_scissors,
            )?;
            assert!(left_offset < full_offset, "uses_texture={uses_texture}");
            let scratch = &renderer.core.instance_scratch;
            assert!(scratch.active);
            assert!(left_bindings.single_scissor);
            let slices = scratch.slices(&scene_a);
            assert_eq!(slices.shadows.len(), 1);
            assert_eq!(slices.underlines.len(), 1);
            assert_eq!(slices.monochrome_sprites.len(), 2);
            assert_eq!(slices.subpixel_sprites.len(), 1);
            assert_eq!(slices.polychrome_sprites.len(), 2);
            assert_eq!(
                renderer
                    .core
                    .frame_instance_data_bytes_for_slices(&PathScratch::default(), &slices),
                Some(left_offset)
            );

            let mut multi_offset = 0;
            let multi_bindings = renderer.core.write_instances_for_scissors(
                &scene_a,
                &mut multi_offset,
                &multi_scissors,
            )?;
            assert!(multi_offset > left_offset && multi_offset < full_offset);
            let scratch = &renderer.core.instance_scratch;
            assert!(scratch.active);
            assert!(!multi_bindings.single_scissor);
            let slices = scratch.slices(&scene_a);
            assert_eq!(slices.shadows.len(), 2);
            assert_eq!(slices.underlines.len(), 2);
            assert_eq!(slices.monochrome_sprites.len(), 3);
            assert_eq!(slices.subpixel_sprites.len(), 2);
            assert_eq!(slices.polychrome_sprites.len(), 3);

            let mut empty_offset = 0;
            let _empty_bindings =
                renderer
                    .core
                    .write_instances_for_scissors(&scene_a, &mut empty_offset, &[])?;
            let scratch = &renderer.core.instance_scratch;
            assert!(scratch.active);
            let slices = scratch.slices(&scene_a);
            assert!(slices.shadows.is_empty());
            assert!(slices.underlines.is_empty());
            assert!(slices.monochrome_sprites.is_empty());
            assert!(slices.subpixel_sprites.is_empty());
            assert!(slices.polychrome_sprites.is_empty());
            assert_eq!(
                Some(empty_offset),
                renderer.core.advance_primitive_offset(0, &scene_a.quads)
            );

            let render_damaged = |renderer: &mut WgpuHeadlessRenderer,
                                  scene: &Scene,
                                  regions: &[Bounds<DevicePixels>]|
             -> anyhow::Result<gpui::BgraImage> {
                let target = renderer
                    .render_target
                    .as_ref()
                    .context("missing headless render target")?;
                let (texture, view) = (target.texture.clone(), target.view.clone());
                renderer.core.render_frame_damaged(
                    scene,
                    &texture,
                    &view,
                    viewport,
                    wgpu::Color::BLACK,
                    Some(regions),
                    None,
                    None,
                )?;
                renderer.read_image()
            };

            let initial = renderer.render_scene_to_image(&scene_a, viewport)?;

            // Single-scissor partial redraw.
            let scene_b = make_scene(0x3bc26f, 0x4698e0, false);
            let partial_left = render_damaged(&mut renderer, &scene_b, &[left_damage])?;
            let full_b = renderer.render_scene_to_image(&scene_b, viewport)?;
            assert_ne!(initial.as_bytes(), full_b.as_bytes());
            assert_eq!(
                partial_left.as_bytes(),
                full_b.as_bytes(),
                "single-scissor mismatch (uses_texture={uses_texture})"
            );

            // Multi-scissor partial redraw.
            let scene_c = make_scene(0xcf7836, 0x9b5de5, false);
            let partial_multi =
                render_damaged(&mut renderer, &scene_c, &[left_damage, right_damage])?;
            let full_c = renderer.render_scene_to_image(&scene_c, viewport)?;
            assert_ne!(full_b.as_bytes(), full_c.as_bytes());
            assert_eq!(
                partial_multi.as_bytes(),
                full_c.as_bytes(),
                "multi-scissor mismatch (uses_texture={uses_texture})"
            );

            // Empty and offscreen damage preserve the rendered frame.
            let after_empty = render_damaged(&mut renderer, &scene_a, &[])?;
            assert_eq!(after_empty.as_bytes(), full_c.as_bytes());
            renderer.render_scene_damaged(&scene_a, viewport, Some(offscreen_damage))?;
            assert_eq!(renderer.read_image()?.as_bytes(), full_c.as_bytes());

            // An effect that reads the frame widens the damage to its bounds, so the change on the right is drawn too.
            let backdrop_a = make_scene(0xe05a47, 0x4698e0, true);
            let backdrop_b = make_scene(
                0x3bc26f,
                if renderer.supports_backdrop_effects() {
                    0xd946ef
                } else {
                    0x4698e0
                },
                true,
            );
            renderer.render_scene_to_image(&backdrop_a, viewport)?;
            let partial_backdrop = render_damaged(&mut renderer, &backdrop_b, &[left_damage])?;
            let full_backdrop = renderer.render_scene_to_image(&backdrop_b, viewport)?;
            assert_eq!(
                partial_backdrop.as_bytes(),
                full_backdrop.as_bytes(),
                "backdrop mismatch (uses_texture={uses_texture})"
            );
            if renderer.supports_backdrop_effects() {
                assert_ne!(full_backdrop.as_bytes(), full_b.as_bytes());
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_a_frame_that_fits_does_not_grow_for_empty_batches() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let capacity = renderer.instance_data_capacity();
        let count = capacity as usize / std::mem::size_of::<Quad>();
        let mut scene = Scene::default();
        for x in 0..count {
            scene.insert_primitive(composite_quad(x as f32, 0., 1., 1.));
        }
        scene.finish();
        let viewport = device_size(count as i32, 1);
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(image.pixels()[count - 1], [0, 0, 255, 255]);
        assert_eq!(renderer.instance_data_capacity(), capacity);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_instance_data_starts_at_64_kib_and_grows_in_one_step() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        assert_eq!(renderer.instance_data_capacity(), 64 * 1024);
        assert_eq!(renderer.instance_data_reallocation_count(), 0);

        let mask = ContentMask {
            bounds: Bounds {
                origin: Point::default(),
                size: Size {
                    width: 64.0.into(),
                    height: 64.0.into(),
                },
            },
        };
        let mut small_scene = Scene::default();
        for i in 0..32u32 {
            let mut quad = composite_quad(0.0, 0.0, 16.0, 16.0);
            quad.order = i;
            small_scene.insert_primitive(quad);
        }
        small_scene.finish();
        renderer.render_scene(&small_scene, device_size(64, 64))?;
        assert_eq!(renderer.instance_data_capacity(), 64 * 1024);
        assert_eq!(renderer.instance_data_reallocation_count(), 0);

        let mut large_scene = Scene::default();
        for i in 0..1_100u32 {
            let mut quad = composite_quad((i % 48) as f32, ((i / 48) % 48) as f32, 8.0, 8.0);
            quad.order = i;
            large_scene.insert_primitive(quad);
        }
        for i in 0..700u32 {
            large_scene.insert_primitive(Shadow {
                order: 2_000 + i,
                blur_radius: 4.0.into(),
                bounds: Bounds {
                    origin: Point::new(2.0.into(), 2.0.into()),
                    size: Size::new(16.0.into(), 16.0.into()),
                },
                shape_bounds: Bounds {
                    origin: Point::new(4.0.into(), 4.0.into()),
                    size: Size::new(12.0.into(), 12.0.into()),
                },
                content_mask: mask,
                color: gpui::hsla(0.0, 0.0, 0.0, 0.25),
                corner_radii: Corners::default(),
                shape_corner_radii: Corners::default(),
                inset: Default::default(),
                corner_curve: Default::default(),
                pad: 0,
            });
        }
        for i in 0..400u32 {
            large_scene.insert_primitive(Underline {
                order: 3_000 + i,
                wave_thickness: 2.0.into(),
                bounds: Bounds {
                    origin: Point::new(0.0.into(), ScaledPixels((i % 40) as f32)),
                    size: Size::new(24.0.into(), 2.0.into()),
                },
                content_mask: mask,
                color: gpui::blue(),
                thickness: 2.0.into(),
                wavy: Default::default(),
            });
        }
        let mut front = composite_quad(0.0, 0.0, 4.0, 4.0);
        front.order = 10_000;
        front.background = gpui::rgb(0x00ff00).into();
        front.border_color = gpui::rgb(0x00ff00).into();
        large_scene.insert_primitive(front);
        large_scene.finish();

        let rendered = renderer.render_scene_to_image(&large_scene, device_size(64, 64))?;
        assert_eq!(renderer.instance_data_capacity(), 512 * 1024);
        assert_eq!(renderer.instance_data_reallocation_count(), 1);
        assert_eq!(rendered.pixels()[0], [0, 255, 0, 255]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_instance_data_and_path_scratch_shrink_after_sustained_low_usage() -> anyhow::Result<()>
    {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(64, 64);
        let path_mask = ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                size: gpui::size(gpui::px(64.), gpui::px(64.)),
            },
        };

        let mut spike_scene = Scene::default();
        for i in 0..4_000u32 {
            let mut quad = composite_quad((i % 32) as f32, ((i / 32) % 32) as f32, 16.0, 16.0);
            quad.order = i;
            spike_scene.insert_primitive(quad);
        }
        for i in 0..450u32 {
            let ox = (i % 32) as f32;
            let mut builder = gpui::PathBuilder::fill();
            builder.move_to(gpui::point(gpui::px(ox), gpui::px(0.)));
            builder.line_to(gpui::point(gpui::px(ox + 24.), gpui::px(0.)));
            builder.line_to(gpui::point(gpui::px(ox + 12.), gpui::px(24.)));
            builder.close();
            let path = builder.build()?;
            spike_scene.insert_primitive(PaintedPath::new(
                path,
                1.0,
                path_mask,
                gpui::blue().into(),
            ));
        }
        spike_scene.finish();

        renderer.render_scene(&spike_scene, viewport)?;
        assert_eq!(renderer.instance_data_capacity(), 1024 * 1024);
        assert!(renderer.path_scratch_capacity_bytes() > MAX_IDLE_SCRATCH_BYTES);

        let mut small_scene = Scene::default();
        small_scene.insert_primitive(composite_quad(0.0, 0.0, 64.0, 64.0));
        small_scene.finish();

        for _ in 0..30 {
            renderer.render_scene(&small_scene, viewport)?;
        }

        let mut medium_scene = Scene::default();
        for i in 0..1_800u32 {
            let mut quad = composite_quad(0.0, 0.0, 16.0, 16.0);
            quad.order = i;
            medium_scene.insert_primitive(quad);
        }
        medium_scene.finish();
        renderer.render_scene(&medium_scene, viewport)?;
        assert_eq!(renderer.instance_data_capacity(), 1024 * 1024);

        for _ in 0..(SHRINK_FRAMES - 1) {
            renderer.render_scene(&small_scene, viewport)?;
        }
        assert_eq!(renderer.instance_data_capacity(), 1024 * 1024);

        let image = renderer.render_scene_to_image(&small_scene, viewport)?;
        assert_eq!(renderer.instance_data_capacity(), 64 * 1024);
        assert_eq!(renderer.path_scratch_capacity_bytes(), 0);
        assert_eq!(image.pixels()[0], [0, 0, 255, 255]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn depth_texture_uses_unorm16_only_when_quad_depths_stay_separate() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(64, 48);

        let mut small_scene = Scene::default();
        small_scene.insert_primitive(composite_quad(0.0, 0.0, 16.0, 16.0));
        small_scene.finish();
        renderer.render_scene(&small_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);

        let mut boundary_scene = Scene::default();
        for index in 0..32_766u32 {
            let mut quad = composite_quad(0.0, 0.0, 16.0, 16.0);
            quad.order = index;
            boundary_scene.insert_primitive(quad);
        }
        let mut front = composite_quad(0.0, 0.0, 16.0, 16.0);
        front.order = 32_766;
        front.background = gpui::rgb(0x00ff00).into();
        front.border_color = gpui::rgb(0x00ff00).into();
        boundary_scene.insert_primitive(front);
        boundary_scene.finish();
        let boundary_image = renderer.render_scene_to_image(&boundary_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        assert_eq!(boundary_image.pixels()[0], [0, 255, 0, 255]);

        let mut large_scene = Scene::default();
        for index in 0..32_768u32 {
            let mut quad = composite_quad(0.0, 0.0, 16.0, 16.0);
            quad.order = index;
            large_scene.insert_primitive(quad);
        }
        large_scene.finish();
        renderer.render_scene(&large_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 4);

        let quad = composite_quad(0.0, 0.0, 16.0, 16.0);
        let mut custom_scene = Scene::default();
        let uniforms = [0.0; 4];
        renderer.paint_custom(
            &mut custom_scene,
            CustomPass {
                bounds: quad.bounds,
                content_mask: quad.content_mask,
                source: r#"
struct Uniforms {
    values: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(uniforms.values.x, 0.0, 0.0, 1.0);
}
"#,
                vertex: "vs_main",
                fragment: "fs_main",
                uniforms: &uniforms,
                vertices: &[],
                vertex_count: 3,
            },
            None,
        )?;
        custom_scene.finish();
        renderer.render_scene(&custom_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 4);
        Ok(())
    }

    #[test]
    fn wgpu_instance_texture_dimensions_cover_startup_growth_and_non_power_of_two_limits() {
        assert_eq!(
            WgpuRendererCore::instance_texture_dimensions(64 * 1024, 16_384),
            (4_096, 1, 64 * 1024)
        );
        assert_eq!(
            WgpuRendererCore::instance_texture_dimensions(512 * 1024, 16_384),
            (16_384, 2, 512 * 1024)
        );
        assert_eq!(
            WgpuRendererCore::instance_texture_dimensions(64 * 1024, 2_048),
            (2_048, 2, 64 * 1024)
        );
        let (width, height, capacity) =
            WgpuRendererCore::instance_texture_dimensions(64 * 1024, 2_000);
        assert_eq!((width, height, capacity), (2_000, 3, 96_000));
        assert_eq!(
            WgpuRendererCore::instance_texture_dimensions(capacity, 2_000).2,
            capacity
        );
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn release_surface_attachments_drops_depth_path_scratch_and_retired_group_targets()
    -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = recorded_group_scene(4.0, 4.0, 32.0, 24.0);
        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(4.), gpui::px(4.)));
        builder.line_to(gpui::point(gpui::px(28.), gpui::px(4.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(20.)));
        builder.close();
        let path = builder.build()?;
        scene.insert_primitive(PaintedPath::new(
            path,
            1.0,
            ContentMask {
                bounds: gpui::Bounds {
                    origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                    size: gpui::size(gpui::px(64.), gpui::px(48.)),
                },
            },
            gpui::blue().into(),
        ));
        scene.finish();

        renderer.render_scene(&scene, device_size(64, 48))?;
        renderer.retire_group_targets()?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        assert_eq!(renderer.cached_group_target_count(), 1);
        assert!(renderer.path_scratch_capacity_bytes() > 0);

        renderer.release_surface_attachments();
        assert_eq!(renderer.depth_texture_bytes(), 0);
        assert_eq!(renderer.cached_group_target_count(), 0);
        assert_eq!(renderer.path_scratch_capacity_bytes(), 0);

        let recovered = renderer.render_scene_to_image(&scene, device_size(64, 48))?;
        assert_eq!(recovered.size(), device_size(64, 48));
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        Ok(())
    }

    #[test]
    fn desired_maximum_frame_latency_uses_two_buffers_for_software_adapters() {
        assert_eq!(
            SurfaceRenderer::desired_maximum_frame_latency(wgpu::DeviceType::Cpu),
            1
        );
        for device_type in [
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::Other,
        ] {
            assert_eq!(
                SurfaceRenderer::desired_maximum_frame_latency(device_type),
                2
            );
        }
    }

    #[cfg(not(target_family = "wasm"))]
    impl WgpuHeadlessRenderer {
        fn new_for_test(
            uses_texture_instance_data: bool,
            alpha_mode: wgpu::CompositeAlphaMode,
        ) -> anyhow::Result<Self> {
            let (context, target_format) = WgpuContext::new_headless()?;
            let observed_error_generation = context.errors().current_generation();
            #[cfg(feature = "bench-support")]
            let gpu_frame_profiler = GpuFrameProfiler::new(&context.device, &context.queue);
            let atlas = Rc::new(WgpuAtlas::from_context(&context));
            let core = WgpuRendererCore::new_with_transport(
                &context,
                atlas,
                target_format,
                alpha_mode,
                uses_texture_instance_data,
            );
            Ok(Self {
                context,
                core,
                render_target: None,
                observed_error_generation,
                #[cfg(feature = "bench-support")]
                gpu_frame_profiler,
            })
        }

        fn render_with_clear(
            &mut self,
            scene: &Scene,
            size: Size<DevicePixels>,
            clear_color: wgpu::Color,
        ) -> anyhow::Result<gpui::BgraImage> {
            self.check_gpu_errors()?;
            self.ensure_render_target(size)?;
            let target = self
                .render_target
                .as_ref()
                .context("headless render target missing")?;
            let (texture, view) = (target.texture.clone(), target.view.clone());
            self.core
                .render_frame(scene, &texture, &view, size, clear_color, None)?;
            self.read_image()
        }

        /// Draws the opaque pass and the quad pass in isolation. When no quad in `scene`
        /// satisfies `is_opaque_rectangle`, the quad pass alone draws every pixel without
        /// early-Z rejection, providing an exact reference for the combined two-pass frame.
        fn isolated_quad_passes(
            &mut self,
            scene: &Scene,
            size: Size<DevicePixels>,
            clear_color: wgpu::Color,
        ) -> anyhow::Result<(gpui::BgraImage, gpui::BgraImage)> {
            self.check_gpu_errors()?;
            self.ensure_render_target(size)?;
            let target = self
                .render_target
                .as_ref()
                .context("headless render target missing")?;
            let frame_view = target.view.clone();

            let count = scene.quads.len();
            let depth_scale = quad_depth_scale(count);
            let depth_format = scene_depth_format(scene, depth_scale);
            self.core.use_depth_format(depth_format);
            let mut instance_offset = 0;
            let instance_bindings = self.core.write_instances(scene, &mut instance_offset)?;
            let needed =
                self.core
                    .resources
                    .pipelines
                    .needed_for_frame(scene, false, false, clear_color);
            self.core.resources.pipelines.ensure(
                &self.core.resources.device,
                &self.core.resources.bind_group_layouts,
                needed,
            );
            let globals = GlobalParams {
                viewport_size: [size.width.0 as f32, size.height.0 as f32],
                path_paint_base: instance_bindings.path_tiles.paint_base,
                path_curve_base: instance_bindings.path_tiles.curve_base,
                depth_scale,
                quad_count: instance_bindings.quad_range.len() as u32,
                premultiplied_alpha: self.core.resources().pipelines.premultiplied_alpha as u32,
                quad_base: instance_bindings.quad_range.start as u32,
            };
            self.core.resources().queue.write_buffer(
                &self.core.resources().globals_buffer,
                0,
                bytemuck::bytes_of(&globals),
            );
            self.core
                .ensure_depth_texture(frame_view.texture().size(), depth_format);
            let depth_view = self
                .core
                .depth_texture
                .as_ref()
                .context("depth texture missing")?
                .view
                .clone();

            {
                let mut encoder = self.core.resources().device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("isolated_opaque_pass"),
                    },
                );
                let mut queries = None;
                let mut pass = begin_scene_pass(
                    &mut encoder,
                    &frame_view,
                    &depth_view,
                    size,
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    &mut queries,
                );
                pass.set_bind_group(0, &self.core.resources().globals_bind_group, &[]);
                self.core.draw_opaque_quads(
                    &scene.quads,
                    0..count,
                    None,
                    &instance_bindings,
                    &mut pass,
                );
                end_scene_pass(pass, &mut queries);
                self.core
                    .resources()
                    .queue
                    .submit(std::iter::once(encoder.finish()));
            }
            let opaque = self.read_image()?;

            {
                let mut encoder = self.core.resources().device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("isolated_quad_pass"),
                    },
                );
                let mut queries = None;
                let mut pass = begin_scene_pass(
                    &mut encoder,
                    &frame_view,
                    &depth_view,
                    size,
                    wgpu::LoadOp::Clear(clear_color),
                    &mut queries,
                );
                pass.set_bind_group(0, &self.core.resources().globals_bind_group, &[]);
                pass.set_viewport(
                    0.0,
                    0.0,
                    size.width.0 as f32,
                    size.height.0 as f32,
                    0.0,
                    1.0,
                );
                WgpuRendererCore::draw_instances_visible(
                    &mut self.core.resources,
                    None,
                    &instance_bindings.quads,
                    |p| p.quads.as_ref().expect("quads pipeline compiled"),
                    &scene.quads,
                    0..count,
                    None,
                    |q| (q.bounds, &q.content_mask),
                    &mut pass,
                );
                end_scene_pass(pass, &mut queries);
                self.core
                    .resources()
                    .queue
                    .submit(std::iter::once(encoder.finish()));
            }
            let expected = self.read_image()?;
            Ok((opaque, expected))
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_renderers_on_one_device_share_compiled_pipelines() -> anyhow::Result<()> {
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0.0, 0.0, 64.0, 48.0));
        scene.insert_primitive(translucent_quad(8.0, 8.0, 16.0, 16.0, gpui::blue()));
        scene.finish();
        let render = |renderer: &mut WgpuHeadlessRenderer| -> anyhow::Result<_> {
            let image = renderer.render_scene_to_image(&scene, device_size(64, 48))?;
            Ok((
                image,
                renderer.core.resources.pipelines.quads.clone(),
                renderer.core.resources.pipelines.opaque_quads.clone(),
            ))
        };

        let mut first = WgpuHeadlessRenderer::new()?;
        let mut second = WgpuHeadlessRenderer::new()?;
        let expected = render(&mut first)?;
        assert!(expected.1.is_some() && expected.2.is_some());
        assert!(render(&mut second)? == expected);

        let format = second.core.target_format;
        let alpha_mode = second.core.resources.pipelines.alpha_mode;
        second
            .core
            .rebuild_pipelines(format, wgpu::CompositeAlphaMode::PreMultiplied);
        let alternate = render(&mut second)?;
        assert_ne!(alternate.1, expected.1);
        assert_eq!(alternate.2, expected.2);
        second.core.rebuild_pipelines(format, alpha_mode);
        assert!(render(&mut second)? == expected);
        Ok(())
    }

    /// Other tests use the same device, so this takes pipelines that they don't fill.
    #[cfg(not(target_family = "wasm"))]
    fn renderer_with_own_pipelines() -> anyhow::Result<WgpuHeadlessRenderer> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.core.resources.pipelines.shared = SharedPipelines::default();
        Ok(renderer)
    }

    #[cfg(not(target_family = "wasm"))]
    fn adapter_as(
        renderer: &WgpuHeadlessRenderer,
        backend: wgpu::Backend,
        device_type: wgpu::DeviceType,
    ) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            backend,
            device_type,
            ..renderer.core.adapter_info.clone()
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn compile_rest(renderer: &WgpuHeadlessRenderer, adapter: &wgpu::AdapterInfo) {
        let resources = &renderer.core.resources;
        resources
            .pipelines
            .compile_rest(&resources.device, &resources.bind_group_layouts, adapter);
    }

    #[cfg(not(target_family = "wasm"))]
    fn wait_for_compiling(renderer: &mut WgpuHeadlessRenderer) -> anyhow::Result<()> {
        Arc::get_mut(&mut renderer.core.resources.pipelines.shared.ahead)
            .and_then(|ahead| ahead.thread.take())
            .flatten()
            .context("no thread was started")?
            .join()
            .map_err(|_| anyhow::anyhow!("compiling failed"))
    }

    #[cfg(not(target_family = "wasm"))]
    fn ready(renderer: &WgpuHeadlessRenderer) -> Vec<&'static str> {
        let pipelines = renderer.core.resources.pipelines.shared.scene.lock();
        let mut names: Vec<_> = pipelines
            .iter()
            .filter(|(_, pipeline)| pipeline.get().is_some())
            .map(|(key, _)| key.name)
            .collect();
        names.sort_unstable();
        names
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn pipelines_compiled_on_another_thread_are_ready_for_the_first_frame_that_needs_them()
    -> anyhow::Result<()> {
        let mut plain = Scene::default();
        plain.insert_primitive(composite_quad(0.0, 0.0, 64.0, 48.0));
        plain.finish();
        let mut shaded = Scene::default();
        shaded.insert_primitive(composite_quad(0.0, 0.0, 64.0, 48.0));
        shaded.insert_primitive(translucent_quad(8.0, 8.0, 16.0, 16.0, gpui::blue()));
        shaded.insert_primitive(gpui::Underline {
            order: 0,
            wave_thickness: 2.0.into(),
            bounds: Bounds {
                origin: Point::new(4.0.into(), 30.0.into()),
                size: Size::new(40.0.into(), 4.0.into()),
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point::default(),
                    size: Size::new(64.0.into(), 48.0.into()),
                },
            },
            color: gpui::red(),
            thickness: 2.0.into(),
            wavy: false.into(),
        });
        shaded.finish();
        let viewport = device_size(64, 48);
        let expected = WgpuHeadlessRenderer::new()?.render_scene_to_image(&shaded, viewport)?;

        let mut renderer = renderer_with_own_pipelines()?;
        renderer.render_scene(&plain, viewport)?;
        assert_eq!(ready(&renderer), ["opaque_quads", "quads"]);

        // The adapter of the tests can be a software one, so pretend that it isn't.
        let on_gpu = adapter_as(
            &renderer,
            wgpu::Backend::Vulkan,
            wgpu::DeviceType::IntegratedGpu,
        );
        for (backend, device_type) in [
            (wgpu::Backend::Gl, wgpu::DeviceType::IntegratedGpu),
            (wgpu::Backend::Gl, wgpu::DeviceType::Other),
            (wgpu::Backend::Vulkan, wgpu::DeviceType::Cpu),
        ] {
            compile_rest(&renderer, &adapter_as(&renderer, backend, device_type));
            assert!(
                renderer
                    .core
                    .resources
                    .pipelines
                    .shared
                    .ahead
                    .thread
                    .get()
                    .is_none(),
                "{backend:?} {device_type:?}"
            );
        }
        compile_rest(&renderer, &on_gpu);
        // Another variant of the pipelines doesn't get another thread.
        renderer.core.use_depth_format(DEPTH32_FORMAT);
        compile_rest(&renderer, &on_gpu);
        renderer.core.use_depth_format(DEPTH16_FORMAT);
        wait_for_compiling(&mut renderer)?;

        let compiled = ready(&renderer);
        for name in ["underlines", "shadows", "path_tiles", "poly_sprites"] {
            assert!(
                compiled.contains(&name),
                "{name} is missing in {compiled:?}"
            );
        }
        assert!(
            renderer
                .core
                .resources
                .pipelines
                .shared
                .scene
                .lock()
                .keys()
                .all(|key| key.depth_format == DEPTH16_FORMAT)
        );
        assert!(renderer.render_scene_to_image(&shaded, viewport)? == expected);
        assert_eq!(ready(&renderer), compiled);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn the_thread_that_compiles_pipelines_ends_with_the_last_owner_of_the_device()
    -> anyhow::Result<()> {
        let renderer = renderer_with_own_pipelines()?;
        let on_gpu = adapter_as(
            &renderer,
            wgpu::Backend::Vulkan,
            wgpu::DeviceType::IntegratedGpu,
        );
        let context = renderer.core.resources.pipelines.shared.clone();
        compile_rest(&renderer, &on_gpu);
        let scene = Arc::clone(&context.scene);

        drop(renderer);
        assert!(!context.ahead.stop.load(Ordering::Relaxed));
        drop(context);
        // The thread has a reference until it ends.
        assert_eq!(Arc::strong_count(&scene), 1);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_thread_that_is_told_to_stop_compiles_no_more_pipelines() -> anyhow::Result<()> {
        let mut renderer = renderer_with_own_pipelines()?;
        let on_gpu = adapter_as(
            &renderer,
            wgpu::Backend::Vulkan,
            wgpu::DeviceType::IntegratedGpu,
        );
        let stop = &renderer.core.resources.pipelines.shared.ahead.stop;
        stop.store(true, Ordering::Relaxed);
        compile_rest(&renderer, &on_gpu);
        wait_for_compiling(&mut renderer)?;
        assert_eq!(ready(&renderer), [""; 0]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_pipelines_compile_lazily_on_first_use_and_skip_unused_primitives() -> anyhow::Result<()>
    {
        use gpui::{
            AtlasKey, FontId, GlyphId, ImageId, Pixels, PlatformAtlas as _, RenderGlyphParams,
            RenderImageParams, TransformationMatrix,
        };

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(64, 48);

        // Fresh renderer compiles nothing up front.
        assert_eq!(
            renderer.core.resources.pipelines.compiled,
            PipelineMask::EMPTY
        );
        assert_eq!(renderer.core.resources.pipelines.compiled.count(), 0);
        assert_eq!(renderer.core.pipeline_compilations, 0);

        // Transparency changes before the first draw compile nothing.
        let target_format = renderer.core.target_format;
        renderer
            .core
            .rebuild_pipelines(target_format, wgpu::CompositeAlphaMode::PreMultiplied);
        renderer
            .core
            .rebuild_pipelines(target_format, wgpu::CompositeAlphaMode::Opaque);
        assert_eq!(
            renderer.core.resources.pipelines.compiled,
            PipelineMask::EMPTY
        );
        assert_eq!(renderer.core.pipeline_compilations, 0);

        // An empty scene needs no pipelines.
        renderer.render_scene(&Scene::default(), viewport)?;
        assert_eq!(
            renderer.core.resources.pipelines.compiled,
            PipelineMask::EMPTY
        );
        assert_eq!(renderer.core.pipeline_compilations, 0);

        // A quad-only scene compiles only quads and opaque_quads, once.
        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(composite_quad(0.0, 0.0, 64.0, 48.0));
        quad_scene.finish();
        let quad_image = renderer.render_scene_to_image(&quad_scene, viewport)?;
        assert_eq!(quad_image.pixels()[0], [0, 0, 255, 255]);
        let expected_quad_mask = PipelineMask::QUADS.union(PipelineMask::OPAQUE_QUADS);
        assert_eq!(
            renderer.core.resources.pipelines.compiled,
            expected_quad_mask
        );
        assert_eq!(renderer.core.pipeline_compilations, 2);

        renderer.render_scene(&quad_scene, viewport)?;
        assert_eq!(renderer.core.pipeline_compilations, 2);

        // Add shadows, paths, underlines, monochrome, polychrome, and subpixel sprites.
        let bounds = Bounds {
            origin: Point::new(0.0.into(), 0.0.into()),
            size: Size::new(16.0.into(), 16.0.into()),
        };
        let mask = ContentMask {
            bounds: Bounds {
                origin: Point::new(0.0.into(), 0.0.into()),
                size: Size::new(64.0.into(), 48.0.into()),
            },
        };
        let mono_tile = renderer
            .core
            .atlas
            .get_or_insert_with(
                AtlasKey::Glyph(RenderGlyphParams {
                    font_id: FontId(0),
                    glyph_id: GlyphId(1),
                    font_size: Pixels::from(12.0),
                    subpixel_variant: Point::default(),
                    scale_factor: 1.0,
                    is_emoji: false,
                    subpixel_rendering: false,
                    dilation: 0,
                }),
                &mut || Ok(Some((device_size(2, 2), vec![255u8; 4].into()))),
            )?
            .expect("mono glyph tile");
        let subpixel_tile = renderer
            .core
            .atlas
            .get_or_insert_with(
                AtlasKey::Glyph(RenderGlyphParams {
                    font_id: FontId(0),
                    glyph_id: GlyphId(2),
                    font_size: Pixels::from(12.0),
                    subpixel_variant: Point::default(),
                    scale_factor: 1.0,
                    is_emoji: false,
                    subpixel_rendering: true,
                    dilation: 0,
                }),
                &mut || {
                    Ok(Some((
                        device_size(2, 2),
                        [255u8, 128, 0, 255].repeat(4).into(),
                    )))
                },
            )?
            .expect("subpixel glyph tile");
        let poly_tile = renderer
            .core
            .atlas
            .get_or_insert_with(
                AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(99),
                    frame_index: 0,
                }),
                &mut || Ok(Some((device_size(2, 2), vec![255u8; 16].into()))),
            )?
            .expect("poly image tile");

        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(4.0), gpui::px(4.0)));
        builder.line_to(gpui::point(gpui::px(20.0), gpui::px(4.0)));
        builder.line_to(gpui::point(gpui::px(12.0), gpui::px(20.0)));
        builder.close();
        let path = builder.build()?;

        let mut full_scene = Scene::default();
        full_scene.insert_primitive(composite_quad(0.0, 0.0, 64.0, 48.0));
        full_scene.insert_primitive(Shadow {
            order: 1,
            blur_radius: 4.0.into(),
            bounds,
            shape_bounds: bounds,
            content_mask: mask,
            color: gpui::hsla(0.0, 0.0, 0.0, 0.5),
            corner_radii: Corners::default(),
            shape_corner_radii: Corners::default(),
            inset: Default::default(),
            corner_curve: Default::default(),
            pad: 0,
        });
        full_scene.insert_primitive(PaintedPath::new(
            path,
            1.0,
            ContentMask {
                bounds: gpui::Bounds {
                    origin: gpui::point(gpui::px(0.0), gpui::px(0.0)),
                    size: gpui::size(gpui::px(64.0), gpui::px(48.0)),
                },
            },
            gpui::green().into(),
        ));
        full_scene.insert_primitive(Underline {
            order: 3,
            wave_thickness: 2.0.into(),
            bounds,
            content_mask: mask,
            color: gpui::blue(),
            thickness: 2.0.into(),
            wavy: Default::default(),
        });
        full_scene.insert_primitive(MonochromeSprite {
            order: 4,
            animation: Default::default(),
            bounds,
            content_mask: mask,
            color: gpui::white(),
            tile: mono_tile,
            transformation: TransformationMatrix::unit(),
        });
        full_scene.insert_primitive(SubpixelSprite {
            order: 5,
            pad: 0,
            bounds,
            content_mask: mask,
            color: gpui::white(),
            tile: subpixel_tile,
            transformation: TransformationMatrix::unit(),
        });
        full_scene.insert_primitive(PolychromeSprite {
            order: 6,
            corner_curve: Default::default(),
            pad: 0,
            bounds,
            content_mask: mask,
            tile: poly_tile,
            grayscale: false.into(),
            opacity: 1.0,
            corner_radii: Corners::default(),
        });
        full_scene.finish();

        renderer.render_scene_to_image(&full_scene, viewport)?;
        let expected_full_mask = expected_quad_mask
            .union(PipelineMask::SHADOWS)
            .union(PipelineMask::PATH_TILES)
            .union(PipelineMask::UNDERLINES)
            .union(PipelineMask::MONO_SPRITES)
            .union(PipelineMask::POLY_SPRITES)
            .union(if renderer.core.resources.pipelines.dual_source_blending {
                PipelineMask::SUBPIXEL_SPRITES
            } else {
                PipelineMask::EMPTY
            });
        assert_eq!(
            renderer.core.resources.pipelines.compiled,
            expected_full_mask
        );
        assert!(
            !renderer
                .core
                .resources
                .pipelines
                .compiled
                .intersects(PipelineMask::CLEAR_SHADERS)
        );
        let compilations_before_damage = renderer.core.pipeline_compilations;

        // Partial damage compiles only clear_opaque (not clear_transparent).
        let damage = Bounds::new(Point::default(), device_size(16, 16));
        renderer.render_scene_damaged(&quad_scene, viewport, Some(damage))?;
        assert!(
            renderer
                .core
                .resources
                .pipelines
                .compiled
                .contains(PipelineMask::CLEAR_OPAQUE)
        );
        assert!(
            !renderer
                .core
                .resources
                .pipelines
                .compiled
                .contains(PipelineMask::CLEAR_TRANSPARENT)
        );
        assert_eq!(
            renderer.core.pipeline_compilations,
            compilations_before_damage + 1
        );

        // Transparent clear and non-dual-source subpixel fallback request the right pipelines.
        let mut fallback_pipelines = WgpuPipelines::new(
            &renderer.core.resources.device,
            &SharedPipelines::default(),
            target_format,
            wgpu::CompositeAlphaMode::PreMultiplied,
            DEPTH16_FORMAT,
            false,
            renderer.core.uses_texture_instance_data,
        );
        let mut subpixel_only_scene = Scene::default();
        subpixel_only_scene.insert_primitive(SubpixelSprite {
            order: 0,
            pad: 0,
            bounds,
            content_mask: mask,
            color: gpui::white(),
            tile: subpixel_tile,
            transformation: TransformationMatrix::unit(),
        });
        subpixel_only_scene.finish();
        let rgb = renderer.render_scene_to_image(&subpixel_only_scene, viewport)?;
        for bgr in [false, true, true, false] {
            let changed = renderer.core.is_bgr != bgr;
            renderer.core.set_subpixel_layout(bgr);
            assert_eq!(renderer.core.gamma_dirty, changed);
            let image = renderer.render_scene_to_image(&subpixel_only_scene, viewport)?;
            assert!(!renderer.core.gamma_dirty);
            assert_eq!(
                image.pixels() != rgb.pixels(),
                bgr && renderer.core.resources.pipelines.dual_source_blending
            );
        }
        assert_eq!(
            renderer.core.pipeline_compilations,
            compilations_before_damage + 1
        );

        assert_eq!(
            fallback_pipelines.needed_for_frame(
                &subpixel_only_scene,
                false,
                true,
                wgpu::Color::TRANSPARENT,
            ),
            PipelineMask::MONO_SPRITES.union(PipelineMask::CLEAR_TRANSPARENT)
        );
        fallback_pipelines.ensure(
            &renderer.core.resources.device,
            &renderer.core.resources.bind_group_layouts,
            PipelineMask::CLEAR_TRANSPARENT,
        );
        assert!(fallback_pipelines.clear_transparent.is_some());
        assert!(fallback_pipelines.clear_opaque.is_none());

        // Switching to depth32 for a custom-only scene compiles zero main pipelines.
        let compilations_before_custom = renderer.core.pipeline_compilations;
        let mut custom_scene = Scene::default();
        let uniforms = [0.0; 4];
        renderer.paint_custom(
            &mut custom_scene,
            CustomPass {
                bounds,
                content_mask: mask,
                source: r#"
struct Uniforms {
    values: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(uniforms.values.x, 0.0, 0.0, 1.0);
}
"#,
                vertex: "vs_main",
                fragment: "fs_main",
                uniforms: &uniforms,
                vertices: &[],
                vertex_count: 3,
            },
            None,
        )?;
        custom_scene.finish();
        renderer.render_scene(&custom_scene, viewport)?;
        assert_eq!(
            renderer.core.resources.pipelines.depth_format,
            DEPTH32_FORMAT
        );
        assert_eq!(
            renderer.core.resources.pipelines.compiled,
            PipelineMask::EMPTY
        );
        assert_eq!(
            renderer.core.pipeline_compilations,
            compilations_before_custom
        );

        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn backdrop_effect_keeps_depth16_and_skips_pipeline_rebuilds() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(64, 48);
        let clip = ContentMask {
            bounds: Bounds {
                origin: Point::new(0.0.into(), 0.0.into()),
                size: Size::new(64.0.into(), 48.0.into()),
            },
        };

        let mut plain_scene = Scene::default();
        plain_scene.insert_primitive(composite_quad(0.0, 0.0, 64.0, 48.0));
        plain_scene.finish();
        renderer.render_scene(&plain_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        assert_eq!(
            renderer.core.resources.pipelines.depth_format,
            DEPTH16_FORMAT
        );
        let compilations = renderer.core.pipeline_compilations;

        let mut effect_scene = Scene::default();
        effect_scene.insert_primitive(composite_quad(0.0, 0.0, 64.0, 48.0));
        effect_scene.insert_primitive(gpui::PaintCustom::backdrop_effect(
            std::rc::Rc::new(gpui::test_effects::inversion(
                [8.0, 8.0, 48.0, 32.0],
                [64, 48],
            )),
            clip,
        ));
        let mut front = composite_quad(24.0, 16.0, 16.0, 16.0);
        front.background = gpui::rgb(0x00ff00).into();
        front.border_color = gpui::rgb(0x00ff00).into();
        effect_scene.insert_primitive(front);
        effect_scene.finish();

        let image = renderer.render_scene_to_image(&effect_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        assert_eq!(
            renderer.core.resources.pipelines.depth_format,
            DEPTH16_FORMAT
        );
        assert_eq!(renderer.core.pipeline_compilations, compilations);
        let pixel = |x: usize, y: usize| image.pixels()[y * 64 + x];
        assert_eq!(pixel(2, 2), [0, 0, 255, 255]);
        assert_eq!(pixel(12, 12), [255, 255, 0, 255]);
        assert_eq!(pixel(30, 22), [0, 255, 0, 255]);

        // Returning to a scene without backdrop effects does not rebuild pipelines.
        renderer.render_scene(&plain_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        assert_eq!(renderer.core.pipeline_compilations, compilations);

        // A real custom pass still switches to Depth32Float.
        let mut custom_scene = Scene::default();
        let uniforms = [0.0; 4];
        renderer.paint_custom(
            &mut custom_scene,
            CustomPass {
                bounds: clip.bounds,
                content_mask: clip,
                source: r#"
struct Uniforms {
    values: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(uniforms.values.x, 0.0, 0.0, 1.0);
}
"#,
                vertex: "vs_main",
                fragment: "fs_main",
                uniforms: &uniforms,
                vertices: &[],
                vertex_count: 3,
            },
            None,
        )?;
        custom_scene.finish();
        renderer.render_scene(&custom_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 4);
        assert_eq!(
            renderer.core.resources.pipelines.depth_format,
            DEPTH32_FORMAT
        );
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn scaled_bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn test_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = scaled_bounds(x, y, width, height);
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            corner_curve: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: Hsla::default(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn build_scene(primitives: &[gpui::Primitive]) -> Scene {
        let mut scene = Scene::default();
        for primitive in primitives.iter().cloned() {
            scene.insert_primitive(primitive);
        }
        scene.finish();
        scene
    }

    #[cfg(not(target_family = "wasm"))]
    fn assert_images_within(
        actual: &gpui::BgraImage,
        expected: &gpui::BgraImage,
        tolerance: u8,
        case: &str,
    ) {
        assert_eq!(actual.size(), expected.size(), "{case}: size mismatch");
        for (index, (a, b)) in actual.pixels().iter().zip(expected.pixels()).enumerate() {
            assert!(
                a.iter().zip(b).all(|(x, y)| x.abs_diff(*y) <= tolerance),
                "{case}: {a:?} instead of {b:?} at pixel {index} (tolerance {tolerance})"
            );
        }
    }

    #[test]
    fn cpu_opaque_quad_predicates_skip_unused_subpasses() {
        let mut quad = Quad::default();
        quad.background = gpui::red().into();
        assert!(is_opaque_solid_quad(&quad));
        assert!(!is_non_solid_quad(&quad));

        quad.background = gpui::red().opacity(0.5).into();
        assert!(!is_opaque_solid_quad(&quad));
        assert!(!is_non_solid_quad(&quad));

        quad.background = linear_gradient(
            45.0,
            linear_color_stop(gpui::red(), 0.0),
            linear_color_stop(gpui::blue(), 1.0),
        );
        assert!(!is_opaque_solid_quad(&quad));
        assert!(is_non_solid_quad(&quad));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn opaque_pass_covers_only_the_solid_interior_of_shaped_quads() -> anyhow::Result<()> {
        let viewport = device_size(128, 128);
        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;
            for curve in [gpui::CornerCurve::Circular, gpui::CornerCurve::Continuous] {
                for (width, height) in [(118.5, 50.0), (50.0, 118.5)] {
                    let mut card = test_quad(3.25, 4.5, width, height, gpui::red());
                    card.corner_curve = curve;
                    card.corner_radii = Corners {
                        top_left: 18.0.into(),
                        top_right: 7.5.into(),
                        bottom_right: 12.0.into(),
                        bottom_left: 0.0.into(),
                    };
                    card.border_style = BorderStyle::Dashed;
                    card.border_color = gpui::green();
                    card.border_widths = Edges {
                        top: 1.5.into(),
                        right: 3.25.into(),
                        bottom: 0.0.into(),
                        left: 2.0.into(),
                    };
                    card.content_mask.bounds = scaled_bounds(6.75, 7.25, 103.0, 105.0);
                    let mut behind = test_quad(0.0, 0.0, 128.0, 128.0, gpui::blue());
                    behind.background = gpui::checkerboard(gpui::blue(), 5.0);
                    let above = test_quad(21.0, 28.0, 64.0, 46.0, gpui::green().opacity(0.5));
                    // Also include an unclipped card whose inner border edge lands on pixel
                    // centers (`4.25 + 2.25 = 6.5`), requiring the `+ 1.0` antialiasing inset.
                    let mut unclipped = test_quad(68.25, 64.25, 48.0, 48.0, gpui::red());
                    unclipped.corner_curve = curve;
                    unclipped.corner_radii = Corners::all(8.0.into());
                    unclipped.border_color = gpui::green();
                    unclipped.border_widths = Edges::all(2.25.into());
                    // Also include a small pill whose inset exceeds half its size (empty interior).
                    let mut pill = test_quad(108.0, 10.0, 12.0, 12.0, gpui::yellow());
                    pill.corner_curve = curve;
                    pill.corner_radii = Corners::all(6.0.into());

                    let scene = build_scene(&[
                        behind.into(),
                        card.into(),
                        unclipped.into(),
                        pill.into(),
                        above.into(),
                    ]);
                    let (opaque, expected) =
                        renderer.isolated_quad_passes(&scene, viewport, wgpu::Color::BLACK)?;
                    let center = (4 + height as usize / 2) * 128 + 3 + width as usize / 2;
                    assert_eq!(
                        opaque.pixels()[center],
                        [0, 0, 255, 255],
                        "transport={uses_texture} {curve:?} {width}x{height}"
                    );
                    assert_eq!(opaque.pixels()[0], [0; 4]);
                    assert_eq!(opaque.pixels()[16 * 128 + 114], [0; 4]);
                    let actual = renderer.render_scene_to_image(&scene, viewport)?;
                    assert!(
                        actual == expected,
                        "transport={uses_texture} {curve:?} {width}x{height}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn opaque_pass_draws_gradients_like_the_quad_pass() -> anyhow::Result<()> {
        let viewport = device_size(128, 128);
        for (uses_texture, alpha_mode, clear_color) in [
            (false, wgpu::CompositeAlphaMode::Opaque, wgpu::Color::BLACK),
            (true, wgpu::CompositeAlphaMode::Opaque, wgpu::Color::BLACK),
            (
                false,
                wgpu::CompositeAlphaMode::PreMultiplied,
                wgpu::Color::TRANSPARENT,
            ),
        ] {
            let mut renderer = WgpuHeadlessRenderer::new_for_test(uses_texture, alpha_mode)?;
            let mut behind = test_quad(0.0, 0.0, 128.0, 128.0, gpui::blue());
            behind.background = gpui::checkerboard(gpui::white(), 5.0);
            let above = test_quad(21.0, 28.0, 64.0, 46.0, gpui::green().opacity(0.5));
            for (start_alpha, is_opaque) in [(1.0, true), (0.9, false)] {
                for color_space in [ColorSpace::Srgb, ColorSpace::Oklab] {
                    for angle in [0.0, 60.0, 200.0, -45.0] {
                        // `1e-6` draws a rectangle in both passes so we can also compare the
                        // culled `Corners::default()` rectangle shortcut against it.
                        for (origin, radius) in [(3.0, 12.0), (3.25, 0.0), (3.5, 0.0), (3.0, 1e-6)]
                        {
                            let mut card = test_quad(origin, origin, 90.0, 60.0, gpui::red());
                            card.corner_radii = Corners::all(radius.into());
                            card.background = linear_gradient(
                                angle,
                                linear_color_stop(gpui::red().opacity(start_alpha), 0.2),
                                linear_color_stop(gpui::green(), 0.9),
                            )
                            .color_space(color_space);
                            let case = format!(
                                "transport={uses_texture}, alpha_mode={alpha_mode:?}, \
                                 alpha={start_alpha}, {color_space:?}, {angle}deg, \
                                 origin={origin}, radius={radius}"
                            );
                            let scene = build_scene(&[behind.into(), card.into(), above.into()]);
                            let (opaque, expected) =
                                renderer.isolated_quad_passes(&scene, viewport, clear_color)?;
                            assert_eq!(
                                opaque.pixels()[34 * 128 + 48][3] == 255,
                                is_opaque,
                                "{case}"
                            );
                            assert_eq!(opaque.pixels()[0], [0; 4], "{case}");
                            let actual =
                                renderer.render_with_clear(&scene, viewport, clear_color)?;
                            assert_images_within(&actual, &expected, 2, &case);
                            if is_opaque {
                                // Uncovered opaque gradient interior pixels (`x=18, y=20` is inside
                                // the `[16..80, 4..62]` inset interior and outside `above`) must
                                // have alpha 255 even on premultiplied transparent surfaces.
                                assert_eq!(actual.pixels()[20 * 128 + 18][3], 255, "{case}");
                            }

                            if radius == 1e-6 {
                                card.corner_radii = Corners::default();
                                let rect_scene =
                                    build_scene(&[behind.into(), card.into(), above.into()]);
                                let rectangle = renderer.render_with_clear(
                                    &rect_scene,
                                    viewport,
                                    clear_color,
                                )?;
                                assert_images_within(&rectangle, &expected, 2, &case);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn borderless_quads_look_the_same_with_and_without_their_shortcut() -> anyhow::Result<()> {
        let viewport = device_size(70, 60);
        let color = gpui::red();
        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;
            let mut render = |quad: &Quad, border_color| {
                let scene = build_scene(&[Quad {
                    border_color,
                    ..*quad
                }
                .into()]);
                renderer.render_scene_to_image(&scene, viewport)
            };
            for (x, y, width, height) in [
                (3.0, 5.0, 50.0, 40.0),
                (3.3, 5.6, 40.5, 20.2),
                (3.5, 5.5, 40.0, 20.0),
            ] {
                for corner_curve in [gpui::CornerCurve::Circular, gpui::CornerCurve::Continuous] {
                    for radii in [
                        [0.0; 4],
                        [6.0; 4],
                        [10.1; 4],
                        [0.0, 3.0, 8.0, 10.0],
                        [0.0, 0.0, 9.0, 0.0],
                    ] {
                        let [top_left, top_right, bottom_right, bottom_left] =
                            radii.map(ScaledPixels::from);
                        let quad = Quad {
                            corner_curve,
                            corner_radii: Corners {
                                top_left,
                                top_right,
                                bottom_right,
                                bottom_left,
                            },
                            ..test_quad(x, y, width, height, color)
                        };
                        assert!(
                            render(&quad, Hsla::default())? == render(&quad, color)?,
                            "transport={uses_texture} {corner_curve:?} {radii:?} at {x},{y}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn linear_gradients_handle_wrapped_angles_hard_stops_and_paths() -> anyhow::Result<()> {
        let viewport = device_size(96, 96);
        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;

            // Negative and >= 360 angles must match their canonical [0, 360) equivalents.
            for (angle_a, angle_b) in [(-90.0, 270.0), (-135.0, 225.0), (450.0, 90.0), (720.0, 0.0)]
            {
                let mut q1 = test_quad(4.0, 4.0, 88.0, 88.0, gpui::red());
                q1.background = linear_gradient(
                    angle_a,
                    linear_color_stop(gpui::red(), 0.15),
                    linear_color_stop(gpui::blue(), 0.85),
                );
                let mut q2 = q1;
                q2.background = linear_gradient(
                    angle_b,
                    linear_color_stop(gpui::red(), 0.15),
                    linear_color_stop(gpui::blue(), 0.85),
                );
                let img_a = renderer.render_scene_to_image(&build_scene(&[q1.into()]), viewport)?;
                let img_b = renderer.render_scene_to_image(&build_scene(&[q2.into()]), viewport)?;
                assert_images_within(
                    &img_a,
                    &img_b,
                    1,
                    &format!("transport={uses_texture} angle {angle_a} vs {angle_b}"),
                );
            }

            // Normal `end > start` stops at a non-zero origin must place stop 0, midpoint, and
            // stop 1 at their exact CSS positions (`x = 20 + 0.25*60 = 35`, `50`, `65`).
            let mut normal = test_quad(20.0, 16.0, 60.0, 60.0, gpui::red());
            normal.background = linear_gradient(
                90.0,
                linear_color_stop(gpui::red(), 0.25),
                linear_color_stop(gpui::blue(), 0.75),
            );
            let normal_img =
                renderer.render_scene_to_image(&build_scene(&[normal.into()]), viewport)?;
            let at_start = normal_img.pixels()[40 * 96 + 34];
            let at_mid = normal_img.pixels()[40 * 96 + 50];
            let at_end = normal_img.pixels()[40 * 96 + 66];
            assert!(
                at_start[2] >= 253 && at_start[0] <= 2,
                "transport={uses_texture} start={at_start:?}"
            );
            assert!(
                at_mid[0].abs_diff(128) <= 6 && at_mid[2].abs_diff(128) <= 6,
                "transport={uses_texture} mid={at_mid:?}"
            );
            assert!(
                at_end[0] >= 253 && at_end[2] <= 2,
                "transport={uses_texture} end={at_end:?}"
            );

            // Reversed stops (`end < start`) and coincident stops (`end == start`) must both
            // produce a clean hard step at `start` (x = 50% of [0, 96] -> x = 48).
            for end_stop in [0.5, 0.2] {
                let mut q = test_quad(0.0, 0.0, 96.0, 96.0, gpui::red());
                q.background = linear_gradient(
                    90.0,
                    linear_color_stop(gpui::red(), 0.5),
                    linear_color_stop(gpui::blue(), end_stop),
                );
                let img = renderer.render_scene_to_image(&build_scene(&[q.into()]), viewport)?;
                // Left of 48 is red (BGRA [0, 0, ~255, 255]), right of 48 is blue ([~255, 0, 0, 255]).
                let left = img.pixels()[48 * 96 + 46];
                let right = img.pixels()[48 * 96 + 50];
                assert!(left[2] >= 253 && left[0] <= 2, "left={left:?}");
                assert!(right[0] >= 253 && right[2] <= 2, "right={right:?}");
            }

            // Zero-extent bounds must not produce NaN.
            let mut zero_w = test_quad(10.0, 10.0, 0.0, 40.0, gpui::red());
            zero_w.background = linear_gradient(
                90.0,
                linear_color_stop(gpui::red(), 0.2),
                linear_color_stop(gpui::blue(), 0.8),
            );
            let zero_img =
                renderer.render_scene_to_image(&build_scene(&[zero_w.into()]), viewport)?;
            assert_eq!(zero_img.pixels()[20 * 96 + 10], [0, 0, 0, 255]);

            // Gradient-filled `PaintedPath` (both interior tiles outside `curve_box` and edge tiles)
            // must match a `Quad` with the exact same bounds and gradient.
            for color_space in [ColorSpace::Srgb, ColorSpace::Oklab] {
                let bg = linear_gradient(
                    125.0,
                    linear_color_stop(gpui::red(), 0.1),
                    linear_color_stop(gpui::green(), 0.9),
                )
                .color_space(color_space);
                let mut builder = gpui::PathBuilder::fill();
                builder.move_to(gpui::point(gpui::px(8.), gpui::px(8.)));
                builder.line_to(gpui::point(gpui::px(88.), gpui::px(8.)));
                builder.line_to(gpui::point(gpui::px(88.), gpui::px(88.)));
                builder.line_to(gpui::point(gpui::px(8.), gpui::px(88.)));
                builder.close();
                let path = builder.build()?;
                let mask = ContentMask {
                    bounds: Bounds {
                        origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                        size: gpui::size(gpui::px(96.), gpui::px(96.)),
                    },
                };
                let path_scene = build_scene(&[PaintedPath::new(path, 1.0, mask, bg).into()]);
                let mut quad = test_quad(8.0, 8.0, 80.0, 80.0, gpui::red());
                quad.background = bg;
                let quad_scene = build_scene(&[quad.into()]);

                let path_img = renderer.render_scene_to_image(&path_scene, viewport)?;
                let quad_img = renderer.render_scene_to_image(&quad_scene, viewport)?;
                assert_images_within(
                    &path_img,
                    &quad_img,
                    2,
                    &format!("transport={uses_texture} path vs quad gradient {color_space:?}"),
                );
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn rounded_polychrome_sprites_match_exact_quad_sdf_at_integer_and_fractional_bounds()
    -> anyhow::Result<()> {
        use gpui::{AtlasKey, ImageId, PlatformAtlas as _, RenderImageParams};

        let viewport = device_size(72, 64);
        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;
            let tile = renderer
                .core
                .atlas
                .get_or_insert_with(
                    AtlasKey::Image(RenderImageParams {
                        image_id: ImageId(999_001),
                        frame_index: 0,
                    }),
                    &mut || Ok(Some((device_size(4, 4), vec![255u8; 4 * 4 * 4].into()))),
                )?
                .context("missing white tile")?;
            let mask = ContentMask {
                bounds: scaled_bounds(0.0, 0.0, 72.0, 64.0),
            };

            for (x, y, w, h) in [
                (4.0, 6.0, 52.0, 44.0),
                (4.3, 6.6, 52.5, 44.2),
                (4.5, 6.5, 52.0, 44.0),
            ] {
                for corner_curve in [gpui::CornerCurve::Circular, gpui::CornerCurve::Continuous] {
                    // Rounded or grayscale sprites bypass `SIMPLE_PRIMITIVE_FLAG` and run the
                    // interior-skipping `quad_sdf` branch in `fs_poly_sprite`.
                    for (radii, grayscale, opacity) in [
                        ([10.0; 4], false, 1.0),
                        ([0.0, 6.0, 12.0, 16.0], false, 1.0),
                        ([10.0; 4], true, 0.75),
                        ([0.0; 4], true, 0.75),
                    ] {
                        {
                            let bounds = scaled_bounds(x, y, w, h);
                            let [tl, tr, br, bl] = radii.map(ScaledPixels::from);
                            let corner_radii = Corners {
                                top_left: tl,
                                top_right: tr,
                                bottom_right: br,
                                bottom_left: bl,
                            };
                            let sprite = PolychromeSprite {
                                order: 0,
                                corner_curve,
                                pad: 0,
                                tile,
                                grayscale: grayscale.into(),
                                opacity,
                                bounds,
                                content_mask: mask,
                                corner_radii,
                            };
                            // A zero-blur white `Shadow` evaluates `quad_sdf` directly on every pixel.
                            let shadow = Shadow {
                                order: 0,
                                blur_radius: ScaledPixels(0.0),
                                bounds,
                                corner_radii,
                                content_mask: mask,
                                color: gpui::white().opacity(opacity),
                                shape_bounds: bounds,
                                shape_corner_radii: corner_radii,
                                inset: Default::default(),
                                corner_curve,
                                pad: 0,
                            };
                            let sprite_img = renderer
                                .render_scene_to_image(&build_scene(&[sprite.into()]), viewport)?;
                            let shadow_img = renderer
                                .render_scene_to_image(&build_scene(&[shadow.into()]), viewport)?;
                            assert_images_within(
                                &sprite_img,
                                &shadow_img,
                                1,
                                &format!(
                                    "transport={uses_texture} {corner_curve:?} {radii:?} \
                                     at ({x},{y},{w},{h}) gray={grayscale} op={opacity}"
                                ),
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn fuzz_two_pass_quads_and_partial_damage_match_reference() -> anyhow::Result<()> {
        struct Rng(u64);
        impl Rng {
            fn next_u32(&mut self) -> u32 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 32) as u32
            }
            fn f32(&mut self) -> f32 {
                (self.next_u32() & 0xffffff) as f32 / (0x1000000 as f32)
            }
            fn range(&mut self, lo: f32, hi: f32) -> f32 {
                lo + (hi - lo) * self.f32()
            }
        }

        let viewport = device_size(96, 96);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for uses_texture in [false, true] {
            let mut renderer =
                WgpuHeadlessRenderer::new_for_test(uses_texture, wgpu::CompositeAlphaMode::Opaque)?;
            for scene_idx in 0..24 {
                let mut quads = Vec::with_capacity(28);
                let mut ref_quads = Vec::with_capacity(28);
                for order in 0..28u32 {
                    let snap = rng.next_u32() % 3;
                    let quant = |v: f32| match snap {
                        0 => v.round(),
                        1 => (v * 2.0).round() * 0.5,
                        _ => v,
                    };
                    let x = quant(rng.range(-8.0, 80.0));
                    let y = quant(rng.range(-8.0, 80.0));
                    let w = quant(rng.range(4.0, 88.0));
                    let h = quant(rng.range(4.0, 88.0));
                    let bounds = scaled_bounds(x, y, w, h);
                    let mask_bounds = if rng.next_u32().is_multiple_of(4) {
                        scaled_bounds(
                            quant(rng.range(0.0, 48.0)),
                            quant(rng.range(0.0, 48.0)),
                            quant(rng.range(16.0, 80.0)),
                            quant(rng.range(16.0, 80.0)),
                        )
                    } else {
                        scaled_bounds(0.0, 0.0, 96.0, 96.0)
                    };

                    let opaque = rng.next_u32().is_multiple_of(2);
                    let a0 = if opaque { 1.0 } else { rng.range(0.15, 0.95) };
                    let a1 = if opaque { 1.0 } else { rng.range(0.15, 0.95) };
                    let c0 = gpui::hsla(rng.f32(), rng.range(0.2, 1.0), rng.range(0.2, 0.8), a0);
                    let c1 = gpui::hsla(rng.f32(), rng.range(0.2, 1.0), rng.range(0.2, 0.8), a1);
                    let background = match rng.next_u32() % 6 {
                        0..=1 => c0.into(),
                        2..=4 => {
                            let s0 = rng.range(0.0, 1.0);
                            let s1 = if rng.next_u32().is_multiple_of(6) {
                                s0
                            } else {
                                rng.range(0.0, 1.0)
                            };
                            let space = if rng.next_u32().is_multiple_of(2) {
                                ColorSpace::Srgb
                            } else {
                                ColorSpace::Oklab
                            };
                            linear_gradient(
                                rng.range(-360.0, 720.0),
                                linear_color_stop(c0, s0),
                                linear_color_stop(c1, s1),
                            )
                            .color_space(space)
                        }
                        _ => gpui::checkerboard(c0, 6.0),
                    };

                    let corner_radii = match rng.next_u32() % 3 {
                        0 => Corners::default(),
                        1 => Corners::all(rng.range(1.0, 18.0).into()),
                        _ => Corners {
                            top_left: rng.range(0.0, 16.0).into(),
                            top_right: rng.range(0.0, 16.0).into(),
                            bottom_right: rng.range(0.0, 16.0).into(),
                            bottom_left: rng.range(0.0, 16.0).into(),
                        },
                    };
                    let has_b = rng.next_u32().is_multiple_of(3);
                    let border_widths = if has_b {
                        Edges {
                            top: rng.range(0.0, 4.0).into(),
                            right: rng.range(0.0, 4.0).into(),
                            bottom: rng.range(0.0, 4.0).into(),
                            left: rng.range(0.0, 4.0).into(),
                        }
                    } else {
                        Edges::default()
                    };
                    let border_color = if has_b {
                        gpui::hsla(
                            rng.f32(),
                            0.8,
                            0.5,
                            if rng.next_u32().is_multiple_of(2) {
                                1.0
                            } else {
                                0.6
                            },
                        )
                    } else {
                        Hsla::default()
                    };
                    let quad = Quad {
                        order,
                        border_style: if has_b && rng.next_u32().is_multiple_of(4) {
                            BorderStyle::Dashed
                        } else {
                            BorderStyle::Solid
                        },
                        corner_curve: if rng.next_u32().is_multiple_of(2) {
                            gpui::CornerCurve::Circular
                        } else {
                            gpui::CornerCurve::Continuous
                        },
                        bounds,
                        content_mask: ContentMask {
                            bounds: mask_bounds,
                        },
                        background,
                        border_color,
                        corner_radii,
                        border_widths,
                    };
                    let mut ref_quad = quad;
                    if opaque {
                        ref_quad.background = ref_quad.background.opacity(0.9999);
                    }
                    quads.push(gpui::Primitive::from(quad));
                    ref_quads.push(gpui::Primitive::from(ref_quad));
                }

                let scene = build_scene(&quads);
                let ref_scene = build_scene(&ref_quads);
                let (_, expected) =
                    renderer.isolated_quad_passes(&ref_scene, viewport, wgpu::Color::BLACK)?;
                let actual = renderer.render_scene_to_image(&scene, viewport)?;
                assert_images_within(
                    &actual,
                    &expected,
                    2,
                    &format!("transport={uses_texture} fuzz scene {scene_idx}"),
                );

                // Also verify damaged partial redraw with mixed opaque solids and gradients.
                let damage = Bounds::new(
                    gpui::point(DevicePixels(16), DevicePixels(14)),
                    device_size(48, 52),
                );
                renderer.render_scene_damaged(&scene, viewport, Some(damage))?;
                let partial = renderer.read_image()?;
                assert_eq!(
                    partial, actual,
                    "transport={uses_texture} damaged fuzz scene {scene_idx}"
                );
            }
        }
        Ok(())
    }
}

/// A rectangle of the render target: its left and top edges, width and height.
type Scissor = (u32, u32, u32, u32);

/// The scissor of each region to draw, where `None` stands for the whole target.
fn redraw_scissors(
    damage: Option<&[Bounds<DevicePixels>]>,
    size: Size<DevicePixels>,
) -> SmallVec<[Option<Scissor>; MAX_DAMAGE_REGIONS]> {
    let whole = (0, 0, size.width.0 as u32, size.height.0 as u32);
    let Some(damage) = damage else {
        return smallvec![None];
    };
    let scissors = damage
        .iter()
        .filter_map(|region| clamp_wgpu_scissor(*region, size))
        .collect::<SmallVec<[Scissor; MAX_DAMAGE_REGIONS]>>();
    if scissors.contains(&whole) {
        return smallvec![None];
    }
    scissors.into_iter().map(Some).collect()
}

fn clamp_wgpu_scissor(
    bounds: Bounds<DevicePixels>,
    viewport_size: Size<DevicePixels>,
) -> Option<Scissor> {
    clamp_scissor_bounds(bounds, viewport_size).map(|rect| {
        (
            rect.origin.x.0 as u32,
            rect.origin.y.0 as u32,
            rect.size.width.0 as u32,
            rect.size.height.0 as u32,
        )
    })
}
