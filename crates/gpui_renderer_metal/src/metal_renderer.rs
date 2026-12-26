use crate::metal_atlas::{MetalAtlas, MetalAtlasFrameGuard};
use anyhow::{Context as _, Result};
use block2::RcBlock;
#[cfg(any(test, feature = "headless-renderer"))]
use gpui::BgraImage;
use gpui::{
    AtlasTextureId, Bounds, ContentMask, DamageRect, DevicePixels, INITIAL_INSTANCE_BUFFER_SIZE,
    InstanceBufferRetention, InstanceScratch, MAX_INSTANCE_BUFFER_SIZE, PaintSurface, PaintedFrame,
    PathScratch, PrimitiveBatch, ScaledPixels, Scene, Size, clamp_scissor_bounds,
    damage_intersects_clipped, for_each_visible_path_tile_run, for_each_visible_run, quad_depth,
    quad_depth_scale, size,
};
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFRetained, CFType, CGSize};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3};
use objc2_core_video::{
    CVImageBuffer, CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture,
    CVPixelBufferGetHeight, CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType,
    CVPixelBufferGetWidth, CVPixelBufferGetWidthOfPlane, kCVImageBufferYCbCrMatrix_ITU_R_709_2,
    kCVImageBufferYCbCrMatrixKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVReturnSuccess,
};
use objc2_foundation::{NSProcessInfo, NSRange, NSString};
#[cfg(target_os = "macos")]
use objc2_metal::MTLCopyAllDevices;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLClearColor, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction,
    MTLCreateSystemDefaultDevice, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice,
    MTLDrawable, MTLGPUFamily, MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLResourceOptions, MTLScissorRect, MTLStorageMode, MTLStoreAction,
    MTLTexture, MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
};
#[cfg(any(test, feature = "headless-renderer"))]
use objc2_metal::{MTLBlitCommandEncoder, MTLOrigin, MTLRegion, MTLSize};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use parking_lot::Mutex;

#[cfg(feature = "bench-support")]
use std::collections::VecDeque;
use std::{
    cell::{Cell, OnceCell, RefCell},
    mem,
    mem::MaybeUninit,
    ops::Range,
    ptr,
    rc::{Rc, Weak},
    slice,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub fn new_renderer(
    context: self::Context,
    transparent: bool,
    use_display_p3: bool,
) -> Result<Renderer> {
    MetalRenderer::new(context, transparent, use_display_p3)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<InstanceBuffer>,
    retention: InstanceBufferRetention,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: INITIAL_INSTANCE_BUFFER_SIZE,
            buffers: Vec::new(),
            retention: InstanceBufferRetention::new(
                INITIAL_INSTANCE_BUFFER_SIZE as u64,
                MAX_INSTANCE_BUFFER_SIZE as u64,
            ),
        }
    }
}

struct InstanceBuffer {
    metal_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
    /// How many bytes its last frame wrote, including those in smaller buffers.
    used: usize,
}

// SAFETY: Each buffer has one CPU writer and returns to the mutex-protected pool only after GPU completion.
unsafe impl Send for InstanceBuffer {}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
        self.retention.reset();
    }

    fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        unified_memory: bool,
    ) -> Result<InstanceBuffer> {
        if let Some(buffer) = self.buffers.pop() {
            return Ok(buffer);
        }
        let options = if unified_memory {
            MTLResourceOptions::StorageModeShared
                // Buffers are write only which can benefit from the combined cache
                // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                | MTLResourceOptions::CPUCacheModeWriteCombined
        } else {
            MTLResourceOptions::StorageModeManaged
        };
        let buffer = device
            .newBufferWithLength_options(self.buffer_size, options)
            .with_context(|| format!("allocating {}-byte instance buffer", self.buffer_size))?;
        Ok(InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
            used: 0,
        })
    }

    fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size != self.buffer_size {
            return;
        }
        if let Some(buffer_size) = self
            .retention
            .shrink_power_of_two(buffer.used as u64, self.buffer_size as u64)
        {
            self.reset(buffer_size as usize);
            return;
        }
        self.buffers.push(buffer)
    }
}

mod custom;
mod effect;
mod group_targets;
pub use custom::BackdropBlur;
pub use effect::EffectRenderer;
use group_targets::GroupTargetPool;
pub enum FrameEvent {
    Encoded { waited: f64, encoded: f64 },
    Completed { started: f64, ended: f64 },
    Presented(f64),
}

pub type FrameObserver = Arc<dyn Fn(FrameEvent) + Send + Sync>;

struct BuiltinPipeline {
    label: &'static str,
    vertex: &'static str,
    fragment: &'static str,
    blending: bool,
    state: OnceCell<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
}

impl BuiltinPipeline {
    fn new(
        label: &'static str,
        vertex: &'static str,
        fragment: &'static str,
        blending: bool,
    ) -> Self {
        Self {
            label,
            vertex,
            fragment,
            blending,
            state: OnceCell::new(),
        }
    }

    fn prepare(&self, pipelines: &MetalPipelines) -> Result<()> {
        if self.state.get().is_none() {
            let pipeline = build_pipeline_state(
                &pipelines.device,
                &pipelines.library,
                self.label,
                self.vertex,
                self.fragment,
                MTLPixelFormat::BGRA8Unorm,
                self.blending,
            )?;
            self.state.get_or_init(|| pipeline);
        }
        Ok(())
    }

    fn state(&self) -> &ProtocolObject<dyn MTLRenderPipelineState> {
        self.state
            .get()
            .expect("pipeline prepared before encoding the scene")
    }
}

struct MetalPipelines {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    path_tiles_pipeline_state: BuiltinPipeline,
    shadows_pipeline_state: BuiltinPipeline,
    quads_pipeline_state: BuiltinPipeline,
    opaque_quads_pipeline_state: BuiltinPipeline,
    underlines_pipeline_state: BuiltinPipeline,
    monochrome_sprites_pipeline_state: BuiltinPipeline,
    polychrome_sprites_pipeline_state: BuiltinPipeline,
    surfaces_pipeline_state: BuiltinPipeline,
    native_views_pipeline_state: BuiltinPipeline,
    clear_pipeline_state: BuiltinPipeline,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    depth_write_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_test_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
}

struct ShownFrame {
    size: Size<DevicePixels>,
    contents_scale_bits: u64,
    painted: PaintedFrame,
}

pub struct MetalRenderer {
    pub observer: Option<FrameObserver>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    custom: custom::Cache,
    effects: effect::Effects,
    layer: Option<Retained<CAMetalLayer>>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    /// Whether the last scene drawn to the layer let native views show through it.
    shows_native_views: bool,
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Holds the offscreen passes encoded since the last frame, for the next one to continue.
    offscreen: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pipelines: Rc<MetalPipelines>,
    /// The last used comes first.
    depth_textures: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    offscreen_instance_pool: Option<Context>,
    offscreen_instances: Option<InstanceBatch>,
    sprite_atlas: Rc<MetalAtlas>,
    core_video_texture_cache: CFRetained<CVMetalTextureCache>,
    has_cached_surfaces: bool,
    drawable_damage: Vec<(usize, Option<Bounds<DevicePixels>>)>,
    partial_instance_scratch: InstanceScratch,
    path_scratch: PathScratch,
    last_drawable_size: Option<Size<DevicePixels>>,
    shown: Option<ShownFrame>,
    /// Set by Metal's completion handler when the GPU gave up on a presented frame.
    frame_failed: Arc<AtomicBool>,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "headless-renderer"))]
    headless_render_target: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    group_targets: GroupTargetPool,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, &device, transparent, use_display_p3);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a renderer for a CAMetalLayer owned by a platform view, such as
    /// the backing layer UIKit creates for a view whose `layerClass` is
    /// `CAMetalLayer`. The renderer retains the layer.
    pub fn from_layer(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        layer: &CAMetalLayer,
        transparent: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = layer.retain();
        Self::configure_layer(&layer, &device, transparent, false);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    fn configure_layer(
        layer: &CAMetalLayer,
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) {
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if use_display_p3 {
            // SAFETY: The constant is extern, from Core Graphics
            let display_p3_name = unsafe { kCGColorSpaceDisplayP3 };
            if let Some(display_p3_color_space) = CGColorSpace::with_name(Some(display_p3_name)) {
                layer.setColorspace(Some(&display_p3_color_space));
            } else {
                log::error!("unable to create the Display P3 color space");
            }
        }
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.setOpaque(!transparent);
        layer.setMaximumDrawableCount(3);
        layer.setNeedsDisplayOnBoundsChange(true);
        // UIKit sizes a view's backing layer itself; only AppKit-hosted
        // layers need to track their superlayer's bounds.
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(
            objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
        );
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Result<Self> {
        let device = Self::create_device()?;
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    #[cfg(target_os = "macos")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(device) = MTLCopyAllDevices()
            .iter()
            .min_by_key(|device| (device.isRemovable(), !device.isLowPower()))
        {
            Ok(device)
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            Self::system_default_device()
        }
    }

    #[cfg(target_os = "ios")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        Self::system_default_device()
    }

    fn system_default_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        MTLCreateSystemDefaultDevice().context("accessing a compatible Metal device")
    }

    fn new_internal(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        layer: Option<Retained<CAMetalLayer>>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Result<Self> {
        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        // iOS does not support managed resources. Its simulator may report a
        // non-unified host GPU even though resources must still use shared storage.
        let is_unified_memory = cfg!(target_os = "ios") || device.hasUnifiedMemory();
        // Only Apple GPUs can create shared-storage textures on macOS.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);

        let pipelines = MetalPipelines::for_device(&device)?;
        let command_queue = device.newCommandQueue().context("creating command queue")?;
        let supports_shared_storage = cfg!(target_os = "ios") || is_apple_gpu;
        let sprite_atlas = Rc::new(MetalAtlas::new(device.clone(), supports_shared_storage));
        let core_video_texture_cache = new_core_video_texture_cache(&device)?;

        Ok(Self {
            observer: None,
            device,
            layer,
            custom: Default::default(),
            effects: Default::default(),
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            shows_native_views: false,
            command_queue,
            offscreen: None,
            pipelines,
            depth_textures: Vec::new(),
            instance_buffer_pool,
            offscreen_instance_pool: None,
            offscreen_instances: None,
            sprite_atlas,
            core_video_texture_cache,
            has_cached_surfaces: false,
            drawable_damage: Vec::new(),
            partial_instance_scratch: InstanceScratch::default(),
            path_scratch: PathScratch::default(),
            last_drawable_size: None,
            shown: None,
            frame_failed: Arc::default(),
            #[cfg(any(test, feature = "headless-renderer"))]
            headless_render_target: None,
            group_targets: GroupTargetPool::default(),
        })
    }
}

impl MetalPipelines {
    fn for_device(device: &ProtocolObject<dyn MTLDevice>) -> Result<Rc<Self>> {
        thread_local! {
            static LAST: RefCell<Weak<MetalPipelines>> = const { RefCell::new(Weak::new()) };
        }
        if let Some(pipelines) = LAST.with_borrow(Weak::upgrade)
            && ptr::eq(&*pipelines.device, device)
        {
            return Ok(pipelines);
        }

        let pipelines = Rc::new(Self::new(device.retain())?);
        LAST.set(Rc::downgrade(&pipelines));
        Ok(pipelines)
    }

    fn prepare(&self, scene: &Scene, clear: bool) -> Result<()> {
        if !scene.paths.is_empty() {
            self.path_tiles_pipeline_state.prepare(self)?;
        }
        if !scene.shadows.is_empty() {
            self.shadows_pipeline_state.prepare(self)?;
        }
        if !scene.quads.is_empty() {
            self.quads_pipeline_state.prepare(self)?;
            self.opaque_quads_pipeline_state.prepare(self)?;
        }
        if clear {
            self.clear_pipeline_state.prepare(self)?;
        }
        if !scene.underlines.is_empty() {
            self.underlines_pipeline_state.prepare(self)?;
        }
        if !scene.monochrome_sprites.is_empty() {
            self.monochrome_sprites_pipeline_state.prepare(self)?;
        }
        if !scene.polychrome_sprites.is_empty() {
            self.polychrome_sprites_pipeline_state.prepare(self)?;
        }
        if !scene.surfaces.is_empty() {
            self.surfaces_pipeline_state.prepare(self)?;
        }
        if !scene.native_views.is_empty() {
            self.native_views_pipeline_state.prepare(self)?;
        }
        Ok(())
    }

    fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Result<Self> {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(SHADERS_SOURCE_FILE),
                Some(&objc2_metal::MTLCompileOptions::new()),
            )
            .context("building Metal library")?;
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(
                SHADERS_METALLIB,
            ))
            .context("loading Metal library")?;

        let path_tiles_pipeline_state =
            BuiltinPipeline::new("path_tiles", "path_tile_vertex", "path_tile_fragment", true);
        let shadows_pipeline_state =
            BuiltinPipeline::new("shadows", "shadow_vertex", "shadow_fragment", true);
        let quads_pipeline_state =
            BuiltinPipeline::new("quads", "quad_vertex", "quad_fragment", true);
        let opaque_quads_pipeline_state = BuiltinPipeline::new(
            "opaque_quads",
            "opaque_quad_vertex",
            "opaque_quad_fragment",
            false,
        );
        let clear_pipeline_state = BuiltinPipeline::new(
            "clear_rect",
            "clear_rect_vertex",
            "clear_rect_fragment",
            false,
        );
        let underlines_pipeline_state =
            BuiltinPipeline::new("underlines", "underline_vertex", "underline_fragment", true);
        let monochrome_sprites_pipeline_state = BuiltinPipeline::new(
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            true,
        );
        let polychrome_sprites_pipeline_state = BuiltinPipeline::new(
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            true,
        );
        let surfaces_pipeline_state =
            BuiltinPipeline::new("surfaces", "surface_vertex", "surface_fragment", true);
        // Blending is off so that the transparent output replaces what was drawn beneath it.
        let native_views_pipeline_state = BuiltinPipeline::new(
            "native_views",
            "native_view_vertex",
            "native_view_fragment",
            false,
        );

        let depth_write_state = build_depth_stencil_state(&device, true)?;
        let depth_test_state = build_depth_stencil_state(&device, false)?;

        Ok(Self {
            device,
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            opaque_quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            clear_pipeline_state,
            library,
            depth_write_state,
            depth_test_state,
        })
    }
}

impl MetalRenderer {
    pub fn layer(&self) -> Option<&CAMetalLayer> {
        self.layer.as_deref()
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Rc<MetalAtlas> {
        &self.sprite_atlas
    }

    /// Whether backdrop effects are drawn. Always true: a layer's drawables stop being
    /// framebuffer-only before the first frame that has to read them.
    pub fn supports_backdrop_effects(&self) -> bool {
        true
    }

    /// Reports the device selected for this renderer. Metal drivers ship with
    /// the OS, so the system version and build identify the driver release.
    pub fn gpu_specs(&self) -> gpui::GpuSpecs {
        gpui::GpuSpecs {
            is_software_emulated: false,
            device_name: self.device.name().to_string(),
            driver_name: "Metal".into(),
            driver_info: NSProcessInfo::processInfo()
                .operatingSystemVersionString()
                .to_string(),
        }
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.presents_with_transaction
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.setPresentsWithTransaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if self.last_drawable_size != Some(size) {
            self.last_drawable_size = Some(size);
            self.drawable_damage.clear();
            self.shown = None;
        }
        if let Some(layer) = &self.layer {
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
    }

    /// Frees the drawables that aren't on screen, depth textures, temporary effect/blur/group
    /// targets, scratch buffers, spare atlas textures, and cached video surfaces. The layer keeps
    /// showing its last frame, and the next one makes new buffers of the same size.
    pub fn release_buffers(&mut self) {
        self.depth_textures.clear();
        // A new drawable can have the address of an old one, but not its contents.
        self.drawable_damage.clear();
        self.shown = None;
        self.effects.release_temporaries();
        self.custom.blur_targets.clear();
        self.custom.blur_targets.shrink_to_fit();
        self.group_targets.release_unused();
        self.path_scratch.release();
        self.partial_instance_scratch.release();
        if self.offscreen.is_none() {
            self.offscreen_instance_pool = None;
        }
        gpui::PlatformAtlas::release_spare_textures(&*self.sprite_atlas);
        if self.has_cached_surfaces
            && let Ok(cache) = new_core_video_texture_cache(&self.device)
        {
            self.core_video_texture_cache = cache;
            self.has_cached_surfaces = false;
        }
        if let Some(layer) = &self.layer {
            // Core Animation frees the drawables of a size as soon as the layer has another one.
            let size = layer.drawableSize();
            layer.setDrawableSize(CGSize::new(1., 1.));
            layer.setDrawableSize(size);
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        if self.opaque == !transparent {
            return;
        }
        self.opaque = !transparent;
        self.drawable_damage.clear();
        self.shown = None;
        if let Some(layer) = &self.layer {
            layer.setOpaque(self.opaque && !self.shows_native_views);
        }
    }

    /// Whether the layer already shows `scene`, so that presenting it would change nothing.
    pub fn shows(&self, scene: &Scene) -> bool {
        let Some(layer) = &self.layer else {
            return false;
        };
        let Some(shown) = &self.shown else {
            return false;
        };
        let layer_size = layer.drawableSize();
        !self.presents_with_transaction
            && self.offscreen.is_none()
            && self.observer.is_none()
            && !self.frame_failed.load(Ordering::Acquire)
            && !self.sprite_atlas.changed_since_frame()
            && layer_size.width == f64::from(shown.size.width.0)
            && layer_size.height == f64::from(shown.size.height.0)
            && layer.contentsScale().to_bits() == shown.contents_scale_bits
            && shown.painted.matches(scene)
    }

    /// Makes the next frame present even if its scene matches the last one.
    pub fn forget_shown_frame(&mut self) {
        self.shown = None;
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        self.draw_with_drawable_and_damage(scene, None, None);
    }

    pub fn draw_damaged(&mut self, scene: &Scene, damage: Option<Bounds<DevicePixels>>) {
        self.draw_with_drawable_and_damage(scene, None, damage);
    }

    /// Draw into a drawable acquired in advance from this renderer's layer,
    /// or acquire one synchronously when `None` is passed.
    pub fn draw_with_drawable(
        &mut self,
        scene: &Scene,
        acquired: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
    ) {
        self.draw_with_drawable_and_damage(scene, acquired, None);
    }

    fn invalidate_drawable_damage(&mut self) {
        self.drawable_damage.clear();
    }

    fn take_drawable_damage(
        &mut self,
        texture_key: usize,
        viewport_size: Size<DevicePixels>,
        current_damage: Option<Bounds<DevicePixels>>,
    ) -> Option<Bounds<DevicePixels>> {
        if self.last_drawable_size != Some(viewport_size) {
            self.last_drawable_size = Some(viewport_size);
            self.drawable_damage.clear();
        }
        let Some(current) = current_damage else {
            self.drawable_damage.clear();
            self.drawable_damage
                .push((texture_key, Some(Bounds::default())));
            return None;
        };
        let clamped = clamp_scissor_bounds(current, viewport_size)?;
        let mut effective: Option<Bounds<DevicePixels>> = None;
        let mut found = false;
        for (key, pending) in &mut self.drawable_damage {
            if *key == texture_key {
                found = true;
                effective = pending.as_ref().map(|p| union_device_bounds(*p, clamped));
                *pending = Some(Bounds::default());
            } else if let Some(existing) = pending {
                *existing = union_device_bounds(*existing, clamped);
            }
        }
        if !found {
            if self.drawable_damage.len() >= 8 {
                self.drawable_damage.clear();
            }
            self.drawable_damage
                .push((texture_key, Some(Bounds::default())));
            return None;
        }
        effective.and_then(|rect| clamp_scissor_bounds(rect, viewport_size))
    }

    fn draw_with_drawable_and_damage(
        &mut self,
        scene: &Scene,
        acquired: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
        damage: Option<Bounds<DevicePixels>>,
    ) {
        let mut shown = self
            .shown
            .take()
            .map(|frame| frame.painted)
            .unwrap_or_default();
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        // Native views sit beneath the layer, so it can only be opaque, and
        // eligible for direct-to-display presentation, while none are showing.
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            layer.setOpaque(self.opaque && !shows_native_views);
        }
        // A frame presented with the window's resize transaction first waits for
        // the frames already committed, so none drawn at an older size is
        // presented after it.
        if self.presents_with_transaction
            && let Some(flush) = self.command_queue.commandBuffer()
        {
            flush.commit();
            flush.waitUntilCompleted();
        }
        debug_assert!(
            acquired
                .as_ref()
                .is_none_or(|drawable| std::ptr::eq(&*drawable.layer(), &*layer)),
            "drawable must come from this renderer's layer"
        );
        let reads_target = scene.customs.iter().any(|custom| custom.reads_target);
        if reads_target && layer.framebufferOnly() {
            layer.setFramebufferOnly(false);
            self.invalidate_drawable_damage();
        }
        // A drawable acquired before the layer changed can't be sampled.
        let acquired =
            acquired.filter(|drawable| !reads_target || !drawable.texture().isFramebufferOnly());
        let observer = self.observer.take();
        let waiting = std::time::Instant::now();
        let Some(drawable) = acquired.or_else(|| layer.nextDrawable()) else {
            self.invalidate_drawable_damage();
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                layer.drawableSize()
            );
            return;
        };
        let waited = waiting.elapsed().as_secs_f64();
        let encoding = std::time::Instant::now();
        // The drawable was sized when the layer handed it out, which can be
        // before a resize the layer has since taken.
        let texture = drawable.texture();
        let viewport_size: Size<DevicePixels> = size(
            (texture.width() as i32).into(),
            (texture.height() as i32).into(),
        );

        let effective_damage =
            self.take_drawable_damage(Retained::as_ptr(&texture) as usize, viewport_size, damage);
        let command_buffer =
            match self.render_frame_damaged(scene, &texture, viewport_size, effective_damage) {
                Ok(command_buffer) => command_buffer,
                Err(error) => {
                    self.invalidate_drawable_damage();
                    log::error!("failed to render: {error:#}");
                    return;
                }
            };

        self.frame_failed.store(false, Ordering::Release);
        let failed = self.frame_failed.clone();
        let completed = observer.clone();
        let block = RcBlock::new(
            move |buffer: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                // SAFETY: Metal passes the live command buffer to its completion handler.
                let buffer = unsafe { buffer.as_ref() };
                if buffer.status() == MTLCommandBufferStatus::Error {
                    failed.store(true, Ordering::Release);
                }
                if let Some(completed) = &completed {
                    completed(FrameEvent::Completed {
                        started: buffer.GPUStartTime(),
                        ended: buffer.GPUEndTime(),
                    });
                }
            },
        );
        // SAFETY: Metal copies the block, which owns everything it captures.
        unsafe { command_buffer.addCompletedHandler(RcBlock::as_ptr(&block)) };
        if let Some(observer) = &observer {
            let presented = observer.clone();
            let block = RcBlock::new(
                move |drawable: ptr::NonNull<ProtocolObject<dyn MTLDrawable>>| {
                    // SAFETY: Metal passes the live drawable to its presented handler.
                    presented(FrameEvent::Presented(
                        unsafe { drawable.as_ref() }.presentedTime(),
                    ));
                },
            );
            // SAFETY: The drawable copies the block, which owns everything it captures.
            unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&block)) };
        }
        if self.presents_with_transaction {
            gpui::note_frame_presented("Metal", &"with the window transaction");
            let _stage = gpui::enter_frame_stage(gpui::FrameStage::Present);
            command_buffer.commit();
            command_buffer.waitUntilScheduled();
            drawable.present();
        } else {
            gpui::note_frame_presented("Metal", &"at vsync");
            let _stage = gpui::enter_frame_stage(gpui::FrameStage::Submit);
            command_buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
            command_buffer.commit();
        }
        self.sprite_atlas.clear_changes();
        if shown.record(scene) {
            self.shown = Some(ShownFrame {
                size: viewport_size,
                contents_scale_bits: layer.contentsScale().to_bits(),
                painted: shown,
            });
        }
        if let Some(observer) = observer {
            observer(FrameEvent::Encoded {
                waited,
                encoded: encoding.elapsed().as_secs_f64(),
            });
        }
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.render_frame_damaged(scene, texture, viewport_size, None)
    }

    fn render_frame_damaged(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.begin_blur_frame();
        self.effects.begin_frame();
        if self.has_cached_surfaces && scene.surfaces.is_empty() {
            // Core Video ages out textures only while new ones are created, and a flush skips
            // recent ones, so the old cache would keep the last frames of a finished video.
            self.core_video_texture_cache = new_core_video_texture_cache(&self.device)?;
            self.has_cached_surfaces = false;
        }
        let offscreen = self.offscreen.take();
        let has_offscreen = offscreen.is_some();
        if !has_offscreen {
            self.offscreen_instance_pool = None;
        }
        let command_buffer = offscreen
            .or_else(|| self.command_queue.commandBuffer())
            .context("creating command buffer")?;
        if let Some(batch) = self.offscreen_instances.take() {
            Self::retire_instance_batch(batch, &command_buffer);
        }
        let encoded = self.encode_scene_damaged_inner(
            scene,
            texture,
            viewport_size,
            &command_buffer,
            damage,
            has_offscreen,
        );
        if encoded.is_err() && has_offscreen {
            // Later frames may sample the offscreen textures without drawing them again.
            command_buffer.commit();
        }
        encoded.map(|()| command_buffer)
    }

    pub fn encode_scene(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        self.encode_scene_damaged(scene, texture, viewport_size, command_buffer, None)
    }

    pub fn encode_scene_damaged(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<()> {
        self.encode_scene_damaged_inner(
            scene,
            texture,
            viewport_size,
            command_buffer,
            damage,
            false,
        )
    }

    fn encode_scene_damaged_inner(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        damage: Option<Bounds<DevicePixels>>,
        commit_on_error: bool,
    ) -> Result<()> {
        let offscreen = self
            .offscreen
            .as_deref()
            .is_some_and(|pending| ptr::eq(pending, command_buffer));
        self.group_targets
            .prepare(&self.device, scene.composite_groups())?;
        let encoded = self.encode_prepared_scene_damaged(
            scene,
            texture,
            viewport_size,
            command_buffer,
            damage,
            offscreen,
            commit_on_error,
        );
        match encoded {
            Ok(()) => {
                self.group_targets.retire_encoded(command_buffer);
                Ok(())
            }
            Err(error) => {
                // Keep targets out of the free list whenever this command buffer will still be
                // committed (pending offscreen work or caller committing after an error).
                if offscreen || commit_on_error {
                    self.group_targets.retire_encoded(command_buffer);
                } else {
                    self.group_targets.pool.release_unsubmitted();
                }
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prepared_scene_damaged(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        damage: Option<Bounds<DevicePixels>>,
        offscreen: bool,
        commit_on_error: bool,
    ) -> Result<()> {
        let mut pending = if offscreen {
            self.offscreen_instances.take()
        } else {
            None
        };
        if let Some(full) = pending.take_if(|batch| !batch.writer.can_append(scene)) {
            Self::retire_instance_batch(full, command_buffer);
        }
        let mut batch = if let Some(batch) = pending {
            batch
        } else {
            let pool: &Context = if offscreen {
                self.offscreen_instance_pool.get_or_insert_default()
            } else {
                &self.instance_buffer_pool
            };
            InstanceBatch {
                writer: InstanceBufferWriter::new(&self.device, pool, self.is_unified_memory)?,
                surface_textures: Vec::new(),
                atlas_frame: self.sprite_atlas.begin_frame(),
            }
        };
        let result = self.draw_primitives_to_texture(
            command_buffer,
            scene,
            &mut batch.writer,
            texture,
            viewport_size,
            &mut batch.surface_textures,
            damage,
        );
        if offscreen {
            self.offscreen_instances = Some(batch);
        } else if result.is_ok() || commit_on_error {
            Self::retire_instance_batch(batch, command_buffer);
        }
        result
    }

    fn retire_instance_batch(
        batch: InstanceBatch,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    ) {
        let InstanceBatch {
            writer,
            surface_textures,
            atlas_frame,
        } = batch;
        let instance_buffer_pool = writer.pool.clone();
        let frame_resources = Cell::new(Some((writer.finish(), surface_textures, atlas_frame)));
        let block = RcBlock::new(
            move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if let Some((instance_buffer, _surface_textures, atlas_frame)) =
                    frame_resources.take()
                {
                    drop(atlas_frame);
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            },
        );
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        // Its captures own the frame resources and use the pool mutex when returning the buffer.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }
    }

    /// Renders the scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<BgraImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawableSize();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        // Taking a drawable would cost the window one of its few drawables,
        // so render into a texture we own.
        self.render_offscreen(scene, viewport_size)
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as a BGRA image.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<BgraImage> {
        // Headless callers do not have a Cocoa event-loop pool to release
        // autoreleased command buffers and render-pass descriptors.
        objc2::rc::autoreleasepool(|_| self.render_offscreen(scene, size))
    }

    /// Renders a scene into a new offscreen texture of `size` and reads it
    /// back, without presenting anything.
    #[cfg(any(test, feature = "headless-renderer"))]
    fn render_offscreen(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<BgraImage> {
        gpui::validate_render_target_size(size, crate::metal_atlas::MAX_TEXTURE_SIZE.width)?;

        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and this descriptor creates a 2D texture.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        // Like the atlas, only Apple GPUs can create shared textures on macOS;
        // Intel Macs cannot, even with unified memory. iOS has no managed storage.
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        texture_descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = self
            .device
            .newTextureWithDescriptor(&texture_descriptor)
            .context("allocating offscreen render target")?;

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Managed textures require an explicit blit synchronize before the CPU
        // can read back the rendered data. Without this, get_bytes returns
        // stale zeros.
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .context("creating blit command encoder")?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }

        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        read_texture_to_image(&target_texture, self.opaque)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.render_scene_damaged(scene, size, None)
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene_damaged(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        gpui::validate_render_target_size(size, crate::metal_atlas::MAX_TEXTURE_SIZE.width)?;

        objc2::rc::autoreleasepool(|_| {
            let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
                texture.width() != size.width.0 as usize
                    || texture.height() != size.height.0 as usize
            });
            if needs_new_target {
                let texture_descriptor = MTLTextureDescriptor::new();
                unsafe {
                    texture_descriptor.setWidth(size.width.0 as usize);
                    texture_descriptor.setHeight(size.height.0 as usize);
                }
                texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
                texture_descriptor
                    .setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
                texture_descriptor.setStorageMode(if uses_shared_storage {
                    MTLStorageMode::Shared
                } else {
                    MTLStorageMode::Managed
                });
                self.headless_render_target = Some(
                    self.device
                        .newTextureWithDescriptor(&texture_descriptor)
                        .context("allocating headless render target")?,
                );
            }
            let effective_damage = if needs_new_target { None } else { damage };
            let target_texture = self
                .headless_render_target
                .clone()
                .context("retrieving headless render target")?;

            let command_buffer =
                self.render_frame_damaged(scene, &target_texture, size, effective_damage)?;

            // Commit without waiting, mirroring presentation to a real window where
            // the CPU doesn't block on the GPU.
            command_buffer.commit();
            Ok(command_buffer)
        })
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn read_headless_image(&self) -> Result<BgraImage> {
        let texture = self
            .headless_render_target
            .as_ref()
            .context("headless render target was not created")?;
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        objc2::rc::autoreleasepool(|_| {
            if !uses_shared_storage {
                let command_buffer = self
                    .command_queue
                    .commandBuffer()
                    .context("creating command buffer")?;
                let blit = command_buffer
                    .blitCommandEncoder()
                    .context("creating blit command encoder")?;
                blit.synchronizeResource(ProtocolObject::from_ref(&**texture));
                blit.endEncoding();
                command_buffer.commit();
                command_buffer.waitUntilCompleted();
            }
            read_texture_to_image(texture, self.opaque)
        })
    }

    fn draw_primitives_to_texture(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        scene: &Scene,
        writer: &mut InstanceBufferWriter,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<()> {
        let mut scratch = mem::take(&mut self.partial_instance_scratch);
        let result = self.draw_primitives_to_texture_inner(
            command_buffer,
            scene,
            writer,
            texture,
            viewport_size,
            surface_textures,
            damage,
            &mut scratch,
        );
        self.partial_instance_scratch = scratch;
        result
    }

    fn draw_primitives_to_texture_inner(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        scene: &Scene,
        writer: &mut InstanceBufferWriter,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
        damage: Option<Bounds<DevicePixels>>,
        scratch: &mut InstanceScratch,
    ) -> Result<()> {
        let alpha = if self.opaque { 1. } else { 0. };
        let clear_color = MTLClearColor {
            red: 0.,
            green: 0.,
            blue: 0.,
            alpha,
        };
        let reads_target = scene.customs.iter().any(|custom| custom.reads_target);
        let damage = damage.filter(|_| !reads_target);
        if reads_target {
            self.end_backdrops();
        }
        let scissor_bounds = damage
            .and_then(|rect| clamp_scissor_bounds(rect, viewport_size))
            .filter(|rect| {
                rect.origin.x.0 > 0
                    || rect.origin.y.0 > 0
                    || rect.size.width.0 < viewport_size.width.0
                    || rect.size.height.0 < viewport_size.height.0
            });
        let scissor = scissor_bounds.map(|rect| MTLScissorRect {
            x: rect.origin.x.0 as usize,
            y: rect.origin.y.0 as usize,
            width: rect.size.width.0 as usize,
            height: rect.size.height.0 as usize,
        });
        let damage_rect = scissor_bounds.map(DamageRect::from_device_bounds);
        self.pipelines.prepare(scene, scissor.is_some())?;
        let (instance_bindings, quad_count) =
            write_instances(scene, writer, scratch, &mut self.path_scratch, damage_rect)
                .with_context(|| format!("writing instance data: {}", scene.summary()))?;
        let depth_texture = self.depth_texture_matching(texture)?;

        let mut command_encoder = new_command_encoder_for_texture(
            command_buffer,
            texture,
            &depth_texture,
            viewport_size,
            clear_color,
            scissor.is_none(),
        )?;
        if let Some(scissor) = scissor {
            command_encoder.setScissorRect(scissor);
            let clear = [0.0f32, 0.0f32, 0.0f32, alpha as f32];
            command_encoder.setRenderPipelineState(self.pipelines.clear_pipeline_state.state());
            // SAFETY: Metal copies the 16-byte float4 matching clear_rect_fragment buffer(0).
            unsafe {
                command_encoder.setFragmentBytes_length_atIndex(
                    ptr::NonNull::from(&clear).cast(),
                    mem::size_of_val(&clear),
                    0,
                );
                command_encoder.drawPrimitives_vertexStart_vertexCount(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                );
            }
        }
        let compacted = scratch.active;
        let depth_scale = quad_depth_scale(quad_count);
        set_global_inputs(&command_encoder, &viewport_size, &depth_scale);

        let mut backdrops = scene
            .customs
            .iter()
            .filter(|custom| custom.reads_target)
            .map(|custom| {
                let original = scene
                    .quads
                    .partition_point(|quad| quad.order <= custom.order);
                scratch.compact_quad_range(0..original).end
            });
        let mut painted = backdrops.next().unwrap_or(quad_count);
        self.draw_opaque_quads(0..painted, quad_count, &instance_bindings, &command_encoder);
        command_encoder.setDepthStencilState(Some(&self.pipelines.depth_test_state));

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        let mut last_depth: Option<(f64, f64)> = None;
        for batch in scene.batches() {
            // Quad shaders assign each quad its own depth.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            let (znear, zfar) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                (0.0, 1.0)
            } else {
                let depth = quad_depth(quad_cursor, depth_scale) as f64;
                (depth, depth)
            };
            if last_depth != Some((znear, zfar)) {
                command_encoder.setViewport(MTLViewport {
                    originX: 0.0,
                    originY: 0.0,
                    width: i32::from(viewport_size.width) as f64,
                    height: i32::from(viewport_size.height) as f64,
                    znear,
                    zfar,
                });
                last_depth = Some((znear, zfar));
            }

            match batch {
                PrimitiveBatch::Shadows(range) => self.draw_instances(
                    self.pipelines.shadows_pipeline_state.state(),
                    &instance_bindings.shadows,
                    ShadowInputIndex::Shadows as usize,
                    scratch.shadows.range_if(compacted, range),
                    &command_encoder,
                ),
                PrimitiveBatch::Quads(range) => {
                    let range = scratch.compact_quad_range(range);
                    quad_cursor += range.len() as u32;
                    self.draw_instances(
                        self.pipelines.quads_pipeline_state.state(),
                        &instance_bindings.quads,
                        QuadInputIndex::Quads as usize,
                        range,
                        &command_encoder,
                    )
                }
                PrimitiveBatch::Paths(range) => {
                    path_tile_cursor = for_each_visible_path_tile_run(
                        &scene.paths[range],
                        path_tile_cursor,
                        damage_rect,
                        None,
                        |tiles| self.draw_path_tiles(tiles, &instance_bindings, &command_encoder),
                    );
                }
                PrimitiveBatch::Underlines(range) => self.draw_instances(
                    self.pipelines.underlines_pipeline_state.state(),
                    &instance_bindings.underlines,
                    UnderlineInputIndex::Underlines as usize,
                    scratch.underlines.range_if(compacted, range),
                    &command_encoder,
                ),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self.draw_sprites(
                    self.pipelines.monochrome_sprites_pipeline_state.state(),
                    &instance_bindings.monochrome_sprites,
                    texture_id,
                    scratch.monochrome_sprites.range_if(compacted, range),
                    &command_encoder,
                ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self.draw_sprites(
                    self.pipelines.polychrome_sprites_pipeline_state.state(),
                    &instance_bindings.polychrome_sprites,
                    texture_id,
                    scratch.polychrome_sprites.range_if(compacted, range),
                    &command_encoder,
                ),
                PrimitiveBatch::Customs(range) => {
                    let runs = scene.customs[range].chunk_by(|a, b| {
                        a.reads_target == b.reads_target
                            && a.order == b.order
                            && a.effect().is_some() == b.effect().is_some()
                    });
                    for run in runs.flat_map(custom::groups) {
                        let mut blurred = Vec::new();
                        if run[0].reads_target {
                            command_encoder.endEncoding();
                            let start = painted;
                            let mut effects = Vec::new();
                            for custom in run {
                                match custom.effect() {
                                    Some(placed) => effects.push(effect::Job::placed(placed)),
                                    None => {
                                        match self.encode_backdrop(custom, command_buffer, texture)
                                        {
                                            Ok(blur) => blurred.push(blur),
                                            Err(error) => {
                                                self.end_backdrops();
                                                return Err(error);
                                            }
                                        }
                                    }
                                }
                                painted = backdrops.next().unwrap_or(quad_count);
                            }
                            if !effects.is_empty() {
                                self.effects.run(
                                    &self.device,
                                    command_buffer,
                                    texture,
                                    &effects,
                                )?;
                            }
                            command_encoder = match new_command_encoder_for_texture(
                                command_buffer,
                                texture,
                                &depth_texture,
                                viewport_size,
                                clear_color,
                                false,
                            ) {
                                Ok(encoder) => encoder,
                                Err(error) => {
                                    self.end_backdrops();
                                    return Err(error);
                                }
                            };
                            set_global_inputs(&command_encoder, &viewport_size, &depth_scale);
                            self.draw_opaque_quads(
                                start..painted,
                                quad_count,
                                &instance_bindings,
                                &command_encoder,
                            );
                            command_encoder
                                .setDepthStencilState(Some(&self.pipelines.depth_test_state));
                        }
                        custom::draw(
                            run,
                            &blurred,
                            &command_encoder,
                            viewport_size,
                            znear,
                            scissor,
                        );
                        if !blurred.is_empty() {
                            self.end_backdrops();
                        }
                    }
                    if let Some(scissor) = scissor {
                        command_encoder.setScissorRect(scissor);
                    }
                    last_depth = None;
                }
                PrimitiveBatch::Surfaces(range) => {
                    if let Err(error) = self.draw_surfaces(
                        &scene.surfaces[range.clone()],
                        range.start,
                        damage_rect,
                        &instance_bindings,
                        &command_encoder,
                        surface_textures,
                    ) {
                        command_encoder.endEncoding();
                        return Err(error);
                    }
                }
                PrimitiveBatch::NativeViews(range) => self.draw_native_views(
                    &scene.native_views,
                    range,
                    damage_rect,
                    &instance_bindings,
                    &command_encoder,
                ),
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }

        command_encoder.endEncoding();

        Ok(())
    }

    fn depth_texture_matching(
        &mut self,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        if let Some(index) = self.depth_textures.iter().position(|depth_texture| {
            depth_texture.width() == target.width() && depth_texture.height() == target.height()
        }) {
            self.depth_textures[..=index].rotate_right(1);
            return Ok(self.depth_textures[0].clone());
        }
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: The size is the size of an existing render target, which the device supports.
        unsafe {
            descriptor.setWidth(target.width());
            descriptor.setHeight(target.height());
        }
        descriptor.setPixelFormat(MTLPixelFormat::Depth32Float);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        // The depth buffer never leaves its render pass, so Apple GPUs can keep
        // it in tile memory without allocating any backing store.
        descriptor.setStorageMode(if self.is_apple_gpu {
            MTLStorageMode::Memoryless
        } else {
            MTLStorageMode::Private
        });
        let depth_texture = self
            .device
            .newTextureWithDescriptor(&descriptor)
            .context("allocating depth texture")?;
        // Memoryless textures cost nothing to keep for a frame's offscreen passes.
        let kept = if self.is_apple_gpu { 4 } else { 1 };
        self.depth_textures.truncate(kept - 1);
        self.depth_textures.insert(0, depth_texture.clone());
        Ok(depth_texture)
    }

    fn draw_opaque_quads(
        &self,
        range: Range<usize>,
        quad_count: usize,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if range.is_empty() {
            return;
        }
        let run = quad_count - range.end..quad_count - range.start;
        let quad_count_value = quad_count as u32;
        command_encoder.setRenderPipelineState(self.pipelines.opaque_quads_pipeline_state.state());
        command_encoder.setDepthStencilState(Some(&self.pipelines.depth_write_state));
        // SAFETY: The scene's quads and the copied count match the shader layouts and slots.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&quad_count_value).cast(),
                mem::size_of_val(&quad_count_value),
                QuadInputIndex::QuadCount as usize,
            );
            // SAFETY: `run` lies within the uploaded quads buffer.
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                run.len(),
                run.start,
            );
        }
    }

    fn draw_native_views(
        &self,
        native_views: &[gpui::PaintNativeView],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let mut bound = false;
        for_each_visible_run(
            native_views,
            range,
            damage,
            |view| damage_intersects_clipped(damage, view.bounds, &view.content_mask),
            |run| {
                if !bound {
                    command_encoder
                        .setRenderPipelineState(self.pipelines.native_views_pipeline_state.state());
                    // SAFETY: The SurfaceBounds instances match the shader layout and slot.
                    // Metal retains the buffer, and writer.finish publishes its writes.
                    unsafe {
                        command_encoder.setVertexBuffer_offset_atIndex(
                            Some(&instance_bindings.native_views.buffer),
                            instance_bindings.native_views.offset,
                            SurfaceInputIndex::Surfaces as usize,
                        );
                    }
                    bound = true;
                }
                // SAFETY: `run` lies within the uploaded native views buffer.
                unsafe {
                    command_encoder
                        .drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            MTLPrimitiveType::TriangleStrip,
                            0,
                            4,
                            run.len(),
                            run.start,
                        );
                }
            },
        );
    }

    fn draw_path_tiles(
        &self,
        run: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if run.is_empty() {
            return;
        }
        command_encoder.setRenderPipelineState(self.pipelines.path_tiles_pipeline_state.state());
        // SAFETY: The scene's tile range and its curves and paints match the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_curves.buffer),
                instance_bindings.path_curves.offset,
                PathTileInputIndex::Curves as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
        }
        // SAFETY: `run` lies within the uploaded path tiles buffer.
        unsafe {
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                run.len(),
                run.start,
            );
        }
    }

    fn draw_instances(
        &self,
        pipeline: &ProtocolObject<dyn MTLRenderPipelineState>,
        binding: &InstanceBinding,
        input_index: usize,
        run: Range<usize>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if run.is_empty() {
            return;
        }
        command_encoder.setRenderPipelineState(pipeline);
        // SAFETY: The scene's instance range matches the uploaded shader layouts and slots.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&binding.buffer),
                binding.offset,
                input_index,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&binding.buffer),
                binding.offset,
                input_index,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                run.len(),
                run.start,
            );
        }
    }

    fn draw_sprites(
        &self,
        pipeline: &ProtocolObject<dyn MTLRenderPipelineState>,
        binding: &InstanceBinding,
        texture_id: AtlasTextureId,
        run: Range<usize>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if run.is_empty() {
            return;
        }
        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(pipeline);
        // SAFETY: The scene's sprite range and copied size match the shader layouts and slots.
        // Metal retains the buffer and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&binding.buffer),
                binding.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&binding.buffer),
                binding.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                run.len(),
                run.start,
            );
        }
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }
        self.has_cached_surfaces = true;

        let mut bound = false;
        for (index, surface) in surfaces.iter().enumerate() {
            if !damage_intersects_clipped(damage, surface.bounds, &surface.content_mask) {
                continue;
            }
            if !bound {
                command_encoder
                    .setRenderPipelineState(self.pipelines.surfaces_pipeline_state.state());
                // SAFETY: The SurfaceBounds instances match the shader layout and slot.
                // Metal retains the buffers, and writer.finish publishes CPU writes before submission.
                unsafe {
                    command_encoder.setVertexBuffer_offset_atIndex(
                        Some(&instance_bindings.surfaces.buffer),
                        instance_bindings.surfaces.offset,
                        SurfaceInputIndex::Surfaces as usize,
                    );
                }
                bound = true;
            }
            let image_buffer = &surface.image_buffer;
            let texture_size = size(
                DevicePixels::from(CVPixelBufferGetWidth(image_buffer) as i32),
                DevicePixels::from(CVPixelBufferGetHeight(image_buffer) as i32),
            );

            let pixel_format = CVPixelBufferGetPixelFormatType(image_buffer);
            if pixel_format != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
                log::error!("unsupported surface pixel format: {pixel_format:#x}");
                continue;
            }

            let plane_texture = |plane, format| -> Result<Option<CFRetained<CVMetalTexture>>> {
                let width = CVPixelBufferGetWidthOfPlane(image_buffer, plane);
                let height = CVPixelBufferGetHeightOfPlane(image_buffer, plane);
                let mut texture = ptr::null_mut();
                // SAFETY: The buffer has two planes matching these formats and dimensions, and the output pointer is writable.
                let status = unsafe {
                    CVMetalTextureCache::create_texture_from_image(
                        None,
                        &self.core_video_texture_cache,
                        image_buffer,
                        None,
                        format,
                        width,
                        height,
                        plane,
                        ptr::NonNull::from(&mut texture),
                    )
                };
                if status != kCVReturnSuccess {
                    log::error!(
                        "creating CoreVideo Metal texture for plane {plane}: status {status}"
                    );
                    return Ok(None);
                }
                let texture =
                    ptr::NonNull::new(texture).context("retrieving CoreVideo Metal texture")?;
                // SAFETY: The successful create call transfers ownership of this non-null texture.
                Ok(Some(unsafe { CFRetained::from_raw(texture) }))
            };
            let ycbcr_to_rgb = ycbcr_to_rgb(image_buffer);
            let y_texture = plane_texture(0, MTLPixelFormat::R8Unorm)?;
            let cb_cr_texture = plane_texture(1, MTLPixelFormat::RG8Unorm)?;
            // Metal can't read every pixel buffer. Leave out this surface, not the whole frame.
            let (Some(y_texture), Some(cb_cr_texture)) = (y_texture, cb_cr_texture) else {
                continue;
            };
            let y_metal_texture =
                CVMetalTextureGetTexture(&y_texture).context("retrieving luma Metal texture")?;
            let cb_cr_metal_texture = CVMetalTextureGetTexture(&cb_cr_texture)
                .context("retrieving chroma Metal texture")?;

            // SAFETY: The size and matrix are copied from live values, and both planes match their shader texture slots.
            // The frame completion handler retains the CoreVideo wrappers until GPU reads finish.
            unsafe {
                command_encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&texture_size).cast(),
                    mem::size_of_val(&texture_size),
                    SurfaceInputIndex::TextureSize as usize,
                );
                command_encoder.setFragmentBytes_length_atIndex(
                    ptr::NonNull::from(&ycbcr_to_rgb).cast(),
                    mem::size_of_val(&ycbcr_to_rgb),
                    SurfaceInputIndex::YcbcrToRgb as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&y_metal_texture),
                    SurfaceInputIndex::YTexture as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&cb_cr_metal_texture),
                    SurfaceInputIndex::CbCrTexture as usize,
                );
            }
            surface_textures.extend([y_texture, cb_cr_texture]);

            // SAFETY: This draws one instance within the uploaded scene's surface range.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    1,
                    first_surface + index,
                );
            }
        }
        Ok(())
    }
}

/// The columns of the matrix that converts a surface's full-range YCbCr values to RGB.
/// HD video is encoded with BT.709. Buffers that don't name a matrix are read as BT.601.
fn ycbcr_to_rgb(image_buffer: &CVImageBuffer) -> [[f32; 4]; 4] {
    // SAFETY: Both keys are immutable Core Video constants, and the attachment mode may be null.
    let is_bt_709 = unsafe {
        image_buffer
            .attachment(kCVImageBufferYCbCrMatrixKey, ptr::null_mut())
            .is_some_and(|matrix| {
                let bt_709: &CFType = kCVImageBufferYCbCrMatrix_ITU_R_709_2;
                *matrix == *bt_709
            })
    };
    if is_bt_709 {
        [
            [1.0, 1.0, 1.0, 0.0],
            [0.0, -0.1873, 1.8556, 0.0],
            [1.5748, -0.4681, 0.0, 0.0],
            [-0.7874, 0.3277, -0.9278, 1.0],
        ]
    } else {
        [
            [1.0, 1.0, 1.0, 0.0],
            [0.0, -0.3441, 1.7720, 0.0],
            [1.4020, -0.7141, 0.0, 0.0],
            [-0.7010, 0.5291, -0.8860, 1.0],
        ]
    }
}

fn union_device_bounds(a: Bounds<DevicePixels>, b: Bounds<DevicePixels>) -> Bounds<DevicePixels> {
    if a.size.width.0 <= 0 || a.size.height.0 <= 0 {
        return b;
    }
    if b.size.width.0 <= 0 || b.size.height.0 <= 0 {
        return a;
    }
    let left = a.origin.x.0.min(b.origin.x.0);
    let top = a.origin.y.0.min(b.origin.y.0);
    let right = a
        .origin
        .x
        .0
        .saturating_add(a.size.width.0)
        .max(b.origin.x.0.saturating_add(b.size.width.0));
    let bottom = a
        .origin
        .y
        .0
        .saturating_add(a.size.height.0)
        .max(b.origin.y.0.saturating_add(b.size.height.0));
    Bounds {
        origin: gpui::point(DevicePixels(left), DevicePixels(top)),
        size: size(DevicePixels(right - left), DevicePixels(bottom - top)),
    }
}

fn set_global_inputs(
    command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    viewport_size: &Size<DevicePixels>,
    depth_scale: &f32,
) {
    // SAFETY: Metal copies both values, which match every vertex shader's
    // `GlobalInputIndex_ViewportSize` and `GlobalInputIndex_DepthScale` arguments.
    unsafe {
        command_encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(viewport_size).cast(),
            mem::size_of_val(viewport_size),
            GlobalInputIndex::ViewportSize as usize,
        );
        command_encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(depth_scale).cast(),
            mem::size_of_val(depth_scale),
            GlobalInputIndex::DepthScale as usize,
        );
    }
}

fn new_command_encoder_for_texture(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    depth_texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
    clear_color: MTLClearColor,
    clear_target: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setStoreAction(MTLStoreAction::Store);
    if clear_target {
        color_attachment.setLoadAction(MTLLoadAction::Clear);
        color_attachment.setClearColor(clear_color);
    } else {
        color_attachment.setLoadAction(MTLLoadAction::Load);
    }

    let depth_attachment = render_pass_descriptor.depthAttachment();
    depth_attachment.setTexture(Some(depth_texture));
    depth_attachment.setLoadAction(MTLLoadAction::Clear);
    depth_attachment.setClearDepth(0.0);
    // The depth buffer is only needed within this pass.
    depth_attachment.setStoreAction(MTLStoreAction::DontCare);

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    command_encoder.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    Ok(command_encoder)
}

#[cfg(any(test, feature = "headless-renderer"))]
fn read_texture_to_image(
    texture: &ProtocolObject<dyn MTLTexture>,
    opaque: bool,
) -> Result<BgraImage> {
    let layout = gpui::ReadbackLayout::new(texture.width() as u32, texture.height() as u32, 1)?;
    let bytes_per_row = layout.row_bytes as usize;
    let mut pixels = vec![0u8; layout.tight_byte_len()?];

    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: layout.width as usize,
            height: layout.height as usize,
            depth: 1,
        },
    };
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            ptr::NonNull::from(pixels.as_mut_slice()).cast(),
            bytes_per_row,
            region,
            0,
        );
    }

    gpui::bgra_image_from_readback(layout.width, layout.height, pixels, opaque)
}

fn build_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    blending: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    pipeline_with_blend(
        device,
        library,
        label,
        vertex_fn_name,
        fragment_fn_name,
        pixel_format,
        blending.then_some(MTLBlendFactor::SourceAlpha),
    )
}

fn pipeline_with_blend(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    source: Option<MTLBlendFactor>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(source.is_some());
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(source.unwrap_or(MTLBlendFactor::One));
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

fn build_depth_stencil_state(
    device: &ProtocolObject<dyn MTLDevice>,
    write_depth: bool,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(MTLCompareFunction::Greater);
    descriptor.setDepthWriteEnabled(write_depth);
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("creating depth stencil state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
}

struct InstanceBindings {
    quads: InstanceBinding,
    path_tiles: InstanceBinding,
    path_curves: InstanceBinding,
    path_paints: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
    native_views: InstanceBinding,
}

fn new_core_video_texture_cache(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<CFRetained<CVMetalTextureCache>> {
    let mut cache = ptr::null_mut();
    // SAFETY: The output pointer is writable and both optional attribute dictionaries are absent.
    let status = unsafe {
        CVMetalTextureCache::create(None, None, device, None, ptr::NonNull::from(&mut cache))
    };
    anyhow::ensure!(
        status == kCVReturnSuccess,
        "creating CoreVideo Metal texture cache: status {status}"
    );
    let cache = ptr::NonNull::new(cache).context("retrieving CoreVideo Metal texture cache")?;
    // SAFETY: The successful create call transfers ownership of this non-null cache.
    Ok(unsafe { CFRetained::from_raw(cache) })
}

fn write_instances(
    scene: &Scene,
    writer: &mut InstanceBufferWriter,
    scratch: &mut InstanceScratch,
    paths: &mut PathScratch,
    damage: Option<DamageRect>,
) -> Result<(InstanceBindings, usize)> {
    if let Some(rect) = damage {
        scratch.prepare(scene, &[rect], gpui::PartialQuads::Compacted);
    } else {
        scratch.deactivate();
    }
    let slices = scratch.slices(scene);
    let quad_count = slices.quads.len();
    paths.prepare(&scene.paths, damage.as_slice());
    let bindings = InstanceBindings {
        quads: writer.write(slices.quads)?,
        path_tiles: writer.write(&paths.tiles)?,
        path_curves: writer.write(&paths.curves)?,
        path_paints: writer.write(&paths.paints)?,
        shadows: writer.write(slices.shadows)?,
        underlines: writer.write(slices.underlines)?,
        monochrome_sprites: writer.write(slices.monochrome_sprites)?,
        polychrome_sprites: writer.write(slices.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
        native_views: writer.write_iter(scene.native_views.iter().map(|native_view| {
            SurfaceBounds {
                bounds: native_view.bounds,
                content_mask: native_view.content_mask,
            }
        }))?,
    };
    paths.finish_frame();
    scratch.finish_frame();
    Ok((bindings, quad_count))
}

struct InstanceBatch {
    writer: InstanceBufferWriter,
    surface_textures: Vec<CFRetained<CVMetalTexture>>,
    atlas_frame: MetalAtlasFrameGuard,
}

struct InstanceBufferWriter {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Result<Self> {
        let current = pool.lock().acquire(device, unified_memory)?;
        Ok(Self {
            device: device.retain(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        })
    }

    fn can_append(&self, scene: &Scene) -> bool {
        let stride = mem::size_of::<gpui::Primitive>().next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        let remaining = self
            .current
            .size
            .saturating_sub(self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT));
        scene.paths.is_empty() && scene.len() <= remaining / stride
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // SAFETY: The aligned reservation lies within this frame's exclusively owned buffer and does not overlap prior writes.
        let values = unsafe {
            let start = self
                .current
                .metal_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        // SAFETY: The disjoint source and destination hold the same number of T values, and the destination stays MaybeUninit.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = pool.retention.grow_power_of_two(
            pool.buffer_size as u64,
            self.current.size as u64,
            required as u64,
        )? as usize;
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory)?;
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            mut current,
            offset,
            ..
        } = self;
        current.used = offset + filled.iter().map(|(_, written)| written).sum::<usize>();

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: *written,
                });
            }
            if offset > 0 {
                current.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: offset,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

/// Vertex buffer slots bound once per render pass and shared by every
/// pipeline. Each primitive's own slots start after these.
#[repr(C)]
enum GlobalInputIndex {
    ViewportSize = 0,
    DepthScale = 1,
}

#[repr(C)]
enum ShadowInputIndex {
    Shadows = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Quads = 2,
    QuadCount = 3,
}

#[repr(C)]
enum UnderlineInputIndex {
    Underlines = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Sprites = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Surfaces = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
    YcbcrToRgb = 6,
}

#[repr(C)]
enum PathTileInputIndex {
    Tiles = 2,
    Curves = 3,
    Paints = 4,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "headless-renderer"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
    /// Frames submitted by `render_scene` whose GPU time hasn't been read yet,
    /// in submission order.
    #[cfg(feature = "bench-support")]
    pending_frames: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    #[cfg(feature = "bench-support")]
    gpu_frame_times: Vec<std::time::Duration>,
}

#[cfg(feature = "bench-support")]
impl MetalHeadlessRenderer {
    /// Reads the GPU time of each pending frame that has finished, so the
    /// pending queue doesn't keep growing across a long measurement.
    fn collect_completed_frames(&mut self) -> Result<()> {
        while let Some(command_buffer) = self.pending_frames.front() {
            match command_buffer.status() {
                MTLCommandBufferStatus::Completed => {
                    let start = command_buffer.GPUStartTime();
                    let end = command_buffer.GPUEndTime();
                    // Metal leaves GPUStartTime at 0.0 when GPU timing data is unavailable.
                    if start > 0.0 && end >= start {
                        self.gpu_frame_times
                            .push(std::time::Duration::from_secs_f64(end - start));
                    }
                }
                MTLCommandBufferStatus::Error => {
                    let error = command_buffer
                        .error()
                        .map(|error| error.to_string())
                        .unwrap_or_default();
                    self.pending_frames.pop_front();
                    anyhow::bail!("Metal command buffer failed: {error}");
                }
                _ => break,
            }
            self.pending_frames.pop_front();
        }
        Ok(())
    }
}

#[cfg(test)]
impl MetalHeadlessRenderer {
    pub fn group_target_frame(&self) -> Vec<(u64, u32, u32)> {
        self.renderer
            .group_targets
            .pool
            .last_frame()
            .iter()
            .map(|target| (target.id, target.width, target.height))
            .collect()
    }

    pub fn group_target_scratch_bytes(&self) -> u64 {
        self.renderer.group_targets.pool.last_frame_bytes()
    }

    pub fn hold_group_target_retirement(&mut self) {
        self.renderer.group_targets.pool.hold_retirement();
    }

    pub fn retire_group_targets(&mut self) {
        self.renderer.group_targets.reclaim(true);
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Result<Self> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        Ok(Self {
            renderer,
            #[cfg(feature = "bench-support")]
            pending_frames: VecDeque::new(),
            #[cfg(feature = "bench-support")]
            gpu_frame_times: Vec::new(),
        })
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<BgraImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        let command_buffer = self.renderer.render_scene(scene, size)?;
        #[cfg(feature = "bench-support")]
        {
            self.pending_frames.push_back(command_buffer);
            self.collect_completed_frames()?;
        }
        #[cfg(not(feature = "bench-support"))]
        drop(command_buffer);
        Ok(())
    }

    fn supports_backdrop_effects(&self) -> bool {
        self.renderer.supports_backdrop_effects()
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        for command_buffer in &self.pending_frames {
            command_buffer.waitUntilCompleted();
        }
        self.collect_completed_frames()?;
        Ok(gpui::GpuStats {
            frame_times: mem::take(&mut self.gpu_frame_times),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{PaintedPath, PlatformAtlas as _, Point};
    use objc2_core_foundation::{CFBoolean, CFDictionary, CFType};
    use objc2_core_video::{
        CVPixelBuffer, CVPixelBufferCreate, CVPixelBufferGetBaseAddressOfPlane,
        CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
        kCVPixelBufferMetalCompatibilityKey,
    };
    use objc2_metal::MTLSharedEvent as _;

    #[test]
    fn pipelines_are_prepared_only_for_the_scene_being_encoded() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(16), DevicePixels(16));
        renderer.render_scene_to_image(&Scene::default(), extent)?;
        assert!(
            renderer
                .pipelines
                .quads_pipeline_state
                .state
                .get()
                .is_none()
        );
        let scene = make_quad_scene(&[(0., 0., 16., 16., gpui::red())]);
        let frame = renderer.render_scene_to_image(&scene, extent)?;
        assert!(
            frame
                .pixels()
                .iter()
                .all(|pixel| *pixel == [0, 0, 255, 255])
        );
        let pipelines = renderer.pipelines.clone();
        let quads = pipelines.quads_pipeline_state.state();
        assert!(pipelines.opaque_quads_pipeline_state.state.get().is_some());
        assert!(pipelines.clear_pipeline_state.state.get().is_none());
        assert!(pipelines.underlines_pipeline_state.state.get().is_none());
        assert!(pipelines.native_views_pipeline_state.state.get().is_none());
        let mut second =
            MetalRenderer::new_internal(renderer.device.clone(), None, true, Default::default())?;
        let mut line = Scene::default();
        line.insert_primitive(gpui::Underline {
            order: 0,
            wave_thickness: gpui::ScaledPixels(2.),
            bounds: solid(0., 4., 16., 2., gpui::blue()).bounds,
            content_mask: solid(0., 0., 16., 16., gpui::blue()).content_mask,
            color: gpui::blue(),
            thickness: gpui::ScaledPixels(2.),
            wavy: Default::default(),
        });
        line.finish();
        let frame = second.render_scene_to_image(&line, extent)?;
        assert!(frame.pixels().iter().any(|pixel| pixel[0] > 0));
        assert!(pipelines.underlines_pipeline_state.state.get().is_some());
        assert!(ptr::eq(
            quads,
            second.pipelines.quads_pipeline_state.state()
        ));
        assert!(pipelines.native_views_pipeline_state.state.get().is_none());
        Ok(())
    }

    #[test]
    fn renderers_on_one_device_share_pipelines_until_the_last_renderer_drops() -> Result<()> {
        let first = MetalRenderer::new_headless(Default::default())?;
        let pipelines = Rc::downgrade(&first.pipelines);
        let mut second =
            MetalRenderer::new_internal(first.device.clone(), None, true, Default::default())?;
        assert!(Rc::ptr_eq(&first.pipelines, &second.pipelines));
        assert!(!Rc::ptr_eq(first.sprite_atlas(), second.sprite_atlas()));
        assert!(!ptr::eq(&*first.command_queue, &*second.command_queue));
        drop(first);

        let scene = make_quad_scene(&[(0., 0., 16., 16., gpui::red())]);
        let frame =
            second.render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))?;
        assert!(
            frame
                .pixels()
                .iter()
                .all(|pixel| *pixel == [0, 0, 255, 255])
        );
        drop(second);
        assert!(pipelines.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn path_uploads_reuse_storage_without_carrying_over_tiles() -> Result<()> {
        use gpui::{point, px};

        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let viewport = size(DevicePixels(16), DevicePixels(16));
        let mut path = gpui::PathBuilder::fill();
        let bounds = Bounds::new(point(px(0.), px(0.)), size(px(16.), px(16.)));
        path.add_polygon(
            &[bounds.origin, bounds.top_right(), bounds.bottom_left()],
            true,
        );
        let mut scene = Scene::default();
        scene.insert_primitive(PaintedPath::new(
            path.build()?,
            1.,
            ContentMask { bounds },
            gpui::blue().into(),
        ));
        scene.finish();

        let first = renderer.render_scene_to_image(&scene, viewport)?;
        let capacities = |paths: &PathScratch| {
            (
                paths.paints.capacity(),
                paths.curves.capacity(),
                paths.tiles.capacity(),
            )
        };
        let allocated = capacities(&renderer.path_scratch);
        assert!(allocated.0 > 0 && allocated.1 > 0 && allocated.2 > 0);
        renderer.render_scene_to_image(&Scene::default(), viewport)?;
        let paths = &renderer.path_scratch;
        assert!(paths.paints.is_empty() && paths.curves.is_empty() && paths.tiles.is_empty());
        assert_eq!(capacities(paths), allocated);
        assert_eq!(renderer.render_scene_to_image(&scene, viewport)?, first);
        Ok(())
    }

    #[test]
    fn small_instance_buffers_grow_and_reuse_the_larger_allocation() -> Result<()> {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return Ok(());
        };
        let pool = Context::default();
        let mut writer = InstanceBufferWriter::new(&device, &pool, device.hasUnifiedMemory())?;
        assert_eq!(writer.current.size, 64 * 1024);
        writer.write(&[1_u32])?;
        writer.write(&vec![2_u8; 64 * 1024])?;
        let grown = writer.finish();
        assert_eq!(grown.size, 128 * 1024);
        let buffer = grown.metal_buffer.clone();
        pool.lock().release(grown);
        let next = InstanceBufferWriter::new(&device, &pool, device.hasUnifiedMemory())?;
        assert!(std::ptr::eq(&*next.current.metal_buffer, &*buffer));
        Ok(())
    }

    #[test]
    fn offscreen_passes_do_not_reserve_main_frame_capacity() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(16), DevicePixels(16));
        let scene = make_quad_scene(&[(0., 0., 16., 16., gpui::red())]);
        let target = renderer.new_scene_texture(extent)?;
        renderer.instance_buffer_pool.lock().reset(1024 * 1024);
        renderer.encode_offscreen(&scene, &target)?;
        renderer.render_scene(&scene, extent)?.waitUntilCompleted();
        let pool = renderer.offscreen_instance_pool.as_ref().unwrap().lock();
        assert_eq!(pool.buffers.len(), 1);
        assert_eq!(pool.buffers[0].size, INITIAL_INSTANCE_BUFFER_SIZE);
        drop(pool);
        renderer.render_scene(&scene, extent)?.waitUntilCompleted();
        assert!(renderer.offscreen_instance_pool.is_none());
        Ok(())
    }

    #[test]
    fn offscreen_passes_fill_another_buffer_without_growing_the_pool() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(8), DevicePixels(8));
        let target = renderer.new_scene_texture(extent)?;
        let mut large = Scene::default();
        for _ in 0..(INITIAL_INSTANCE_BUFFER_SIZE * 3 / 4 / mem::size_of::<gpui::Quad>()) {
            large.insert_primitive(solid(0., 0., 8., 8., gpui::red().opacity(0.5)));
        }
        large.finish();
        let small = make_quad_scene(&[(0., 0., 8., 8., gpui::blue())]);
        renderer.encode_offscreen(&large, &target)?;
        renderer.encode_offscreen(&large, &target)?;
        renderer.encode_offscreen(&small, &target)?;
        renderer.render_scene(&small, extent)?.waitUntilCompleted();

        let pool = renderer.offscreen_instance_pool.as_ref().unwrap().lock();
        assert_eq!(pool.buffer_size, INITIAL_INSTANCE_BUFFER_SIZE);
        assert_eq!(pool.buffers.len(), 2);
        Ok(())
    }

    #[test]
    fn instance_buffers_shrink_after_sustained_low_usage() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let viewport = size(DevicePixels(8), DevicePixels(8));
        let quads = |count: usize| {
            let mut scene = Scene::default();
            for _ in 0..count {
                scene.insert_primitive(solid(0., 0., 8., 8., gpui::red().opacity(0.5)));
            }
            scene.finish();
            scene
        };
        let capacity = |renderer: &MetalRenderer| renderer.instance_buffer_pool.lock().buffer_size;

        let count = 1024 * 1024 / mem::size_of::<gpui::Quad>();
        renderer.render_scene_to_image(&quads(count), viewport)?;
        assert_eq!(capacity(&renderer), 1024 * 1024);

        // One larger frame starts the count again.
        for low_frames in [40, 63] {
            renderer.render_scene_to_image(&quads(count / 2), viewport)?;
            for _ in 0..low_frames {
                renderer.render_scene_to_image(&quads(1), viewport)?;
            }
            assert_eq!(capacity(&renderer), 1024 * 1024);
        }
        renderer.render_scene_to_image(&quads(1), viewport)?;
        assert_eq!(capacity(&renderer), 64 * 1024);
        Ok(())
    }

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_times_each_rendered_frame_on_the_gpu() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.finish();

        let mut renderer = MetalHeadlessRenderer::new()?;
        for _ in 0..3 {
            renderer.render_scene(&scene, size(DevicePixels(32), DevicePixels(32)))?;
        }
        renderer.render_scene_to_image(&scene, size(DevicePixels(32), DevicePixels(32)))?;

        assert_eq!(renderer.take_gpu_stats()?.frame_times.len(), 3);
        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[test]
    fn an_unreadable_surface_leaves_the_rest_of_the_frame() -> Result<()> {
        let mut image_buffer = ptr::null_mut();
        // SAFETY: The output pointer is writable and there are no attributes.
        let status = unsafe {
            CVPixelBufferCreate(
                None,
                16,
                16,
                kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                None,
                ptr::NonNull::from(&mut image_buffer),
            )
        };
        assert_eq!(status, kCVReturnSuccess);
        let image_buffer = ptr::NonNull::new(image_buffer).context("creating pixel buffer")?;
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.), ScaledPixels(16.)),
        };
        let content_mask = ContentMask { bounds };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask,
            background: gpui::white().into(),
            ..Default::default()
        });
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask,
            // SAFETY: The successful create call transfers ownership of the buffer.
            image_buffer: unsafe { CFRetained::from_raw(image_buffer) },
        });
        scene.finish();
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))?;
        assert!(image.pixels().iter().all(|pixel| *pixel == [255; 4]));
        Ok(())
    }

    #[test]
    fn render_to_image_rejects_zero_sized_layer() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        for (width, height) in [(0, 0), (0, 64), (64, 0)] {
            renderer.update_drawable_size(size(DevicePixels(width), DevicePixels(height)));
            assert!(renderer.render_to_image(&Scene::default()).is_err());
        }
        Ok(())
    }

    fn surface_pixel_buffer() -> CFRetained<CVPixelBuffer> {
        // SAFETY: Both keys are immutable CoreVideo constants available on our deployment targets.
        let keys = unsafe {
            [
                kCVPixelBufferIOSurfacePropertiesKey,
                kCVPixelBufferMetalCompatibilityKey,
            ]
        };
        let attributes = CFDictionary::<_, CFType>::from_slices(
            &keys,
            &[
                &CFDictionary::<CFType, CFType>::empty(),
                CFBoolean::new(true),
            ],
        );
        let mut image_buffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            },
            kCVReturnSuccess
        );
        let image_buffer = ptr::NonNull::new(image_buffer).unwrap();
        let image_buffer = unsafe { CFRetained::from_raw(image_buffer) };
        unsafe {
            assert_eq!(
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
            for plane in 0..2 {
                let bytes = CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>();
                let length = CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                    * CVPixelBufferGetHeightOfPlane(&image_buffer, plane);
                slice::from_raw_parts_mut(bytes, length).fill(128);
            }
            assert_eq!(
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
        }
        image_buffer
    }

    #[test]
    fn render_core_video_surface() {
        let image_buffer = surface_pixel_buffer();

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.0), ScaledPixels(16.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            image_buffer: image_buffer.clone(),
        });
        drop(image_buffer);
        scene.finish();

        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))
            .unwrap();
        for [blue, green, red, alpha] in image.pixels() {
            assert!(red.abs_diff(128) <= 2);
            assert!(green.abs_diff(128) <= 2);
            assert!(blue.abs_diff(128) <= 2);
            assert_eq!(*alpha, 255);
        }

        let descriptor = MTLTextureDescriptor::new();
        unsafe {
            descriptor.setWidth(16);
            descriptor.setHeight(16);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
        descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap();
        let command_buffer = renderer
            .render_frame(
                &scene,
                &target_texture,
                size(DevicePixels(16), DevicePixels(16)),
            )
            .unwrap();
        if !uses_shared_storage {
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }
        drop(scene);
        let opaque = renderer.opaque;
        drop(renderer);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        assert_eq!(
            command_buffer.status(),
            MTLCommandBufferStatus::Completed,
            "Metal failed to render after dropping the scene and renderer: {:?}",
            command_buffer.error(),
        );
        assert_eq!(
            read_texture_to_image(&target_texture, opaque).unwrap(),
            image
        );
    }

    #[test]
    fn surface_textures_are_released_once_no_frame_shows_them() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let viewport = size(DevicePixels(16), DevicePixels(16));
        let bounds = Bounds::new(Point::default(), viewport.map(|v| ScaledPixels(v.0 as f32)));
        let cached = objc2::rc::autoreleasepool(|_| {
            let image_buffer = surface_pixel_buffer();
            let mut texture = ptr::null_mut();
            // SAFETY: The buffer's first plane has this format and size, and the output pointer is writable.
            let status = unsafe {
                CVMetalTextureCache::create_texture_from_image(
                    None,
                    &renderer.core_video_texture_cache,
                    &image_buffer,
                    None,
                    MTLPixelFormat::R8Unorm,
                    16,
                    16,
                    0,
                    ptr::NonNull::from(&mut texture),
                )
            };
            assert_eq!(status, kCVReturnSuccess);
            let texture = ptr::NonNull::new(texture).context("creating surface texture")?;
            // SAFETY: The successful create call transfers ownership of this texture.
            let texture = unsafe { CFRetained::from_raw(texture) };
            let texture = CVMetalTextureGetTexture(&texture).context("no Metal texture")?;

            let mut scene = Scene::default();
            scene.insert_primitive(PaintSurface {
                order: 0,
                bounds,
                content_mask: ContentMask { bounds },
                image_buffer,
            });
            scene.finish();
            renderer.render_scene_to_image(&scene, viewport)?;
            anyhow::Ok(objc2::rc::Weak::from_retained(&texture))
        })?;

        renderer.render_scene_to_image(&Scene::default(), viewport)?;
        assert!(cached.load().is_none());
        Ok(())
    }

    #[test]
    fn an_unsupported_surface_leaves_the_rest_of_the_frame() -> Result<()> {
        let mut image_buffer = ptr::null_mut();
        // SAFETY: The output pointer is writable and there are no attributes.
        let status = unsafe {
            CVPixelBufferCreate(
                None,
                16,
                16,
                objc2_core_video::kCVPixelFormatType_32BGRA,
                None,
                ptr::NonNull::from(&mut image_buffer),
            )
        };
        assert_eq!(status, kCVReturnSuccess);
        let image_buffer = ptr::NonNull::new(image_buffer).context("creating pixel buffer")?;
        let quad = solid(0., 0., 16., 16., gpui::white());
        let mut scene = Scene::default();
        scene.insert_primitive(quad);
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: quad.bounds,
            content_mask: quad.content_mask,
            // SAFETY: The successful create call transfers ownership of the buffer.
            image_buffer: unsafe { CFRetained::from_raw(image_buffer) },
        });
        scene.finish();

        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))?;
        assert!(image.pixels().iter().all(|pixel| *pixel == [255; 4]));
        Ok(())
    }

    #[test]
    fn surfaces_convert_colors_with_their_own_matrix() -> Result<()> {
        // SAFETY: These are immutable Core Video constants available on our deployment targets.
        let (keys, matrix_key, bt_709) = unsafe {
            (
                [
                    kCVPixelBufferIOSurfacePropertiesKey,
                    kCVPixelBufferMetalCompatibilityKey,
                ],
                objc2_core_video::kCVImageBufferYCbCrMatrixKey,
                objc2_core_video::kCVImageBufferYCbCrMatrix_ITU_R_709_2,
            )
        };
        let attributes = CFDictionary::<_, CFType>::from_slices(
            &keys,
            &[
                &CFDictionary::<CFType, CFType>::empty(),
                CFBoolean::new(true),
            ],
        );
        let viewport = size(DevicePixels(16), DevicePixels(16));
        let bounds = Bounds::new(Point::default(), viewport.map(|v| ScaledPixels(v.0 as f32)));
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        for (matrix, expected) in [(None, [202, 48, 101]), (Some(bt_709), [214, 66, 101])] {
            let mut image_buffer = ptr::null_mut();
            // SAFETY: The output pointer is writable and the attributes are valid.
            let status = unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            };
            assert_eq!(status, kCVReturnSuccess);
            let image_buffer = ptr::NonNull::new(image_buffer).context("creating pixel buffer")?;
            // SAFETY: The successful create call transfers ownership of the buffer. Its planes
            // are written while it is locked, within the size it reports for each.
            let image_buffer = unsafe {
                let image_buffer = CFRetained::from_raw(image_buffer);
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty());
                for (plane, value) in [[100, 100], [128, 200]].iter().enumerate() {
                    let bytes = slice::from_raw_parts_mut(
                        CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>(),
                        CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                            * CVPixelBufferGetHeightOfPlane(&image_buffer, plane),
                    );
                    for pair in bytes.chunks_exact_mut(2) {
                        pair.copy_from_slice(value);
                    }
                }
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty());
                if let Some(matrix) = matrix {
                    image_buffer.set_attachment(
                        matrix_key,
                        matrix,
                        objc2_core_video::CVAttachmentMode::ShouldPropagate,
                    );
                }
                image_buffer
            };
            let mut scene = Scene::default();
            scene.insert_primitive(PaintSurface {
                order: 0,
                bounds,
                content_mask: ContentMask { bounds },
                image_buffer,
            });
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, viewport)?;
            let [blue, green, red, _] = image.pixels()[0];
            for (actual, expected) in [red, green, blue].into_iter().zip(expected) {
                assert!(
                    actual.abs_diff(expected) <= 2,
                    "{red}, {green}, {blue} with {matrix:?}"
                );
            }
        }
        Ok(())
    }

    const BACKDROP_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; };
vertex Out backdrop_test_vertex(uint id [[vertex_id]]) {
    float2 corner = float2((id == 1 || id == 4 || id == 5) ? 1. : 0., (id == 2 || id == 3 || id == 5) ? 1. : 0.);
    return {float4(corner.x * 2. - 1., 1. - corner.y * 2., 0., 1.)};
}
fragment float4 backdrop_test_fragment(Out in [[stage_in]], constant float4 &area [[buffer(6)]],
        texture2d<float> below [[texture(0)]], sampler s [[sampler(0)]]) {
    return below.sample(s, (in.position.xy - area.xy) / area.zw);
}
fragment float4 backdrop_test_invert(Out in [[stage_in]], constant float4 &area [[buffer(6)]],
        texture2d<float> below [[texture(0)]], sampler s [[sampler(0)]]) {
    return float4(1. - below.sample(s, (in.position.xy - area.xy) / area.zw).rgb, 1.);
}
"#;

    fn solid(x: f32, y: f32, w: f32, h: f32, color: gpui::Hsla) -> gpui::Quad {
        let bounds = Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(w), ScaledPixels(h)),
        };
        gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            ..Default::default()
        }
    }

    fn insert_backdrop(
        renderer: &mut MetalRenderer,
        scene: &mut Scene,
        area: [f32; 4],
        sigma: f32,
    ) -> Result<()> {
        let blur = BackdropBlur {
            sigma,
            linear: false,
        };
        insert_shaded_backdrop(renderer, scene, area, blur, "backdrop_test_fragment")
    }

    fn insert_shaded_backdrop(
        renderer: &mut MetalRenderer,
        scene: &mut Scene,
        [x, y, w, h]: [f32; 4],
        blur: BackdropBlur,
        fragment: &'static str,
    ) -> Result<()> {
        let bounds = Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(w), ScaledPixels(h)),
        };
        renderer.paint_backdrop(
            scene,
            gpui::CustomPass {
                bounds,
                content_mask: ContentMask { bounds },
                source: BACKDROP_SHADER,
                vertex: "backdrop_test_vertex",
                fragment,
                uniforms: &[0.],
                vertices: &[],
                vertex_count: 6,
            },
            blur,
            None,
        )
    }

    const COPY_SHADER: &str = "#include <metal_stdlib>
        using namespace metal;
        struct Point { float4 position [[position]]; float2 uv; };
        vertex Point copy_vertex(uint i [[vertex_id]]) {
          float2 uv = float2((i << 1) & 2, i & 2);
          return {float4(uv * float2(2, -2) + float2(-1, 1), 0, 1), uv};
        }
        fragment float4 copy_fragment(Point in [[stage_in]],
                                      texture2d<float> source [[texture(0)]],
                                      sampler smooth [[sampler(0)]]) {
          return source.sample(smooth, in.uv);
        }";

    #[test]
    fn offscreen_scenes_share_the_command_buffer_of_the_next_frame() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(32), DevicePixels(32));
        for (color, expected) in [(gpui::red(), [255, 0, 0]), (gpui::blue(), [0, 0, 255])] {
            let first = renderer.new_scene_texture(extent)?;
            let mut scene = Scene::default();
            scene.insert_primitive(solid(0., 0., 32., 32., color));
            scene.finish();
            renderer.encode_offscreen(&scene, &first)?;
            let command_buffer = renderer.offscreen.clone().context("no offscreen passes")?;
            let other = renderer.new_scene_texture(extent)?;
            let green = make_quad_scene(&[(0., 0., 32., 32., gpui::green())]);
            for _ in 0..16 {
                renderer.encode_offscreen(&green, &other)?;
            }
            let second = renderer.blur(&first, 2.)?;
            assert!(ptr::eq(
                &*command_buffer,
                &**renderer.offscreen.as_ref().context("no offscreen passes")?
            ));
            let mut frame = Scene::default();
            let bounds = Bounds::new(Default::default(), extent.map(|v| ScaledPixels(v.0 as f32)));
            let pass = gpui::CustomPass {
                source: COPY_SHADER,
                vertex: "copy_vertex",
                fragment: "copy_fragment",
                bounds,
                content_mask: ContentMask { bounds },
                uniforms: &[0.; 4],
                vertices: &[],
                vertex_count: 3,
            };
            renderer.paint_custom(&mut frame, pass, Some(&*second))?;
            let other_library = gpui::CustomPass {
                source: BACKDROP_SHADER,
                ..pass
            };
            assert!(
                renderer
                    .paint_custom(&mut frame, other_library, Some(&*second))
                    .is_err()
            );
            frame.finish();
            let image = renderer.render_scene_to_image(&frame, extent)?;
            assert!(renderer.offscreen.is_none());
            assert_eq!(
                command_buffer.status(),
                objc2_metal::MTLCommandBufferStatus::Completed
            );
            let pool = renderer.offscreen_instance_pool.as_ref().unwrap().lock();
            assert_eq!(pool.buffers.len(), 1);
            assert_eq!(pool.buffers[0].size, INITIAL_INSTANCE_BUFFER_SIZE);
            let center = (16 * 32 + 16) * 4;
            let pixel = &image.as_bytes()[center..center + 3];
            assert_eq!([pixel[2], pixel[1], pixel[0]], expected);
        }
        Ok(())
    }

    #[test]
    fn blur_targets_of_changing_sizes_are_dropped_without_a_backdrop() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let frame = size(DevicePixels(8), DevicePixels(8));
        for step in 0..20 {
            let source =
                renderer.new_scene_texture(size(DevicePixels(16 + step), DevicePixels(16)))?;
            renderer.encode_offscreen(&Scene::default(), &source)?;
            let blurred = renderer.blur(&source, if step < 10 { 2. } else { 9. })?;
            assert_eq!(ptr::eq(&*blurred, &*source), step < 10);
            renderer.render_scene(&Scene::default(), frame)?;
            assert!(renderer.custom.blur_targets.len() <= 3);
        }
        Ok(())
    }

    #[test]
    fn moving_content_does_not_flicker_below_a_backdrop_blur() -> Result<()> {
        const LENGTH: usize = 400;
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        // White bands on black below a backdrop with `length` pixels along `down` or
        // across, read back through its middle.
        let mut profile = |bands: &[[f32; 2]], down: bool, length: f32, sigma: f32| {
            let turned =
                |x: f32, y: f32, w: f32, h: f32| if down { [y, x, h, w] } else { [x, y, w, h] };
            let mut scene = Scene::default();
            scene.insert_primitive(solid(0., 0., 400., 400., gpui::black()));
            for [start, thickness] in bands {
                let [x, y, w, h] = turned(*start, 0., *thickness, 400.);
                scene.insert_primitive(solid(x, y, w, h, gpui::white()));
            }
            let start = LENGTH as f32 / 2. - f32::floor(length / 2.);
            let bounds = turned(start, 180., length, 40.);
            insert_backdrop(&mut renderer, &mut scene, bounds, sigma)?;
            scene.finish();
            let extent = size(DevicePixels(LENGTH as i32), DevicePixels(LENGTH as i32));
            let image = renderer.render_scene_to_image(&scene, extent)?;
            let step = if down { LENGTH } else { 1 };
            let first = if down { 200 } else { 200 * LENGTH };
            let green = |i: usize| image.as_bytes()[(first + i * step) * 4 + 1] as f32 / 255.;
            anyhow::Ok((0..LENGTH).map(green).collect::<Vec<_>>())
        };
        for (sigma, length) in [
            (6., 201.),
            (9., 200.),
            (9., 201.),
            (18., 200.),
            (18., 201.),
            (18., 206.),
            (33., 165.),
        ] {
            for down in [false, true] {
                let case = format!("sigma {sigma}, length {length}, down {down}");
                for x in 190..206 {
                    let x = x as f32;
                    let line: f32 = profile(&[[x, 1.]], down, length, sigma)?.iter().sum();
                    assert!(
                        (line - 1.).abs() < 0.2,
                        "{case}: a line at {x} is {line} thick"
                    );
                    let half = profile(&[[x, 400. - x]], down, length, sigma)?;
                    let edge = 400. - half.iter().sum::<f32>();
                    assert!(
                        (edge - x).abs() < 0.2,
                        "{case}: an edge at {x} is at {edge}"
                    );
                }
                let period = f32::floor(sigma / 2.);
                let mut range = [[1f32, 0.]; 21];
                for shift in 0..period as usize {
                    let bands: Vec<_> = (0..=(400. / period) as usize)
                        .map(|i| [i as f32 * period + shift as f32, f32::floor(period / 2.)])
                        .collect();
                    let stripes = profile(&bands, down, length, sigma)?;
                    for ([low, high], level) in range.iter_mut().zip(&stripes[190..]) {
                        *low = low.min(*level);
                        *high = high.max(*level);
                    }
                }
                for [low, high] in range {
                    assert!(
                        high - low < 0.02,
                        "{case}: stripes flicker from {low} to {high}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_linear_backdrop_blur_converts_what_it_reads() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        for (sigma, length) in [(2., 60.), (9., 61.), (18., 62.)] {
            for (linear, expected) in [(false, 128u8), (true, 55)] {
                let mut scene = Scene::default();
                let gray = gpui::rgb(0x808080).into();
                scene.insert_primitive(solid(0., 0., 64., 64., gray));
                let blur = BackdropBlur { sigma, linear };
                let bounds = [0., 0., length, length];
                let fragment = "backdrop_test_fragment";
                insert_shaded_backdrop(&mut renderer, &mut scene, bounds, blur, fragment)?;
                scene.finish();
                let image = renderer
                    .render_scene_to_image(&scene, size(DevicePixels(64), DevicePixels(64)))?;
                let level = image.as_bytes()[(32 * 64 + 32) * 4];
                assert!(
                    level.abs_diff(expected) <= 1,
                    "sigma {sigma}, linear {linear}: {level}, expected {expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn backdrop_blurs_only_what_is_below_it() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        for sigma in [2., 6., 12., 40.] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid(0., 0., 200., 200., gpui::red()));
            scene.insert_primitive(solid(200., 0., 200., 200., gpui::blue()));
            insert_backdrop(&mut renderer, &mut scene, [100., 50., 200., 100.], sigma)?;
            scene.insert_primitive(solid(180., 80., 100., 90., gpui::green()));
            scene.finish();
            let image = renderer
                .render_scene_to_image(&scene, size(DevicePixels(400), DevicePixels(200)))?;
            let bytes = image.as_bytes();
            let at = |x: usize, y: usize| {
                let i = (y * 400 + x) * 4;
                [bytes[i + 2], bytes[i + 1], bytes[i]]
            };
            assert_eq!(at(20, 100), [255, 0, 0], "outside the backdrop");
            assert_eq!(at(20, 20), [255, 0, 0]);
            assert!(at(230, 100)[1] > 120, "painted above the backdrop");
            for x in (102..298).step_by(7) {
                let [red, green, blue] = at(x, 60);
                assert_eq!(green, 0, "a quad above the backdrop leaked into it at {x}");
                let distance = (x as f32 + 0.5 - 200.) / sigma;
                let expected = 255. * 0.5 * (1. + erf(distance / std::f32::consts::SQRT_2));
                assert!(
                    (blue as f32 - expected).abs() <= 6.,
                    "sigma {sigma} at {x}: {blue}, expected {expected}"
                );
                assert!((red as i32 + blue as i32 - 255).abs() <= 3);
            }
        }
        Ok(())
    }

    #[test]
    fn first_backdrop_samples_a_drawable_acquired_before_it() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        renderer.update_drawable_size(size(DevicePixels(64), DevicePixels(64)));
        let acquired = renderer
            .layer()
            .context("renderer has no layer")?
            .nextDrawable()
            .context("acquiring a drawable")?;
        assert!(acquired.texture().isFramebufferOnly());

        let mut scene = Scene::default();
        scene.insert_primitive(solid(0., 0., 64., 64., gpui::red()));
        insert_backdrop(&mut renderer, &mut scene, [16., 16., 32., 32.], 2.)?;
        scene.finish();
        renderer.draw_with_drawable(&scene, Some(acquired));
        assert!(
            !renderer.custom.blur_targets.is_empty(),
            "the backdrop did not sample the drawable"
        );
        Ok(())
    }

    fn erf(x: f32) -> f32 {
        let t = 1. / (1. + 0.3275911 * x.abs());
        let y = 1.
            - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
                + 0.254_829_6)
                * t
                * (-x * x).exp();
        y.copysign(x)
    }

    #[test]
    fn content_sampled_by_a_backdrop_is_not_culled() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid(0., 0., 300., 300., gpui::red()));
        scene.insert_primitive(solid(110., 110., 60., 60., gpui::blue()));
        insert_backdrop(&mut renderer, &mut scene, [80., 80., 120., 20.], 10.)?;
        scene.insert_primitive(solid(100., 102., 100., 100., gpui::green()));
        scene.finish();
        assert_eq!(scene.quads.len(), 3);
        Ok(())
    }

    #[test]
    fn stacked_backdrops_sample_each_other() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid(0., 0., 200., 200., gpui::blue()));
        insert_backdrop(&mut renderer, &mut scene, [0., 0., 100., 100.], 8.)?;
        scene.insert_primitive(solid(20., 20., 60., 60., gpui::red()));
        insert_backdrop(&mut renderer, &mut scene, [30., 30., 40., 40.], 2.)?;
        insert_backdrop(&mut renderer, &mut scene, [150., 150., 40., 40.], 2.)?;
        scene.finish();
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(200), DevicePixels(200)))?;
        let bytes = image.as_bytes();
        let at = |x: usize, y: usize| {
            let i = (y * 200 + x) * 4;
            [bytes[i + 2], bytes[i + 1], bytes[i]]
        };
        assert_eq!(at(50, 50), [255, 0, 0]);
        assert_eq!(at(170, 170), [0, 0, 255]);
        assert_eq!(at(10, 10), [0, 0, 255]);
        Ok(())
    }

    #[test]
    fn a_backdrop_directly_above_another_samples_it() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid(0., 0., 200., 200., gpui::red()));
        let blur = BackdropBlur {
            sigma: 2.,
            linear: false,
        };
        for area in [
            [0., 0., 120., 120.],
            [40., 40., 40., 40.],
            [160., 160., 40., 40.],
        ] {
            insert_shaded_backdrop(
                &mut renderer,
                &mut scene,
                area,
                blur,
                "backdrop_test_invert",
            )?;
        }
        scene.insert_primitive(solid(50., 50., 10., 10., gpui::green()));
        scene.finish();

        let groups = custom::groups(&scene.customs).map(<[_]>::len);
        assert_eq!(groups.collect::<Vec<_>>(), [1, 2]);

        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(200), DevicePixels(200)))?;
        let bytes = image.as_bytes();
        let at = |x: usize, y: usize| {
            let i = (y * 200 + x) * 4;
            [bytes[i + 2], bytes[i + 1], bytes[i]]
        };
        assert_eq!(at(20, 20), [0, 255, 255]);
        assert_eq!(at(70, 70), [255, 0, 0]);
        assert_eq!(at(180, 180), [0, 255, 255]);
        assert_eq!(at(140, 140), [255, 0, 0]);
        assert_eq!(at(55, 55), [0, 128, 0]);
        assert_eq!(at(61, 55), [255, 0, 0]);
        Ok(())
    }

    fn make_quad_scene(quads: &[(f32, f32, f32, f32, gpui::Hsla)]) -> Scene {
        let mut scene = Scene::default();
        for &(x, y, w, h, color) in quads {
            let bounds = Bounds {
                origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(w), ScaledPixels(h)),
            };
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask: ContentMask {
                    bounds: Bounds {
                        origin: gpui::point(ScaledPixels(0.), ScaledPixels(0.)),
                        size: size(ScaledPixels(4096.), ScaledPixels(4096.)),
                    },
                },
                background: color.into(),
                ..Default::default()
            });
        }
        scene.finish();
        scene
    }

    fn make_shared_test_target(
        renderer: &MetalRenderer,
        viewport: Size<DevicePixels>,
    ) -> Retained<ProtocolObject<dyn MTLTexture>> {
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: Test dimensions are positive 2D extents.
        unsafe {
            descriptor.setWidth(viewport.width.0 as usize);
            descriptor.setHeight(viewport.height.0 as usize);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(if test_target_uses_shared_storage(renderer) {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap()
    }

    fn test_target_uses_shared_storage(renderer: &MetalRenderer) -> bool {
        cfg!(target_os = "ios") || renderer.is_apple_gpu
    }

    fn read_test_target(
        renderer: &MetalRenderer,
        texture: &ProtocolObject<dyn MTLTexture>,
        opaque: bool,
    ) -> BgraImage {
        if !test_target_uses_shared_storage(renderer) {
            let command_buffer = renderer.command_queue.commandBuffer().unwrap();
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(texture));
            blit.endEncoding();
            command_buffer.commit();
            command_buffer.waitUntilCompleted();
        }
        read_texture_to_image(texture, opaque).unwrap()
    }

    fn picture(width: i32, height: i32, seed: usize) -> (Size<DevicePixels>, Vec<u8>) {
        let pixels = (0..width as usize * height as usize)
            .flat_map(|ix| {
                let color = ix.wrapping_mul(2_654_435_761).wrapping_add(seed * 977) >> 7;
                [color as u8, (color >> 8) as u8, (color >> 16) as u8, 255]
            })
            .collect();
        (size(DevicePixels(width), DevicePixels(height)), pixels)
    }

    fn picture_key(image_id: usize) -> gpui::AtlasKey {
        gpui::AtlasKey::Image(gpui::RenderImageParams {
            image_id: gpui::ImageId(image_id),
            frame_index: 0,
        })
    }

    fn insert_picture(
        renderer: &MetalRenderer,
        image_id: usize,
        (extent, pixels): &(Size<DevicePixels>, Vec<u8>),
    ) -> gpui::AtlasTile {
        renderer
            .sprite_atlas
            .get_or_insert_with(picture_key(image_id), &mut || {
                Ok(Some((*extent, pixels.into())))
            })
            .unwrap()
            .unwrap()
    }

    fn picture_scene(tile: gpui::AtlasTile, width: f32, height: f32) -> Scene {
        let bounds = Bounds::new(
            Point::default(),
            size(ScaledPixels(width), ScaledPixels(height)),
        );
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::PolychromeSprite {
            order: Default::default(),
            corner_curve: Default::default(),
            pad: 0,
            tile,
            grayscale: Default::default(),
            opacity: 1.,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Default::default(),
        });
        scene.finish();
        scene
    }

    #[test]
    fn a_picture_is_not_overwritten_while_a_frame_shows_it() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(640), DevicePixels(360));
        let target = make_shared_test_target(&renderer, extent);
        let texture = |renderer: &MetalRenderer, tile: gpui::AtlasTile| {
            renderer
                .sprite_atlas
                .metal_texture(tile.texture_id)
                .unwrap()
        };
        let pictures = [1, 2, 3].map(|seed| picture(640, 360, seed));

        let first = insert_picture(&renderer, 1, &pictures[0]);
        let first_texture = texture(&renderer, first);
        let first_scene = picture_scene(first, 640., 360.);
        let expected = renderer.render_scene_to_image(&first_scene, extent)?;

        // The GPU is held up before this frame, which was already committed to it.
        let event = renderer.device.newSharedEvent().unwrap();
        let hold_up = renderer.command_queue.commandBuffer().unwrap();
        hold_up.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
        hold_up.commit();
        let frame = renderer.render_frame(&first_scene, &target, extent)?;
        frame.commit();
        renderer.sprite_atlas.remove(&picture_key(1));
        let second = insert_picture(&renderer, 2, &pictures[1]);
        let second_texture = texture(&renderer, second);
        std::thread::sleep(std::time::Duration::from_millis(50));
        let status_after_insert = frame.status();
        event.setSignaledValue(1);
        frame.waitUntilCompleted();
        assert_ne!(status_after_insert, MTLCommandBufferStatus::Completed);
        assert!(read_test_target(&renderer, &target, true) == expected);
        assert!(!std::ptr::eq(&*second_texture, &*first_texture));

        let second_scene = picture_scene(second, 640., 360.);
        let shown = renderer.render_scene_to_image(&second_scene, extent)?;
        assert!(shown != expected);
        renderer.sprite_atlas.remove(&picture_key(2));
        let third = insert_picture(&renderer, 3, &pictures[2]);
        let third_texture = texture(&renderer, third);
        if test_target_uses_shared_storage(&renderer) {
            assert!(
                std::ptr::eq(&*third_texture, &*first_texture)
                    || std::ptr::eq(&*third_texture, &*second_texture)
            );
        }
        let third_scene = picture_scene(third, 640., 360.);
        let shown = renderer.render_scene_to_image(&third_scene, extent)?;
        assert!(shown != expected);
        Ok(())
    }

    #[test]
    fn a_custom_pass_keeps_its_picture_after_the_image_is_removed() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(640), DevicePixels(360));
        let pictures = [picture(640, 360, 1), picture(640, 360, 2)];
        let mut images = Vec::new();
        for replaced in [false, true] {
            let tile = insert_picture(&renderer, 1, &pictures[0]);
            let bounds = Bounds::new(Default::default(), extent.map(|v| ScaledPixels(v.0 as f32)));
            let pass = gpui::CustomPass {
                source: COPY_SHADER,
                vertex: "copy_vertex",
                fragment: "copy_fragment",
                bounds,
                content_mask: ContentMask { bounds },
                uniforms: &[0.; 4],
                vertices: &[],
                vertex_count: 3,
            };
            let mut scene = Scene::default();
            renderer.paint_tiles(&mut scene, pass, [&tile, &tile])?;
            scene.finish();
            if replaced {
                renderer.sprite_atlas.remove(&picture_key(1));
                insert_picture(&renderer, 2, &pictures[1]);
            }
            images.push(renderer.render_scene_to_image(&scene, extent)?);
        }
        assert!(images[0] == images[1]);
        let other = insert_picture(&renderer, 2, &pictures[1]);
        let shown = renderer.render_scene_to_image(&picture_scene(other, 640., 360.), extent)?;
        assert!(images[0] != shown);
        Ok(())
    }

    #[test]
    fn pictures_look_the_same_in_any_texture_layout() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let atlases = [
            Rc::new(MetalAtlas::new(renderer.device.clone(), false)),
            renderer.sprite_atlas.clone(),
        ];
        let pictures = [(513, 3), (517, 41), (641, 359), (1023, 767), (3, 601)];
        for (ix, (width, height)) in pictures.into_iter().enumerate() {
            for (shown_width, shown_height) in [(width, height), (201, 113), (1100, 800)] {
                let extent = size(DevicePixels(1100), DevicePixels(800));
                let images = atlases.clone().map(|atlas| {
                    renderer.sprite_atlas = atlas;
                    // The second picture may take over the texture of the first one.
                    insert_picture(&renderer, 0, &picture(width, height, ix + 100));
                    renderer.sprite_atlas.remove(&picture_key(0));
                    let tile = insert_picture(&renderer, 1, &picture(width, height, ix));
                    let scene = picture_scene(tile, shown_width as f32, shown_height as f32);
                    let image = renderer.render_scene_to_image(&scene, extent).unwrap();
                    renderer.sprite_atlas.remove(&picture_key(1));
                    image
                });
                assert!(images[0] == images[1], "{width} x {height}, {shown_width}");
            }
        }
        Ok(())
    }

    #[test]
    fn partial_redraw_matches_full_redraw_for_moving_quad_opaque() {
        let viewport = size(DevicePixels(128), DevicePixels(128));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let bg = gpui::rgb(0x203040).into();
        let fg = gpui::rgb(0xff4080).into();
        let scene_a = make_quad_scene(&[(0., 0., 128., 128., bg), (10., 10., 22., 22., fg)]);
        let scene_b = make_quad_scene(&[(0., 0., 128., 128., bg), (20., 14., 22., 22., fg)]);

        let cb = renderer
            .render_frame_damaged(&scene_a, &target, viewport, None)
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let damage = Bounds {
            origin: gpui::point(DevicePixels(8), DevicePixels(8)),
            size: size(DevicePixels(36), DevicePixels(30)),
        };
        let cb = renderer
            .render_frame_damaged(&scene_b, &target, viewport, Some(damage))
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let partial = read_test_target(&renderer, &target, true);
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[test]
    fn partial_redraw_matches_full_redraw_transparent_disappear() {
        let viewport = size(DevicePixels(128), DevicePixels(128));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        renderer.update_transparency(true);
        let target = make_shared_test_target(&renderer, viewport);
        let fg = gpui::rgb(0x00ccff).into();
        let scene_a = make_quad_scene(&[(32., 32., 24., 24., fg), (90., 90., 16., 16., fg)]);
        let scene_b = make_quad_scene(&[(90., 90., 16., 16., fg)]);

        let cb = renderer
            .render_frame_damaged(&scene_a, &target, viewport, None)
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let damage = Bounds {
            origin: gpui::point(DevicePixels(30), DevicePixels(30)),
            size: size(DevicePixels(28), DevicePixels(28)),
        };
        let cb = renderer
            .render_frame_damaged(&scene_b, &target, viewport, Some(damage))
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let partial = read_test_target(&renderer, &target, false);
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[test]
    fn drawable_damage_tracks_older_drawables_and_resets_on_resize() {
        let viewport = size(DevicePixels(200), DevicePixels(200));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let d1 = Bounds {
            origin: gpui::point(DevicePixels(10), DevicePixels(10)),
            size: size(DevicePixels(20), DevicePixels(20)),
        };
        let d2 = Bounds {
            origin: gpui::point(DevicePixels(100), DevicePixels(120)),
            size: size(DevicePixels(22), DevicePixels(22)),
        };
        assert_eq!(renderer.take_drawable_damage(1, viewport, Some(d1)), None);
        assert_eq!(renderer.take_drawable_damage(2, viewport, Some(d2)), None);
        assert_eq!(
            renderer.take_drawable_damage(1, viewport, Some(d2)),
            Some(d2)
        );
        let expected_d2 = union_device_bounds(d2, d2);
        assert_eq!(
            renderer.take_drawable_damage(2, viewport, Some(d1)),
            Some(union_device_bounds(d2, d1))
        );
        assert_eq!(expected_d2, d2);
        let resized = size(DevicePixels(240), DevicePixels(200));
        assert_eq!(renderer.take_drawable_damage(1, resized, Some(d1)), None);
    }

    #[test]
    fn invalidate_drawable_damage_forces_full_redraw_on_all_drawables() {
        let viewport = size(DevicePixels(200), DevicePixels(200));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let d1 = Bounds {
            origin: gpui::point(DevicePixels(10), DevicePixels(10)),
            size: size(DevicePixels(20), DevicePixels(20)),
        };
        assert_eq!(renderer.take_drawable_damage(1, viewport, Some(d1)), None);
        assert_eq!(renderer.take_drawable_damage(2, viewport, Some(d1)), None);
        assert_eq!(
            renderer.take_drawable_damage(1, viewport, Some(d1)),
            Some(d1)
        );
        renderer.invalidate_drawable_damage();
        assert_eq!(renderer.take_drawable_damage(1, viewport, Some(d1)), None);
        assert_eq!(renderer.take_drawable_damage(2, viewport, Some(d1)), None);
    }

    #[test]
    fn one_visible_run_uploads_from_the_scene_without_offsets() {
        let source = [0, 1, 2, 3, 4, 5];
        let mut compacted = gpui::CompactedInstances::default();
        let rect = DamageRect::from_device_bounds(Bounds::new(
            gpui::point(DevicePixels(0), DevicePixels(0)),
            size(DevicePixels(8), DevicePixels(8)),
        ));
        compacted.prepare(&source, &[rect], |&i, _| (2..5).contains(&i));
        let items = compacted.items_or(&source);
        assert!(std::ptr::eq(items, &source[2..5]));
        assert_eq!(compacted.capacities(), (0, 0));
        assert_eq!(compacted.compact_range(2..5), 0..3);
    }

    #[test]
    fn partial_uploads_preserve_every_batch_boundary() {
        let source = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut compacted = gpui::CompactedInstances::default();
        let rect = DamageRect::from_device_bounds(Bounds::new(
            gpui::point(DevicePixels(0), DevicePixels(0)),
            size(DevicePixels(8), DevicePixels(8)),
        ));
        for len in 0..=source.len() {
            let source = &source[..len];
            for mask in 0..(1_u32 << len) {
                let visible = |&i: &u32| mask & (1_u32 << i) != 0;
                compacted.prepare(source, &[rect], |item, _| visible(item));
                let expected = |end: usize| source[..end].iter().copied().filter(visible).count();
                assert_eq!(compacted.items_or(source).len(), expected(len));
                for start in 0..=len {
                    for end in start..=len {
                        assert_eq!(
                            compacted.compact_range(start..end),
                            expected(start)..expected(end)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn partial_instance_scratch_shrinks_after_sustained_full_redraws() -> Result<()> {
        let viewport = size(DevicePixels(256), DevicePixels(256));
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let mut scene = Scene::default();
        let mask = gpui::ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(0.), ScaledPixels(0.)),
                size: size(ScaledPixels(256.), ScaledPixels(256.)),
            },
        };
        for i in 0..2048 {
            let x = if i % 2 == 0 { 2. } else { 200. };
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(ScaledPixels(x), ScaledPixels((i % 64) as f32 * 4.)),
                    size: size(ScaledPixels(8.), ScaledPixels(4.)),
                },
                content_mask: mask,
                background: gpui::blue().into(),
                ..Default::default()
            });
        }
        scene.finish();
        let left = Some(Bounds::new(
            gpui::point(DevicePixels(0), DevicePixels(0)),
            size(DevicePixels(32), DevicePixels(256)),
        ));
        renderer.render_scene_damaged(&scene, viewport, None)?;
        renderer.render_scene_damaged(&scene, viewport, left)?;
        let peak = renderer.partial_instance_scratch.quads.capacities();
        assert!(peak.0 >= 1024 && peak.1 > 0);
        for _ in 1..gpui::SHRINK_FRAMES {
            renderer.render_scene_damaged(&scene, viewport, None)?;
        }
        assert_eq!(renderer.partial_instance_scratch.quads.capacities(), peak);
        renderer.render_scene_damaged(&scene, viewport, None)?;
        assert_eq!(renderer.partial_instance_scratch.quads.capacities(), (0, 0));
        Ok(())
    }

    #[test]
    fn partial_redraw_matches_full_redraw_with_mixed_culled_batches() {
        let viewport = size(DevicePixels(256), DevicePixels(256));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let full_mask = gpui::ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                size: size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
            },
        };
        use gpui::{AtlasKey, PlatformAtlas};
        let dimensions = size(DevicePixels(513), DevicePixels(8));
        let tile = |key, channels: usize, value| {
            renderer
                .sprite_atlas()
                .get_or_insert_with(key, &mut || {
                    Ok(Some((
                        dimensions,
                        std::borrow::Cow::Owned(vec![value; 513 * 8 * channels]),
                    )))
                })
                .unwrap()
                .unwrap()
        };
        let mono = [0, 1].map(|i| {
            tile(
                AtlasKey::Svg(gpui::RenderSvgParams {
                    path: format!("mask-{i}").into(),
                    size: dimensions,
                }),
                1,
                if i == 0 { 128 } else { 255 },
            )
        });
        let poly = [0, 1].map(|i| {
            tile(
                AtlasKey::Image(gpui::RenderImageParams {
                    image_id: gpui::ImageId(i),
                    frame_index: 0,
                }),
                4,
                if i == 0 { 128 } else { 255 },
            )
        });
        assert_ne!(mono[0].texture_id, mono[1].texture_id);
        assert_ne!(poly[0].texture_id, poly[1].texture_id);
        let make_scene = |spinner_x: f32, spinner_y: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                    size: size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x18222c).into(),
                ..Default::default()
            });
            for i in 0..80 {
                let x = ((i * 29) % 210) as f32;
                let y = ((i * 37) % 210) as f32;
                scene.insert_primitive(gpui::Quad {
                    bounds: Bounds {
                        origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                        size: size(gpui::ScaledPixels(24.), gpui::ScaledPixels(16.)),
                    },
                    content_mask: full_mask,
                    background: gpui::hsla(0.55, 0.4, 0.4, if i % 2 == 0 { 1.0 } else { 0.5 })
                        .into(),
                    ..Default::default()
                });
                if i % 4 == 0 {
                    scene.insert_primitive(gpui::Shadow {
                        blur_radius: gpui::ScaledPixels(6.),
                        bounds: Bounds {
                            origin: gpui::point(
                                gpui::ScaledPixels(x - 6.),
                                gpui::ScaledPixels(y - 6.),
                            ),
                            size: size(gpui::ScaledPixels(36.), gpui::ScaledPixels(28.)),
                        },
                        shape_bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                            size: size(gpui::ScaledPixels(24.), gpui::ScaledPixels(16.)),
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
                        bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y + 12.)),
                            size: size(gpui::ScaledPixels(20.), gpui::ScaledPixels(2.)),
                        },
                        content_mask: full_mask,
                        color: gpui::hsla(0.1, 0.8, 0.6, 0.9),
                        thickness: gpui::ScaledPixels(2.),
                        wavy: Default::default(),
                    });
                }
            }
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(
                        gpui::ScaledPixels(spinner_x),
                        gpui::ScaledPixels(spinner_y),
                    ),
                    size: size(gpui::ScaledPixels(22.), gpui::ScaledPixels(22.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x568fd6).into(),
                ..Default::default()
            });
            for x in [12., spinner_x, 192., 124.] {
                let mut path = gpui::PathBuilder::fill();
                let at = |dx: f32, dy: f32| gpui::point(gpui::px(x + dx), gpui::px(112. + dy));
                path.move_to(at(0., 0.));
                path.line_to(at(10., 0.));
                path.line_to(at(5., 12.));
                path.close();
                scene.insert_primitive(PaintedPath::new(
                    path.build().unwrap(),
                    1.,
                    ContentMask {
                        bounds: Bounds::new(
                            gpui::point(gpui::px(0.), gpui::px(0.)),
                            size(gpui::px(256.), gpui::px(256.)),
                        ),
                    },
                    gpui::blue().into(),
                ));
            }

            let bounds = |x, y, w, h| {
                Bounds::new(
                    gpui::point(ScaledPixels(x), ScaledPixels(y)),
                    size(ScaledPixels(w), ScaledPixels(h)),
                )
            };
            for (index, x) in [16., 112., 122., 196.].into_iter().enumerate() {
                let content_mask = ContentMask {
                    bounds: bounds(x, 116., 7., 16.),
                };
                scene.insert_primitive(gpui::MonochromeSprite {
                    order: Default::default(),
                    animation: Default::default(),
                    tile: mono[index % 2],
                    bounds: bounds(x - 36., 116., 8., 8.),
                    content_mask,
                    color: gpui::green(),
                    transformation: gpui::TransformationMatrix::unit()
                        .translate(gpui::point(ScaledPixels(36.), ScaledPixels(0.))),
                });
                scene.insert_primitive(gpui::PolychromeSprite {
                    order: Default::default(),
                    corner_curve: Default::default(),
                    pad: 0,
                    tile: poly[index % 2],
                    grayscale: Default::default(),
                    opacity: 1.,
                    bounds: bounds(x, 124., 8., 8.),
                    content_mask,
                    corner_radii: Default::default(),
                });
            }
            scene.finish();
            scene
        };
        let scene_a = make_scene(110., 110.);
        let scene_b = make_scene(114., 112.);
        let cb = renderer
            .render_frame_damaged(&scene_a, &target, viewport, None)
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let damage = Bounds {
            origin: gpui::point(DevicePixels(108), DevicePixels(108)),
            size: size(DevicePixels(30), DevicePixels(28)),
        };
        let cb = renderer
            .render_frame_damaged(&scene_b, &target, viewport, Some(damage))
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let partial = read_test_target(&renderer, &target, false);
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);

        let mut backdrop = make_scene(110., 110.);
        insert_backdrop(&mut renderer, &mut backdrop, [10., 10., 60., 60.], 4.).unwrap();
        backdrop.finish();
        assert!(backdrop.customs.iter().any(|custom| custom.reads_target));
        for (scene, rect) in [(&backdrop, damage), (&scene_b, Bounds::default())] {
            let cb = renderer
                .render_frame_damaged(scene, &target, viewport, Some(rect))
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(
                read_test_target(&renderer, &target, false),
                renderer.render_scene_to_image(scene, viewport).unwrap()
            );
        }
    }

    #[test]
    #[ignore]
    fn partial_redraw_spinner_gpu_bench() {
        let viewport = size(DevicePixels(2160), DevicePixels(1600));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let mut base = vec![(0., 0., 2160., 1600., gpui::rgb(0x18222c).into())];
        for i in 0..200 {
            let x = ((i * 97) % 2000) as f32;
            let y = ((i * 53) % 1500) as f32;
            base.push((
                x,
                y,
                120.,
                40.,
                gpui::rgb(0x22303e + (i * 0x0101) as u32).into(),
            ));
        }
        let spinner_damage = Bounds {
            origin: gpui::point(DevicePixels(2098), DevicePixels(18)),
            size: size(DevicePixels(26), DevicePixels(26)),
        };
        let mut full_us = Vec::new();
        let mut partial_us = Vec::new();

        for frame in 0..140 {
            let mut quads = base.clone();
            let dx = (frame % 2) as f32;
            quads.push((2100. + dx, 20., 22., 22., gpui::rgb(0x568fd6).into()));
            let scene = make_quad_scene(&quads);
            let cb = renderer
                .render_frame_damaged(&scene, &target, viewport, None)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                full_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        for frame in 0..140 {
            let mut quads = base.clone();
            let dx = (frame % 2) as f32;
            quads.push((2100. + dx, 20., 22., 22., gpui::rgb(0x568fd6).into()));
            let scene = make_quad_scene(&quads);
            let dmg = if frame == 0 {
                None
            } else {
                Some(spinner_damage)
            };
            let cb = renderer
                .render_frame_damaged(&scene, &target, viewport, dmg)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                partial_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        full_us.sort_by(f64::total_cmp);
        partial_us.sort_by(f64::total_cmp);
        println!(
            "2160x1600 spinner GPU us: full p50={:.1} p95={:.1} | partial p50={:.1} p95={:.1}",
            full_us[60], full_us[114], partial_us[60], partial_us[114]
        );
    }

    #[test]
    #[ignore]
    fn partial_redraw_heavy_chat_gpu_bench() {
        let viewport = size(DevicePixels(2160), DevicePixels(1600));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let full_mask = gpui::ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                size: size(gpui::ScaledPixels(2160.), gpui::ScaledPixels(1600.)),
            },
        };
        let make_heavy_scene = |dx: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                    size: size(gpui::ScaledPixels(2160.), gpui::ScaledPixels(1600.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x18222c).into(),
                ..Default::default()
            });
            for i in 0..1200 {
                let x = ((i * 97) % 1920) as f32;
                let y = ((i * 53) % 1500) as f32;
                scene.insert_primitive(gpui::Quad {
                    bounds: Bounds {
                        origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                        size: size(gpui::ScaledPixels(160.), gpui::ScaledPixels(44.)),
                    },
                    content_mask: full_mask,
                    background: gpui::hsla(
                        0.58,
                        0.32,
                        0.28 + ((i % 7) as f32) * 0.03,
                        if i % 2 == 0 { 1.0 } else { 0.65 },
                    )
                    .into(),
                    ..Default::default()
                });
                if i % 8 == 0 {
                    scene.insert_primitive(gpui::Shadow {
                        blur_radius: gpui::ScaledPixels(8.),
                        bounds: Bounds {
                            origin: gpui::point(
                                gpui::ScaledPixels(x - 8.),
                                gpui::ScaledPixels(y - 8.),
                            ),
                            size: size(gpui::ScaledPixels(176.), gpui::ScaledPixels(60.)),
                        },
                        shape_bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                            size: size(gpui::ScaledPixels(160.), gpui::ScaledPixels(44.)),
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
                if i % 4 == 0 {
                    scene.insert_primitive(gpui::Underline {
                        order: Default::default(),
                        wave_thickness: gpui::ScaledPixels(2.),
                        bounds: Bounds {
                            origin: gpui::point(
                                gpui::ScaledPixels(x + 8.),
                                gpui::ScaledPixels(y + 32.),
                            ),
                            size: size(gpui::ScaledPixels(110.), gpui::ScaledPixels(2.)),
                        },
                        content_mask: full_mask,
                        color: gpui::hsla(0.55, 0.7, 0.6, 0.9),
                        thickness: gpui::ScaledPixels(2.),
                        wavy: Default::default(),
                    });
                }
            }
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(2100. + dx), gpui::ScaledPixels(20.)),
                    size: size(gpui::ScaledPixels(22.), gpui::ScaledPixels(22.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x568fd6).into(),
                ..Default::default()
            });
            scene.finish();
            scene
        };
        let scene_even = make_heavy_scene(0.);
        let scene_odd = make_heavy_scene(1.);
        let spinner_damage = Bounds {
            origin: gpui::point(DevicePixels(2098), DevicePixels(18)),
            size: size(DevicePixels(26), DevicePixels(26)),
        };
        let mut full_us = Vec::new();
        let mut partial_us = Vec::new();
        for frame in 0..140 {
            let scene = if frame % 2 == 0 {
                &scene_even
            } else {
                &scene_odd
            };
            let cb = renderer
                .render_frame_damaged(scene, &target, viewport, None)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                full_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        for frame in 0..140 {
            let scene = if frame % 2 == 0 {
                &scene_even
            } else {
                &scene_odd
            };
            let dmg = if frame == 0 {
                None
            } else {
                Some(spinner_damage)
            };
            let cb = renderer
                .render_frame_damaged(scene, &target, viewport, dmg)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                partial_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        full_us.sort_by(f64::total_cmp);
        partial_us.sort_by(f64::total_cmp);
        println!(
            "2160x1600 heavy chat GPU us (1202 quads, 150 shadows, 300 underlines): full p50={:.1} p95={:.1} | partial p50={:.1} p95={:.1}",
            full_us[60], full_us[114], partial_us[60], partial_us[114]
        );
    }

    #[test]
    #[ignore]
    fn nested_translucent_100_groups_gpu_bench() {
        let viewport = size(DevicePixels(1920), DevicePixels(1080));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let full_mask = gpui::ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                size: size(gpui::ScaledPixels(1920.), gpui::ScaledPixels(1080.)),
            },
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds: full_mask.bounds,
            content_mask: full_mask,
            background: gpui::rgb(0x18222c).into(),
            ..Default::default()
        });
        for i in 0..100 {
            let x = 120. + ((i % 10) as f32) * 140.;
            let y = 100. + ((i / 10) as f32) * 78.;
            scene.push_layer();
            scene.insert_primitive(gpui::Shadow {
                blur_radius: gpui::ScaledPixels(12.),
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(x - 12.), gpui::ScaledPixels(y - 12.)),
                    size: size(gpui::ScaledPixels(224.), gpui::ScaledPixels(164.)),
                },
                shape_bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                    size: size(gpui::ScaledPixels(200.), gpui::ScaledPixels(140.)),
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
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                    size: size(gpui::ScaledPixels(200.), gpui::ScaledPixels(140.)),
                },
                content_mask: full_mask,
                background: gpui::hsla((i as f32) * 0.01, 0.45, 0.45, 0.45).into(),
                ..Default::default()
            });
            scene.insert_primitive(gpui::Underline {
                order: Default::default(),
                wave_thickness: gpui::ScaledPixels(2.),
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(x + 12.), gpui::ScaledPixels(y + 100.)),
                    size: size(gpui::ScaledPixels(140.), gpui::ScaledPixels(2.)),
                },
                content_mask: full_mask,
                color: gpui::hsla(0.55, 0.7, 0.65, 0.8),
                thickness: gpui::ScaledPixels(2.),
                wavy: Default::default(),
            });
            scene.pop_layer();
        }
        // Opaque modal/panel covering ~65% of the viewport (and the nested groups behind it).
        scene.insert_primitive(gpui::Quad {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(80.), gpui::ScaledPixels(60.)),
                size: size(gpui::ScaledPixels(1600.), gpui::ScaledPixels(960.)),
            },
            content_mask: full_mask,
            background: gpui::rgb(0x22303e).into(),
            ..Default::default()
        });
        scene.finish();

        let mut gpu_us = Vec::new();
        for frame in 0..140 {
            let cb = renderer
                .render_frame_damaged(&scene, &target, viewport, None)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                gpu_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        gpu_us.sort_by(f64::total_cmp);
        println!(
            "1920x1080 100-group GPU us: p50={:.1} p95={:.1} | culled={} kept_quads={} kept_shadows={} kept_underlines={}",
            gpu_us[60],
            gpu_us[114],
            scene.culled_primitives(),
            scene.quads.len(),
            scene.shadows.len(),
            scene.underlines.len(),
        );
    }

    fn group_device_size(width: i32, height: i32) -> Size<DevicePixels> {
        size(DevicePixels(width), DevicePixels(height))
    }

    fn group_quad(x: f32, y: f32, width: f32, height: f32, color: gpui::Hsla) -> gpui::Quad {
        let bounds = Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        };
        gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            ..Default::default()
        }
    }

    fn group_viewport(scene: &mut Scene, recording: bool) {
        scene.set_composite_recording(recording);
        scene.set_composite_path(gpui::CompositePath::Optimized);
        scene.set_viewport(Bounds {
            origin: gpui::point(ScaledPixels(0.), ScaledPixels(0.)),
            size: size(ScaledPixels(64.), ScaledPixels(48.)),
        });
    }

    fn overlapping_group_scene(recording: bool) -> Scene {
        let mut scene = Scene::default();
        group_viewport(&mut scene, recording);
        scene.push_layer();
        let clip = ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(8.), ScaledPixels(8.)),
                size: size(ScaledPixels(40.), ScaledPixels(32.)),
            },
        };
        scene.set_open_layer_clip(clip);
        scene.set_open_layer_opacity(0.8);
        let mut first = group_quad(8., 8., 28., 20., gpui::hsla(0., 1., 0.5, 0.5));
        first.content_mask = clip;
        let mut second = group_quad(20., 14., 28., 20., gpui::hsla(0.6, 1., 0.5, 0.5));
        second.content_mask = clip;
        scene.insert_primitive(first);
        scene.insert_primitive(second);
        scene.pop_layer();
        scene.finish();
        scene
    }

    fn recorded_group_scene(clip_x: f32, clip_y: f32, clip_w: f32, clip_h: f32) -> Scene {
        let mut scene = Scene::default();
        group_viewport(&mut scene, true);
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(clip_x), ScaledPixels(clip_y)),
                size: size(ScaledPixels(clip_w), ScaledPixels(clip_h)),
            },
        });
        scene.insert_primitive(group_quad(
            clip_x,
            clip_y,
            clip_w.max(1.),
            clip_h.max(1.),
            gpui::red(),
        ));
        scene.pop_layer();
        scene.finish();
        scene
    }

    fn nested_recorded_group_scene() -> Scene {
        let mut scene = Scene::default();
        group_viewport(&mut scene, true);
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(4.), ScaledPixels(4.)),
                size: size(ScaledPixels(40.), ScaledPixels(30.)),
            },
        });
        scene.insert_primitive(group_quad(4., 4., 40., 30., gpui::red()));
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(10.), ScaledPixels(8.)),
                size: size(ScaledPixels(20.2), ScaledPixels(10.1)),
            },
        });
        scene.insert_primitive(group_quad(10., 8., 20.2, 10.1, gpui::red()));
        scene.pop_layer();
        scene.pop_layer();
        scene.finish();
        scene
    }

    #[test]
    fn metal_group_targets_stay_unused_when_recording_is_off() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(group_quad(0., 0., 32., 24., gpui::red()));
        scene.finish();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        Ok(())
    }

    #[test]
    fn metal_group_targets_follow_visible_bounds() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let scene = recorded_group_scene(8., 8., 20.2, 10.1);
        renderer.render_scene(&scene, group_device_size(64, 48))?;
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

    #[test]
    fn released_drawables_are_freed_and_the_next_frame_is_whole() -> Result<()> {
        use objc2::rc::{Weak, autoreleasepool};
        type Texture = ProtocolObject<dyn MTLTexture>;

        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        let size = group_device_size(64, 48);
        renderer.update_drawable_size(size);
        let layer = renderer.layer().context("missing layer")?.retain();
        let acquire = || layer.nextDrawable().context("missing drawable");
        // Only weak references stay, so the layer decides how long the textures live.
        let textures = autoreleasepool(|_| -> Result<Vec<Weak<Texture>>> {
            let drawables = [acquire()?, acquire()?];
            Ok(drawables
                .iter()
                .map(|drawable| Weak::from_retained(&drawable.texture()))
                .collect())
        })?;
        let alive = || {
            autoreleasepool(|_| {
                let textures = textures.iter();
                textures.filter(|texture| texture.load().is_some()).count()
            })
        };
        assert_eq!(alive(), 2);

        let part = Bounds::new(gpui::point(3.into(), 3.into()), group_device_size(5, 5));
        assert_eq!(renderer.take_drawable_damage(1, size, Some(part)), None);
        assert_eq!(
            renderer.take_drawable_damage(1, size, Some(part)),
            Some(part)
        );
        renderer.release_buffers();
        assert_eq!(alive(), 0);
        assert!(renderer.depth_textures.is_empty());
        assert_eq!(
            renderer.take_drawable_damage(1, size, Some(part)),
            None,
            "a new drawable has to be drawn whole"
        );
        let texture = acquire()?.texture();
        assert_eq!((texture.width(), texture.height()), (64, 48));
        Ok(())
    }

    #[test]
    fn release_buffers_drops_temporary_pools_and_scratch() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let mut scene = Scene::default();
        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(4.), gpui::px(4.)));
        builder.line_to(gpui::point(gpui::px(28.), gpui::px(4.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(20.)));
        builder.close();
        scene.insert_primitive(gpui::PaintedPath::new(
            builder.build()?,
            1.,
            gpui::ContentMask {
                bounds: Bounds::new(
                    gpui::point(gpui::px(0.), gpui::px(0.)),
                    size(gpui::px(64.), gpui::px(64.)),
                ),
            },
            gpui::blue().into(),
        ));
        scene.insert_primitive(gpui::PaintCustom::backdrop_effect(
            Rc::new(gpui::test_effects::channel_rotation(
                [0., 0., 64., 64.],
                [64, 64],
            )),
            gpui::ContentMask {
                bounds: Bounds::new(
                    gpui::point(ScaledPixels(0.), ScaledPixels(0.)),
                    size(ScaledPixels(64.), ScaledPixels(64.)),
                ),
            },
        ));
        scene.finish();

        let target = size(DevicePixels(64), DevicePixels(64));
        let before = renderer.render_scene_to_image(&scene, target)?;
        let group = recorded_group_scene(0., 0., 32., 24.);
        renderer.render_scene_to_image(&group, target)?;
        renderer.group_targets.reclaim(true);
        assert!(renderer.group_targets.pool.free_len() > 0);
        assert!(renderer.effects.pooled().0 > 0);
        assert!(renderer.path_scratch.paints.capacity() > 0);
        assert!(!renderer.depth_textures.is_empty());

        renderer.release_buffers();
        assert!(renderer.depth_textures.is_empty());
        assert_eq!(renderer.path_scratch.paints.capacity(), 0);
        assert_eq!(renderer.path_scratch.curves.capacity(), 0);
        assert_eq!(renderer.path_scratch.tiles.capacity(), 0);
        assert!(renderer.custom.blur_targets.is_empty());
        assert_eq!(renderer.group_targets.pool.free_len(), 0);
        assert_eq!(renderer.effects.pooled(), (0, 0));

        let after = renderer.render_scene_to_image(&scene, target)?;
        assert!(before == after);
        Ok(())
    }

    #[test]
    fn metal_group_targets_reuse_only_after_retirement() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let scene = recorded_group_scene(0., 0., 32., 24.);
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let first = renderer.group_target_frame();
        assert_eq!(first.len(), 1);

        renderer.hold_group_target_retirement();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let held = renderer.group_target_frame();
        assert_eq!(held.len(), 1);
        assert_ne!(held[0].0, first[0].0);

        renderer.retire_group_targets();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let reused = renderer.group_target_frame();
        assert_eq!(reused.len(), 1);
        assert!(reused[0].0 == first[0].0 || reused[0].0 == held[0].0);
        assert_eq!((reused[0].1, reused[0].2), (first[0].1, first[0].2));
        Ok(())
    }

    #[test]
    fn metal_hidden_or_smaller_group_drops_the_full_size_target() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let large = recorded_group_scene(0., 0., 48., 32.);
        renderer.render_scene(&large, group_device_size(64, 48))?;
        let large_frame = renderer.group_target_frame();
        assert_eq!(large_frame.len(), 1);
        let large_bytes = renderer.group_target_scratch_bytes();
        renderer.retire_group_targets();

        let hidden = recorded_group_scene(80., 80., 8., 8.);
        assert!(hidden.composite_groups()[0].hidden);
        renderer.render_scene(&hidden, group_device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        assert_eq!(renderer.group_target_scratch_bytes(), 0);
        renderer.retire_group_targets();

        let smaller = recorded_group_scene(0., 0., 12., 8.);
        renderer.render_scene(&smaller, group_device_size(64, 48))?;
        let small_frame = renderer.group_target_frame();
        assert_eq!(small_frame.len(), 1);
        assert!(small_frame[0].1 < large_frame[0].1);
        assert!(small_frame[0].2 < large_frame[0].2);
        assert!(renderer.group_target_scratch_bytes() < large_bytes);
        Ok(())
    }

    #[test]
    fn metal_nested_group_targets_follow_visible_bounds() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let scene = nested_recorded_group_scene();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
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

    #[test]
    fn metal_group_targets_reuse_after_the_previous_frame_retires() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let scene = recorded_group_scene(0., 0., 32., 24.);
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let first = renderer.group_target_frame();
        assert_eq!(first.len(), 1);
        renderer.retire_group_targets();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let reused = renderer.group_target_frame();
        assert_eq!(reused.len(), 1);
        assert_eq!(reused[0].0, first[0].0);
        assert_eq!((reused[0].1, reused[0].2), (first[0].1, first[0].2));
        Ok(())
    }

    #[test]
    fn metal_group_recording_keeps_overlapping_premultiplied_pixels() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let plain = overlapping_group_scene(false);
        let recorded = overlapping_group_scene(true);
        assert!(plain.composite_groups().is_empty());
        assert_eq!(plain.quads.len(), recorded.quads.len());
        let plain_image = renderer.render_scene_to_image(&plain, group_device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        let recorded_image =
            renderer.render_scene_to_image(&recorded, group_device_size(64, 48))?;
        assert_eq!(plain_image.as_bytes(), recorded_image.as_bytes());
        assert_eq!(renderer.group_target_frame().len(), 1);
        Ok(())
    }

    fn oversized_scene_with_group() -> Scene {
        let mut scene = Scene::default();
        group_viewport(&mut scene, true);
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds::new(Point::default(), size(ScaledPixels(32.), ScaledPixels(24.))),
        });
        let quad = solid(0., 0., 8., 8., gpui::red().opacity(0.5));
        scene.insert_primitive(quad);
        scene.pop_layer();
        scene.finish();
        let count = MAX_INSTANCE_BUFFER_SIZE / mem::size_of::<gpui::Quad>() + 1;
        scene.quads.resize(count, quad);
        scene
    }

    #[test]
    fn failed_frame_with_pending_offscreen_retires_batch_and_group_targets() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(64), DevicePixels(48));
        let target = make_shared_test_target(&renderer, extent);
        let pictures = [picture(640, 360, 1), picture(640, 360, 2)];

        let first = insert_picture(&renderer, 1, &pictures[0]);
        let first_texture = renderer
            .sprite_atlas
            .metal_texture(first.texture_id)
            .unwrap();
        let offscreen = renderer.new_scene_texture(size(DevicePixels(16), DevicePixels(16)))?;
        let _blurred = renderer.blur(&offscreen, 2.)?;
        assert!(renderer.offscreen.is_some());
        assert!(renderer.offscreen_instances.is_none());

        // Hold up the queue so the committed shared command buffer stays in flight.
        let event = renderer.device.newSharedEvent().unwrap();
        let hold_up = renderer.command_queue.commandBuffer().unwrap();
        hold_up.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
        hold_up.commit();

        let oversized = oversized_scene_with_group();
        assert!(renderer.render_frame(&oversized, &target, extent).is_err());
        assert!(renderer.offscreen.is_none());

        let free_while_in_flight = renderer.group_targets.pool.free_len();
        let retired_while_in_flight = renderer.group_targets.pool.retired_len();

        // Removing picture 1 and inserting picture 2 while the committed command buffer is still
        // running must not reuse `first_texture`.
        renderer.sprite_atlas.remove(&picture_key(1));
        let second = insert_picture(&renderer, 2, &pictures[1]);
        let second_texture = renderer
            .sprite_atlas
            .metal_texture(second.texture_id)
            .unwrap();
        let reused_in_flight = std::ptr::eq(&*second_texture, &*first_texture);

        event.setSignaledValue(1);
        let drain = renderer.command_queue.commandBuffer().unwrap();
        drain.commit();
        drain.waitUntilCompleted();

        assert_eq!(free_while_in_flight, 0);
        assert_eq!(retired_while_in_flight, 1);
        assert!(!reused_in_flight);

        renderer.group_targets.reclaim(true);
        assert_eq!(renderer.group_targets.pool.free_len(), 1);
        assert_eq!(renderer.group_targets.pool.retired_len(), 0);
        assert!(!renderer.instance_buffer_pool.lock().buffers.is_empty());
        Ok(())
    }

    #[test]
    fn failed_offscreen_encode_retires_group_targets_until_next_frame_completes() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(64), DevicePixels(48));
        let offscreen = renderer.new_scene_texture(extent)?;
        let oversized = oversized_scene_with_group();

        assert!(renderer.encode_offscreen(&oversized, &offscreen).is_err());
        assert!(renderer.offscreen.is_some());
        assert_eq!(renderer.group_targets.pool.free_len(), 0);
        assert_eq!(renderer.group_targets.pool.retired_len(), 1);

        renderer.render_scene_to_image(&Scene::default(), extent)?;
        renderer.group_targets.reclaim(true);
        assert_eq!(renderer.group_targets.pool.free_len(), 1);
        assert_eq!(renderer.group_targets.pool.retired_len(), 0);
        Ok(())
    }

    #[test]
    fn failed_frame_without_offscreen_releases_group_targets_immediately() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(64), DevicePixels(48));
        let target = make_shared_test_target(&renderer, extent);
        let oversized = oversized_scene_with_group();

        assert!(renderer.render_frame(&oversized, &target, extent).is_err());
        assert_eq!(renderer.group_targets.pool.retired_len(), 0);
        assert_eq!(renderer.group_targets.pool.free_len(), 1);
        Ok(())
    }

    #[test]
    fn framebuffer_only_switch_invalidates_stale_drawable_damage() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        let extent = size(DevicePixels(64), DevicePixels(64));
        renderer.update_drawable_size(extent);
        let plain = make_quad_scene(&[(0., 0., 64., 64., gpui::red())]);
        renderer.draw_damaged(&plain, None);
        assert!(renderer.layer().unwrap().framebufferOnly());
        let old_key = renderer.drawable_damage[0].0;

        let mut backdrop = make_quad_scene(&[(0., 0., 64., 64., gpui::blue())]);
        insert_backdrop(&mut renderer, &mut backdrop, [16., 16., 32., 32.], 2.)?;
        backdrop.finish();
        let part = Bounds::new(
            gpui::point(DevicePixels(4), DevicePixels(4)),
            size(DevicePixels(8), DevicePixels(8)),
        );
        renderer.draw_damaged(&backdrop, Some(part));
        assert!(!renderer.layer().unwrap().framebufferOnly());
        assert!(
            !renderer
                .drawable_damage
                .iter()
                .any(|(key, _)| *key == old_key),
            "old framebufferOnly drawable key remained in drawable_damage after setFramebufferOnly(false)"
        );
        assert_eq!(
            renderer.take_drawable_damage(old_key, extent, Some(part)),
            None
        );
        Ok(())
    }

    #[test]
    fn custom_pass_rejects_non_finite_bounds_and_unreadable_inputs() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(16), DevicePixels(16));
        let valid_bounds =
            Bounds::new(Point::default(), size(ScaledPixels(16.), ScaledPixels(16.)));
        let valid_mask = ContentMask {
            bounds: valid_bounds,
        };
        let readable = renderer.new_scene_texture(extent)?;
        let mut layer_renderer = MetalRenderer::new(Default::default(), false, false)?;
        layer_renderer.update_drawable_size(extent);
        let unreadable = layer_renderer
            .layer()
            .context("missing layer")?
            .nextDrawable()
            .context("missing drawable")?
            .texture();
        assert!(!unreadable.usage().contains(MTLTextureUsage::ShaderRead));

        for bounds in [
            Bounds::new(
                gpui::point(ScaledPixels(f32::NAN), ScaledPixels(0.)),
                size(ScaledPixels(16.), ScaledPixels(16.)),
            ),
            Bounds::new(
                gpui::point(ScaledPixels(0.), ScaledPixels(f32::INFINITY)),
                size(ScaledPixels(16.), ScaledPixels(16.)),
            ),
            Bounds::new(
                Point::default(),
                size(ScaledPixels(f32::INFINITY), ScaledPixels(16.)),
            ),
            Bounds::new(
                Point::default(),
                size(ScaledPixels(16.), ScaledPixels(f32::NEG_INFINITY)),
            ),
            Bounds::new(
                Point::default(),
                size(ScaledPixels(f32::NAN), ScaledPixels(16.)),
            ),
        ] {
            let mut scene = Scene::default();
            let pass = gpui::CustomPass {
                source: COPY_SHADER,
                vertex: "copy_vertex",
                fragment: "copy_fragment",
                bounds,
                content_mask: valid_mask,
                uniforms: &[0.; 4],
                vertices: &[],
                vertex_count: 3,
            };
            assert!(
                renderer
                    .paint_custom(&mut scene, pass, Some(&*readable))
                    .is_err()
            );
            assert!(
                renderer
                    .paint_backdrop(&mut scene, pass, BackdropBlur::default(), None)
                    .is_err()
            );
            assert!(scene.customs.is_empty());
        }

        let mut scene = Scene::default();
        let pass = gpui::CustomPass {
            source: COPY_SHADER,
            vertex: "copy_vertex",
            fragment: "copy_fragment",
            bounds: valid_bounds,
            content_mask: valid_mask,
            uniforms: &[0.; 4],
            vertices: &[],
            vertex_count: 3,
        };
        assert!(
            renderer
                .paint_custom(&mut scene, pass, Some(&*unreadable))
                .is_err()
        );
        assert!(
            renderer
                .paint_inputs(
                    &mut scene,
                    pass,
                    [Some(readable.clone()), Some(unreadable.clone())]
                )
                .is_err()
        );
        assert!(
            renderer
                .paint_backdrop(&mut scene, pass, BackdropBlur::default(), Some(unreadable))
                .is_err()
        );
        assert!(scene.customs.is_empty());

        // A NaN content mask must clip the custom pass out rather than drawing unclipped.
        let source_scene = make_quad_scene(&[(0., 0., 16., 16., gpui::red())]);
        renderer.encode_offscreen(&source_scene, &readable)?;
        let nan_mask = ContentMask {
            bounds: Bounds::new(
                gpui::point(ScaledPixels(f32::NAN), ScaledPixels(0.)),
                size(ScaledPixels(16.), ScaledPixels(16.)),
            ),
        };
        let mut masked_scene = Scene::default();
        renderer.paint_custom(
            &mut masked_scene,
            gpui::CustomPass {
                content_mask: nan_mask,
                ..pass
            },
            Some(&*readable),
        )?;
        masked_scene.finish();
        let image = renderer.render_scene_to_image(&masked_scene, extent)?;
        assert!(image.pixels().iter().all(|pixel| *pixel == [0, 0, 0, 255]));
        Ok(())
    }

    #[test]
    fn blur_and_encode_offscreen_validate_inputs_before_touching_offscreen() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(16), DevicePixels(16));
        let valid = renderer.new_scene_texture(extent)?;
        let read_only_tile = insert_picture(&renderer, 1, &picture(16, 16, 1));
        let read_only = renderer
            .sprite_atlas
            .metal_texture(read_only_tile.texture_id)
            .context("missing atlas texture")?;
        assert!(read_only.usage().contains(MTLTextureUsage::ShaderRead));
        assert!(!read_only.usage().contains(MTLTextureUsage::RenderTarget));

        let mut layer_renderer = MetalRenderer::new(Default::default(), false, false)?;
        layer_renderer.update_drawable_size(extent);
        let write_only = layer_renderer
            .layer()
            .context("missing layer")?
            .nextDrawable()
            .context("missing drawable")?
            .texture();
        assert!(!write_only.usage().contains(MTLTextureUsage::ShaderRead));
        assert!(write_only.usage().contains(MTLTextureUsage::RenderTarget));

        let mut linear_scene = make_quad_scene(&[(0., 0., 16., 16., gpui::red())]);
        insert_shaded_backdrop(
            &mut renderer,
            &mut linear_scene,
            [0., 0., 16., 16.],
            BackdropBlur {
                sigma: 2.,
                linear: true,
            },
            "backdrop_test_fragment",
        )?;
        linear_scene.finish();
        renderer.render_scene_to_image(&linear_scene, extent)?;
        let wrong_format = renderer
            .custom
            .blur_targets
            .iter()
            .find(|target| target.texture.pixelFormat() == MTLPixelFormat::BGRA8Unorm_sRGB)
            .context("missing sRGB blur target")?
            .texture
            .clone();
        assert!(wrong_format.usage().contains(MTLTextureUsage::ShaderRead));
        assert!(wrong_format.usage().contains(MTLTextureUsage::RenderTarget));

        for sigma in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 513.0] {
            assert!(renderer.blur(&valid, sigma).is_err(), "sigma {sigma}");
            assert!(renderer.offscreen.is_none());
        }
        assert!(renderer.blur(&write_only, 2.0).is_err());
        assert!(renderer.blur(&write_only, 10.0).is_err());
        assert!(renderer.blur(&read_only, 2.0).is_err());
        assert!(renderer.blur(&wrong_format, 2.0).is_err());
        assert!(
            renderer
                .encode_offscreen(&Scene::default(), &read_only)
                .is_err()
        );
        assert!(
            renderer
                .encode_offscreen(&Scene::default(), &wrong_format)
                .is_err()
        );
        assert!(renderer.offscreen.is_none());

        // Zero sigma returns the source unchanged without creating an offscreen command buffer.
        let unchanged = renderer.blur(&valid, 0.0)?;
        assert!(ptr::eq(&*unchanged, &*valid));
        assert!(renderer.offscreen.is_none());

        // Downsampled blur only reads `source`, so a ShaderRead-only source succeeds cleanly.
        let downsampled = renderer.blur(&read_only, 10.0)?;
        assert!(!ptr::eq(&*downsampled, &*read_only));
        assert!(renderer.offscreen.is_some());
        renderer.render_scene_to_image(&Scene::default(), extent)?;
        Ok(())
    }

    #[test]
    fn shows_tracks_presented_scene_layer_state_atlas_and_outside_content() -> Result<()> {
        use gpui::PlatformAtlas as _;
        use std::borrow::Cow;

        let extent = size(DevicePixels(64), DevicePixels(64));
        let first = make_quad_scene(&[(0., 0., 32., 32., gpui::red())]);
        let second = make_quad_scene(&[(16., 0., 32., 32., gpui::blue())]);

        // Headless renderers have no presented layer.
        let mut headless = MetalRenderer::new_headless(Default::default())?;
        assert!(!headless.shows(&first));
        headless.render_scene_to_image(&first, extent)?;
        assert!(!headless.shows(&first));

        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        renderer.update_drawable_size(extent);
        assert!(!renderer.shows(&first));

        renderer.draw(&first);
        assert!(renderer.shows(&first));
        assert!(!renderer.shows(&second));

        // Presenting a different scene updates what is shown.
        renderer.draw(&second);
        assert!(renderer.shows(&second));
        assert!(!renderer.shows(&first));

        // Resizing invalidates the shown frame.
        let resized = size(DevicePixels(80), DevicePixels(64));
        renderer.update_drawable_size(resized);
        assert!(!renderer.shows(&second));
        renderer.draw(&second);
        assert!(renderer.shows(&second));

        // External layer drawableSize or contentsScale mutations also invalidate shows().
        let layer = renderer.layer().context("missing layer")?.retain();
        layer.setDrawableSize(CGSize::new(96., 64.));
        assert!(!renderer.shows(&second));
        layer.setDrawableSize(CGSize::new(80., 64.));
        assert!(renderer.shows(&second));
        let previous_scale = layer.contentsScale();
        layer.setContentsScale(previous_scale + 1.0);
        assert!(!renderer.shows(&second));
        layer.setContentsScale(previous_scale);
        assert!(renderer.shows(&second));

        // Transparency changes invalidate shows(), whereas redundant calls preserve it.
        renderer.update_transparency(false);
        assert!(renderer.shows(&second));
        renderer.update_transparency(true);
        assert!(!renderer.shows(&second));
        renderer.draw(&second);
        assert!(renderer.shows(&second));

        // Synchronous transactions and one-shot frame observers always present.
        renderer.set_presents_with_transaction(true);
        assert!(!renderer.shows(&second));
        renderer.set_presents_with_transaction(false);
        assert!(renderer.shows(&second));

        renderer.observer = Some(Arc::new(|_| {}));
        assert!(!renderer.shows(&second));
        renderer.observer = None;
        assert!(renderer.shows(&second));

        // Atlas uploads invalidate shows(), and render_to_image does not clear that flag.
        let key = gpui::AtlasKey::Image(gpui::RenderImageParams {
            image_id: gpui::ImageId(701),
            frame_index: 0,
        });
        let tile_size = size(DevicePixels(8), DevicePixels(8));
        let pixels = vec![255u8; 8 * 8 * 4];
        renderer
            .sprite_atlas()
            .get_or_insert_with(key.clone(), &mut || {
                Ok(Some((tile_size, Cow::Borrowed(pixels.as_slice()))))
            })?;
        assert!(!renderer.shows(&second));
        let _ = renderer.render_to_image(&second)?;
        assert!(
            !renderer.shows(&second),
            "offscreen readback must not clear pending atlas changes for window presentation"
        );
        renderer.draw(&second);
        assert!(renderer.shows(&second));

        // Removing the last tile of a texture slot invalidates shows().
        renderer.sprite_atlas().remove(&key);
        assert!(!renderer.shows(&second));
        renderer.draw(&second);
        assert!(renderer.shows(&second));

        // Pending offscreen command buffers must not be stranded by skipping a frame.
        let offscreen = renderer.new_scene_texture(size(DevicePixels(16), DevicePixels(16)))?;
        renderer.encode_offscreen(&first, &offscreen)?;
        assert!(!renderer.shows(&second));
        renderer.draw(&second);
        assert!(renderer.shows(&second));

        // Releasing hidden buffers and explicit invalidation clear the shown frame.
        renderer.release_buffers();
        assert!(!renderer.shows(&second));
        renderer.draw(&second);
        assert!(renderer.shows(&second));
        renderer.forget_shown_frame();
        assert!(!renderer.shows(&second));
        renderer.draw(&second);
        assert!(renderer.shows(&second));

        // A frame that failed on the GPU never reached the screen.
        renderer.frame_failed.store(true, Ordering::Release);
        assert!(!renderer.shows(&second));
        renderer.draw(&second);
        assert!(renderer.shows(&second));

        // A failed draw clears the shown frame and leaves pending atlas changes intact.
        renderer.sprite_atlas().get_or_insert_with(key, &mut || {
            Ok(Some((tile_size, Cow::Borrowed(pixels.as_slice()))))
        })?;
        let oversized = oversized_scene_with_group();
        renderer.draw(&oversized);
        assert!(!renderer.shows(&oversized));
        assert!(!renderer.shows(&second));
        assert!(renderer.sprite_atlas().changed_since_frame());
        renderer.draw(&second);
        assert!(renderer.shows(&second));

        // Backdrop effects participate in PaintedFrame matching.
        let effect_mask = ContentMask {
            bounds: Bounds::new(Point::default(), size(ScaledPixels(80.), ScaledPixels(64.))),
        };
        let mut effect_scene = make_quad_scene(&[(0., 0., 80., 64., gpui::red())]);
        effect_scene.insert_primitive(gpui::PaintCustom::backdrop_effect(
            Rc::new(gpui::test_effects::pixel_inversion(
                [0., 0., 80., 64.],
                [80, 64],
            )),
            effect_mask,
        ));
        effect_scene.finish();
        renderer.draw(&effect_scene);
        assert!(renderer.shows(&effect_scene));

        let mut moved_effect_scene = make_quad_scene(&[(0., 0., 80., 64., gpui::red())]);
        moved_effect_scene.insert_primitive(gpui::PaintCustom::backdrop_effect(
            Rc::new(gpui::test_effects::pixel_inversion(
                [4., 0., 76., 64.],
                [80, 64],
            )),
            effect_mask,
        ));
        moved_effect_scene.finish();
        assert!(!renderer.shows(&moved_effect_scene));

        // Non-effect custom passes have outside content and never match.
        let mut custom_scene = Scene::default();
        let valid_bounds =
            Bounds::new(Point::default(), size(ScaledPixels(16.), ScaledPixels(16.)));
        renderer.paint_custom(
            &mut custom_scene,
            gpui::CustomPass {
                source: COPY_SHADER,
                vertex: "copy_vertex",
                fragment: "copy_fragment",
                bounds: valid_bounds,
                content_mask: ContentMask {
                    bounds: valid_bounds,
                },
                uniforms: &[0.; 4],
                vertices: &[],
                vertex_count: 3,
            },
            Some(&*offscreen),
        )?;
        custom_scene.finish();
        renderer.draw(&custom_scene);
        assert!(!renderer.shows(&custom_scene));
        Ok(())
    }
}
